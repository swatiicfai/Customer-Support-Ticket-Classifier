import {
  CATEGORY_TO_QUEUE,
  OUTPUT_JSON_SCHEMA,
  isVagueTicketText,
} from "./guardrails.js";

const SYSTEM_INSTRUCTIONS = `You are a strictly grounded Customer Support Ticket Classifier.
Analyze ONLY the provided ticket text and metadata. Do NOT assume or invent external facts, policies, URLs, timelines, or customer details.

Classification rules:
1. category (must be one of: "Billing", "Technical", "General"):
   - "Billing": charges, duplicate billing, refunds, invoices, payments, subscription billing.
   - "Technical": bugs, crashes, error codes (500/404), broken features, outages, API or app failures.
   - "General": how-to questions (e.g., "How do I reset my password?"), general inquiries, or vague/unclear messages (e.g., "Something is wrong").
2. priority (must be one of: "High", "Medium", "Low"):
   - "High": urgent language ("immediately", "urgent", "asap"), duplicate/incorrect charges, financial loss, or blocking outage.
   - "Medium": specific technical bug or actionable general/how-to inquiry without critical urgency.
   - "Low": vague/underspecified issue ("Something is wrong"), minor question, or informational feedback.
3. routing_queue:
   - "Billing" -> "Billing Support"
   - "Technical" -> "Technical Support"
   - "General" -> "General Support"
4. response_draft:
   - Polite, concise customer reply referencing ONLY details present in the ticket.
   - If critical details are missing or vague, ask the customer to share them (e.g., transaction ID for billing, or details of what happened for vague tickets).

Return valid JSON matching the exact schema.`;

export function buildUserPrompt(parsedTicket) {
  const parts = [];
  if (parsedTicket.ticket_id) parts.push(`ticket_id: ${parsedTicket.ticket_id}`);
  if (parsedTicket.channel) parts.push(`channel: ${parsedTicket.channel}`);
  parts.push(`ticket_text: ${parsedTicket.ticket_text || "(empty)"}`);
  return `${SYSTEM_INSTRUCTIONS}\n\nTicket:\n${parts.join("\n")}`;
}

function parseJsonResponse(text) {
  const cleaned = String(text || "")
    .trim()
    .replace(/^```json\s*/i, "")
    .replace(/^```\s*/i, "")
    .replace(/```\s*$/i, "")
    .trim();
  return JSON.parse(cleaned);
}

/**
 * Calls Gemini using the official @google/genai Interactions API when installed,
 * or falls back to the Gemini Interactions REST API via built-in fetch.
 */
async function callGemini(prompt) {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error("GEMINI_API_KEY is not configured.");
  }
  const model = process.env.GEMINI_MODEL || "gemini-4-hydrogen";

  try {
    const mod = await import("@google/genai");
    const GoogleGenAI = mod.GoogleGenAI;
    const client = new GoogleGenAI({ apiKey });
    const interaction = await client.interactions.create({
      model,
      input: prompt,
      response_format: {
        type: "text",
        mime_type: "application/json",
        schema: OUTPUT_JSON_SCHEMA,
      },
    });
    return parseJsonResponse(interaction.output_text);
  } catch (err) {
    if (err?.code !== "ERR_MODULE_NOT_FOUND") {
      throw err;
    }
  }

  const response = await fetch(
    "https://generativelanguage.googleapis.com/v1/interactions",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        model,
        input: prompt,
        response_format: {
          type: "text",
          mime_type: "application/json",
          schema: OUTPUT_JSON_SCHEMA,
        },
      }),
    }
  );

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Gemini API error (${response.status}): ${body}`);
  }

  const data = await response.json();
  const outputText = extractInteractionText(data);
  return parseJsonResponse(outputText);
}

function extractInteractionText(interaction) {
  if (typeof interaction?.output_text === "string") {
    return interaction.output_text;
  }
  const steps = Array.isArray(interaction?.steps) ? interaction.steps : [];
  for (let i = steps.length - 1; i >= 0; i -= 1) {
    const step = steps[i];
    if (step?.type === "model_output" && Array.isArray(step.content)) {
      const texts = step.content
        .filter((c) => c?.type === "text" && typeof c.text === "string")
        .map((c) => c.text);
      if (texts.length > 0) return texts.join("");
    }
  }
  throw new Error("Gemini response did not contain model_output text.");
}

async function callOpenAI(prompt) {
  const apiKey = process.env.OPENAI_API_KEY;
  if (!apiKey) {
    throw new Error("OPENAI_API_KEY is not configured.");
  }
  const baseUrl = (
    process.env.OPENAI_BASE_URL || "https://api.openai.com/v1"
  ).replace(/\/+$/, "");
  const model = process.env.OPENAI_MODEL || "gpt-4o-mini";

  const response = await fetch(`${baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${apiKey}`,
    },
    body: JSON.stringify({
      model,
      temperature: 0,
      messages: [
        { role: "system", content: SYSTEM_INSTRUCTIONS },
        { role: "user", content: prompt },
      ],
      response_format: {
        type: "json_schema",
        json_schema: {
          name: "ticket_classification",
          strict: true,
          schema: OUTPUT_JSON_SCHEMA,
        },
      },
    }),
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`OpenAI API error (${response.status}): ${body}`);
  }

  const data = await response.json();
  const content = data?.choices?.[0]?.message?.content;
  return parseJsonResponse(content);
}

async function callOllama(prompt) {
  const baseUrl = (
    process.env.OLLAMA_BASE_URL || "http://localhost:11434"
  ).replace(/\/+$/, "");
  const model = process.env.OLLAMA_MODEL || "llama3.1";

  const response = await fetch(`${baseUrl}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model,
      stream: false,
      format: OUTPUT_JSON_SCHEMA,
      messages: [{ role: "user", content: prompt }],
    }),
  });

  if (!response.ok) {
    const body = await response.text();
    throw new Error(`Ollama API error (${response.status}): ${body}`);
  }

  const data = await response.json();
  return parseJsonResponse(data?.message?.content);
}

/**
 * Deterministic grounded classifier for offline use, testing, and fallback.
 * Strictly relies only on patterns present in parsedTicket.ticket_text.
 */
function classifyLocally(parsedTicket) {
  const text = parsedTicket.ticket_text || "";
  const lower = text.toLowerCase();

  const billingRegex =
    /\b(charge|charged|double\s*charge|charged\s*twice|billing|bill|invoice|refund|payment|subscription|credit\s*card|overcharged|receipt|deducted)\b/i;
  const technicalRegex =
    /\b(crash|crashed|error|500|404|403|timeout|bug|broken|api|server|outage|down|not\s*loading|won't\s*load|failed|failure|exception|glitch|freeze|slow)\b/i;
  const generalHowToRegex =
    /\b(how\s+do\s+i|how\s+to|reset\s+(?:my\s+)?password|forgot\s+password|change\s+email|update\s+profile|where\s+can\s+i|account\s+settings)\b/i;
  const urgencyRegex =
    /\b(immediately|urgent|urgently|asap|right\s+now|critical|emergency|blocked|cannot\s+access|outage|down|charged\s+twice|double\s*charge)\b/i;

  if (!text || isVagueTicketText(text)) {
    return {
      category: "General",
      priority: "Low",
      routing_queue: CATEGORY_TO_QUEUE.General,
      response_draft:
        "Thank you for contacting support. Could you please share more details about the issue you are experiencing so we can assist you?",
    };
  }

  let category = "General";
  if (billingRegex.test(lower)) {
    category = "Billing";
  } else if (generalHowToRegex.test(lower) && !technicalRegex.test(lower)) {
    category = "General";
  } else if (technicalRegex.test(lower)) {
    category = "Technical";
  }

  let priority = "Medium";
  if (urgencyRegex.test(lower)) {
    priority = "High";
  } else if (
    category === "General" &&
    /\b(question|wondering|info|information|feedback|suggestion)\b/i.test(lower)
  ) {
    priority = "Low";
  }

  let responseDraft;
  if (category === "Billing") {
    if (/charged\s*twice|double\s*charge/i.test(lower)) {
      responseDraft =
        "We apologize for the inconvenience. We will review the duplicate charge and process a refund shortly. Please share your transaction ID if available.";
    } else if (/refund/i.test(lower)) {
      responseDraft =
        "Thank you for reaching out about your refund request. Our billing team will review your account details and follow up shortly. Please share your transaction or invoice ID if available.";
    } else {
      responseDraft =
        "We apologize for the billing concern. Our Billing Support team will review the charge on your account shortly. Please share your invoice or transaction ID if available.";
    }
  } else if (category === "Technical") {
    responseDraft =
      "We apologize for the technical issue you are experiencing. Our Technical Support team is investigating this and will follow up shortly. Please share any error messages or steps to reproduce if available.";
  } else if (/password/i.test(lower)) {
    responseDraft =
      "Thank you for reaching out. You can reset your password using the password reset option on the sign-in page. If you still need assistance, please reply with the email address associated with your account.";
  } else {
    responseDraft =
      "Thank you for contacting support. We have received your inquiry and routed it to our General Support team, who will respond shortly.";
  }

  return {
    category,
    priority,
    routing_queue: CATEGORY_TO_QUEUE[category],
    response_draft: responseDraft,
  };
}

/**
 * Resolves active provider based on explicit selection or available credentials.
 */
export function resolveProvider(requestedProvider) {
  const pref = String(
    requestedProvider || process.env.LLM_PROVIDER || "auto"
  ).toLowerCase();

  if (pref !== "auto") return pref;
  if (process.env.GEMINI_API_KEY) return "gemini";
  if (process.env.OPENAI_API_KEY) return "openai";
  return "local";
}

/**
 * Invokes the chosen LLM provider (or deterministic local classifier)
 * and returns the raw parsed JSON object.
 */
export async function runClassificationProvider(parsedTicket, requestedProvider) {
  const provider = resolveProvider(requestedProvider);
  const prompt = buildUserPrompt(parsedTicket);

  let rawResult;
  if (provider === "gemini") {
    rawResult = await callGemini(prompt);
  } else if (provider === "openai") {
    rawResult = await callOpenAI(prompt);
  } else if (provider === "ollama") {
    rawResult = await callOllama(prompt);
  } else if (provider === "local") {
    rawResult = classifyLocally(parsedTicket);
  } else {
    throw new Error(
      `Unsupported provider '${provider}'. Choose from: auto, gemini, openai, ollama, local.`
    );
  }

  return { provider, rawResult };
}
