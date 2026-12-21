/**
 * Strict output JSON schema, taxonomy normalization, and grounding guardrails
 * for Customer Support Ticket Classification.
 */

export const CATEGORY_TO_QUEUE = {
  Billing: "Billing Support",
  Technical: "Technical Support",
  General: "General Support",
};

export const VALID_CATEGORIES = Object.keys(CATEGORY_TO_QUEUE);
export const VALID_PRIORITIES = ["High", "Medium", "Low"];

export const OUTPUT_JSON_SCHEMA = {
  type: "object",
  properties: {
    category: {
      type: "string",
      enum: VALID_CATEGORIES,
      description:
        "Ticket category strictly based on input text: 'Billing', 'Technical', or 'General'.",
    },
    priority: {
      type: "string",
      enum: VALID_PRIORITIES,
      description:
        "Urgency level strictly based on input text: 'High', 'Medium', or 'Low'.",
    },
    routing_queue: {
      type: "string",
      enum: Object.values(CATEGORY_TO_QUEUE),
      description:
        "Support queue mapped to category: 'Billing Support', 'Technical Support', or 'General Support'.",
    },
    response_draft: {
      type: "string",
      description:
        "Polite, concise draft reply grounded strictly in the provided ticket text without inventing external facts, timelines, or policies.",
    },
  },
  required: ["category", "priority", "routing_queue", "response_draft"],
  additionalProperties: false,
};

const VAGUE_PATTERNS = [
  /^(something|it|this|things?)\s+(is|are|went|looks?|seems?)\s+(wrong|broken|off|weird|not working|bad)\.?$/i,
  /^(help|issue|problem|error|hello|hi|hey)\.?$/i,
  /^(need help|not working|broken|please help)\.?$/i,
];

/**
 * Checks if a ticket is empty or too vague to determine a specific billing/technical issue.
 */
export function isVagueTicketText(ticketText) {
  const cleaned = String(ticketText || "").trim();
  if (!cleaned) return true;
  if (VAGUE_PATTERNS.some((re) => re.test(cleaned))) return true;
  const words = cleaned.split(/\s+/).filter(Boolean);
  const hasSpecificDomainSignal =
    /\b(charge|charged|bill|billing|invoice|refund|payment|subscription|card|crash|error|500|404|timeout|bug|api|login|password|reset|outage|down|slow|fail|failed)\b/i.test(
      cleaned
    );
  return words.length <= 4 && !hasSpecificDomainSignal;
}

function normalizeCategory(rawCategory) {
  const val = String(rawCategory || "").trim().toLowerCase();
  if (val.includes("bill") || val.includes("payment") || val.includes("refund")) {
    return "Billing";
  }
  if (val.includes("tech") || val.includes("bug") || val.includes("engineering")) {
    return "Technical";
  }
  return "General";
}

function normalizePriority(rawPriority) {
  const val = String(rawPriority || "").trim().toLowerCase();
  if (val === "high" || val.includes("urgent") || val.includes("critical")) {
    return "High";
  }
  if (val === "low" || val.includes("minor")) {
    return "Low";
  }
  if (val === "medium" || val.includes("normal")) {
    return "Medium";
  }
  return "Low";
}

/**
 * Validates and normalizes model output into the exact 4-field schema,
 * enforcing grounded priority/category invariants for empty or vague inputs.
 */
export function validateAndNormalizeOutput(rawOutput, parsedTicket) {
  const obj = rawOutput && typeof rawOutput === "object" ? rawOutput : {};
  let category = normalizeCategory(obj.category);
  let priority = normalizePriority(obj.priority);
  let responseDraft =
    typeof obj.response_draft === "string" ? obj.response_draft.trim() : "";

  if (!parsedTicket.ticket_text) {
    category = "General";
    priority = "Low";
    responseDraft =
      "Thank you for reaching out. Could you please share details about your issue so we can assist you?";
  } else if (isVagueTicketText(parsedTicket.ticket_text)) {
    category = "General";
    priority = "Low";
    if (!responseDraft) {
      responseDraft =
        "Thank you for contacting support. Could you please provide more details about what went wrong so we can look into it for you?";
    }
  }

  if (!responseDraft) {
    responseDraft =
      "Thank you for contacting support. We have received your request and will review the details shortly.";
  }

  const routingQueue = CATEGORY_TO_QUEUE[category];

  return {
    category,
    priority,
    routing_queue: routingQueue,
    response_draft: responseDraft,
  };
}
