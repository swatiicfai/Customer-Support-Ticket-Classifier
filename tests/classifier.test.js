import assert from "node:assert/strict";
import test from "node:test";
import { classifyBatch, classifyTicket } from "../src/classifier.js";
import {
  CATEGORY_TO_QUEUE,
  validateAndNormalizeOutput,
} from "../src/guardrails.js";
import { parseTicketInput } from "../src/parser.js";
import { createServer } from "../src/server.js";

function assertExactOutputSchema(output) {
  assert.deepEqual(
    Object.keys(output).sort(),
    ["category", "priority", "response_draft", "routing_queue"]
  );
  assert.equal(typeof output.category, "string");
  assert.equal(typeof output.priority, "string");
  assert.equal(typeof output.routing_queue, "string");
  assert.equal(typeof output.response_draft, "string");
  assert.ok(output.response_draft.length > 0);
  assert.equal(output.routing_queue, CATEGORY_TO_QUEUE[output.category]);
}

test("Parser handles structured key-value and plain-text tickets", () => {
  const structured = parseTicketInput(
    "ticket_id: TCK-2001\nchannel: email\nticket_text: I was charged twice for my subscription."
  );
  assert.equal(structured.ticket_id, "TCK-2001");
  assert.equal(structured.channel, "email");
  assert.equal(structured.ticket_text, "I was charged twice for my subscription.");

  const plain = parseTicketInput("How do I reset my password?");
  assert.equal(plain.ticket_id, null);
  assert.equal(plain.channel, null);
  assert.equal(plain.ticket_text, "How do I reset my password?");
});

test("Example Input (TCK-2001): Duplicate charge classifies as Billing / High", async () => {
  const input =
    "ticket_id: TCK-2001\nchannel: email\nticket_text: I was charged twice for my subscription. Please fix this immediately.";
  const result = await classifyTicket(input, { provider: "local" });
  assertExactOutputSchema(result);
  assert.equal(result.category, "Billing");
  assert.equal(result.priority, "High");
  assert.equal(result.routing_queue, "Billing Support");
  assert.match(result.response_draft, /refund|duplicate/i);
});

test("Test Case 1: Billing issue classifies as Billing / High", async () => {
  const result = await classifyTicket(
    "Urgent: unauthorized invoice charge on my credit card, please fix immediately.",
    { provider: "local" }
  );
  assertExactOutputSchema(result);
  assert.equal(result.category, "Billing");
  assert.equal(result.priority, "High");
  assert.equal(result.routing_queue, "Billing Support");
});

test("Test Case 2: General query ('How do I reset my password?') classifies as General", async () => {
  const result = await classifyTicket("How do I reset my password?", {
    provider: "local",
  });
  assertExactOutputSchema(result);
  assert.equal(result.category, "General");
  assert.equal(result.routing_queue, "General Support");
});

test("Test Case 3: Vague issue ('Something is wrong') classifies as General / Low", async () => {
  const result = await classifyTicket("Something is wrong", {
    provider: "local",
  });
  assertExactOutputSchema(result);
  assert.equal(result.category, "General");
  assert.equal(result.priority, "Low");
  assert.equal(result.routing_queue, "General Support");
});

test("Technical error ticket classifies as Technical / High -> Technical Support", async () => {
  const result = await classifyTicket(
    "Production API returns 500 error and users cannot access the portal.",
    { provider: "local" }
  );
  assertExactOutputSchema(result);
  assert.equal(result.category, "Technical");
  assert.equal(result.priority, "High");
  assert.equal(result.routing_queue, "Technical Support");
});

test("Guardrails override ungrounded LLM labels on vague input", () => {
  const parsed = parseTicketInput("Something is wrong");
  const normalized = validateAndNormalizeOutput(
    {
      category: "Billing",
      priority: "High",
      routing_queue: "Wrong Queue",
      response_draft: "",
    },
    parsed
  );
  assertExactOutputSchema(normalized);
  assert.equal(normalized.category, "General");
  assert.equal(normalized.priority, "Low");
  assert.equal(normalized.routing_queue, "General Support");
});

test("Batch classification handles mixed inputs", async () => {
  const results = await classifyBatch(
    [
      "I was charged twice for my subscription. Please fix this immediately.",
      "How do I reset my password?",
      "Something is wrong",
    ],
    { provider: "local" }
  );
  assert.equal(results.length, 3);
  assert.equal(results[0].category, "Billing");
  assert.equal(results[1].category, "General");
  assert.equal(results[2].priority, "Low");
});

test("HTTP server serves health, presets, single classify, and batch endpoints", async () => {
  const server = createServer();
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  const baseUrl = `http://127.0.0.1:${port}`;

  try {
    const healthRes = await fetch(`${baseUrl}/api/health`);
    assert.equal(healthRes.status, 200);
    const health = await healthRes.json();
    assert.equal(health.status, "ok");

    const classifyRes = await fetch(`${baseUrl}/api/classify`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ticket:
          "ticket_id: TCK-2001\nchannel: email\nticket_text: I was charged twice for my subscription. Please fix this immediately.",
        provider: "local",
      }),
    });
    assert.equal(classifyRes.status, 200);
    const classified = await classifyRes.json();
    assertExactOutputSchema(classified.result);
    assert.equal(classified.result.category, "Billing");

    const batchRes = await fetch(`${baseUrl}/api/batch`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        tickets: ["How do I reset my password?", "Something is wrong"],
        provider: "local",
      }),
    });
    assert.equal(batchRes.status, 200);
    const batch = await batchRes.json();
    assert.equal(batch.summary.total, 2);
    assert.equal(batch.summary.byCategory.General, 2);
  } finally {
    await new Promise((resolve) => server.close(resolve));
  }
});
