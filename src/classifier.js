import { loadEnvFile } from "./env.js";
import { validateAndNormalizeOutput } from "./guardrails.js";
import { runClassificationProvider } from "./llmClient.js";
import { parseTicketInput } from "./parser.js";

loadEnvFile();

/**
 * Classifies a single customer support ticket and returns the exact
 * 4-field schema: { category, priority, routing_queue, response_draft }.
 * Pass `{ includeMetadata: true }` to receive parsed ticket metadata and provider info separately.
 */
export async function classifyTicket(input, options = {}) {
  const parsedTicket = parseTicketInput(input);
  const { provider, rawResult } = await runClassificationProvider(
    parsedTicket,
    options.provider
  );
  const result = validateAndNormalizeOutput(rawResult, parsedTicket);

  if (options.includeMetadata) {
    return {
      result,
      metadata: {
        ticket_id: parsedTicket.ticket_id,
        channel: parsedTicket.channel,
        ticket_text: parsedTicket.ticket_text,
        provider,
      },
    };
  }

  return result;
}

/**
 * Classifies an array of tickets sequentially or in bounded batches.
 */
export async function classifyBatch(inputs, options = {}) {
  const items = Array.isArray(inputs) ? inputs : [];
  const results = [];
  for (const item of items) {
    const classified = await classifyTicket(item, {
      ...options,
      includeMetadata: true,
    });
    results.push({
      ticket_id: classified.metadata.ticket_id,
      channel: classified.metadata.channel,
      ticket_text: classified.metadata.ticket_text,
      provider: classified.metadata.provider,
      ...classified.result,
    });
  }
  return results;
}
