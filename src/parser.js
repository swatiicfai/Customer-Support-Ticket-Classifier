/**
 * Parses raw customer support ticket text or structured objects
 * into normalized ticket fields without assuming missing metadata.
 */

const FIELD_PREFIX_REGEX = /^(ticket_id|channel|ticket_text|subject|message)\s*:\s*(.*)$/i;

/**
 * Parses either a key-value formatted string, a plain text message,
 * or an object `{ ticket_id, channel, ticket_text }`.
 * @param {string | Record<string, unknown>} input
 * @returns {{ ticket_id: string | null, channel: string | null, ticket_text: string, raw: string }}
 */
export function parseTicketInput(input) {
  if (input && typeof input === "object" && !Array.isArray(input)) {
    const ticketId = input.ticket_id ? String(input.ticket_id).trim() : null;
    const channel = input.channel ? String(input.channel).trim() : null;
    const ticketText = String(
      input.ticket_text ?? input.text ?? input.message ?? ""
    ).trim();
    const rawParts = [];
    if (ticketId) rawParts.push(`ticket_id: ${ticketId}`);
    if (channel) rawParts.push(`channel: ${channel}`);
    if (ticketText) rawParts.push(`ticket_text: ${ticketText}`);
    return {
      ticket_id: ticketId,
      channel,
      ticket_text: ticketText,
      raw: rawParts.join("\n"),
    };
  }

  const raw = String(input ?? "").trim();
  if (!raw) {
    return { ticket_id: null, channel: null, ticket_text: "", raw: "" };
  }

  const lines = raw.split(/\r?\n/);
  let ticketId = null;
  let channel = null;
  const textLines = [];
  let inTicketText = false;
  let sawStructuredField = false;

  for (const line of lines) {
    const match = line.match(FIELD_PREFIX_REGEX);
    if (match) {
      const key = match[1].toLowerCase();
      const val = match[2].trim();
      sawStructuredField = true;
      if (key === "ticket_id") {
        ticketId = val || null;
        inTicketText = false;
        continue;
      }
      if (key === "channel") {
        channel = val || null;
        inTicketText = false;
        continue;
      }
      if (key === "ticket_text" || key === "message" || key === "subject") {
        if (val) textLines.push(val);
        inTicketText = true;
        continue;
      }
    }

    if (inTicketText || !sawStructuredField) {
      textLines.push(line);
    }
  }

  const ticketText = textLines.join("\n").trim();

  return {
    ticket_id: ticketId,
    channel,
    ticket_text: ticketText || (sawStructuredField ? "" : raw),
    raw,
  };
}
