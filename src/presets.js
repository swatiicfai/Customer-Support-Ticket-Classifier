/**
 * Official Phase 1 example & test cases for quick testing and UI presets.
 */

export const PRESET_TICKETS = [
  {
    id: "example-tck-2001",
    label: "Example: Duplicate Charge (TCK-2001)",
    expected: { category: "Billing", priority: "High", routing_queue: "Billing Support" },
    input:
      "ticket_id: TCK-2001\nchannel: email\nticket_text: I was charged twice for my subscription. Please fix this immediately.",
  },
  {
    id: "case-1-billing",
    label: "Test Case 1: Urgent Billing Issue",
    expected: { category: "Billing", priority: "High", routing_queue: "Billing Support" },
    input:
      "ticket_id: TCK-2042\nchannel: chat\nticket_text: Urgent: My invoice shows an unauthorized payment deduction. Please refund immediately.",
  },
  {
    id: "case-2-general",
    label: "Test Case 2: General Query (Password Reset)",
    expected: { category: "General", priority: "Medium", routing_queue: "General Support" },
    input: "How do I reset my password?",
  },
  {
    id: "case-3-vague",
    label: "Test Case 3: Vague Issue",
    expected: { category: "General", priority: "Low", routing_queue: "General Support" },
    input: "Something is wrong",
  },
  {
    id: "extra-technical",
    label: "Extra: Technical Error (500 API)",
    expected: { category: "Technical", priority: "High", routing_queue: "Technical Support" },
    input:
      "ticket_id: TCK-2099\nchannel: web\nticket_text: Our checkout API keeps returning HTTP 500 error and customers cannot access the service.",
  },
];
