# Customer Support Ticket Classifier (Phase 1 — Project #11)

A grounded Generative AI system that classifies customer support tickets, assigns priority, routes tickets to the appropriate support queue, and drafts polite, strictly grounded responses using **only** the provided ticket text.

## Problem Statement & Objectives
- Automatically classify incoming support tickets (`Billing`, `Technical`, `General`).
- Assign priority (`High`, `Medium`, `Low`) and route to the matching queue (`Billing Support`, `Technical Support`, `General Support`).
- Generate a concise, grounded `response_draft` without relying on external context or fabricating details.
- Output strict, validated JSON matching the expected schema.

## Expected Output Schema
```json
{
  "category": "string",
  "priority": "string",
  "routing_queue": "string",
  "response_draft": "string"
}
```

## Architecture
- `src/parser.js`: Parses both structured key-value tickets (`ticket_id`, `channel`, `ticket_text`) and free-text messages.
- `src/guardrails.js`: Enforces `OUTPUT_JSON_SCHEMA`, canonical `category -> routing_queue` mapping, and strict grounding invariants for vague or empty inputs (e.g., `"Something is wrong"`).
- `src/llmClient.js`: Supports **Gemini (`gemini-4-hydrogen`)** via the Interactions API (`@google/genai` or native `fetch` REST fallback), **OpenAI-compatible APIs**, **Ollama**, and a **Deterministic Local** engine for zero-dependency offline execution.
- `src/classifier.js`: Orchestrates single-ticket and batch classification (`classifyTicket`, `classifyBatch`).
- `src/server.js` & `public/index.html`: Interactive web dashboard with single-ticket inspection, 1-click official test presets, and batch triage export.
- `src/cli.js`: Command-line interface for single tickets, preset benchmarks, and JSON batch files.

## Quick Start

### 1. Run Official Test Suite
```bash
npm test
```

### 2. Run CLI Examples
```bash
# Run the official TCK-2001 example
npm run cli

# Run all 5 preset cases (including Test Cases 1, 2, and 3)
node src/cli.js --presets

# Classify a custom ticket
node src/cli.js --ticket "How do I reset my password?"

# Batch classify a JSON file
node src/cli.js --file sample_tickets.json
```

### 3. Start Web Dashboard
```bash
npm start
```
Then open `http://127.0.0.1:3000`.

## Using a Live LLM Provider (Optional)
Copy `.env.example` to `.env` and set your credentials:
- **Gemini (Recommended):** Set `GEMINI_API_KEY` (defaults to `gemini-4-hydrogen`). Optionally install `@google/genai` (`npm install @google/genai`), or rely on the built-in Interactions REST client.
- **OpenAI-compatible:** Set `OPENAI_API_KEY` (and optionally `OPENAI_BASE_URL`, `OPENAI_MODEL`).
- **Ollama (Local LLM):** Set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=llama3.1`.
- **Offline / Deterministic Mode:** Works automatically when no API key is set (`LLM_PROVIDER=local` or `auto` fallback).

## Test Cases Covered
1. **Billing Issue:** Duplicate charge / urgent billing request → `Billing`, `High`, `Billing Support`.
2. **General Query:** `"How do I reset my password?"` → `General`, `General Support`.
3. **Vague Issue:** `"Something is wrong"` → `General`, `Low`, `General Support`, asking for clarification without inventing facts.
