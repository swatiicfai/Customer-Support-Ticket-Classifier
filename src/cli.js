import fs from "node:fs";
import { classifyBatch, classifyTicket } from "./classifier.js";
import { PRESET_TICKETS } from "./presets.js";

function parseArgs(argv) {
  const args = { provider: undefined, ticket: undefined, file: undefined, presets: false };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--provider" && argv[i + 1]) {
      args.provider = argv[++i];
    } else if (arg === "--ticket" && argv[i + 1]) {
      args.ticket = argv[++i];
    } else if (arg === "--file" && argv[i + 1]) {
      args.file = argv[++i];
    } else if (arg === "--presets") {
      args.presets = true;
    } else if (arg === "--help" || arg === "-h") {
      args.help = true;
    }
  }
  return args;
}

function printHelp() {
  console.log(`Customer Support Ticket Classifier CLI

Usage:
  node src/cli.js --ticket "I was charged twice. Please fix this immediately."
  node src/cli.js --presets [--provider auto|gemini|openai|ollama|local]
  node src/cli.js --file tickets.json [--provider auto|gemini|openai|ollama|local]
`);
}

async function main() {
  const args = parseArgs(process.argv.slice(2));
  if (args.help) {
    printHelp();
    return;
  }

  if (args.presets) {
    const results = [];
    for (const preset of PRESET_TICKETS) {
      const output = await classifyTicket(preset.input, { provider: args.provider });
      results.push({ label: preset.label, output });
    }
    console.log(JSON.stringify(results, null, 2));
    return;
  }

  if (args.file) {
    const raw = fs.readFileSync(args.file, "utf8");
    const items = JSON.parse(raw);
    const results = await classifyBatch(items, { provider: args.provider });
    console.log(JSON.stringify(results, null, 2));
    return;
  }

  if (args.ticket) {
    const output = await classifyTicket(args.ticket, { provider: args.provider });
    console.log(JSON.stringify(output, null, 2));
    return;
  }

  // Default: run the official Example Input (TCK-2001)
  const sample = PRESET_TICKETS[0].input;
  const output = await classifyTicket(sample, { provider: args.provider });
  console.log(JSON.stringify(output, null, 2));
}

main().catch((err) => {
  console.error("Error:", err.message);
  process.exit(1);
});
