import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { classifyBatch, classifyTicket } from "./classifier.js";
import { loadEnvFile } from "./env.js";
import { resolveProvider } from "./llmClient.js";
import { PRESET_TICKETS } from "./presets.js";

loadEnvFile();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const PUBLIC_DIR = path.resolve(__dirname, "..", "public");

function sendJson(res, statusCode, payload) {
  const body = JSON.stringify(payload, null, 2);
  res.writeHead(statusCode, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(body),
  });
  res.end(body);
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    let raw = "";
    req.on("data", (chunk) => {
      raw += chunk;
      if (raw.length > 1024 * 1024) {
        reject(new Error("Request body too large."));
        req.destroy();
      }
    });
    req.on("end", () => {
      try {
        resolve(raw ? JSON.parse(raw) : {});
      } catch {
        reject(new Error("Invalid JSON request body."));
      }
    });
    req.on("error", reject);
  });
}

function summarizeBatch(items) {
  const byCategory = { Billing: 0, Technical: 0, General: 0 };
  const byPriority = { High: 0, Medium: 0, Low: 0 };
  for (const item of items) {
    byCategory[item.category] = (byCategory[item.category] || 0) + 1;
    byPriority[item.priority] = (byPriority[item.priority] || 0) + 1;
  }
  return { total: items.length, byCategory, byPriority };
}

export function createServer() {
  return http.createServer(async (req, res) => {
    const urlPath = (req.url || "/").split("?")[0];

    try {
      if (req.method === "GET" && urlPath === "/api/health") {
        return sendJson(res, 200, {
          status: "ok",
          defaultProvider: resolveProvider("auto"),
          configured: {
            gemini: Boolean(process.env.GEMINI_API_KEY),
            openai: Boolean(process.env.OPENAI_API_KEY),
            ollama: Boolean(process.env.OLLAMA_BASE_URL),
            local: true,
          },
        });
      }

      if (req.method === "GET" && urlPath === "/api/presets") {
        return sendJson(res, 200, { presets: PRESET_TICKETS });
      }

      if (req.method === "POST" && urlPath === "/api/classify") {
        const body = await readJsonBody(req);
        const input = body.ticket ?? {
          ticket_id: body.ticket_id,
          channel: body.channel,
          ticket_text: body.ticket_text,
        };
        const data = await classifyTicket(input, {
          provider: body.provider,
          includeMetadata: true,
        });
        return sendJson(res, 200, data);
      }

      if (req.method === "POST" && urlPath === "/api/batch") {
        const body = await readJsonBody(req);
        if (!Array.isArray(body.tickets)) {
          return sendJson(res, 400, { error: "`tickets` must be an array." });
        }
        const results = await classifyBatch(body.tickets, {
          provider: body.provider,
        });
        return sendJson(res, 200, {
          summary: summarizeBatch(results),
          results,
        });
      }

      if (req.method === "GET" && (urlPath === "/" || urlPath === "/index.html")) {
        const htmlPath = path.join(PUBLIC_DIR, "index.html");
        const html = fs.readFileSync(htmlPath, "utf8");
        res.writeHead(200, {
          "Content-Type": "text/html; charset=utf-8",
          "Content-Length": Buffer.byteLength(html),
        });
        return res.end(html);
      }

      return sendJson(res, 404, { error: "Not found" });
    } catch (err) {
      return sendJson(res, 500, { error: err.message || "Internal server error" });
    }
  });
}

// Start server only when executed directly
const isDirectRun =
  process.argv[1] &&
  path.resolve(process.argv[1]) === path.resolve(__filename);

if (isDirectRun) {
  const port = Number(process.env.PORT || 3000);
  const server = createServer();
  server.listen(port, "127.0.0.1", () => {
    console.log(
      `Customer Support Ticket Classifier running at http://127.0.0.1:${port} (provider: ${resolveProvider("auto")})`
    );
  });
}
