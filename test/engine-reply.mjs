// Envoie une complétion par le constructeur de Quanta vers un llama-server réel.
import { spawn } from "node:child_process";
import { readdirSync, writeFileSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { buildChatRequest } from "../lib/chat-request.js";

const scratch = process.env.QUANTA_SCRATCH;
const root = new URL("..", import.meta.url);
const models = new URL(".models/", root);
const port = Number(process.env.QUANTA_ENGINE_PORT || 18080);
const llama = process.env.LLAMA || "/media/ruben/SSD2TO/_a-supprimer-2026-11-11/llama-dspine/build/bin/llama-server";

function findGguf() {
  let names = [];
  try { names = readdirSync(models); } catch { names = []; }
  const file = names.find((name) => name.endsWith(".gguf"));
  return file ? join(models.pathname, file) : "";
}

async function main() {
  const lines = [];
  const model = findGguf();
  if (!model) {
    lines.push("pas de GGUF dans .models");
    if (scratch) writeFileSync(`${scratch}/engine-reply.log`, lines.join("\n") + "\n");
    process.exitCode = 2;
    return;
  }
  const server = spawn(llama, [
    "-m", model, "--host", "127.0.0.1", "--port", String(port),
    "-ngl", "0", "--jinja", "-c", "512", "-t", "4", "-np", "1",
  ], {
    stdio: ["ignore", "pipe", "pipe"],
    env: {
      ...process.env,
      LD_LIBRARY_PATH: `${dirname(llama)}:${process.env.LD_LIBRARY_PATH || ""}`,
    },
  });
  let log = "";
  server.stdout.on("data", (chunk) => { log += chunk; });
  server.stderr.on("data", (chunk) => { log += chunk; });
  const base = `http://127.0.0.1:${port}/v1`;
  try {
    let ready = false;
    for (let i = 0; i < 80; i++) {
      if (server.exitCode !== null) break;
      try {
        const probe = await fetch(`${base}/models`);
        if (probe.ok) { ready = true; break; }
      } catch { /* démarre */ }
      await delay(250);
    }
    if (!ready) {
      lines.push("llama-server n'a pas répondu");
      lines.push(log.slice(-800));
      process.exitCode = 3;
      return;
    }
    const body = buildChatRequest({
      model: "local",
      text: "Réponds par le seul mot: prêt",
      temperature: 0,
      maxTokens: 16,
      effort: "none",
      think: false,
    });
    const response = await fetch(`${base}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const raw = await response.text();
    lines.push(`HTTP ${response.status}`);
    lines.push(raw.slice(0, 1200));
    if (!response.ok) {
      process.exitCode = 4;
      return;
    }
    const json = JSON.parse(raw);
    const reply = json.choices?.[0]?.message?.content || "";
    lines.push(`REPLY ${JSON.stringify(reply)}`);
    if (!reply.trim()) process.exitCode = 5;
  } finally {
    server.kill("SIGTERM");
    if (scratch) {
      mkdirSync(scratch, { recursive: true });
      writeFileSync(`${scratch}/engine-reply.log`, lines.join("\n") + "\n");
    } else {
      console.log(lines.join("\n"));
    }
  }
}

main().catch((error) => {
  if (scratch) writeFileSync(`${scratch}/engine-reply.log`, String(error.stack || error));
  process.exitCode = 1;
});
