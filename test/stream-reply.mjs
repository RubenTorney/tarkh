// Ouvre la page courante et envoie un message par onSubmit (stream: true).
import { spawn } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import { dirname } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const scratch = process.env.QUANTA_SCRATCH;
const root = fileURLToPath(new URL("..", import.meta.url));
const model = process.env.QUANTA_MODEL
  || `${root}/.models/qwen2.5-0.5b-instruct-q4_k_m.gguf`;
const llama = process.env.LLAMA
  || "/media/ruben/SSD2TO/_a-supprimer-2026-11-11/llama-dspine/build/bin/llama-server";
const enginePort = Number(process.env.QUANTA_ENGINE_PORT || 18082);
const pagePort = Number(process.env.QUANTA_PORT || 8793);

function start(cmd, args, env) {
  return spawn(cmd, args, { cwd: root, env, stdio: ["ignore", "pipe", "pipe"] });
}

async function waitOk(url) {
  for (let i = 0; i < 80; i++) {
    try {
      const response = await fetch(url);
      if (response.ok) return;
    } catch { /* démarre */ }
    await delay(250);
  }
  throw new Error(`injoignable: ${url}`);
}

const page = start("python3", ["bin/serve.py", "--host", "127.0.0.1", "--port", String(pagePort)]);
const engine = start(llama, [
  "-m", model, "--host", "127.0.0.1", "--port", String(enginePort),
  "-ngl", "0", "--jinja", "-c", "512", "-t", "4", "-np", "1",
], { ...process.env, LD_LIBRARY_PATH: `${dirname(llama)}:${process.env.LD_LIBRARY_PATH || ""}` });

let engineLog = "";
engine.stderr.on("data", (chunk) => { engineLog += chunk; });
engine.stdout.on("data", (chunk) => { engineLog += chunk; });

try {
  await waitOk(`http://127.0.0.1:${pagePort}/`);
  await waitOk(`http://127.0.0.1:${enginePort}/v1/models`);
  const debug = 9411;
  const chrome = start("google-chrome", [
    "--headless=new", "--disable-gpu", "--no-sandbox",
    `--remote-debugging-port=${debug}`, "--remote-allow-origins=*",
    "--window-size=390,844",
    `--user-data-dir=${scratch}/chrome-stream`,
    "about:blank",
  ]);
  await waitOk(`http://127.0.0.1:${debug}/json/version`);
  const tab = await (await fetch(`http://127.0.0.1:${debug}/json/new?${encodeURI(`http://127.0.0.1:${pagePort}/`)}`, { method: "PUT" })).json();
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", reject);
  });
  let next = 0;
  const pending = new Map();
  ws.addEventListener("message", (event) => {
    const message = JSON.parse(event.data);
    if (message.id && pending.has(message.id)) {
      const { resolve, reject } = pending.get(message.id);
      pending.delete(message.id);
      if (message.error) reject(new Error(JSON.stringify(message.error)));
      else resolve(message.result);
    }
  });
  const send = (method, params = {}) => {
    const id = ++next;
    ws.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => pending.set(id, { resolve, reject }));
  };
  await send("Runtime.enable");
  await send("Page.enable");
  await send("Page.navigate", { url: `http://127.0.0.1:${pagePort}/` });
  await delay(800);
  const raw = await send("Runtime.evaluate", {
    expression: `(() => {
      window.__sent = null;
      const orig = window.fetch.bind(window);
      window.fetch = (url, opts) => {
        if (String(url).includes("/chat/completions") && opts && opts.body) window.__sent = opts.body;
        return orig(url, opts);
      };
      document.querySelector("#host").value = "127.0.0.1";
      document.querySelector("#port").value = "${enginePort}";
      document.querySelector("#port").dispatchEvent(new Event("input", { bubbles: true }));
      document.querySelector("#prompt").value = "Réponds par le seul mot: prêt";
      document.querySelector("#think").checked = false;
      document.querySelector("#think").dispatchEvent(new Event("change", { bubbles: true }));
      document.querySelector("#composer").requestSubmit();
      return "sent";
    })()`,
    returnByValue: true,
  });
  if (raw.exceptionDetails) throw new Error(raw.exceptionDetails.text || "evaluate");
  let reply = "";
  for (let i = 0; i < 40; i++) {
    await delay(250);
    const probe = await send("Runtime.evaluate", {
      expression: `(() => {
        const node = document.querySelector(".msg.assistant .bubble");
        return node ? node.innerText : "";
      })()`,
      returnByValue: true,
    });
    reply = probe.result?.value || "";
    if (reply.trim() && !reply.includes("…")) break;
  }
  const sent = await send("Runtime.evaluate", {
    expression: `window.__sent || ""`,
    returnByValue: true,
  });
  const body = JSON.parse(sent.result.value || "{}");
  const lines = [
    `stream ${body.stream}`,
    `think ${body.chat_template_kwargs && body.chat_template_kwargs.think}`,
    `max_tokens ${body.max_tokens}`,
    `temperature ${body.temperature}`,
    `REPLY ${JSON.stringify(reply.slice(0, 400))}`,
  ];
  await mkdir(scratch, { recursive: true });
  await writeFile(`${scratch}/engine-reply.log`, lines.join("\n") + "\n");
  ws.close();
  chrome.kill("SIGKILL");
  if (body.stream !== true || !reply.trim()) process.exitCode = 1;
} catch (error) {
  await mkdir(scratch, { recursive: true });
  await writeFile(`${scratch}/engine-reply.log`, `${error.stack || error}\n${engineLog.slice(-600)}`);
  process.exitCode = 1;
} finally {
  page.kill("SIGTERM");
  engine.kill("SIGTERM");
}
