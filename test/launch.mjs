import { spawn } from "node:child_process";
import { mkdir, writeFile } from "node:fs/promises";
import { setTimeout as delay } from "node:timers/promises";
import { fileURLToPath } from "node:url";

const scratch = process.env.QUANTA_SCRATCH;
const port = Number(process.env.QUANTA_PORT || 8787);
const pass = Number(process.env.QUANTA_PASS || 1);

if (!scratch) {
  console.error("QUANTA_SCRATCH manquant");
  process.exit(1);
}

function startPage() {
  return spawn("python3", ["bin/serve.py", "--host", "127.0.0.1", "--port", String(port)], {
    cwd: fileURLToPath(new URL("..", import.meta.url)),
    stdio: ["ignore", "pipe", "pipe"],
  });
}

async function waitPage() {
  for (let i = 0; i < 50; i++) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/`);
      if (response.ok && (await response.text()).includes("Quanta")) return;
    } catch {
      // le serveur démarre
    }
    await delay(100);
  }
  throw new Error("page injoignable");
}

async function chromeVersion(debugPort) {
  for (let i = 0; i < 50; i++) {
    try {
      const response = await fetch(`http://127.0.0.1:${debugPort}/json/version`);
      if (response.ok) return response.json();
    } catch {
      // chrome démarre
    }
    await delay(100);
  }
  throw new Error("chrome debug injoignable");
}

function startChrome(debugPort, width, height, profile) {
  return spawn("google-chrome", [
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    `--remote-debugging-port=${debugPort}`,
    "--remote-allow-origins=*",
    `--window-size=${width},${height}`,
    `--user-data-dir=${profile}`,
    "about:blank",
  ], { stdio: "ignore" });
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.next = 0;
    this.pending = new Map();
    this.errors = [];
    ws.addEventListener("message", (event) => {
      const message = JSON.parse(event.data);
      if (message.id && this.pending.has(message.id)) {
        const { resolve, reject } = this.pending.get(message.id);
        this.pending.delete(message.id);
        if (message.error) reject(new Error(JSON.stringify(message.error)));
        else resolve(message.result);
        return;
      }
      if (message.method === "Runtime.exceptionThrown") {
        this.errors.push(message.params.exceptionDetails.text || "exception");
      }
      if (message.method === "Runtime.consoleAPICalled" && message.params.type === "error") {
        this.errors.push("console.error");
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.next;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject }));
  }
}

async function openPage(debugPort, width, height, profile) {
  const chrome = startChrome(debugPort, width, height, profile);
  await chromeVersion(debugPort);
  const created = await fetch(`http://127.0.0.1:${debugPort}/json/new?${encodeURI(`http://127.0.0.1:${port}/`)}`, { method: "PUT" });
  const tab = await created.json();
  const ws = new WebSocket(tab.webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve);
    ws.addEventListener("error", reject);
  });
  const cdp = new Cdp(ws);
  await cdp.send("Runtime.enable");
  await cdp.send("Page.enable");
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: 1,
    mobile: width < 700,
  });
  const nav = await cdp.send("Page.navigate", { url: `http://127.0.0.1:${port}/` });
  if (nav.errorText) throw new Error(nav.errorText);
  await delay(1000);
  return { chrome, ws, cdp };
}

async function shot(cdp, file) {
  const { data } = await cdp.send("Page.captureScreenshot", { format: "png" });
  await writeFile(file, Buffer.from(data, "base64"));
}

async function layout(cdp) {
  const raw = await evaluate(cdp, `(() => {
    const stage = document.querySelector("#stage");
    const transcript = document.querySelector("#transcript");
    const box = transcript.getBoundingClientRect();
    const view = stage.getBoundingClientRect();
    return JSON.stringify({
      title: document.querySelector("h1").textContent,
      empty: document.querySelector(".empty").textContent,
      stageH: view.height,
      chatH: box.height,
      chatW: box.width,
      innerH: window.innerHeight,
      innerW: window.innerWidth,
    });
  })()`);
  return JSON.parse(raw);
}

async function evaluate(cdp, expression) {
  const result = await cdp.send("Runtime.evaluate", {
    expression,
    returnByValue: true,
    awaitPromise: true,
  });
  if (result.exceptionDetails) {
    const text = (result.exceptionDetails.exception && result.exceptionDetails.exception.description)
      || result.exceptionDetails.text
      || JSON.stringify(result.exceptionDetails);
    throw new Error(text);
  }
  return result.result && result.result.value;
}

async function changeTemperature(cdp) {
  const raw = await evaluate(cdp, `(() => {
    const node = document.querySelector("#request-preview");
    const before = node ? node.textContent : "";
    const input = document.querySelector("#temperature");
    const think = document.querySelector("#think");
    if (!input || !think || !node) {
      return JSON.stringify({ missing: true, href: location.href, before });
    }
    document.querySelector("#prompt").value = "Bonjour";
    input.value = "0.15";
    input.dispatchEvent(new Event("input", { bubbles: true }));
    think.checked = false;
    think.dispatchEvent(new Event("change", { bubbles: true }));
    let preview;
    try { preview = JSON.parse(node.textContent); }
    catch (error) { return JSON.stringify({ parse: node.textContent.slice(0, 200), href: location.href }); }
    think.checked = true;
    think.dispatchEvent(new Event("change", { bubbles: true }));
    const on = JSON.parse(node.textContent);
    return JSON.stringify({
      temperature: preview.temperature,
      thinkOff: preview.chat_template_kwargs && preview.chat_template_kwargs.think,
      effortOff: preview.chat_template_kwargs && preview.chat_template_kwargs.reasoning_effort,
      thinkOn: on.chat_template_kwargs && on.chat_template_kwargs.think,
      effortOn: on.chat_template_kwargs && on.chat_template_kwargs.reasoning_effort,
      maxTokens: on.max_tokens,
      before: before.slice(0, 120),
    });
  })()`);
  return JSON.parse(raw);
}

async function main() {
  await mkdir(scratch, { recursive: true });
  const log = [];
  const page = startPage();
  try {
    await waitPage();
    log.push(`page http://127.0.0.1:${port}/ ok`);
    const phone = await openPage(9400 + pass, 390, 844, `${scratch}/chrome-phone-${pass}`);
    const phoneLayout = await layout(phone.cdp);
    const phoneControls = await changeTemperature(phone.cdp);
    await shot(phone.cdp, `${scratch}/phone-${pass}.png`);
    log.push(`phone ${JSON.stringify(phoneLayout)}`);
    log.push(`controls ${JSON.stringify(phoneControls)}`);
    log.push(`cdp-errors ${JSON.stringify(phone.cdp.errors)}`);
    phone.ws.close();
    phone.chrome.kill("SIGKILL");

    const desk = await openPage(9500 + pass, 1280, 800, `${scratch}/chrome-desk-${pass}`);
    const deskLayout = await layout(desk.cdp);
    await shot(desk.cdp, `${scratch}/desktop-${pass}.png`);
    log.push(`desktop ${JSON.stringify(deskLayout)}`);
    log.push(`cdp-errors ${JSON.stringify(desk.cdp.errors)}`);
    desk.ws.close();
    desk.chrome.kill("SIGKILL");

    const chatFills = phoneLayout.chatH > phoneLayout.innerH * 0.45
      && deskLayout.chatH > deskLayout.innerH * 0.45
      && phoneLayout.title === "Quanta"
      && deskLayout.title === "Quanta";
    const controlsOk = phoneControls.temperature === 0.15
      && phoneControls.thinkOff === false
      && phoneControls.effortOff === "none"
      && phoneControls.thinkOn === true
      && phoneControls.maxTokens === 512;
    const clean = phone.cdp.errors.length === 0 && desk.cdp.errors.length === 0;
    if (!chatFills || !controlsOk || !clean) {
      log.push(`FAIL chatFills=${chatFills} controlsOk=${controlsOk} clean=${clean}`);
      await writeFile(`${scratch}/launch-${pass}.log`, log.join("\n") + "\n");
      process.exitCode = 1;
      return;
    }
    log.push("PASS");
    await writeFile(`${scratch}/launch-${pass}.log`, log.join("\n") + "\n");
  } finally {
    page.kill();
  }
}

main().catch(async (error) => {
  await mkdir(scratch, { recursive: true });
  await writeFile(`${scratch}/launch-unavailable.log`, String(error && error.stack || error));
  process.exitCode = 1;
});
