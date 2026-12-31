import { buildChatRequest, MAX_UPLOAD_BYTES } from "/lib/chat-request.js";
import { measureThroughput, parseLlamaBench } from "/lib/benchmark.js";
import { authHeaders, exposurePolicy, uiExposureLines } from "/lib/exposure.js";

const $ = (id) => document.getElementById(id);
const attachments = [];
const history = [];
const STORAGE_KEY = "quanta.prefs.v1";

let activeAbort = null;
let toastTimer = null;

function showToast(message) {
  const toast = $("toast");
  toast.textContent = message;
  toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    toast.hidden = true;
  }, 2200);
}

function loadPrefs() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const prefs = JSON.parse(raw);
    if (typeof prefs.host === "string") $("host").value = prefs.host;
    if (prefs.port) $("port").value = String(prefs.port);
    if (typeof prefs.model === "string") $("model").value = prefs.model;
    if (prefs.maxTokens) {
      $("max-tokens").value = String(prefs.maxTokens);
      $("max-out").textContent = String(prefs.maxTokens);
    }
    if (prefs.temperature !== undefined) {
      $("temperature").value = String(prefs.temperature);
      $("temp-out").textContent = String(prefs.temperature);
    }
    if (typeof prefs.effort === "string") $("effort").value = prefs.effort;
    if (typeof prefs.think === "boolean") $("think").checked = prefs.think;
    if (prefs.theme === "light" || prefs.theme === "dark") {
      document.documentElement.dataset.theme = prefs.theme;
    }
  } catch {
    // ignore corrupted storage
  }
}

function savePrefs() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      host: $("host").value,
      port: Number($("port").value),
      model: $("model").value,
      maxTokens: Number($("max-tokens").value),
      temperature: Number($("temperature").value),
      effort: $("effort").value,
      think: $("think").checked,
      theme: document.documentElement.dataset.theme || null,
    }));
  } catch {
    // ignore storage quota errors
  }
}

function controls() {
  return {
    model: $("model").value.trim() || "local",
    text: $("prompt").value,
    temperature: Number($("temperature").value),
    maxTokens: Number($("max-tokens").value),
    effort: $("effort").value,
    think: $("think").checked,
    attachments: attachments.slice(),
    stream: false,
  };
}

function policy() {
  return exposurePolicy({
    host: $("host").value,
    port: Number($("port").value),
    apiKey: $("api-key").value,
  });
}

function paintQuickBar() {
  const think = $("think").checked;
  const effort = $("effort").value;
  $("quick-think").classList.toggle("active", think);
  $("quick-think-val").textContent = think ? "on" : "off";
  $("quick-effort-val").textContent = think ? effort : "none";
  $("quick-tokens-val").textContent = $("max-tokens").value;
  $("quick-temp-val").textContent = $("temperature").value;

  for (const btn of $("effort-pills").querySelectorAll("button")) {
    btn.classList.toggle("active", btn.dataset.effort === effort);
  }
}

function paintPolicy() {
  const current = policy();
  const lines = uiExposureLines(current);
  $("openai-base").textContent = lines.base;
  $("key-required").textContent = lines.key;
  $("policy-error").hidden = !current.error;
  $("policy-error").textContent = current.error || "";
  $("send").disabled = !current.allowed || activeAbort !== null;
  $("bench-run").disabled = !current.allowed;

  const badge = $("key-badge");
  if (current.keyRequired) {
    badge.textContent = current.allowed ? "Clé active" : "Clé requise";
    badge.classList.toggle("warn", !current.allowed);
  } else {
    badge.textContent = "Local";
    badge.classList.remove("warn");
  }
  if (!current.allowed) {
    $("status-pill").dataset.state = "locked";
  }
}

function paintPreview() {
  try {
    const body = buildChatRequest(controls());
    const text = JSON.stringify(body);
    $("request-preview").textContent = text;
    $("request-visible").textContent = JSON.stringify(body, null, 2);
  } catch (error) {
    const err = JSON.stringify({ error: error.message });
    $("request-preview").textContent = err;
    $("request-visible").textContent = JSON.stringify({ error: error.message }, null, 2);
  }
}

function autoResizePrompt() {
  const el = $("prompt");
  el.style.height = "auto";
  el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
}

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} o`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} Kio`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} Mio`;
}

function copyText(text, label = "Copié dans le presse-papiers") {
  if (!text) return;
  navigator.clipboard?.writeText(text).then(
    () => showToast(label),
    () => showToast("Copie impossible"),
  );
}

function appendInlineMarkdown(parent, line) {
  const pattern = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`|\[[^\]]+\]\(https?:\/\/[^)]+\))/g;
  let cursor = 0;
  let match;
  while ((match = pattern.exec(line)) !== null) {
    if (match.index > cursor) {
      parent.appendChild(document.createTextNode(line.slice(cursor, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.appendChild(strong);
    } else if (token.startsWith("*") && token.endsWith("*")) {
      const em = document.createElement("em");
      em.textContent = token.slice(1, -1);
      parent.appendChild(em);
    } else if (token.startsWith("`") && token.endsWith("`")) {
      const code = document.createElement("code");
      code.textContent = token.slice(1, -1);
      parent.appendChild(code);
    } else if (token.startsWith("[")) {
      const sep = token.indexOf("](");
      const label = token.slice(1, sep);
      const href = token.slice(sep + 2, -1);
      const a = document.createElement("a");
      a.textContent = label;
      a.href = href;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      parent.appendChild(a);
    }
    cursor = match.index + token.length;
  }
  if (cursor < line.length) {
    parent.appendChild(document.createTextNode(line.slice(cursor)));
  }
}

function renderMarkdown(container, markdown) {
  const root = document.createElement("div");
  root.className = "md-body";
  const lines = String(markdown || "").replace(/\r\n/g, "\n").split("\n");
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];

    if (line.trimStart().startsWith("```")) {
      const lang = line.trimStart().slice(3).trim() || "code";
      const codeLines = [];
      i++;
      while (i < lines.length && !lines[i].trimStart().startsWith("```")) {
        codeLines.push(lines[i]);
        i++;
      }
      if (i < lines.length) i++;
      const block = document.createElement("div");
      block.className = "code-block";
      const head = document.createElement("div");
      head.className = "code-head";
      const langSpan = document.createElement("span");
      langSpan.textContent = lang;
      const copyBtn = document.createElement("button");
      copyBtn.type = "button";
      copyBtn.className = "code-copy";
      copyBtn.textContent = "Copier";
      const codeContent = codeLines.join("\n");
      copyBtn.addEventListener("click", () => copyText(codeContent, "Code copié"));
      head.append(langSpan, copyBtn);
      const pre = document.createElement("pre");
      const code = document.createElement("code");
      code.textContent = codeContent;
      pre.appendChild(code);
      block.append(head, pre);
      root.appendChild(block);
      continue;
    }

    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      const h = document.createElement(`h${heading[1].length}`);
      appendInlineMarkdown(h, heading[2]);
      root.appendChild(h);
      i++;
      continue;
    }

    if (line.startsWith("> ")) {
      const bq = document.createElement("blockquote");
      const quoteLines = [];
      while (i < lines.length && lines[i].startsWith("> ")) {
        quoteLines.push(lines[i].slice(2));
        i++;
      }
      appendInlineMarkdown(bq, quoteLines.join("\n"));
      root.appendChild(bq);
      continue;
    }

    if (/^\s*[-*]\s+/.test(line)) {
      const ul = document.createElement("ul");
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        const li = document.createElement("li");
        appendInlineMarkdown(li, lines[i].replace(/^\s*[-*]\s+/, ""));
        ul.appendChild(li);
        i++;
      }
      root.appendChild(ul);
      continue;
    }

    if (/^\s*\d+\.\s+/.test(line)) {
      const ol = document.createElement("ol");
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        const li = document.createElement("li");
        appendInlineMarkdown(li, lines[i].replace(/^\s*\d+\.\s+/, ""));
        ol.appendChild(li);
        i++;
      }
      root.appendChild(ol);
      continue;
    }

    if (line.trim() === "") {
      i++;
      continue;
    }

    const para = document.createElement("p");
    const paraLines = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !lines[i].trimStart().startsWith("```") &&
      !/^(#{1,3})\s+/.test(lines[i]) &&
      !lines[i].startsWith("> ") &&
      !/^\s*[-*]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i])
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    paraLines.forEach((pl, idx) => {
      if (idx > 0) para.appendChild(document.createElement("br"));
      appendInlineMarkdown(para, pl);
    });
    root.appendChild(para);
  }

  container.replaceChildren(root);
}

function splitThinkTags(rawText, reasoningText) {
  let content = rawText || "";
  let reasoning = reasoningText || "";
  const fullTag = /<think>([\s\S]*?)<\/think>/g;
  content = content.replace(fullTag, (_, inner) => {
    reasoning = reasoning ? `${reasoning}\n${inner.trim()}` : inner.trim();
    return "";
  });
  const openIdx = content.indexOf("<think>");
  if (openIdx !== -1) {
    const partial = content.slice(openIdx + 7);
    reasoning = reasoning ? `${reasoning}\n${partial.trimStart()}` : partial.trimStart();
    content = content.slice(0, openIdx);
  }
  return { content: content.trimStart(), reasoning: reasoning.trim() };
}

const initialEmptyHtml = $("empty-state") ? $("empty-state").outerHTML : "";

function removeEmptyState() {
  const emptyCard = $("empty-state");
  if (emptyCard) emptyCard.remove();
  $("clear-chat").disabled = false;
}

function restoreEmptyState() {
  if ($("empty-state")) return;
  if (initialEmptyHtml) {
    const holder = document.createElement("div");
    holder.innerHTML = initialEmptyHtml;
    const restored = holder.firstElementChild;
    if (restored) {
      $("transcript").replaceChildren(restored);
      $("clear-chat").disabled = true;
      return;
    }
  }
  const tpl = document.createElement("div");
  tpl.id = "empty-state";
  tpl.className = "empty-card";
  const h2 = document.createElement("h2");
  h2.textContent = "Nouvelle discussion prête";
  const p = document.createElement("p");
  p.className = "empty";
  p.textContent = "Écris pour dialoguer avec ton moteur local. Une image part en vision. Un texte joint est lu avec le message.";
  tpl.append(h2, p);
  $("transcript").replaceChildren(tpl);
  $("clear-chat").disabled = true;
}

function scrollTranscript() {
  const el = $("transcript");
  el.scrollTop = el.scrollHeight;
}

function addUserMessage(text, files) {
  removeEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg user";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const images = files.filter((f) => f.dataUrl);
  const docs = files.filter((f) => !f.dataUrl);

  if (images.length > 0) {
    const grid = document.createElement("div");
    grid.className = "msg-images";
    for (const imgFile of images) {
      const img = document.createElement("img");
      img.src = imgFile.dataUrl;
      img.alt = imgFile.name;
      grid.appendChild(img);
    }
    bubble.appendChild(grid);
  }

  if (docs.length > 0) {
    const tags = document.createElement("div");
    tags.className = "msg-files";
    for (const doc of docs) {
      const tag = document.createElement("span");
      tag.className = "msg-file-tag";
      tag.textContent = doc.name;
      tags.appendChild(tag);
    }
    bubble.appendChild(tags);
  }

  if (text) {
    const p = document.createElement("span");
    p.textContent = text;
    bubble.appendChild(p);
  } else if (images.length === 0 && docs.length === 0) {
    bubble.textContent = "(message vide)";
  }

  wrap.appendChild(bubble);
  $("transcript").appendChild(wrap);
  scrollTranscript();
}

function createAssistantMessage() {
  removeEmptyState();
  const wrap = document.createElement("div");
  wrap.className = "msg assistant";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const dots = document.createElement("div");
  dots.className = "typing-dots";
  dots.innerHTML = "<span></span><span></span><span></span>";
  bubble.appendChild(dots);

  const meta = document.createElement("div");
  meta.className = "msg-meta";
  meta.hidden = true;

  wrap.append(bubble, meta);
  $("transcript").appendChild(wrap);
  scrollTranscript();

  let thinkDetails = null;
  let thinkBody = null;
  let answerHost = null;

  return {
    update(rawContent, rawReasoning, isStreaming) {
      const { content, reasoning } = splitThinkTags(rawContent, rawReasoning);
      if (!content && !reasoning) return;

      if (dots.parentNode) dots.remove();

      if (reasoning) {
        if (!thinkDetails) {
          thinkDetails = document.createElement("details");
          thinkDetails.className = "thinking-box";
          if (isStreaming) thinkDetails.open = true;
          const summary = document.createElement("summary");
          summary.textContent = "Raisonnement";
          thinkBody = document.createElement("div");
          thinkBody.className = "thinking-body";
          thinkDetails.append(summary, thinkBody);
          bubble.prepend(thinkDetails);
        }
        thinkBody.textContent = reasoning;
        thinkDetails.querySelector("summary").textContent = isStreaming
          ? `Raisonnement en cours (${reasoning.length} car.)`
          : `Raisonnement (${reasoning.length} car.)`;
      }

      if (content) {
        if (!answerHost) {
          answerHost = document.createElement("div");
          bubble.appendChild(answerHost);
        }
        renderMarkdown(answerHost, content);
      }
      scrollTranscript();
    },
    finish({ finalText, error = false, stats = null }) {
      if (dots.parentNode) dots.remove();
      if (error) {
        wrap.classList.add("is-error");
        const p = document.createElement("p");
        p.style.margin = "0";
        p.textContent = finalText;
        bubble.replaceChildren(p);
      } else if (!bubble.textContent.trim()) {
        const p = document.createElement("p");
        p.style.margin = "0";
        p.textContent = "(réponse vide)";
        bubble.appendChild(p);
      }

      meta.hidden = false;
      meta.replaceChildren();
      if (stats) {
        const statSpan = document.createElement("span");
        statSpan.textContent = stats;
        meta.appendChild(statSpan);
      }
      if (finalText && !error) {
        const copyBtn = document.createElement("button");
        copyBtn.type = "button";
        copyBtn.className = "msg-copy";
        copyBtn.textContent = "Copier";
        copyBtn.addEventListener("click", () => copyText(finalText, "Réponse copiée"));
        meta.appendChild(copyBtn);
      }
      scrollTranscript();
    },
  };
}

function readFile(file) {
  return new Promise((resolve, reject) => {
    if (file.size > MAX_UPLOAD_BYTES) {
      reject(new Error(`fichier trop lourd (max ${MAX_UPLOAD_BYTES} octets): ${file.name}`));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error(`lecture impossible: ${file.name}`));
    if (file.type.startsWith("image/")) {
      reader.onload = () => resolve({
        name: file.name,
        mime: file.type,
        size: file.size,
        dataUrl: String(reader.result),
      });
      reader.readAsDataURL(file);
      return;
    }
    reader.onload = () => resolve({
      name: file.name,
      mime: file.type || "text/plain",
      size: file.size,
      text: String(reader.result),
    });
    reader.readAsText(file);
  });
}

function paintFiles() {
  $("files").replaceChildren(...attachments.map((file, index) => {
    const chip = document.createElement("span");
    chip.className = "chip";

    if (file.dataUrl) {
      const thumb = document.createElement("img");
      thumb.className = "chip-thumb";
      thumb.src = file.dataUrl;
      thumb.alt = "";
      chip.appendChild(thumb);
    }

    const name = document.createElement("span");
    name.className = "chip-name";
    name.textContent = file.name;

    const size = document.createElement("span");
    size.className = "chip-size";
    size.textContent = formatBytes(file.size || 0);

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "chip-remove";
    remove.title = "Retirer";
    remove.setAttribute("aria-label", `Retirer ${file.name}`);
    remove.textContent = "×";
    remove.addEventListener("click", () => {
      attachments.splice(index, 1);
      paintFiles();
      paintPreview();
    });

    chip.append(name, size, remove);
    return chip;
  }));
}

async function addPickedFiles(fileList) {
  try {
    for (const file of fileList) {
      attachments.push(await readFile(file));
    }
  } catch (error) {
    showToast(error.message);
  }
  paintFiles();
  paintPreview();
}

let steerEnabled = false;

function paintSteerChip(available, enabled) {
  const chip = $("quick-steer");
  if (!chip) return;
  steerEnabled = Boolean(enabled);
  chip.hidden = !available;
  chip.classList.toggle("active", steerEnabled);
  const val = $("quick-steer-val");
  if (val) val.textContent = steerEnabled ? "on" : "off";
}

async function refreshSteer(current) {
  try {
    const r = await fetch(`${current.openaiBaseUrl}/tarkh/steer`, {
      headers: authHeaders($("api-key").value),
    });
    if (!r.ok) {
      paintSteerChip(false, false);
      return;
    }
    const j = await r.json();
    paintSteerChip(Boolean(j && j.available), Boolean(j && j.enabled));
  } catch {
    paintSteerChip(false, false);
  }
}

async function refreshModel() {
  const current = policy();
  const pill = $("status-pill");
  if (!current.allowed) {
    pill.dataset.state = "locked";
    $("model-name").textContent = "clé requise";
    paintSteerChip(false, false);
    return;
  }
  pill.classList.add("spinning");
  pill.dataset.state = "checking";
  try {
    const response = await fetch(`${current.openaiBaseUrl}/models`, {
      headers: authHeaders($("api-key").value),
    });
    if (!response.ok) {
      pill.dataset.state = "offline";
      $("model-name").textContent = `erreur HTTP ${response.status}`;
      paintSteerChip(false, false);
      return;
    }
    const json = await response.json();
    const list = Array.isArray(json.data) ? json.data : [];
    const id = list[0] && list[0].id;
    pill.dataset.state = "connected";
    $("model-name").textContent = id || "moteur connecté";
    const dl = $("model-options");
    if (dl) {
      dl.innerHTML = "";
      for (const item of list) {
        if (item && item.id) {
          const opt = document.createElement("option");
          opt.value = item.id;
          dl.append(opt);
        }
      }
    }
    const curVal = $("model").value.trim();
    if (id && (!curVal || curVal === "local")) {
      $("model").value = id;
      syncAll();
    }
    refreshSteer(current);
  } catch {
    pill.dataset.state = "offline";
    $("model-name").textContent = "moteur injoignable";
    paintSteerChip(false, false);
  } finally {
    pill.classList.remove("spinning");
  }
}

function setGenerating(isGenerating) {
  $("send").hidden = isGenerating;
  $("stop").hidden = !isGenerating;
  if (!isGenerating) {
    activeAbort = null;
  }
  paintPolicy();
}

async function readStreamResponse(response, ui, onProgress) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let content = "";
  let reasoning = "";
  let timings = null;
  let usage = null;
  let dirty = false;
  let rafId = null;

  const flush = () => {
    rafId = null;
    if (!dirty) return;
    dirty = false;
    ui.update(content, reasoning, true);
  };

  const scheduleFlush = () => {
    if (onProgress) onProgress(content, reasoning);
    dirty = true;
    if (rafId === null) {
      rafId = requestAnimationFrame(flush);
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) continue;
      const payload = line.slice(5).trim();
      if (!payload || payload === "[DONE]") continue;
      let chunk;
      try {
        chunk = JSON.parse(payload);
      } catch {
        continue;
      }
      if (chunk.timings) timings = chunk.timings;
      if (chunk.usage) usage = chunk.usage;
      const delta = chunk.choices?.[0]?.delta;
      if (!delta) continue;
      if (typeof delta.reasoning_content === "string") {
        reasoning += delta.reasoning_content;
        scheduleFlush();
      }
      if (typeof delta.content === "string") {
        content += delta.content;
        scheduleFlush();
      }
    }
  }

  if (rafId !== null) cancelAnimationFrame(rafId);
  ui.update(content, reasoning, false);
  return { content, reasoning, timings, usage };
}

function formatStats(elapsedSec, timings, usage) {
  const parts = [];
  const tps = Number(timings?.predicted_per_second);
  const tokens = Number(timings?.predicted_n ?? usage?.completion_tokens);
  if (Number.isFinite(tps) && tps > 0) {
    parts.push(`${tps.toFixed(1)} tok/s`);
  } else if (Number.isFinite(tokens) && tokens > 0 && elapsedSec > 0) {
    parts.push(`${(tokens / elapsedSec).toFixed(1)} tok/s`);
  }
  if (Number.isFinite(tokens) && tokens > 0) {
    parts.push(`${tokens} tok`);
  }
  parts.push(`${elapsedSec.toFixed(1)}s`);
  return parts.join(" · ");
}

async function onSubmit(event) {
  event.preventDefault();
  const current = policy();
  if (!current.allowed || activeAbort) return;

  const promptText = $("prompt").value;
  const sentFiles = attachments.slice();
  let body;
  try {
    body = buildChatRequest({ ...controls(), stream: true });
  } catch (error) {
    showToast(error.message);
    return;
  }

  const userMessage = body.messages[0];
  body.messages = [...history, userMessage];

  $("request-preview").textContent = JSON.stringify(buildChatRequest(controls()));
  addUserMessage(promptText, sentFiles);
  $("prompt").value = "";
  autoResizePrompt();
  attachments.length = 0;
  paintFiles();
  paintPreview();

  const ui = createAssistantMessage();
  activeAbort = new AbortController();
  setGenerating(true);
  const started = performance.now();

  try {
    const response = await fetch(`${current.openaiBaseUrl}/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders($("api-key").value) },
      body: JSON.stringify(body),
      signal: activeAbort.signal,
    });

    if (!response.ok) {
      const errText = await response.text();
      ui.finish({ finalText: errText.slice(0, 500) || `HTTP ${response.status}`, error: true });
      return;
    }

    const contentType = response.headers.get("content-type") || "";
    let content = "";
    let reasoning = "";
    let timings = null;
    let usage = null;
    let partialContent = "";
    let partialReasoning = "";

    if (contentType.includes("text/event-stream") && response.body) {
      ({ content, reasoning, timings, usage } = await readStreamResponse(
        response,
        ui,
        (c, r) => {
          partialContent = c;
          partialReasoning = r;
        },
      ));
    } else {
      const json = JSON.parse(await response.text());
      const message = json.choices?.[0]?.message;
      content = message?.content || "";
      reasoning = message?.reasoning_content || "";
      timings = json.timings || null;
      usage = json.usage || null;
      ui.update(content, reasoning, false);
    }

    const elapsed = (performance.now() - started) / 1000;
    const cleaned = splitThinkTags(content, reasoning);
    const finalText = cleaned.content || cleaned.reasoning;
    if (finalText) {
      history.push(userMessage, { role: "assistant", content: finalText });
    }
    ui.finish({
      finalText,
      stats: formatStats(elapsed, timings, usage),
    });
  } catch (error) {
    if (error.name === "AbortError") {
      const cleaned = splitThinkTags(partialContent || "", partialReasoning || "");
      const partialText = cleaned.content || cleaned.reasoning;
      ui.finish({
        finalText: partialText || "Génération interrompue.",
        stats: "interrompu",
        error: false,
      });
    } else {
      ui.finish({ finalText: error.message || "Erreur réseau", error: true });
    }
  } finally {
    setGenerating(false);
  }
}

async function onBench() {
  const current = policy();
  if (!current.allowed) return;
  const body = buildChatRequest({
    ...controls(),
    text: "Réponds par un seul mot : prêt.",
    maxTokens: Number($("bench-tokens").value),
    temperature: 0,
    think: false,
    effort: "none",
    attachments: [],
  });
  $("bench-result").textContent = "mesure en cours…";
  $("bench-run").disabled = true;
  try {
    const result = await measureThroughput(fetch, {
      url: `${current.openaiBaseUrl}/chat/completions`,
      body,
      headers: authHeaders($("api-key").value),
    });
    $("bench-result").textContent = `${result.tokensPerSecond.toFixed(2)} tok/s`;
  } catch (error) {
    $("bench-result").textContent = error.message;
  } finally {
    paintPolicy();
  }
}

function onParseBench() {
  try {
    const value = parseLlamaBench($("bench-paste").value);
    $("bench-result").textContent = `${value.toFixed(2)} tok/s (llama-bench)`;
  } catch (error) {
    $("bench-result").textContent = error.message;
  }
}

function setSheetOpen(open) {
  $("rail").classList.toggle("open", open);
  $("rail-backdrop").hidden = !open;
  $("settings").setAttribute("aria-expanded", String(open));
}

function syncAll() {
  paintPolicy();
  paintQuickBar();
  paintPreview();
  savePrefs();
}

loadPrefs();

$("max-tokens").addEventListener("input", () => {
  $("max-out").textContent = $("max-tokens").value;
  syncAll();
});

$("temperature").addEventListener("input", () => {
  $("temp-out").textContent = $("temperature").value;
  syncAll();
});

for (const id of ["effort", "think", "model", "host", "port", "api-key", "prompt"]) {
  $(id).addEventListener("input", syncAll);
  $(id).addEventListener("change", syncAll);
}

$("prompt").addEventListener("input", autoResizePrompt);

$("prompt").addEventListener("keydown", (event) => {
  if (
    event.key === "Enter" &&
    !event.shiftKey &&
    !event.isComposing &&
    window.matchMedia("(pointer: fine)").matches
  ) {
    event.preventDefault();
    if (!$("send").disabled && ($("prompt").value.trim() || attachments.length > 0)) {
      $("composer").requestSubmit();
    }
  }
});

$("prompt").addEventListener("paste", (event) => {
  const items = event.clipboardData?.items;
  if (!items) return;
  const images = [];
  for (const item of items) {
    if (item.type.startsWith("image/")) {
      const f = item.getAsFile();
      if (f) images.push(f);
    }
  }
  if (images.length > 0) {
    event.preventDefault();
    addPickedFiles(images);
  }
});

$("composer").addEventListener("dragover", (event) => {
  event.preventDefault();
  $("composer").classList.add("drag-over");
});

$("composer").addEventListener("dragleave", () => {
  $("composer").classList.remove("drag-over");
});

$("composer").addEventListener("drop", (event) => {
  event.preventDefault();
  $("composer").classList.remove("drag-over");
  if (event.dataTransfer?.files?.length) {
    addPickedFiles([...event.dataTransfer.files]);
  }
});

$("file").addEventListener("change", async () => {
  const picked = [...$("file").files];
  $("file").value = "";
  await addPickedFiles(picked);
});

$("composer").addEventListener("submit", (event) => {
  onSubmit(event).catch((error) => showToast(error.message));
});

$("stop").addEventListener("click", () => {
  if (activeAbort) activeAbort.abort();
});

$("bench-run").addEventListener("click", () => {
  onBench().catch((error) => {
    $("bench-result").textContent = error.message;
  });
});

$("bench-parse").addEventListener("click", onParseBench);

$("effort-pills").addEventListener("click", (event) => {
  const btn = event.target.closest("button[data-effort]");
  if (!btn) return;
  $("effort").value = btn.dataset.effort;
  $("effort").dispatchEvent(new Event("change", { bubbles: true }));
});

for (const btn of document.querySelectorAll(".preset-btn")) {
  btn.addEventListener("click", () => {
    const preset = btn.dataset.preset;
    if (preset === "fast") {
      $("think").checked = false;
      $("effort").value = "none";
      $("temperature").value = "0.2";
      $("max-tokens").value = "256";
    } else if (preset === "balanced") {
      $("think").checked = true;
      $("effort").value = "medium";
      $("temperature").value = "0.6";
      $("max-tokens").value = "512";
    } else if (preset === "deep") {
      $("think").checked = true;
      $("effort").value = "max";
      $("temperature").value = "0.7";
      $("max-tokens").value = "2048";
    }
    $("max-out").textContent = $("max-tokens").value;
    $("temp-out").textContent = $("temperature").value;
    syncAll();
    showToast(`Profil ${btn.textContent} appliqué`);
  });
}

$("quick-think").addEventListener("click", () => {
  $("think").checked = !$("think").checked;
  $("think").dispatchEvent(new Event("change", { bubbles: true }));
});

if ($("quick-steer")) {
  $("quick-steer").addEventListener("click", async () => {
    const current = policy();
    if (!current.allowed) return;
    try {
      const r = await fetch(`${current.openaiBaseUrl}/tarkh/steer`, {
        method: "POST",
        headers: { ...authHeaders($("api-key").value), "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: !steerEnabled }),
      });
      if (r.ok) {
        const j = await r.json();
        paintSteerChip(Boolean(j.available !== false), Boolean(j.enabled));
        showToast(j.enabled ? "Mode Uncensored (.steer) activé" : "Mode Uncensored (.steer) désactivé");
      }
    } catch {
      showToast("Erreur de bascule .steer");
    }
  });
}

const quickTargetMap = {
  "quick-effort": "effort-pills",
  "quick-tokens": "max-tokens",
  "quick-temp": "temperature",
};
for (const [id, targetId] of Object.entries(quickTargetMap)) {
  $(id).addEventListener("click", () => {
    if (window.matchMedia("(min-width: 900px)").matches) {
      const el = $(targetId);
      if (el) {
        el.scrollIntoView({ behavior: "smooth", block: "nearest" });
        if (typeof el.focus === "function") el.focus();
      }
    } else {
      setSheetOpen(true);
    }
  });
}

$("transcript").addEventListener("click", (event) => {
  const btn = event.target.closest(".starter-btn");
  if (!btn) return;
  $("prompt").value = btn.dataset.prompt || "";
  autoResizePrompt();
  $("prompt").focus();
  syncAll();
});

$("clear-chat").addEventListener("click", () => {
  history.length = 0;
  restoreEmptyState();
  showToast("Conversation réinitialisée");
});

$("status-pill").addEventListener("click", refreshModel);

$("theme-toggle").addEventListener("click", () => {
  const prefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const current = document.documentElement.dataset.theme || (prefersDark ? "dark" : "light");
  document.documentElement.dataset.theme = current === "dark" ? "light" : "dark";
  savePrefs();
});

$("toggle-key").addEventListener("click", () => {
  const input = $("api-key");
  input.type = input.type === "password" ? "text" : "password";
});

$("copy-base").addEventListener("click", () => {
  copyText($("openai-base").textContent, "URL OpenAI copiée");
});

$("settings").addEventListener("click", () => {
  setSheetOpen(!$("rail").classList.contains("open"));
});

$("rail-close").addEventListener("click", () => setSheetOpen(false));
$("rail-backdrop").addEventListener("click", () => setSheetOpen(false));

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && $("rail").classList.contains("open")) {
    setSheetOpen(false);
  }
});

paintPolicy();
paintQuickBar();
paintPreview();
refreshModel();
