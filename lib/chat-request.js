// Construit le corps OpenAI envoyé à llama-server (--jinja).
// Le template Inkling lit reasoning_effort (none → max). think false force "none".

export const MAX_UPLOAD_BYTES = 8 * 1024 * 1024;

export const EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];

const IMAGE_MIME = new Set(["image/png", "image/jpeg", "image/webp", "image/gif"]);

function byteLength(file) {
  if (Number.isInteger(file.size)) return file.size;
  const raw = file.text ?? "";
  return new TextEncoder().encode(raw).length;
}

function isImage(file) {
  return IMAGE_MIME.has(file.mime);
}

export function buildChatRequest(opts) {
  const model = opts.model || "local";
  const text = opts.text ?? "";
  const temperature = opts.temperature;
  const maxTokens = opts.maxTokens;
  const effort = opts.effort;
  const think = opts.think;
  const attachments = opts.attachments ?? [];

  if (typeof temperature !== "number" || Number.isNaN(temperature) || temperature < 0 || temperature > 2) {
    throw new Error("température invalide");
  }
  if (!Number.isInteger(maxTokens) || maxTokens < 1 || maxTokens > 131072) {
    throw new Error("taille de réponse invalide");
  }
  if (!EFFORTS.includes(effort)) {
    throw new Error("niveau d'effort inconnu");
  }
  if (typeof think !== "boolean") {
    throw new Error("mode think requis");
  }

  const content = [];
  if (text.length > 0) {
    content.push({ type: "text", text });
  }

  for (const file of attachments) {
    const size = byteLength(file);
    if (size > MAX_UPLOAD_BYTES) {
      throw new Error(`fichier trop lourd (max ${MAX_UPLOAD_BYTES} octets): ${file.name || "pièce"}`);
    }
    if (isImage(file)) {
      if (typeof file.dataUrl !== "string" || !file.dataUrl.startsWith("data:image/")) {
        throw new Error("image sans data URL");
      }
      content.push({
        type: "image_url",
        image_url: { url: file.dataUrl },
      });
    } else {
      content.push({
        type: "text",
        text: file.text ?? "",
        file: {
          filename: file.name || "piece-jointe",
          mime: file.mime || "application/octet-stream",
        },
      });
    }
  }

  if (content.length === 0) {
    throw new Error("message vide");
  }

  const reasoning = think ? effort : "none";
  return {
    model,
    temperature,
    max_tokens: maxTokens,
    stream: opts.stream === true,
    messages: [{ role: "user", content }],
    reasoning_effort: reasoning,
    chat_template_kwargs: {
      reasoning_effort: reasoning,
      think,
      effort,
    },
  };
}
