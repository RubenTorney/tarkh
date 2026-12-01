import assert from "node:assert/strict";
import test from "node:test";
import { buildChatRequest, MAX_UPLOAD_BYTES } from "../lib/chat-request.js";

const base = {
  model: "inkling-phone-qm",
  text: "Bonjour",
  temperature: 0.6,
  maxTokens: 512,
  effort: "high",
  think: true,
};

test("think on envoie la taille, la température et l'effort", () => {
  const body = buildChatRequest(base);
  assert.equal(body.max_tokens, 512);
  assert.equal(body.temperature, 0.6);
  assert.equal(body.chat_template_kwargs.effort, "high");
  assert.equal(body.chat_template_kwargs.think, true);
  assert.equal(body.chat_template_kwargs.reasoning_effort, "high");
  assert.equal(body.reasoning_effort, "high");
});

test("think off force reasoning_effort à none et garde le niveau choisi", () => {
  const body = buildChatRequest({ ...base, think: false, effort: "medium" });
  assert.equal(body.chat_template_kwargs.think, false);
  assert.equal(body.chat_template_kwargs.effort, "medium");
  assert.equal(body.chat_template_kwargs.reasoning_effort, "none");
  assert.equal(body.reasoning_effort, "none");
});

test("un fichier texte joint est dans le message, une image part en vision", () => {
  const body = buildChatRequest({
    ...base,
    attachments: [
      { name: "notes.txt", mime: "text/plain", size: 12, text: "recette B" },
      { name: "photo.png", mime: "image/png", size: 20, dataUrl: "data:image/png;base64,aaaa" },
    ],
  });
  const parts = body.messages[0].content;
  const file = parts.find((part) => part.file);
  const image = parts.find((part) => part.type === "image_url");
  assert.equal(file.file.filename, "notes.txt");
  assert.equal(file.text, "recette B");
  assert.equal(file.type, "text");
  assert.equal(image.type, "image_url");
  assert.equal(image.image_url.url, "data:image/png;base64,aaaa");
});

test("un texte seul, sans mmproj, reste un message de chat", () => {
  const body = buildChatRequest(base);
  assert.equal(body.messages[0].content.some((part) => part.type === "image_url"), false);
  assert.equal(body.messages[0].content[0].text, "Bonjour");
});

test("un fichier au-dessus de la limite est refusé", () => {
  assert.throws(
    () => buildChatRequest({
      ...base,
      attachments: [{ name: "gros.txt", mime: "text/plain", size: MAX_UPLOAD_BYTES + 1, text: "x" }],
    }),
    /trop lourd/,
  );
});
