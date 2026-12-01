import assert from "node:assert/strict";
import { createServer } from "node:http";
import test from "node:test";
import { readFileSync } from "node:fs";
import { measureThroughput, parseLlamaBench } from "../lib/benchmark.js";
import { exposurePolicy, uiExposureLines } from "../lib/exposure.js";

test("le benchmark lit un débit numérique sur l'endpoint connecté", async () => {
  const rate = 4 + Math.random() * 40;
  const server = createServer((req, res) => {
    let size = 0;
    req.on("data", (chunk) => {
      size += chunk.length;
    });
    req.on("end", () => {
      assert.ok(size > 0);
      const body = JSON.stringify({
        choices: [{ message: { content: "prêt" } }],
        usage: { completion_tokens: 8 },
        timings: { predicted_n: 8, predicted_per_second: rate },
      });
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(body);
    });
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address();
  try {
    const result = await measureThroughput(fetch, {
      url: `http://127.0.0.1:${port}/v1/chat/completions`,
      body: { max_tokens: 8 },
      headers: {},
    });
    assert.equal(typeof result.tokensPerSecond, "number");
    assert.ok(Math.abs(result.tokensPerSecond - rate) < 1e-9);
    assert.equal(result.tokens, 8);
  } finally {
    server.close();
  }
});

test("llama-bench : le dernier tg est le débit affiché", () => {
  const sample = [
    "| inkling | 8.96 GiB | 26 B | CPU | 0 | pp512 | 4.20 ± 0.10 |",
    "| inkling | 8.96 GiB | 26 B | CPU | 0 | tg128 | 3.75 ± 0.05 |",
  ].join("\n");
  assert.equal(parseLlamaBench(sample), 3.75);
});

test("en loopback la clé n'est pas requise et l'URL OpenAI est celle de l'UI", () => {
  const policy = exposurePolicy({ host: "127.0.0.1", port: 8080, apiKey: "" });
  const lines = uiExposureLines(policy);
  assert.equal(policy.keyRequired, false);
  assert.equal(policy.allowed, true);
  assert.equal(lines.key, "non");
  assert.equal(lines.base, "http://127.0.0.1:8080/v1");
  assert.equal(policy.bindHost, "127.0.0.1");
});

test("hors loopback sans clé, l'exposition est refusée", () => {
  const policy = exposurePolicy({ host: "0.0.0.0", port: 8080, apiKey: "" });
  assert.equal(policy.keyRequired, true);
  assert.equal(policy.allowed, false);
  assert.match(policy.error, /clé API/);
  const withKey = exposurePolicy({ host: "192.168.1.20", port: 8080, apiKey: "saisie-utilisateur" });
  assert.equal(withKey.allowed, true);
  assert.equal(withKey.bindHost, "0.0.0.0");
  assert.equal(uiExposureLines(withKey).key, "oui");
});

test("la page ne contient pas de clé en dur", () => {
  const page = readFileSync(new URL("../public/index.html", import.meta.url), "utf8");
  const app = readFileSync(new URL("../public/app.js", import.meta.url), "utf8");
  const engine = readFileSync(new URL("../bin/engine.sh", import.meta.url), "utf8");
  for (const source of [page, app, engine]) {
    assert.equal(source.includes("sk-"), false);
    assert.equal(/--api-key ["'][^"$][^"']*["']/.test(source), false);
  }
});
