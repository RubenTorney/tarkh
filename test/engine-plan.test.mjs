import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { enginePlan } from "../lib/engine-plan.js";

test("android-arm épingle mmap, le KV q8 et flash attention", () => {
  const plan = enginePlan({
    platform: "android-arm",
    model: "/data/models/phone-QM.gguf",
    threads: 6,
    ctx: 4096,
    mmproj: "/data/models/mmproj.gguf",
  });
  const line = plan.args.join(" ");
  assert.equal(plan.cpuStrict, true);
  assert.equal(plan.kv, "q8_0");
  assert.match(line, /-lm mmap/);
  assert.match(line, /-ctk q8_0/);
  assert.match(line, /-ctv q8_0/);
  assert.match(line, /-fa on/);
  assert.match(line, /--jinja/);
  assert.match(line, /-b 512/);
  assert.match(line, /-ub 512/);
  assert.match(line, /-t 6/);
  assert.match(line, /--mmproj \/data\/models\/mmproj\.gguf/);
  assert.equal(plan.args.includes("--api-key"), false);
  assert.equal(plan.openaiBaseUrl, "http://127.0.0.1:8080/v1");
});

test("hors du téléphone, une clé est exigée et le KV reste f16", () => {
  assert.throws(
    () => enginePlan({ platform: "desktop", model: "/m.gguf", host: "0.0.0.0" }),
    /clé API/,
  );
  const plan = enginePlan({
    platform: "desktop",
    model: "/m.gguf",
    host: "192.168.1.8",
    port: 8080,
    apiKey: "saisie",
  });
  assert.equal(plan.kv, "f16");
  assert.equal(plan.cpuStrict, false);
  assert.equal(plan.keyRequired, true);
  assert.ok(plan.args.includes("--api-key"));
  assert.equal(plan.args.at(-1), "saisie");
});

test("le script Android contient le même profil", () => {
  const shell = readFileSync(new URL("../bin/engine.sh", import.meta.url), "utf8");
  for (const flag of ["-lm mmap", "-ctk", "q8_0", "-fa on", "--jinja", "--cpu-strict 1", "mmproj"]) {
    assert.ok(shell.includes(flag), flag);
  }
  assert.match(shell, /clé API est obligatoire/);
});
