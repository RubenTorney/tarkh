// Ligne de commande llama-server.
// android-arm reprend le profil téléphone : cœurs rapides, KV q8, flash attention, mmap.
// Le bureau garde jinja et la même règle de clé. L'affinité CPU se calcule au lancement.

import { exposurePolicy } from "./exposure.js";

export function enginePlan(opts) {
  const platform = opts.platform === "android-arm" ? "android-arm" : "desktop";
  const model = opts.model;
  const port = opts.port ?? 8080;
  const ctx = opts.ctx ?? (platform === "android-arm" ? 4096 : 8192);
  const threads = opts.threads ?? (platform === "android-arm" ? 6 : 8);
  const policy = exposurePolicy({
    host: opts.host ?? "127.0.0.1",
    port,
    apiKey: opts.apiKey ?? "",
  });
  if (!policy.allowed) {
    throw new Error(policy.error);
  }
  if (!model) {
    throw new Error("chemin GGUF requis");
  }
  const llama = opts.llama || "llama-server";
  const args = [
    llama, "-m", model,
    "--host", policy.bindHost,
    "--port", String(port),
    "--jinja",
    "-np", "1",
    "-c", String(ctx),
    "-t", String(threads),
    "-tb", String(threads),
    "-fa", "on",
  ];
  if (platform === "android-arm") {
    args.push("-lm", "mmap", "-ctk", "q8_0", "-ctv", "q8_0", "-b", "512", "-ub", "512");
  }
  if (opts.mmproj) {
    args.push("--mmproj", opts.mmproj);
  }
  if (!opts.mmproj && opts.noMmproj) {
    args.push("--no-mmproj");
  }
  if (policy.keyRequired) {
    args.push("--api-key", String(opts.apiKey).trim());
  }
  return {
    platform,
    args,
    cpuStrict: platform === "android-arm",
    kv: platform === "android-arm" ? "q8_0" : "f16",
    openaiBaseUrl: policy.openaiBaseUrl,
    keyRequired: policy.keyRequired,
  };
}
