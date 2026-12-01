// Débit mesuré sur une complétion, ou lu dans la sortie de llama-bench.

export async function measureThroughput(fetchImpl, { url, body, headers }) {
  const started = performance.now();
  const response = await fetchImpl(url, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...(headers || {}) },
    body: JSON.stringify(body),
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(`benchmark HTTP ${response.status}: ${detail.slice(0, 200)}`);
  }
  const json = await response.json();
  const elapsed = (performance.now() - started) / 1000;
  const timings = json.timings || {};
  const tokens = Number(
    timings.predicted_n ?? json.usage?.completion_tokens ?? json.usage?.completion_tokens_details?.reasoning_tokens
  );
  let tokensPerSecond = Number(timings.predicted_per_second);
  if (!Number.isFinite(tokensPerSecond) || tokensPerSecond <= 0) {
    if (!Number.isFinite(tokens) || tokens <= 0 || elapsed <= 0) {
      throw new Error("débit introuvable dans la réponse");
    }
    tokensPerSecond = tokens / elapsed;
  }
  return { tokensPerSecond, tokens: Number.isFinite(tokens) ? tokens : null, elapsed };
}

export function parseLlamaBench(text) {
  const source = String(text || "");
  const rows = [];
  const row = /\btg\d+\s*\|\s*([0-9]+(?:\.[0-9]+)?)/g;
  let match;
  while ((match = row.exec(source)) !== null) {
    rows.push(Number(match[1]));
  }
  if (rows.length === 0) {
    const plain = source.match(/([0-9]+(?:\.[0-9]+)?)\s*t\/s/);
    if (plain) rows.push(Number(plain[1]));
  }
  if (rows.length === 0) {
    throw new Error("aucune mesure llama-bench");
  }
  return rows[rows.length - 1];
}
