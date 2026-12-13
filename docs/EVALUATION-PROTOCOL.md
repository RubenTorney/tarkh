# Tarkh v2.0 — Quality, Divergence & Performance Evaluation Protocol

> *"Bring frontier-class local intelligence to the phone in your pocket and the desk in front of you — no discrete GPU, no cloud, no DGX B200 required."*
>
> **Author:** [Ruben Torney](https://rubentorney.com) · **License:** Apache-2.0 · **Frozen Pack:** `tarkh-quality-pack-v2.0` (`seed=42`, `sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229`)

## Why We Benchmark Against Community References

The goal of Tarkh is **not** to "beat" or disparage upstream quantizers such as **Unsloth**, **Bartowski**, or **llama.cpp**. On the contrary, we treat full-precision upstream checkpoints (**BF16** / **Q8_0**) and established community GGUFs (**`Q4_K_M`**, **`Q3_K_M`**, **`Q2_K`**, **`IQ2_M`**, **`UD-IQ2_XXS`**) as **trusted reference targets**.

When compressing 15B–35B models so they fit on everyday 8–12 GB smartphones and 8–16 GB Raspberry Pi 5 boards without expert pruning or vocabulary truncation, measuring against trusted references answers one honest question:

> *How close can we stay to full-precision and `Q4_K_M` quality while keeping the footprint small enough to run smoothly offline on consumer mobile hardware?*

---

## Master Evaluation Summary — All 4 Frozen Tarkh v2.0 Champions

Every variant below was evaluated on the exact same frozen deterministic pack (`seed=42`, `sha256=e5a5ec12...`) using greedy decoding (`temp=0.0, top_k=1`) and exact full-vocabulary logits. Tarkh v2.0 generative scores (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`) ran directly on the real C++20 **`quanta_core`** engine reading the release `.tarkh` binaries (zero simulator gap). Full per-benchmark `± SE` breakdowns (`ARC-C`, `HellaSwag`, `WinoGrande`, MMLU categories, choice agreement): **[docs/QUALITY-PAPER-v2.md](QUALITY-PAPER-v2.md)** · Reproduction script: **[benchmarks/QUALITY-PROTOCOL.md](../benchmarks/QUALITY-PROTOCOL.md)**.

| Model Family | Variant | Active Size | MMLU (`1,140`) | 4-Bench Avg | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | 6-Dom / WT2 KL (`↓`) | **16-Task Tool-Call** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(ceiling)* | `55.87 GiB` | `81.49 ± 1.15%` | `74.18%` | `91.00 ± 2.02%` | `84.76 ± 2.81%` | `7.175` | `0.0000` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref)* | `32.77 GiB` | `81.75 ± 1.14%` | `74.75%` | `89.50 ± 2.17%` | `86.59 ± 2.66%` | `7.166` | `0.0476` *(WT2)* | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(compact ref)* | `21.79 GiB` | `81.49 ± 1.15%` | `73.68%` | `89.50 ± 2.17%` | `81.71 ± 3.02%` | `6.744`† | `0.2342` *(WT2)* | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32 ± 1.26%`** | **`71.72%`** *(96.7% BF16)* | **`73.00 ± 3.14%`** | **`50.61 ± 3.90%`** | **`8.111`** | **`0.2769`** *(6-dom)* | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(ceiling)* | `21.30 GiB` | `80.26 ± 1.18%` | `74.96%` | `90.50 ± 2.07%` | `63.41 ± 3.76%` | `7.212` | `0.0000` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref)* | `15.47 GiB` | `80.53 ± 1.17%` | `75.04%` | `90.00 ± 2.12%` | `67.07 ± 3.67%` | `7.224` | `0.0028` *(WT2)* | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(compact ref)* | `7.90 GiB` | `78.77 ± 1.21%` | `73.03%` | `90.00 ± 2.12%` | `57.93 ± 3.85%` | `7.742` | `0.0921` *(WT2)* | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60 ± 1.31%`** | **`69.54%`** *(92.8% BF16)* | **`76.50 ± 3.00%`** | **`57.93 ± 3.85%`** | **`9.033`** | **`0.1353`** *(6-dom)* | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Official `BF16` *(ceiling)* | `27.97 GiB` | `77.46 ± 1.24%` | `68.80%` | `83.00 ± 2.66%` | `76.83 ± 3.29%` | `9.664` | `0.0000` | — |
| MiniCPM5-15B | Official `Q4_K_M` *(ref)* | `8.49 GiB` | `78.33 ± 1.22%` | `69.02%` | `81.50 ± 2.75%` | `75.00 ± 3.38%` | `9.668` | `0.0368` *(WT2)* | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(compact ref)* | `5.41 GiB` | `75.09 ± 1.28%` | `65.90%` | `73.50 ± 3.12%` | `71.95 ± 3.51%` | `10.859` | `0.1799` *(WT2)* | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21 ± 1.37%`** | **`63.66%`** *(92.5% BF16)* | **`68.00 ± 3.30%`** | **`53.05 ± 3.90%`** | **`12.871`** | **`0.2300`** *(6-dom)* | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Official `BF16` *(ceiling)* | `7.77 GiB` | `59.74 ± 1.45%` | `56.82%` | `67.00 ± 3.32%` | `15.85 ± 2.85%` | `34.987`‡ | `0.0000` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Official `Q4_K_M` *(ref)* | `2.60 GiB` | `58.16 ± 1.46%` | `56.39%` | `62.50 ± 3.42%` | `14.02 ± 2.71%` | `30.806`‡ | `0.0749` *(WT2)* | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(compact ref)* | `2.02 GiB` | `52.02 ± 1.48%` | `52.35%` | `51.00 ± 3.53%` | `15.85 ± 2.85%` | `33.649`‡ | `0.3596` *(WT2)* | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72 ± 1.47%`** | **`48.89%`** *(86.0% BF16)* | **`35.00 ± 3.37%`** | **`15.24 ± 2.81%`** | **`37.931`**‡ | **`0.4373`** *(6-dom)* | **`16/16 (100.0%)`** |

> `*` Qwen4-35B resident active weights are `8.79 GiB` (`+5.07 GiB` external `::pread()` PLE sidecar). `†` `UD-IQ2_XXS` WikiText-2 PPL reflects Wikipedia-calibrated imatrix sharpening even as KL rises to `0.2342`. `‡` `llama-perplexity` prepends BOS per 512-token chunk on Llama-tokenizer models; each variant is strictly compared against its own engine's BF16 baseline (`+8.41%` Tarkh vs PyTorch BF16; `+9.67%` `Q3_K_M` vs `llama.cpp` BF16).

---

## Pillar 1 — Distributional Fidelity (`KL Divergence`, `Top-1`, `PPL`)

Quantization fidelity is measured directly against original unquantized **BF16** (or near-lossless **Q8_0** GGUF) probability distributions over held-out text:

1. **6-Domain Held-Out Logit Divergence (`.tarkh` vs Original BF16, `a8=True`)**:
   - Evaluates token-by-token probability distributions across 6 distinct domains: **English prose**, **Python/C++ code**, **Math/reasoning**, **Structured JSON**, **Tool-use schemas**, and **Multilingual text** with exact runtime `INT8` dynamic activation quantization matching `quanta_core`.
   - Reports Forward KL Divergence ($D_{\mathrm{KL}}(P_{\mathrm{BF16}} \,\|\, P_{\mathrm{quant}})$ in nats), Top-1 Agreement (`%`), Top-5 Agreement (`%`), High-Confidence Flip Rate (`p_BF16 >= 0.90`), and 6-Domain Perplexity delta (`ΔPPL`).
2. **WikiText-2 Perplexity & KL Divergence (`wikitext-2-raw-v1` test, `16×512` & `60×512`)**:
   - Follows the `llama-perplexity --kl-divergence` convention (contiguous `512`-token chunks, second half `256` tokens scored per chunk) on both `.tarkh` (`BF16` vs `Tarkh v2.0`) and community GGUFs (`llama.cpp b13171`). Cross-engine parity between our PyTorch BF16 harness and `llama.cpp Q8_0` is verified within `0.05%` on Qwen4 (`7.175` vs `7.179`) and `0.16%` on Inkling-2 (`7.212` vs `7.224`).

---

## Pillar 2 — Standard Downstream & Generative Benchmarks (`Frozen Pack seed=42`)

Executed via the open Apache-2.0 script [`benchmarks/run_quality_eval_v2.py`](../benchmarks/run_quality_eval_v2.py) (detailed in [`benchmarks/QUALITY-PROTOCOL.md`](../benchmarks/QUALITY-PROTOCOL.md)):

- **Multiple-Choice Log-Likelihood (`N = 4,579` items):** `MMLU` (`5-shot`, `1,140` stratified across all 57 subjects), `ARC-Challenge` (`0-shot`, **100% FULL 1,172** `acc_norm`), `HellaSwag` (`0-shot`, `1,000` `acc_norm`), `WinoGrande` (`0-shot`, **100% FULL 1,267**).
- **Real Token-by-Token Generation (`temp=0.0, top_k=1`):** `GSM8K` (`4-shot CoT`, `200` exact numeric match; plus `Qwen4-35B` `K=6 + EMNLP 2026 Eq. 4` validation at **`94.0%` on `GSM8K-50`** and **`26/26 (100% TC16 + Math10)`**) and `HumanEval` (**100% FULL 164/164** `pass@1` with real isolated `python3 -I` unit-test execution).
- **Mandatory Quality Gate**: No quantization variant ships in Tarkh unless it passes real downstream quality gates (for example, 1-bit cold-expert weight compression on Qwen4 was rejected before release after failing `GSM8K`).
- **Runtime Zero-Degradation Gate (`TARKH-MFlashKV-Edge v2`)**: Every `.tarkh` model is verified for **`0-ULP` (`0.000000e+00`) bit-exact parity** across fresh `MFlashKV-Edge v2`, `.kvcache` save/restore interop, truncate/partial restore, and `128K`, plus **Vault-7 `6,146`-token Needle-in-a-Haystack** (`67%` spilled to disk: exact `AMBER-FALCON-9421` retrieved with **`95.6×` lower read amplification**, `1,559.23 → 16.30 MiB`).

---

## Pillar 3 — Live 16-Task Multilingual Tool-Calling Benchmark

Perplexity alone can hide structural or schema regressions (dropped keys, broken JSON, hallucinated parameters, or failure to abstain). Every Tarkh v2.0 champion and every community GGUF reference is evaluated end-to-end on the **exact same 16-task live tool-calling suite**:

- **Decoding**: Strictly deterministic greedy argmax (`temperature = 0.0`, `top_p = 1.0`, exact full vocabulary — **no vocab truncation**).
- **Prompt Formatting**: Each model's **native Hugging Face chat & tool-calling template** (`Qwen4` / `Nanbeige` XML `<tool_call><function=...>` · `MiniCPM5` `<function name="...">` · `Inkling-2` `<|content_xml|>`).
- **Task Coverage (16 Tasks)**: Multilingual queries across **English**, **French**, **Chinese**, and **Japanese**; strict typed parameters, nested JSON arrays/objects, parallel multi-tool calls, SQL/file operations, plus **3 Abstention Traps** where the model **must not** call any tool.
- **Metrics Reported**: Overall Pass Rate (`X / 16`), Valid Format/JSON (`%`), Exact Tool Name (`%`), Exact Typed Arguments (`%`), and Abstention Accuracy (`%`).

---

## Pillar 4 — Reproducible Speed, Memory, Long-Context & Live Interactive Sessions (`Protocol v2.0`)

All throughput, memory, and long-context numbers are generated by the open, single-command harness [`benchmarks/run_transparent_bench.py`](../benchmarks/run_transparent_bench.py) (detailed in [`benchmarks/PROTOCOL.md`](../benchmarks/PROTOCOL.md)) alongside verified live multi-turn mobile/desktop sessions:

- **Full Provenance & 4-Sensor Cold Thermal Gate**: Records device model, SoC, OS/kernel, CPU governor/clocks, RAM & Swap before/after, SoC/battery thermal readings (smartphone fan-cooled 4-sensor cold gate `batt 27.0–31.4 °C`, hard safety ceiling `<= 39.5 °C`), git commit, and full `SHA256` hashes of the engine binary, `.tarkh` model, and speculative drafter.
- **Strict Separation**: Prefill (`pp tok/s`) and Decode (`tg tok/s`) are never mixed; rejected speculative draft tokens are never counted; both Run 1 (cold) and Run 2 (warm) are disclosed alongside `majflt` page faults and exact KV RAM footprint (`TARKH-MFlashKV-Edge v2` zero-opt-in auto across `0.5K → 128K–256K`).
- **Suite A (4 Non-Repetitive Domains)**: Hard technical prose, Python concurrency code, strict JSON extraction, and French technical explanation (`128` output tokens each), comparing **Plain `B=1`** side-by-side with **Lossless Speculative Decoding (`DFLASH-2` / `EAGLE-3`)** and reporting exact character-level output parity.
- **Suite B (Unique Non-Repetitive Multi-Context Scaling + Needle Recall)**: Slices unique, non-repetitive C++20 source code from `quanta_core/` across `0.5K → 4K → 16K → 32K → 64K → 128K → 256K` with an embedded 3-field audit record (`codename`, `ring_bytes`, `failover_port`) recalled verbatim (`3/3`), complemented by the **Vault-7 `6,146`-token Needle-in-a-Haystack** (`67%` spilled to disk, exact `AMBER-FALCON-9421`, `95.6×` less `pread`).
- **One-Command Reproduction**: Runs natively on Linux / Raspberry Pi 5 and remotely over USB-C on any Android smartphone via `--adb-serial <SERIAL>`. *(Note: Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release.)*
