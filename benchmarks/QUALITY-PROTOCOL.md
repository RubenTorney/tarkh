# Tarkh v2.0 — Transparent Quality Evaluation Protocol

> **Goal & Philosophy.** This protocol documents *exactly* how every quality metric reported in [QUALITY-PAPER-v2.md](../docs/QUALITY-PAPER-v2.md), [README.md](../README.md), and the four `RTorney/*-Tarkh-Mobile-v2` Hugging Face model cards was measured, so that any researcher or developer can independently audit and reproduce our results.
>
> **Reference-Target Framing.** We evaluate original `BF16` weights as the theoretical quality ceiling and official **Unsloth Dynamic (`UD-Q4_K_M`, `UD-Q2_K_XL`, `UD-IQ2_XXS`)** and community (**Bartowski**, **OpenBMB**, **Nanbeige**, **prithivMLmods**) GGUFs as trusted reference targets. The goal is **not** to "beat" Unsloth or `llama.cpp` — it is to verify transparently how faithfully Tarkh v2.0 preserves full-precision intelligence inside mobile 12 GB smartphone and 16 GB single-board-computer RAM envelopes.

---

## 1. Frozen Deterministic Benchmark Pack (`seed=42`)

All model variants (`BF16`, `Tarkh-v2-PV`, and all Unsloth/community GGUF references) are scored on the **exact same frozen JSON question pack** generated directly from official Hugging Face datasets via [`benchmarks/run_quality_eval_v2.py`](run_quality_eval_v2.py):

- **Pack Version**: `tarkh-quality-pack-v2.0`
- **Random Seed**: `42`
- **Content SHA-256**: `e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229`

| # | Benchmark | Official HF Dataset & Split | Sample Count | Prompt & Scoring Protocol |
|---|---|---|---|---|
| 1 | **WikiText-2 KLD & PPL** | `Salesforce/wikitext` (`wikitext-2-raw-v1`, `test`) | `16 × 512` (`4,096` tok, exact `llama-perplexity` match) **and** `60 × 512` (`15,360` tok) | Contiguous `512`-token chunks, **second half (`256` tokens/chunk) scored** (`llama-perplexity --kl-divergence` protocol). Reports exact full-vocab Forward `KLD ± SE`, Reverse `KLD`, `Top-1 % ± SE`, `Top-5 %`, High-Confidence Flips (`p_BF16 >= 0.90`), `PPL(BF16)`, `PPL(Quant)`, `PPL Ratio`, and `RMS Δp %`. |
| 2 | **6-Domain Held-Out Fidelity** | Multi-domain held-out corpus (`chat`, `code`, `math`, `tools`, `structured`, `multilingual`) | `32 × 1024` (`~32K` tok) | Exact full-vocab Forward/Reverse `KL`, `Top-1 %`, `Top-5 %`, `HC-Flip %`, and `ΔPPL %` vs `BF16` per domain and overall. |
| 3 | **MMLU (5-shot)** | `cais/mmlu` (`all`, `dev` + `test`) | **1,140** (`57` subjects × `20` stratified, `seed=42`) | Canonical Hendrycks 5-shot prompt ending in `Answer:`. Exact next-token log-probability over `[" A", " B", " C", " D"]`. Reports overall accuracy `± SE`, 4-category breakdown (`STEM`, `Humanities`, `Social Sciences`, `Other`), `% BF16 Retained`, and exact per-item **Choice Agreement %** (`BF16 == Quant`). |
| 4 | **ARC-Challenge (0-shot)** | `allenai/ai2_arc` (`ARC-Challenge`, `test`) | **1,172 (100% FULL test split)** | Exact `lm-eval-harness` `acc_norm`: `sum log P(choice | prompt) / len(choice_chars)` (raw `acc` also logged). Zero subsampling variance. |
| 5 | **HellaSwag (0-shot)** | `Rowan/hellaswag` (`validation`) | **1,000** (`seed=42`) | Exact `lm-eval-harness` `acc_norm` over 4 cleaned narrative continuations (raw `acc` also logged). |
| 6 | **WinoGrande (0-shot)** | `allenai/winogrande` (`winogrande_xl`, `validation`) | **1,267 (100% FULL val split)** | Exact `lm-eval-harness` suffix log-likelihood: compares `sum log P(suffix | prefix + option1)` vs `option2`. Zero subsampling variance. |
| 7 | **GSM8K (4-shot CoT)** | `openai/gsm8k` (`main`, `train[:4]` + `test`) | **200** (`seed=42`) | Fixed 4-shot chain-of-thought completion (`Question: ...\nAnswer:`), greedy decoding (`temperature=0.0, top_k=1, repeat_penalty=1.0`), `max_tokens=320`, stop on `\nQuestion:`. Exact numeric match against gold `#### <answer>`. |
| 8 | **HumanEval (`pass@1`)** | `openai/openai_humaneval` (`test`) | **164 / 164 (100% FULL test split)** | Canonical OpenAI function-completion prompt, greedy decoding (`temperature=0.0, top_k=1, repeat_penalty=1.0`), `max_tokens=320`, stop at column-0 `def`/`class`/`if __name__`. **Real isolated Python (`python3 -I`) subprocess unit-test execution** (`5.0s` timeout per problem). |
| 9 | **Multilingual Tool-Calling** | Tarkh 16-task agentic suite (`EN`, `FR`, `ZH`, `JA`) | **16 / 16** (single call, parallel multi-call, nested JSON, abstention) | Greedy `temperature=0.0`, identical Hugging Face chat template, strict AST/JSON schema + exact argument value grading. |

---

## 2. Exact Artifacts Verified (SHA-256 Fingerprints)

Every Tarkh v2.0 measurement was produced from the exact release `.tarkh` binary artifacts below (zero weight cherry-picking, zero expert pruning, zero vocabulary truncation):

| Champion Artifact | Exact Size | Format | SHA-256 |
|---|---|---|---|
| `Qwen4-35B-A3B-Tarkh-v2-PV/model.tarkh` | `9,438,519,104 B` (`8.79 GiB`) | `TARKH001` (+ `5.07 GiB` `pread` PLE) | `f235e31f2547ca7f4f4991e2ecd104a295dafc96bd765d2cd09986b68214af39` |
| `Inkling-2-Mini-Tarkh-v2-PV/model.tarkh` | `7,120,386,240 B` (`6.63 GiB`) | `TARKH001` | `177db60e03358885160a2f5f04f7837bf3dfc8ac81028df42c99ae1a40ee242c` |
| `MiniCPM5-15B-A2.5B-Tarkh-v2-PV/model.tarkh` | `4,342,055,296 B` (`4.04 GiB`) | `TARKH001` | `eeeb70d4d12413637a71045dc6b68e746b61774499aebf286cd5c520874770c9` |
| `Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh` | `1,770,403,840 B` (`1.65 GiB`) | `TARKH001` | `48b77df364a4b51d96610a90f710fe0046c1fc4342dcbfd6c7db5ab44e60ee51` |

---

## 3. Execution Backends & Runtime Parity Guarantees

1. **Log-Likelihood & Full-Vocabulary KLD (`WikiText-2`, `MMLU`, `ARC-Challenge`, `HellaSwag`, `WinoGrande`)**:
   - **BF16 & Tarkh-v2-PV**: Executed in `bfloat16` on cloud GPUs (`NVIDIA RTX PRO 6000 Blackwell 102 GB` for 35B/26B models; `NVIDIA A100 40 GB` for 15B/3B models) with **exact runtime `INT8` (`a8=True`) dynamic activation quantization** (including exact input permutation, sign-flip, orthonormal block-FWHT, and symmetric `[-127, 127]` rounding) matching C++20 `quanta_core` kernels.
   - **Right-Padding Causal Invariance Gate**: Every GPU run explicitly verifies `max|logp(B=1) - logp(batched_right_pad)| < 0.05` (observed `0.00000` on Nanbeige, `< 1e-3` across all models) before scoring.
   - **Unsloth & Community GGUFs**: Executed with official prebuilt **`llama.cpp` `b13171` CUDA 12.8** (`llama-server -ngl 99 --flash-attn on`) on the exact same frozen benchmark pack (`sha256=e5a5ec12...`) and **`llama-perplexity --kl-divergence`** for WikiText-2 KLD.
2. **Real Token-by-Token Generation (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`)**:
   - **Tarkh-v2-PV**: Executed directly on the **real C++20 `quanta_core` v2.0.0 runtime** (`/completion`, greedy `temperature=0.0, top_k=1`) reading the exact `.tarkh` binary files — zero simulator gap!
   - **BF16 & Unsloth / Community GGUFs**: Executed directly on **`llama-server` `b13171` CUDA 12.8** (`/completion`, greedy `temperature=0.0, top_k=1, repeat_penalty=1.0`) with the exact same prompt strings, stop sequences, and Python unit-test harness.
3. **Standard Errors & Uncertainty**:
   - All binary accuracy benchmarks (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`) report exact binomial standard error `SE = sqrt(p * (1 - p) / N)`.
   - WikiText-2 KLD and Top-1 report per-token standard error `SE = std(x_i) / sqrt(N)` matching `llama-perplexity`.

---

## 4. How to Reproduce Locally (Step-by-Step)

### Prerequisites

```bash
pip install datasets
```

### Step 1 — Generate the Frozen Benchmark Pack (`seed=42`)

```bash
python3 benchmarks/run_quality_eval_v2.py build-pack \
  --out /tmp/tarkh_quality_pack_v2.json
```

Verify the printed content hash matches:
`sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229`.

### Step 2 — Evaluate a Tarkh v2.0 Model Locally (`quanta_core`)

Start `quanta_core` in OpenAI/completion server mode:

```bash
./quanta_core \
  --model /path/to/MiniCPM5-15B-A2.5B-Tarkh-v2/model.tarkh \
  --serve --port 8080 -t 8 -c 2048
```

Run `GSM8K (200)` and `HumanEval (164/164)` directly against the live C++20 engine:

```bash
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8080 \
  --name MiniCPM5-15B-Tarkh-v2 \
  --pack /tmp/tarkh_quality_pack_v2.json \
  --tasks gsm8k,humaneval \
  --workers 1 \
  --out results/minicpm5_tarkh_v2_gen.json
```

### Step 3 — Evaluate an Unsloth or Community GGUF Reference (`llama-server`)

Start `llama-server` (`llama.cpp >= b13171`):

```bash
llama-server \
  -m /path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  -ngl 99 -c 16384 -np 8 --flash-attn on --port 8081
```

Run the full 6-benchmark suite on the exact same frozen pack:

```bash
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8081 \
  --name MiniCPM5-15B-Q4_K_M \
  --pack /tmp/tarkh_quality_pack_v2.json \
  --tasks mmlu,arc,hellaswag,winogrande,gsm8k,humaneval \
  --workers 8 \
  --out results/minicpm5_q4km.json
```

### Step 4 — Reproduce WikiText-2 KL Divergence (`llama-perplexity`)

```bash
# Compute full-precision / Q8_0 base logits once
llama-perplexity -m base_bf16_or_q8.gguf -f wiki.test.raw \
  -c 512 --chunks 16 --kl-divergence-base base_logits.kld -ngl 99

# Score any quantized GGUF against exact base logits
llama-perplexity -m quant.gguf -f wiki.test.raw \
  -c 512 --chunks 16 --kl-divergence-base base_logits.kld --kl-divergence -ngl 99
```

---

*Authored by **Ruben Torney** (`rubentorney.com`) — Tarkh v2.0 Transparent Quality Suite.*
