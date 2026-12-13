# Benchmarks, Unsloth Comparison, Context Scaling (`2k → 128k`) & Thermal Telemetry — Samsung Galaxy S24 Ultra

![KL-Divergence vs GGUF File Size](pareto-kld-vs-size.svg)

![Top-1 Token Agreement vs GGUF File Size](pareto-top1-vs-size.svg)

![Quality vs Real Decode Speed on Samsung Galaxy S24 Ultra](pareto-quality-vs-speed-s24.svg)

![Per-Token Latency Breakdown on Snapdragon 8 Gen 3](latency-breakdown-s24.svg)

![Context Scaling 2k to 128k on Samsung Galaxy S24 Ultra](context-scaling-s24-ultra.svg)

## Overview

All measurements below were collected on a stock **Samsung Galaxy S24 Ultra** (Snapdragon 8 Gen 3, 12 GB LPDDR5X RAM, UFS 4.0 storage, 5,000 mAh battery) running our custom **`Inkling-2-Mini-Tarkh`** models ([Hugging Face](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)) with Tarkh’s ARM64/Vulkan engine (`quanta_core`), alongside an apples-to-apples comparison against Unsloth’s smallest public quant (`unsloth/Inkling-2-Mini-GGUF :: Inkling-2-Mini-UD-IQ1_S.gguf`, `7.231 GiB`).

---

## 1. Transparent Evaluation & Reproducibility Protocol

### A. Blind 100-Chunk Quality Evaluation (KLD, Top-1 Match, RMS Δp)
- **Hardware**: Dual NVIDIA RTX 3090 (`-ngl 99 -fa on`).
- **Baseline logits**: Official `Inkling-2-Mini` `BF16/NVFP4` checkpoint (`base-bf16nvfp4-c1024-100ch.bin`).
- **Evaluation set**: 100 blind chunks × 1,024 tokens (`102,400` tokens) from `corpus-eval.txt` via upstream `llama-perplexity`:
  ```bash
  llama-perplexity -m <model.gguf> -f corpus-eval.txt \
    --kl-divergence --kl-divergence-base base-bf16nvfp4-c1024-100ch.bin \
    --override-kv inkling2.expert_used_count=int:<K> \
    --chunks 100 -c 1024 -ngl 99 -fa on
  ```
- **Bit-exact Unsloth header conversion**: `unsloth/Inkling-2-Mini-GGUF` uses the pre-merge `inkling2_loop` architecture schema; we applied a bit-exact metadata/tensor-name rewrite (`inkling2_loop → inkling2`) with **zero weight bytes modified** before running `llama-perplexity` and Android `llama.cpp`.

### B. Clean-RAM On-Device Benchmarking (Samsung Galaxy S24 Ultra, 12 GB)
- **RAM reset before every model**: `killall`, `am kill-all`, `pm trim-caches 4G`, 2 s settle, `/proc/meminfo` logged (`MemAvailable = 5.2–6.4 GiB`).
- **Tarkh Engine**: `quanta_core --threads 6 --ctx 4096 --no-spec --hot-head tarkh-hot16k-*.bin --hot-head-tau 1.5`, pinned to performance cores `[7,2,3,4,5,6]`. Warm steady-state Run 2 speed is reported alongside exact `majflt` (major page faults) and per-op `ms/tok` profiling (`attn_proj`, `moe_q2`, `moe_iq`, `moe_dn`, `lm_head`, `other`).
- **Unsloth `UD-IQ1_S` (`7.231 GiB`, `K=8`)**: Stock Android aarch64 `llama-server` (`build 12572`, Clang 19, `-t 6 -tb 6 -c 4096 -b 512 -ub 512 -np 1 --no-repack`). Measured **`4.50 tok/s`** prompt prefill (`110` tokens in `24.47 s`), followed by Android LMK OOM termination during decode on two consecutive clean-RAM runs (`7.23 GiB` weights + KV + compute buffers exceed the ~`6.5 GiB` resident RAM cliff on 12 GB Android devices).

---

## 2. Full Model Accuracy & Speed Matrix (Tarkh vs Unsloth)

| Model | Size | Experts / `K` | Mean KLD ↓ | Top-1 Match ↑ | RMS Δp ↓ | S24 Ultra (12 GB) Decode | Best Fit |
|---|---:|---:|---:|---:|---:|---:|---|
| **`Inkling-2-Mini-Tarkh-REAP-80E-K4.gguf`** | **4.27 GiB** | 80E / `K=4` *(dist.)* | 0.3051 | 82.75% | 17.07% | **25.48 tok/s** *(majflt=0)* | 8–12 GB phones (fastest, smallest) |
| **`Inkling-2-Mini-Tarkh-Pocket-K6.gguf`** | **5.60 GiB** | 128E / `K=6` | 0.2089 | 85.13% | 14.08% | *RAM-resident* | 8–12 GB phones, Pi 5 (8 GB) |
| **`Inkling-2-Mini-Tarkh-128E-K4-Pocket.gguf`** | **5.61 GiB** | 128E / `K=4` *(dist.)* | 0.2520 | 83.78% | 15.53% | **19.70 tok/s** *(majflt=0)* | 8–12 GB phones (`100% IQ1_XS` ref) |
| **`Inkling-2-Mini-Tarkh-Apex-Speed-K6.gguf`** | **6.39 GiB** | 128E / `K=6` | **0.1537** | **87.41%** | 12.19% | **22.65 tok/s** *(majflt=0)* | Flagship 12 GB phones (speed/quality sweet spot) |
| **`Inkling-2-Mini-Tarkh-128E-K4-Apex.gguf`** | **6.43 GiB** | 128E / `K=4` *(dist.)* | 0.1964 | 85.85% | 13.41% | **23.65 tok/s** *(majflt=0)* | Flagship 12 GB phones (fastest 128E intact) |
| **`Inkling-2-Mini-Tarkh-Prism-K6.gguf`** ★ | **6.47 GiB** | 128E / `K=6` | **0.1287** | **88.47%** | **10.75%** | *12 GB RAM-resident* | Flagship 12 GB phones (best quality `< 6.5 GiB`) |
| **`Inkling-2-Mini-Tarkh-Apex-Quality-K6.gguf`** | **6.75 GiB** | 128E / `K=6` | 0.1270 | 88.29% | 10.97% | — | 12–16 GB phones, Pi 5 (16 GB) |
| **`Inkling-2-Mini-Tarkh-128E-K4-AllQ2.gguf`** | **7.25 GiB** | 128E / `K=4` *(dist.)* | 0.1745 | 86.42% | 12.49% | 7.95 tok/s *(163k majflt)* | 16 GB phones & Pi 5 (16 GB), 0 `IQ1` |
| **`Inkling-2-Mini-Tarkh-AllQ2-K6.gguf`** | **7.25 GiB** | 128E / `K=6` | 0.1232 | 88.50% | 10.87% | *16 GB+ recommended* | 16 GB phones & Pi 5 (16 GB), 100% NEON `Q2_0` |
| **`Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf`** ★ | **7.26 GiB** | 128E / `K=6` (`K=8`) | **0.0981** (`0.0809`) | **89.62%** (`90.54%`) | **9.20%** (`8.47%`) | *16 GB+ recommended* | 16 GB phones, Pi 5 (16 GB), Desktop |
| *Unsloth `UD-IQ1_S` (smallest Unsloth)* | *7.23 GiB* | *128E / `K=8` (`K=6` / `K=4`)* | *0.0675 (`0.0836` / `0.1559`)* | *91.44% (`90.43%` / `87.11%`)* | *7.57%* | *OOM / LMK on 12 GB (pp `4.50` t/s)* | *Desktop / GPU / 16 GB+ only* |

---

## 3. Context Scaling (`2k → 128k`) & Multi-Context Prefill (`128 / 256 / 512`)

### A. `Inkling-2-Mini-Tarkh-Apex-Speed-K6` (`6.39 GiB`, 128E, `K=6`)

| Context | Exact Dense Decode | Long-Context Turbo Live Decode | `128k` Attention (`Exact` → `Turbo`) | Cold KV Spill (`Q8` → `Q4`) | Android `MemAvailable` |
|---:|---:|---:|---:|---:|---:|
| **2k** | **15.9 tok/s** *(22.65 short)* | **17+ tok/s** | 14.8 ms → ~10 ms | 0 MiB | 4.8–5.2 GiB |
| **8k** | **13.3 tok/s** | **11.76 tok/s** *(Full K=6)* | 27.2 ms → **13.1 ms** | 0 MiB | 4.8–5.3 GiB |
| **32k** | 9.30 tok/s | **10.84 tok/s** *(Full K=6)* | 59.6 ms → **14.5–15.6 ms** | 408 MiB → **216 MiB** | 4.8–5.3 GiB |
| **64k** | 6.36 tok/s | **11.91 tok/s** *(Full K=6)* | 109.3 ms → **16.6 ms** | 952 MiB → **504 MiB** | 4.8–5.3 GiB |
| **128k** | 3.68 tok/s | **10.65 tok/s** *(Full K=6)* | 151.7–221.8 ms → **17.9–18.0 ms** | 2,040 MiB → **1,080 MiB (-47%)** | **4.8–5.6 GiB** |

### B. `Inkling-2-Mini-Tarkh-REAP-80E-K4` (`4.27 GiB`, 80E Distilled, `K=4` — Zero-Page-Fault Mobile Champion)

- **Hybrid CPU + Adreno 750 Vulkan Prefill (`majflt = 0` across all prompt lengths)**:
  - `128` tokens: **`27.23 tok/s`** (`4.70 s`, `majflt = 0`)
  - `256` tokens: **`22.30 tok/s`** (`11.48 s`, `majflt = 0`)
  - `512` tokens: **`20.56 tok/s`** (`24.90 s`, `majflt = 0`)

| Context | Exact Dense Decode | Long-Context Turbo Live Decode | Attention (`Exact` → `Turbo`) | Cold KV Spill (`Q8` → `Q4`) | Android `MemAvailable` |
|---:|---:|---:|---:|---:|---:|
| **Short (`ctx=4096`)** | **25.48 tok/s** *(majflt=0)* | **25.48 tok/s** | 0.9 ms | 0 MiB | **5.80 GiB** |
| **2k** | **12.00 tok/s** | **10.94 tok/s** | 15.1 ms → **13.9 ms** | 0 MiB | **5.82 GiB** |
| **8k** | **12.41 tok/s** | **9.50 tok/s** | 22.2 ms → 23.2 ms | 68 MiB → **36 MiB** | **5.77 GiB** |
| **32k** | 7.99 tok/s | **9.58 tok/s** | 61.7 ms → **22.6 ms** | 476 MiB → **252 MiB** | **5.76 GiB** |
| **64k** | 5.66 tok/s | **11.69 tok/s** | 114.4 ms → **23.4 ms** | 1,020 MiB → **540 MiB** | **5.77 GiB** |
| **128k** | 2.93 tok/s | **10.73 tok/s** | 219.4 ms → **24.9 ms (-88.7%)** | 2,108 MiB → **1,116 MiB (-47%)** | **5.76 GiB** |

> *Note on `Tarkh-Prism-K6` (`6.47 GiB`, `IQ2_XXS` core + `Q8_0` core attn)*: On Snapdragon 8 Gen 3 (12 GB), `Prism-K6` measured `13.70 tok/s` Hybrid Vulkan prefill (`128 tok`, `majflt=0`) and `9.63 tok/s` at `2k` (`8.47 tok/s` at `8k`, `5.09 tok/s` at `32k`) due to `IQ2_XXS` LUT cost (~`3×` slower per pass than NEON `SDOT` `Q2_0`). Thus **`Apex-Speed-K6` (`6.39 GiB`)** and **`REAP-80E-K4` (`4.27 GiB`)** remain the primary high-speed 12 GB smartphone choices, while **`Prism-K6` / `Prism-Max-K6`** target maximum accuracy on 16 GB phones, Raspberry Pi 5 (16 GB), and desktops.

### Real Generation & Passkey Retrieval Check
Across live French/Python prompts and a passkey hidden inside compressed cold storage, both **Exact Dense** and **App Long-Context Turbo** achieved **100% exact passkey retrieval** with crisp French explanations and valid Python code.

---

## 4. Thermal & Battery Telemetry (Sustained 3-Minute Stress Test)

Continuous back-to-back execution: `5×64`-token CPU decode → `4×128`-token Hybrid CPU+GPU prefill → full `8k→128k` Turbo sweep → 15s cooldown.

| Stage | Battery % | Battery Temp | CPU Die | GPU Die | Free RAM | Sustained Throughput |
|---|---:|---:|---:|---:|---:|---|
| Idle Baseline | 71% | **31.9 °C** | 37.1 °C | 38.0 °C | 4.25 GiB | — |
| After CPU Decode (`5×64`) | 71% | **32.5 °C** *(+0.6 °C)* | 65.3 °C | 57.0 °C | 4.80 GiB | **18.23 tok/s** |
| After Hybrid CPU+GPU Prefill | 71% | **33.9 °C** *(+2.0 °C)* | 58.6 °C | 53.1 °C | 5.48 GiB | **18.71 tok/s** |
| After `8k→128k` Turbo Sweep | 71% | **34.5 °C** *(+2.6 °C)* | 56.7 °C | 54.3 °C | **5.88 GiB** | **`17.9 ms` attn · `9.45–10.65 tok/s`** |
| After 15s Cooldown | 71% | **34.6 °C** | **45.0 °C** | **44.9 °C** | 5.79 GiB | Fast thermal recovery |

- **Power Efficiency**: Measured `~5.7 W` total active system power during sustained decode (`3,850 mV`, `-822 mA` net battery delta over USB trickle) — projecting **~3.4 hours of non-stop continuous generation** on a single 5,000 mAh charge with **< 1% battery drop** over the full 3-minute stress suite and **zero thermal throttling**.
