<p align="center">
  <img src="docs/screenshots/app-icon.png" width="96" alt="Tarkh App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device Mobile AI & USB-C Compute Engine</h1>

<p align="center">
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Qwen4--35B--A3B--Mobile-F59E0B?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Inkling--2--Mini--Mobile-FFD21E?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.1.0%20ARM64-10B981?style=for-the-badge&logo=android&logoColor=white" alt="Download Android APK"/></a>
  <a href="docs/USB-COMPUTE-SERVER.md"><img src="https://img.shields.io/badge/USB--C%20Server-VS%20Code%20%2B%20OpenCode-06B6D4?style=for-the-badge" alt="USB Compute Server"/></a>
</p>

**Tarkh** is a self-contained mobile LLM runtime (`quanta_core/`, `1.7 MiB` zero-dependency C++20 ARM64 binary) and offline-first Android workspace app (`quanta_app/`) engineered to run **Qwen4-35B-A3B** (`57.99 tok/s` prefill, `28.84 tok/s` live HTTP + DFlash2, `30.69 tok/s` Suffix Wide-32, `0.06s` cold load, `0` swap) and **Inkling-2-Mini** (`25.5 tok/s`, **128k context**) directly on 12 GB smartphones — plus **1-tap USB-C Compute Server mode** to power VS Code, OpenCode, or Claude Code from your phone with zero cloud calls.

<p align="center">
  <img src="docs/screenshots/qwen4-wave9-x-showcase.png" width="100%" alt="Tarkh v1.1 Wave 9 — Qwen4-35B-A3B on Galaxy S24 Ultra (12 GB)" />
</p>

---

## 🔥 New in v1.1.0 — Qwen4-35B-A3B Wave 9 Mobile Engine

Run [**`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) (**35B Hybrid MoE + Gated DeltaNet + Flash PLE**) natively on a 12 GB Android smartphone with **zero swap** and **`0.06–0.16s` cold boot**:

### Live `1.0×` Real-Time Captures (Unedited, Galaxy S24 Ultra)

<table>
  <tr>
    <td align="center" width="68%">
      <a href="docs/screenshots/qwen4-opencode-live-1x.mp4"><img src="docs/screenshots/qwen4-opencode-live-preview.png" width="100%" alt="Qwen4-35B-A3B Live in OpenCode over USB-C (1.0x real time)" /></a><br/>
      <sub><b>OpenCode v2.0.27 over USB-C (1.0× Real Time)</b> — <code>18.3 tok/s</code> avg (<code>35.7 tok/s</code> DFlash2 bursts, <code>73.4%</code> accept, <code>0.16s</code> boot, <code>0</code> swap) · <a href="docs/screenshots/qwen4-opencode-live-1x.mp4">Watch MP4</a></sub>
    </td>
    <td align="center" width="32%">
      <a href="docs/screenshots/qwen4-light-app-live-1x.mp4"><img src="docs/screenshots/07-qwen4-light-mode.png" width="100%" alt="Tarkh App Apple Frost Light Mode Live (1.0x real time)" /></a><br/>
      <sub><b>Tarkh Light Mode App (1.0× Real Time)</b> — <code>20.9 tok/s</code> live, <code>1.1s</code> prefill, <code>0</code> swap · <a href="docs/screenshots/qwen4-light-app-live-1x.mp4">Watch MP4</a></sub>
    </td>
  </tr>
</table>

| Metric (`Qwen4-35B-A3B-96E-Turbo-Q4Core-Q2-PV`, `4.74 GiB` active + `5.36 GiB` Flash PLE) | Wave 7 | **Wave 9 (`v1.1.0`)** | Delta |
|---|---:|---:|---:|
| **Cold Load (`10.10 GiB` GGUF + `212 MiB` DFlash2)** | `1.48 s` | **`0.06–0.16 s`** (`0.00 s` DF2) | **9×–24× faster** |
| **Prefill (`pp256`, L1D-Tiled ARMv8.6 `i8mm SMMLA`)** | `41.47 tok/s` | **`57.99 tok/s`** | **`+39.8%`** |
| **Live OpenAI HTTP Server (`+ Pre-Packed DFlash2`)** | `14.27 tok/s` | **`28.84 tok/s`** | **`2.02×` faster** |
| **Peak Zero-RAM Speculative (`SuffixDrafterV5` Wide-32)** | `26.11 tok/s` *(1.12G MTP)* | **`30.69 tok/s`** *(0 MiB draft)* | **`+17.5%`, `100%` bit-exact** |
| **Plain `B=1` Decode (`FP16` DeltaNet + `K8V4` + `Hot-64K`)** | `18.36–20.06 tok/s` | **`21.30 tok/s`** | **`+6.2%–16.0%`** |
| **Process Heap (`RssAnon`) / Swap (`VmSwap`)** | `~1,130 MiB` / `0` | **`82.5–175 MiB`** / **`0 MiB`** | **`-949 MiB` (`-85%`)** |

<details>
<summary><b>Detailed S24 Ultra Speed &amp; Wave 9 Architecture Diagrams</b></summary>

![Tarkh v1.1 Wave 9 Qwen4-35B-A3B S24 Ultra Benchmarks](reports/qwen4_mobile_s24ultra_speed.svg)

![Tarkh Wave 9 Architecture & RAM Savings](reports/qwen4_wave9_architecture_kpi.svg)

</details>

### Key Wave 9 Engineering Upgrades (`v1.1.0`)
- **Zero-RAM Pre-Packed `Q4PACK4R` (`--repack-q4-inplace`)**: Reversible in-place `TileQ4_0_4r` disk layout for both Qwen4 GGUFs (384 tensors) and `qwen4-dflash2-q4.pack` (`212 MiB`). Attached read-only from `mmap` (`--no-pack-dense`), eliminating `~949 MiB` of heap copies and booting in `0.06–0.16 s`.
- **Native ARM64 `i8mm` Pre-Packed DFlash2 Drafter + `SuffixDrafterV5` Wide-24/32**: `212 MiB` parallel 7-token drafter (`10.8 ms/rd`, `79–93%` acceptance, `0.00 s` load) cascaded behind an `O(1)` hash suffix matcher with ChatML boundary guard — **100% bit-exact greedy (`T=0`)**, and directly importable as `.pack` inside the Tarkh Android app!
- **L1D-Tiled Single-Pass Weight Streaming (`prfm pldl1keep`)**: Reordered all 7 batched GEMM kernels in `quanta_core/batch_kernels.hpp` for 4-row L1D reuse, lifting `pp256` prefill to **`57.99 tok/s`**.
- **ARMv8.2 `FP16` DeltaNet + `K8V4` KV + One-Shot PLE Eviction + Two-Stage `Hot-64K` LM Head**: Halves recurrent state (`60 → 30 MiB`), evicts one-shot `pread()` PLE pages (`-242 MiB` stale cache) on load/reset without per-token stall, and reclaims `200 MiB` of cold vocab tail while preserving 100% code & Latin/EU token fidelity.

---

## ⚡ Inkling-2-Mini Mobile Lineup (Fastest → Highest Quality)

All models live on [**`RTorney/Inkling-2-Mini-Tarkh-Mobile`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) and are ordered below **from fastest on phone to highest desktop/16 GB quality**:

| Tier (Fastest → Slowest) | Model File (Click to Download) | Size | S24 Ultra Decode | Top-1 ↑ | KLD ↓ | Best For |
|---|---|---:|---:|---:|---:|---|
| ![#1 Fastest](https://img.shields.io/badge/%F0%9F%9F%A2_FASTEST-25.5_tok%2Fs-00C853?style=flat-square) | [**`REAP-80E-K4.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-REAP-80E-K4.gguf) *(+ [`reap80e Hot-16k`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-hot16k-inkling2-reap80e.q4_0.bin))* | **4.27 GiB** | **25.48 tok/s** *(majflt=0)* | 82.75% | 0.3051 | **Start here on 8–12 GB phones** — smallest & fastest (`-41%` size vs Unsloth) |
| ![Fast 128E](https://img.shields.io/badge/%F0%9F%94%B5_FAST_128E-23.7_tok%2Fs-00B0FF?style=flat-square) | [**`128E-K4-Apex.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-128E-K4-Apex.gguf) *(+ [`128E Hot-16k`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-hot16k-inkling2.q4_0.bin))* | **6.43 GiB** | **23.65 tok/s** *(majflt=0)* | 85.85% | 0.1964 | **Flagship 12 GB phones** — fastest full-128-expert model |
| ![Best Balance](https://img.shields.io/badge/%F0%9F%94%B7_BEST_BALANCE-22.7_tok%2Fs-2979FF?style=flat-square) | [**`Apex-Speed-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Apex-Speed-K6.gguf) *(+ [`128E Hot-16k`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-hot16k-inkling2.q4_0.bin))* | **6.39 GiB** | **22.65 tok/s** *(majflt=0)* | **87.41%** | **0.1537** | **Recommended daily driver (12 GB phones)** — best speed/quality ratio |
| ![Compact](https://img.shields.io/badge/%F0%9F%9F%A1_COMPACT_128E-19.7_tok%2Fs-F59E0B?style=flat-square) | [**`128E-K4-Pocket.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-128E-K4-Pocket.gguf) / [**`Pocket-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Pocket-K6.gguf) | **5.60 GiB** | **19.70 tok/s** *(majflt=0)* | 83.78% / 85.13% | 0.2520 / 0.2089 | **8–12 GB phones & Pi 5 (8 GB)** — extra RAM headroom |
| ![Quality 12GB](https://img.shields.io/badge/%F0%9F%9F%A3_QUALITY_%3C6.5GB-9.6_tok%2Fs-8B5CF6?style=flat-square) | [**`Prism-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-K6.gguf) | **6.47 GiB** | 9.63 tok/s @ 2k | **88.47%** | **0.1287** | **12–16 GB Quality-First** — best accuracy under the 12 GB RAM cliff |
| ![Max Quality](https://img.shields.io/badge/%F0%9F%9F%A0_MAX_QUALITY-16GB%2B_%2F_Pi_5-F97316?style=flat-square) | [**`Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **7.26 GiB** | *16 GB+ only* | **89.62%** *(90.54% @ K=8)* | **0.0981** *(0.0809 @ K=8)* | **16 GB phones, Raspberry Pi 5 (16 GB), Desktop** — top Tarkh quality |
| ![AllQ2 16GB](https://img.shields.io/badge/%F0%9F%9F%A4_ALL--Q2_NEON-16GB%2B_%2F_Pi_5-64748B?style=flat-square) | [**`AllQ2-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-AllQ2-K6.gguf) / [**`128E-K4-AllQ2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-128E-K4-AllQ2.gguf) | **7.25 GiB** | *7.95 t/s on 12 GB (paging)* | 88.50% / 86.42% | 0.1232 / 0.1745 | **16 GB phones & Pi 5 (16 GB)** — 100% NEON `Q2_0`, zero `IQ1` |
| ![Reference](https://img.shields.io/badge/%E2%9A%AA_UNSLOTH_REF-Desktop_%2F_16GB%2B-475569?style=flat-square) | *Unsloth `UD-IQ1_S` (external reference)* | *7.23 GiB* | *OOM / LMK on 12 GB (pp 4.50)* | *91.44% (@ K=8)* | *0.0675 (@ K=8)* | *Desktop / GPU / 16 GB+ only (exceeds 12 GB Android RAM cliff)* |

> **Rule of thumb:** Pick **`🟢 REAP-80E-K4`** (`4.27 GiB`) if you want **maximum speed (`25.5 tok/s`)** on any 8–12 GB phone, or **`🔷 Apex-Speed-K6`** (`6.39 GiB`) for the **best daily-driver quality + speed (`22.7 tok/s`)** on 12 GB flagships. Pair it with the tiny `27 MiB` **`Hot-16k`** file for `-228 MiB` RAM and `3×–5.5×` faster vocabulary projection.

---

## 🚀 Install & Run on Android (60 Seconds)

1. **Install the Android ARM64 APK**
   - Download `tarkh-v1.1.0-android-arm64.apk` from [**GitHub Releases**](https://github.com/RubenTorney/tarkh/releases/latest) and install it on your Android phone (or build from source below).
2. **Download a Model from Hugging Face**
   - **Flagship 35B MoE (`Qwen4-35B-A3B`)**: Grab [**`Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) (`4.74 GiB` active RAM + `5.36 GiB` Flash PLE) + optional pre-packed [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) (`212 MiB`, `2.02×` HTTP speedup — import `.pack` directly in Tarkh!).
   - **Compact Ultra-Fast (`Inkling-2-Mini`, `128k` context)**: Grab [**`Inkling-2-Mini-Tarkh-REAP-80E-K4.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-REAP-80E-K4.gguf) (`4.27 GiB`, `25.5 tok/s`) + optional [`tarkh-hot16k-inkling2-reap80e.q4_0.bin`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/tarkh-hot16k-inkling2-reap80e.q4_0.bin) (`27 MiB`).
3. **Launch & Auto-Calibrate**
   - Open **Tarkh** → tap **Models** → select your `.gguf` → tap **Auto-Calibrate** (detects your fast CPU cores + Vulkan GPU automatically) → chat **100% offline**!

---

## 🔌 Use Your Phone as a USB-C Compute Server (30 Seconds)

Plug your phone in via USB-C and use it as a private local LLM server for **VS Code + OpenCode**, **Claude Code**, **Continue.dev**, or **Aider**:

```bash
# 1. On your phone: open Tarkh -> Models -> USB Server (note the phone port)
# 2. On your laptop: open the USB-C tunnel in one command
./bin/tarkh-usb-connect.sh <phone_port>

# 3. Chat in VS Code / terminal with OpenCode (lightweight mobile agent)
opencode --agent phone
```

- **Full setup (copy-paste `opencode.json`, Claude Code LiteLLM bridge, security & teardown)**: [**`docs/USB-COMPUTE-SERVER.md`**](docs/USB-COMPUTE-SERVER.md)

---

## Inside Tarkh

<table>
  <tr>
    <td align="center"><img src="docs/screenshots/07-qwen4-light-mode.png" width="195" alt="Qwen4-35B-A3B Live Light Mode" /><br/><sub><b>Qwen4-35B-A3B Live (Apple Frost Light)</b></sub></td>
    <td align="center"><img src="docs/screenshots/01-chat-dark-code.png" width="195" alt="Obsidian Dark Mode & Code" /><br/><sub><b>Obsidian Dark & Code Cards</b></sub></td>
    <td align="center"><img src="docs/screenshots/02-chat-light-mode.png" width="195" alt="1-Tap Apple Frost Light Mode" /><br/><sub><b>1-Tap Light Mode</b></sub></td>
    <td align="center"><img src="docs/screenshots/03-web-search-sources.png" width="195" alt="Built-in Web Search" /><br/><sub><b>Zero-Key Web Search</b> (<a href="docs/screenshots/tarkh-web-search-demo.mp4">MP4</a>)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/screenshots/04-engine-calibration-128k.png" width="195" alt="Device Auto-Calibration" /><br/><sub><b>Auto-Calibration & RAM Telemetry</b></sub></td>
    <td align="center"><img src="docs/screenshots/05-offline-export-pdf-pptx.png" width="195" alt="Offline PDF/PPTX Export" /><br/><sub><b>100% Offline PDF / PPTX / MD Export</b></sub></td>
    <td align="center" colspan="2"><img src="docs/screenshots/06-prefill-decode-benchmark.png" width="195" alt="In-App Prefill & Decode Benchmark" /><br/><sub><b>Live In-App Prefill & Decode Benchmark</b></sub></td>
  </tr>
</table>

---

## Quality & Speed Benchmarks (Tarkh vs Unsloth)

All models are evaluated on the **exact same blind 100-chunk KL-Divergence protocol** against the official `BF16/NVFP4` reference, alongside Unsloth’s smallest public quant (`unsloth/Inkling-2-Mini-GGUF :: Inkling-2-Mini-UD-IQ1_S.gguf`, `7.231 GiB`).

![KL-Divergence vs GGUF File Size](reports/pareto-kld-vs-size.svg)

![Top-1 Token Agreement vs GGUF File Size](reports/pareto-top1-vs-size.svg)

![Quality vs Real Decode Speed on Samsung Galaxy S24 Ultra](reports/pareto-quality-vs-speed-s24.svg)

![Per-Token Latency Breakdown on Snapdragon 8 Gen 3](reports/latency-breakdown-s24.svg)

> **Honest Positioning — Tarkh vs Unsloth `UD-IQ1_S` (`7.23 GiB`)**:
> - **Where Unsloth `UD-IQ1_S` wins**: Pure desktop/GPU perplexity & KLD at `7.23 GiB` (`0.0675` KLD @ `K=8`, `0.0836` @ `K=6`), thanks to an 8,238-chunk imatrix, `K=8` active experts (`+33%` to `+100%` more MoE reads per token), `Q8_0` attention, and 14 heterogeneous lattice quant types (`IQ2_XXS/XS/S`, `IQ1_S`, `IQ4_XS`, `NVFP4`).
> - **Where Tarkh wins**: **Real smartphones (8–12 GB RAM)** and **ARM64 bandwidth efficiency**. Unsloth’s smallest quant (`7.23 GiB`) crosses the **12 GB Android RAM cliff (`~6.5 GiB`)**, prefills at only **`4.50 tok/s`** on `llama.cpp` ARM64 (`4×–6×` slower than Tarkh), and triggers Android LMK / OOM kills during decode on a 12 GB Galaxy S24 Ultra. Tarkh’s `< 6.5 GiB` lineup (`REAP-80E-K4`, `Apex-Speed-K6`, `128E-K4-Apex`, `Prism-K6`) stays **100% RAM-resident (`majflt = 0`)** at **`22.65–25.48 tok/s`** decode and **`19.2–27.8 tok/s`** prefill, while `Prism-Max` (`7.26 GiB`) closes the KLD gap to `0.0809` (`90.54%` Top-1 @ `K=8`) for 16 GB devices & Raspberry Pi 5.

---

## Context Scaling (`2k → 128k` on Samsung Galaxy S24 Ultra)

![Context Scaling 2k to 128k on Samsung Galaxy S24 Ultra](reports/context-scaling-s24-ultra.svg)

| Mode | Short Decode (`Hot-16k`) | `64k` Live | `128k` (`131,072`) Live | `128k` Attention | Prefill (`128 / 256 / 512` tok) | Free RAM (`128k`) |
|---|---:|---:|---:|---:|---:|---:|
| **`REAP-80E-K4` (`4.27 GiB`) — Turbo (`128k`)** | **25.48 tok/s** | **11.69 tok/s** | **10.73 tok/s** | **24.9 ms (-88.7%)** | **27.23 / 22.30 / 20.56 tok/s** *(majflt=0)* | **5.76 GiB** |
| **`REAP-80E-K4` (`4.27 GiB`) — Exact Dense** | **25.48 tok/s** | 5.66 tok/s *(234 majflt)* | 2.93 tok/s | 219.4 ms | **27.23 / 22.30 / 20.56 tok/s** *(majflt=0)* | **5.80 GiB** |
| **`Apex-Speed-K6` (`6.39 GiB`) — Turbo (`128k`)** | **22.65 tok/s** | **11.91 tok/s** | **10.65 tok/s** | **17.9–18.0 ms** | **18.06–24.92 tok/s** | **5.2–5.6 GiB** |
| **`Apex-Speed-K6` (`6.39 GiB`) — Exact Dense** | **22.65 tok/s** | 6.36 tok/s *(warm)* | 3.68 tok/s *(warm)* | 151.7–221.8 ms | 18.06 / 16.27 / 14.99 tok/s | **4.8–5.5 GiB** |

Full benchmark, thermal telemetry (`31.9°C → 34.5°C`, `~5.7 W`), and commands are documented in [reports/CONTEXT-SCALING-128K.md](reports/CONTEXT-SCALING-128K.md).

---

## Transparent & Reproducible Evaluation Protocol

1. **Quality & Faithfulness (Blind 100-Chunk KLD, Top-1 Match, RMS Δp)**
   - Evaluated against official `Inkling-2-Mini` `BF16/NVFP4` weights (`100` blind chunks × `1,024` tokens = `102,400` tokens from `corpus-eval.txt`):
     ```bash
     llama-perplexity -m <model.gguf> -f corpus-eval.txt \
       --kl-divergence --kl-divergence-base base-bf16nvfp4-c1024-100ch.bin \
       --chunks 100 -c 1024 -ngl 99 -fa on
     ```
   - Cross-`K` parity uses `--override-kv inkling2.expert_used_count=int:<K>` (no weights altered).
   - `unsloth/Inkling-2-Mini-GGUF` uses the pre-merge `inkling2_loop` GGUF schema; a bit-exact metadata/tensor-name header rewrite (`inkling2_loop → inkling2`, zero weight bytes modified) was applied before `llama-perplexity` and Android `llama.cpp`.

2. **Mobile Speed & RAM Profiling (Samsung Galaxy S24 Ultra, Stock Android, 12 GB LPDDR5X)**
   - Before every model: kill background inference processes, run `am kill-all` + `pm trim-caches 4G`, wait 2 s, log `/proc/meminfo` (`MemAvailable = 5.2–6.4 GiB`).
   - Warm steady-state Run 2 measured at `majflt = 0` (`--threads 6`, pinned to Cortex-X4 + A720 `[7,2,3,4,5,6]`, `--ctx 4096`, `--hot-head ... --hot-head-tau 1.5`). Models exceeding the `~6.5 GiB` 12 GB Android RAM cliff report their real `majflt` (`7.95 tok/s`, `162,954` `majflt`) or LMK OOM (`Unsloth UD-IQ1_S`, `4.50 tok/s` prefill on Android aarch64 `llama-server` build `12572`).

---

## Key Features & Multi-Platform Support

- **Minimalist Apple / ChatGPT-Style UI**: Obsidian Dark & Apple Frost Light themes with **1-tap Sun/Moon toggle**, collapsible reasoning blocks, and clean code cards.
- **100% Offline Private Workspace**: Attach **PDF, `.docx`, `.pptx`, Images, CSV, Markdown, or Source Code** on-device, and export answers to **A4 PDF, 16:9 PPTX, Markdown, or Source Code**.
- **Opt-In Zero-API-Key Web Search**: 1-tap **Web** toggle with collapsible cited source cards (`[1]`, `[2]`, …).
- **USB-C Compute Server**: Serve OpenCode, Claude Code, Continue.dev, and Aider over USB-C ([docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md)).
- **Multi-Platform ARM64**: **Android ARM64**, native **Raspberry Pi 5 / Linux ARM64** ([docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md)), and experimental **iOS** ([docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md)).

---

## Building from Source & Testing

```bash
# 1. Build ARM64 Android engine (Android NDK 28)
./bin/build-quanta-core.sh

# 2. Run host C++ unit tests
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Run Flutter & Node test suites
cd quanta_app && flutter analyze && flutter test && cd .. && npm test

# 4. Build release ARM64 Android APK
cd quanta_app && flutter build apk --release --target-platform android-arm64
```
