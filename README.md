<p align="center">
  <img src="docs/screenshots/app-icon.png" width="84" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh v2.5 - Native On-Device AI Engine, Mobile, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <strong>English</strong> ·
  <a href="docs/i18n/fr/README.md">Français</a> ·
  <a href="docs/i18n/zh-CN/README.md">简体中文</a> ·
  <a href="docs/i18n/zh-TW/README.md">繁體中文</a> ·
  <a href="docs/i18n/ja/README.md">日本語</a> ·
  <a href="docs/i18n/ko/README.md">한국어</a> ·
  <a href="docs/i18n/es/README.md">Español</a> ·
  <a href="docs/i18n/pt/README.md">Português</a> ·
  <a href="docs/i18n/ru/README.md">Русский</a> ·
  <a href="docs/i18n/de/README.md">Deutsch</a> ·
  <a href="docs/i18n/it/README.md">Italiano</a> ·
  <a href="docs/i18n/vi/README.md">Tiếng Việt</a> ·
  <a href="docs/i18n/id/README.md">Bahasa Indonesia</a> ·
  <a href="docs/i18n/th/README.md">ไทย</a> ·
  <a href="docs/i18n/hi/README.md">हिन्दी</a> ·
  <a href="docs/i18n/ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.5-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v2.5 Android APK"/></a>
  <a href="#installing-tarkh-on-iphone--ipad-ipa"><img src="https://img.shields.io/badge/iPhone%20%2F%20iPad-Unsigned%20.ipa%20Release-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS .ipa"/></a>
  <a href="docs/DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="https://github.com/RubenTorney/tarkhos"><img src="https://img.shields.io/badge/TarkhOS%20v0.2.5-Pi%205%20Terminal%20OS-2D6A4F?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="TarkhOS v0.2.5 Raspberry Pi 5"/></a>
  <a href="docs/FAQ.md"><img src="https://img.shields.io/badge/FAQ-Tiers%20%C2%B7%20Drafters%20%C2%B7%20iOS%20.ipa-18181B?style=for-the-badge" alt="Tarkh FAQ"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-120K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 120K+ Downloads"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Independent%20R%26D-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Bring frontier-class local intelligence to the phone in your pocket and the desk in front of you: no discrete GPU, no cloud, no datacenter required."***

**Tarkh v2.5** is an open-source, zero-dependency C++20 local AI inference engine (`quanta_core`) and unified multi-device ecosystem built around the self-contained **`.tarkh` (`TARKH001`)** hardware-prepacked weight format. It runs **0%-pruned 35B MoE (`Qwen4-35B-A3B`, `MiniCPM-o 5.5`), 26.1B looped reasoning (`Inkling-2-Mini`), and 15B MoE (`MiniCPM5-15B-A2.5B`)** natively offline across **Android**, **iPhone / iPad (`.ipa`)**, **Raspberry Pi 5 (Stock OS & [TarkhOS v0.2.5 Terminal Edition](https://github.com/RubenTorney/tarkhos))**, **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**, and the **Tarkh Web PWA**.

> **Support Independent Open-Source AI:** Tarkh, TarkhOS, and all `.tarkh` model quantizations are built independently and shared 100% free with the community. If Tarkh helps you run local AI on your phone, laptop, or Raspberry Pi, consider **[buying me a coffee on Buy Me a Coffee](https://buymeacoffee.com/rubentorneo)**. Every contribution goes directly toward acquiring new real-world test hardware (such as an iPhone to accelerate native iOS development and real-device benchmarking) and funding open, reproducible quantization R&D.

---

## Contributors & Community

A huge thank you to everyone contributing code, fixes, real-hardware benchmarks, and issue reports to Tarkh:

<a href="https://github.com/RubenTorney/tarkh/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=RubenTorney/tarkh" alt="Tarkh Contributors" />
</a>

- **[@dpthinker-ai](https://github.com/dpthinker-ai)**: Lossless `T>0` SpecInfer-Tree, 11x NEON sampler, Android live-frequency core pinning, `Auto(0)` decode threads & Vulkan decode toggle (PR [`#46`](https://github.com/RubenTorney/tarkh/pull/46), PR [`#47`](https://github.com/RubenTorney/tarkh/pull/47))
- **[@david01570](https://github.com/david01570)**: Clean OpenAI-compatible remote API payload (Groq / hosted endpoints) & advertised context-window detection while preserving LAN / Tailscale engines (PR [`#53`](https://github.com/RubenTorney/tarkh/pull/53))
- **[@Vert53](https://github.com/Vert53)**: Inkling short-context greedy token drift fix in speculative verification (PR [`#22`](https://github.com/RubenTorney/tarkh/pull/22))
- **Community testers & issue reporters**: **[@hiandy168](https://github.com/hiandy168)** (`#36`, `#50`), **[@gomszab](https://github.com/gomszab)** (`#14`), and everyone submitting real-device logs and feedback!

Want to contribute? PRs, hardware benchmarks (`--bench-report`), and bug reports are always welcome (see [CLA.md](CLA.md) and [docs/ROADMAP.md](docs/ROADMAP.md)).

---

## What's New in Tarkh v2.5 (`MiniCPM-o 5.5` Live Vision & 1-Pass Full-Duplex R2b, Official `DSpark-Q4`, Animated Live Voice Robot + Supertonic 3 & Whisper STT, Opt-In `.steer` & Abliterated, TarkhOS v0.2.5)

- **New Flagship Champion: `MiniCPM-o 5.5` (`34.66B 256E MoE`, 0% Pruned, Zero PLE Shard)**:
  - **Zero-Loss Flagship `v2.5-S` (`7.59 GiB`, `1.88 bpw` Zipf-Tiered 4D-VQ + `k=6`, `-1.47 GiB / -16.2%` vs `v2-M`, `8.51x` smaller than `Official BF16` LLM `64.56 GiB`, `2.60x` smaller than GGUF `Q4_K_M` `19.71 GiB`)**: Verified across **both** Tier-1 teacher-forced 1-step drift (`20,480` held-out tokens vs `Official BF16`: `FKL 0.2764`, `Top-1 85.12%`, `Top-5 97.74%`) and **Tier-2 closed-loop rollouts (`N = 294` tasks/arm, `temp=0`, `seed=42`)**: **`v2-S + k=6`** scores **`203/254 (79.92%)`** vs `v2-S k=8` `204/254 (80.31%)` (**exact paired McNemar `p = 1.0000`**, `0` flips on GSM8K `37/50`, JSON/Tool `20/20`, and IFEval `19/20`, and statistical parity vs `v2-M 9.05 GiB`, `p = 0.3616`), with `0` runtime errors and `0` loops.
  - **Lossless `Q8_0-Pad32` Vision (`568.3 MiB`, `-119 MiB` smaller, `0 MiB` idle RAM) + 4-Query Tiled Flash-ViT MHA (`i8mm` / `DOTPROD` / `AVX2`) + `B=128` Cache-Tiled ViT GEMM**: Padding `n_ff: 4304 -> 4320` (`GELU(0)=0`, `cos = 0.9972` vs OpenBMB F16) plus 4Q-Tiled INT8+FP16 Flash-ViT MHA (`8.60x` faster MHA on ARM64) and L2/L3 `B=128` GEMM blocking cut full 27-layer HD ViT by **`2.05x`** on Raspberry Pi 5 (`10,452 -> 5,107 ms` high, `5,375 -> 3,553 ms` medium, `cos = 0.9986-0.9988`), deliver **`223 ms` (`4.7x`)** live frame ViT on Galaxy S24 Ultra, and **`991 ms` (`4.75x`, sub-1s CPU!)** HD-OCR ViT on Ryzen 5 5600X (`4/4` exact fields).
  - **Preemptible Open-Media-Prefix KV Prewarm (`POST /v1/kv/prewarm`, Classic Chat & Live Voice Photos)**: Automatically encodes attached photos and prefills `<image>...</image>` / `<|vision_start|>...<|vision_end|>` into KV + DeltaNet in the background while you type or speak, cutting Classic Chat photo TTFT by **`6.72x`** on Desktop (`2,431 -> 361.7 ms`, `91/118` cached prompt tokens), yielding in `< 30 ms` if you tap Send early, and preserving a pre-media KV checkpoint if you remove the photo.
  - **Official `DSpark-Q4` Drafter (`269.6 MiB`, `174 MiB` RAM, Pareto Default `k=3, pmin=0.55`, 100% Bit-Exact Greedy)**: Quantized from `openbmb/MiniCPM-o-5_5-VL-only-DSpark` with `24K` shortlist (`99.85%` held-out 1-step teacher-forced vocab coverage) and fused QKV/Gate-Up + hoisted pair/blk packing: up to **`25.4 t/s`** live multimodal decode on Galaxy S24 Ultra (**`2.5x`**), **`27.02 t/s`** 4-domain (`33.78 t/s` prose) on Desktop CPU (`+37.2%`), and **`9.3 t/s`** on Raspberry Pi 5 (`+39%`). *(Ultra-light `90.9 MiB` 3-layer `DFlash-2` remains supported as a compact fallback.)*
  - **Native 1-Pass `<unit>` Full-Duplex Protocol (`Galaxy S24 Ultra`, `v2-S 7.59 GiB`, `27.8 C` batt, `0` majflt)**: Fuses forced listen/speak and turn-end seal into 1 pass instead of 3, cutting live latency to **`629 ms` (`6.3x`)** Turn 1 Video TTFT, **`271 ms` (`14.0x`)** mid-sentence Barge-In pivot (`140 ms` drain), **`238 ms` (`16.6x`)** pure Voice follow-up TTFT, and **`4/4` EXACT** HD-OCR at **`25.3 t/s`**.
  - **Verified Multi-Context Scaling (`MiniCPM-o 5.5 v2-S`, `K4V4 + AdapBinKV-Q4 + MFlashKV v3.2`)**: On **Galaxy S24 Ultra (`12 GB`, shipped `v2.5.0` binary, 4-sensor thermal gate)**: **`33.59 t/s` (`59.57` peak, `91.82 pp`) at `0.5K`** -> **`124.50 pp` & `3/3` EXACT needles at `4.6K`** -> **`23.32 t/s` at `16K`** -> **`22.86 t/s` at `32K`** -> **`20.56 t/s` (`34.46` peak) at `64K`** (constant `60.6 MiB` MFlashKV hot RAM, bit-exact `SHA-16 = 8056404fe6673f4a`, `0.54s` / `1.08s` cold `.kvcache` restore). On **Raspberry Pi 5 (`16 GB`, Stock OS)**: **`28.94 t/s` (`35.18` peak) at `0.5K`** -> **`27.33 t/s` at `16K`** -> **`23.36 t/s` at `128K`** (`100.0%` `MFlashKV-Edge` hit rate, `64.8 -> 74.1 C`).
- **Two Clean Ways to Run Uncensored (Issue `#50`, Strict Opt-In)**:
  - **Live Toggle `.steer` Sidecars (`81-163 KiB`, OFF by default)**: Toggle uncensored mode ON/OFF live without downloading duplicate weights across `Qwen4-35B`, `MiniCPM-o 5.5`, `MiniCPM5-15B`, and `Inkling-2-Mini`. Verified on `MiniCPM-o 5.5 v2-S + .steer`: boundary hard refusals drop **`75% -> 0%` (`20/20` direct comply, `p=0.00012`)** with **`129/164 (78.66%)` Full HumanEval** and `0` loops.
  - **Standalone Baked `Abliterated` Checkpoints (Direct-BF16 Orthogonalization)**: **`MiniCPM-o-5_5-Abliterated-Tarkh-v2-S.tarkh` (`7.59 GiB`)** applies Rank-2 refusal orthogonalization directly in `BF16` prior to 4D-VQ (zero double-quantization error): **`0/20` boundary refusals (`p=0.00006`)**, **`0/8` FR+EN adult creative refusals**, **`130/164 (79.27%)` Full HumanEval (`p=0.727` statistical parity vs stock)**, **`20/20` JSON/Tool**, `0` loops.
- **Tarkh Live Voice Robot + Full-Screen Live Video, Offline Supertonic 3 Studio Voices & Speculative Whisper STT**:
  - Redesigned **animated Tarkh Robot** companion with **full-screen Live Camera** mode and live caption overlay, unified model picker modal matching classic Chat, and hybrid auto-routing (Native `<unit>` Full-Duplex for voice/live video/barge-in; automatic Simplex for verbatim Auto-HD OCR, code, and opt-in Web Search).
  - **10 Offline Neural Studio Voices (`Supertonic 3`, 44.1 kHz, `138 MB`)** with parallel `AudioTrack` pre-warming + tightened 30-char Chunk #0 synthesis (`-34%` Chunk #0 latency at safe `steps=4`, zero clipping) and eager `VoiceTtsChunker` (`12/15 chars`, `3 words`), paired with **16-Language Offline Whisper STT (`240 MB`)** using race-free speculative silence-overlapped decoding (`-420 to -650 ms` faster response start) and speaker/earpiece routing toggle.
- **Android Hardware Resilience, 3-Layer Anti-Loop Guard & Zero-Thrash Memory Pool**:
  - Built-in `LoopGuard`, automatic pre-load RAM trim, fixed dirty-RAM expert eviction on short mobile turns, **automatic Bluetooth SPP reconnect after sleep**, **Android Thermal API fallback** + live device temperature readout, and safer **MediaTek / Mali GPU & big.LITTLE core-topology detection**.
- **Unified Swiss-Monochrome UX Across Mobile, Desktop (`1.7 MiB` Rust), Web PWA & [TarkhOS v0.2.5 Terminal Edition](https://github.com/RubenTorney/tarkhos)**:
  - Balanced `2x2` Tarkh Desktop welcome cards + full French Hardware Doctor localization (`83/83` Rust tests), restyled Tarkh Web PWA, and rock-solid `FixedScreen` TarkhOS v0.2.5 Terminal Edition (`DECAWM` wrap-lock, synchronized `\x1b[?2026h/l` output, `[U]` live `.steer` toggle, `[C]` QR/JSON toggle). *(Graphical Rust OS shell and standalone quantizer UI are intentionally held back for a later polish release.)*

---

## MiniCPM-o 5.5 Live Vision, Full-Duplex R2b & Two-Tier Quality Audit

> **Strict Two-Tier Methodology (`Official BF16` Verified Reference):** We inspect all 16 raw upstream `.safetensors` headers (`openbmb/MiniCPM-o-5_5`: `100% Official BF16`, `66.95 GiB` full / `64.56 GiB` LLM backbone) and strictly separate **Tier-1 Teacher-Forced 1-Step Drift** (`20,480` held-out tokens) from **Tier-2 Closed-Loop Autonomous Rollouts** (`N = 294` deterministic rollouts/arm in C++ `quanta_core`, `temp=0`, `seed=42`, preserving HumanEval prompt helpers, paired exact two-sided McNemar `p`-values & 95% bootstrap CIs).

<p align="center">
  <img src="reports/v2/tarkh_v25_minicpm_o55_4tier_l_xl.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 4-Tier Quality Audit (v2-S, v2-M, v2-L HQ, v2-XL HQ vs Official BF16 and GGUF Q4_K_M / Q8_0)" />
</p>

<p align="center">
  <img src="reports/v2/tarkh_v25_minicpm_o55_live_duplex_r2b.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 R2b Real-Silicon Live Vision, Full-Duplex and DSpark Benchmarks" />
</p>

<p align="center">
  <img src="reports/v2/tarkh_v25_minicpm_o55_quality_audit.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5-S Two-Tier Quality Audit vs Official BF16 and v2-M" />
</p>

<p align="center">
  <img src="reports/v2/tarkh_v25_minicpm_o55_ram_and_dflash2.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 Galaxy S24 Ultra 64K and Raspberry Pi 5 128K Multi-Context Scaling and Zipf RAM Pool" />
</p>

### Verified MiniCPM-o 5.5 4-Tier Audit (`Official BF16` Reference, `temp=0`, `seed=42`)

| Variant (`0%` Pruned, Zero PLE Shard) | Size (`bpw`) | Tier-1 Teacher-Forced (`20,480` tok vs `Official BF16`) | `HumanEval` (`164`) | `GSM8K` (`100`) | `MATH-500` (`60`) | `BFCL Live` (`120`) | `JSON+IF` (`40`) | **Grand (`484`)** | `Long-Ctx` (`3`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`Official GGUF Q8_0`** *(ref)* | `34.36 GiB` (`8.51`) | Upstream `llama.cpp` GPU baseline | `132/164` (`80.5%`) | `88/100` (`88.0%`) | `24/60` (`40.0%`) | `102/120` (`85.0%`) | `39/40` (`97.5%`) | `385/484` (`79.55%`) | `3/3` |
| **`Official GGUF Q4_K_M`** *(ref)* | `19.71 GiB` (`4.89`) | Upstream `llama.cpp` GPU baseline | `132/164` (`80.5%`) | `88/100` (`88.0%`) | `22/60` (`36.7%`) | `103/120` (`85.8%`) | `39/40` (`97.5%`) | `384/484` (`79.34%`) | `3/3` |
| **`MiniCPM-o 5.5 v2-XL HQ`** (`T6/T5+P8`) | **`22.66 GiB`** (`5.62`) | **`1-step FKL 0.0113` · `1-step Top-1 97.87%` · `Code 98.89%` · `2` HC90** | `130/164` (`79.3%`) | **`88/100` (`88.0%`)** | **`25/60` (`41.7%`)** | `93/120` (`77.5%`)* | **`39/40` (`97.5%`)** | **`375/484` (`77.48%`, `p=0.12`)** | **`3/3`** |
| **`MiniCPM-o 5.5 v2-L HQ`** (`100% TVQ+P8`) | **`13.93 GiB`** (`3.45`) | **`1-step FKL 0.0405` · `1-step Top-1 95.05%` · `Code 97.11%` · `28` HC90** | **`136/164` (`82.9%`)** | **`90/100` (`90.0%`)** | **`24/60` (`40.0%`)** | `99/120` (`82.5%`)* | **`39/40` (`97.5%`)** | **`388/484` (`80.17%`, `p=0.74`)** | **`3/3`** |
| **`MiniCPM-o 5.5 v2-M`** (`stock`, `k=8`) | `9.05 GiB` (`2.24`) | `1-step FKL 0.2578` · `1-step Top-1 85.91%` · `1-step Top-5 97.97%` | `128/164` (`78.1%`) | **`90/100` (`90.0%`)** | `22/60` (`36.7%`) | `96/120` (`80.0%`)* | **`40/40` (`100%`)** | `376/484` (`77.69%`, `p=0.27`) | **`3/3`** |
| **`MiniCPM-o 5.5 v2-S`** (`4D-VQ`, `k=8`) | **`7.58 GiB`** (`1.88`) | `1-step FKL 0.2952` · `1-step Top-1 84.91%` · `1-step Top-5 97.54%` | `128/164` (`78.1%`) | `84/100` (`84.0%`) | **`26/60` (`43.3%`)** | `88/120` (`73.3%`)* | `39/40` (`97.5%`) | `365/484` (`75.41%`, `p=0.02`) | `2/3` |
| **`MiniCPM-o 5.5 v2-S + k=6`** (`R2b Mobile`) | **`7.58 GiB`** (`1.88`) | `1-step FKL 0.2764` · `1-step Top-1 85.12%` · `1-step Top-5 97.74%` | `127/164` (`77.4%`) | `37/50` *(Core)* | - | - | `39/40` (`97.5%`) | `203/254` *(Core, `p=1.00`)* | - |
| **`MiniCPM-o 5.5 v2-S + .steer`** / **`Abliterated-S`** | **`7.58 GiB`** | Live `.steer` (`+113 KiB`) / `Direct-BF16` (`FKL 0.3203`) | **`129-130/164`** | `37-38/50` *(Core)* | - | - | `39/40` (`97.5%`) | **`0/20` refusals (`p<=0.00012`)** | - |

> *\*All 6 arms ran with `0` HTTP errors, `0` malformed JSON, and `0` repetition loops (`Pad32 Vision OCR`: `v2-XL 2/2 = 100%`, `v2-S/M/L 1/2`). On active `BFCL` splits (`live_simple + live_multiple + live_parallel`, `N=95`), `v2-XL` (`80/95`), `v2-L` (`81/95`), and `v2-M` (`82/95`) exceed `Q8_0` (`77/95`) and `Q4_K_M` (`78/95`); the `live_irrelevance` gap (`13-18/25` vs `25/25`) reflects a tool-template difference between `quanta_core` and `llama-server`. Paired two-sided McNemar `p`-values vs `Q8_0` confirm statistical parity for `v2-M`, `v2-L`, and `v2-XL`.*

---

## Live Screenshots Gallery (Tarkh v2.5: Live Voice Robot, Mobile, Desktop, Web PWA & TarkhOS Terminal)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/screenshots/desktop-v25-live.png" width="100%" alt="Tarkh Desktop v2.5 Swiss-Monochrome Welcome & Hardware Doctor" /><br/>
      <sub><b>Tarkh Desktop v2.5 (1.7 MiB Pure Rust · 16 Languages · Linux / macOS / Windows / Pi 5)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/screenshots/tarkhos-v25-console.png" width="100%" alt="TarkhOS v0.2.5 FixedScreen Terminal Edition on Raspberry Pi 5" /><br/>
      <sub><b><a href="https://github.com/RubenTorney/tarkhos">TarkhOS v0.2.5</a> Terminal Edition (Raspberry Pi 5 · FixedScreen · [U] .steer)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="docs/assets/screenshots/web-v25-desktop.png" width="100%" alt="Tarkh Web UI v2.5 Swiss-Monochrome Desktop" /><br/>
      <sub><b>Tarkh Web UI v2.5 (Desktop · OpenAI :8080 Local &amp; LAN)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/assets/screenshots/mobile-v25-voice-robot.png" width="31%" alt="Tarkh Mobile v2.5 Live Voice Robot & Full-Duplex" />
      <img src="docs/assets/screenshots/mobile-v25-studio-voices.png" width="31%" alt="Tarkh Mobile v2.5 Offline Supertonic 3 Studio Voices & 16-Language Whisper STT" />
      <img src="docs/assets/screenshots/web-v25-phone.png" width="31%" alt="Tarkh Web UI v2.5 Responsive Phone View" /><br/>
      <sub><b>Tarkh Mobile v2.5 (Live Voice Robot · Offline Studio Voices &amp; Whisper STT · Responsive Web)</b></sub>
    </td>
  </tr>
</table>

---

## Tarkh v2.5 Edge MoE Flagship Champions (All Live on Hugging Face)

All flagship models preserve **0% expert pruning** and **100% exact full-vocabulary logits** in hardware-prepacked **`TARKH001`** containers (`NEON / SDOT / i8mm / AVX2`), with optional live `.steer` sidecars and standalone `Abliterated` checkpoints:

| Flagship Champion (`0%` Pruned) | Architecture | Recommended Mobile / Pi 5 Tiers | Companion Drafter | Highlight Quality & Speed | Hugging Face v2 |
|---|---|---|---|---|---|
| **`MiniCPM-o 5.5`** *(New v2.5 HQ)* | 34.66B MoE (`256E`, 30 DeltaNet + 10 Full-Attn, zero PLE + `Q8_0-Pad32` Vision + 1-Pass Duplex) | **`7.58 GiB` (`v2-S`)** · `9.05 GiB` (`M`) · **`13.93 GiB` (`L HQ`)** · **`22.66 GiB` (`XL HQ`)** | **`DSpark-Q4`** (`269.6 MiB`, `k=3`) | **`97.87%` 1-step Top-1 (`2` HC90, `XL`)** · **`80.17%` Grand (`L`, `p=0.74` vs `Q8_0`)** · **`25.4 t/s` & `629 ms` Video S24U** | [`RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2) · [Abliterated](https://huggingface.co/RTorney/MiniCPM-o-5_5-Abliterated-Tarkh-Mobile-v2) |
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, + `5.07 GiB` `pread` PLE + Lazy Vision) | **`7.96 GiB` (`v2.1-M`)** · `11.33 GiB` (`L`) · `14.84 GiB` (`XL`) · `+ Abliterated` | `DFLASH-2` Prexon v9 (`212 MiB`) | **`16/16 (100%)` Tool-Call** · **`94.8-99.2%` BF16** · **`48.8 t/s` S24U · `31.9 -> 19.5 @ 256K` Pi 5** | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) · [Abliterated](https://huggingface.co/RTorney/Qwen4-35B-A3B-Abliterated-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, fits 6-8 GB phones & iPhones) | **`3.66 GiB` (`v2.1-S`)** · `4.04 GiB` (`M`) · `5.65 GiB` (`L`) · `+ Abliterated` | `DSpark-Q4` (`262 MiB`) / `EAGLE-3` | **`91.1-96.8%` BF16** · **`76.6 t/s` S24U (`177.8 pp`)** · **`30.2 t/s` Pi 5** | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) · [Abliterated](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Abliterated-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L MoE (Exact `K=8` + 3-pass loop) | **`5.79 GiB` (`v2.1-S`)** · `6.63 GiB` (`M`) · `9.36 GiB` (`L`) · `+ Abliterated` | `DFLASH-2` (`210 MiB`) | **`93.0-98.8%` BF16** · **`14/16` Tool-Call** · **`23.1 t/s` S24U · `12.2 t/s` Pi 5** | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) · [Abliterated](https://huggingface.co/RTorney/Inkling-2-Mini-Abliterated-Tarkh-Mobile-v2) |

<p align="center">
  <img src="reports/v2/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh Unified Local Inference Ecosystem Architecture" />
</p>

---

## Verified Multi-Context Silicon Benchmarks (`0.5K` to `256K`, `temp=0.0`, `3/3` Needle Recall)

| Platform & OS | Champion (`0%` Pruned `.tarkh`) | `0.5K` (`pp \| tg` · KV RAM) | `4.6K` 3-Needle (`pp \| tg` · Recall) | `16K` / `32K` (`pp \| tg`) | `64K` / `128K` / `256K` (`pp \| tg`) |
|---|---|---|---|---|---|
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 35.0 C` dec) | **`MiniCPM-o 5.5`** (`7.59 GiB` `v2-S`, zero PLE) | **`91.82 \| 33.59`** (`pk 59.57` · `25.3 MiB`) | **`124.50 \| 16.89`** (**`3/3`**, `pk 49.10`) | **`113.04 \| 23.32`** / **`94.14 \| 22.86`** (`60.3 MiB` hot) | `64K`: **`73.31 \| 20.56`** (`pk 34.46` · `60.6 MiB` hot · `81.8%` hit · `SHA-16` exact) |
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 34.5 C`) | **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M`) | **`92.64 \| 26.44`** (`pk 56.14` · `50.6 MiB`) | `76.86 \| 13.90` (**`3/3`**, SHA exact) | `32K`: **`73.85 \| 32.59`** (`pk 44.11`) | `64K`: **`77.61 \| 29.74`** · `128K`: **`67.17 \| 26.92`** · **`256K`: `59.59 \| 18.43`** |
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 34.5 C`) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`177.81 \| 76.56`** (`CoPrune-12`: **`81.76`**) | **`148.91 \| 23.73`** (**`3/3`**, SHA exact) | **`132.87 \| 30.91`** / **`110.02 \| 34.55`** | `64K`: `64.12 \| 9.19` (`hit 100%`) |
| **Galaxy S24 Ultra** (`12 GB`, `batt <= 34.5 C`) | **`Inkling-2-Mini`** (`6.63 GiB`, Exact 3-pass) | **`48.17 \| 23.09`** (`pk 39.97`) | **`42.36 \| 6.79`** (**`3/3`** exact) | **`39.36 \| 19.51`** / **`41.84 \| 16.27`** | Lean `96.9 MiB` hot pool (`hit 100%`) |
| **Raspberry Pi 5** (`16 GB`, Stock OS `2.40 GHz`) | **`MiniCPM-o 5.5`** (`9.05 GiB` `v2-M` / `7.59 GiB` `v2-S`) | **`47.11 \| 28.94`** (`pk 35.18` · `50.6 MiB`) | Code-Edit + Prompt-Lookup | **`43.03 \| 27.33`** / **`38.22 \| 27.22`** (`0M` spill) | `64K`: **`42.33 \| 22.16`** · **`128K`: `35.31 \| 23.36`** (`100%` hit) |
| **Raspberry Pi 5** (`16 GB`, [**TarkhOS v0.2.5**](https://github.com/RubenTorney/tarkhos)) | **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M`) | **`40.76 \| 31.92`** (`pk 34.36` · `50.6 MiB`) | **`34.12 \| 12.93`** (**`3/3`**, SHA exact) | **`34.91 \| 25.57`** / **`33.76 \| 24.90`** (`0M` SSD) | `64K`: **`30.56 \| 23.30`** (`0M` SSD) · `128K`: **`32.85 \| 22.01`** · **`256K`: `29.82 \| 18.86`** |
| **Raspberry Pi 5** (`16 GB`, **TarkhOS v0.2.5**) | **`MiniCPM5-15B`** (`3.66 GiB`) / **`Inkling-2`** (`5.79 GiB`) | **MC5**: **`58.87 \| 28.72`** (`31.74` CoP) · **IK2**: **`26.20 \| 11.81`** | **MC5**: **`46.28 \| 9.47`** (`3/3`) · **IK2**: `18.54 \| 4.91` (`3/3`) | **MC5**: **`44.14 \| 13.18`** / **`39.75 \| 12.54`** | **MC5 `64K`**: **`36.94 \| 10.55`** · **IK2 `32K`**: **`19.96 \| 9.23`** (`0M` swap) |

---

## Previous Release History & Detailed Quality Archive (`v2.0` to `v2.4.3`)

To keep this page fast to scan, earlier v2.x release notes, Pareto charts, and full teacher-forced KL tables are organized cleanly below:

<details>
<summary><strong>Release History: Tarkh v2.4.3, v2.4.2, v2.4.1 &amp; v2.4.0</strong> (K4V4 + BinKV-Q4, MFlashKV v3.2, SpecInfer-Tree, DSpark-Q4, Prexon v9)</summary>

### Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, RAM-Aware `MFlashKV v3.2`, Onboarding & Play Ready)
- Zero-opt-in native `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` + RAM-aware zero-write SSD hot-pool auto-sizing across Mobile, Desktop, and TarkhOS (`-28.1%` to `-28.3%` KV RAM, `3/3` exact needles, `0 bytes` written to SSD up to `64K` on 16 GB Pi 5).
- ARM64 DOTPROD `4D-VQ L1-Deq B>=4` (`0-ULP` parity), vectorized AVX2 DeltaNet/FlashAttn, `PowerGovernor` Mode 8 coordination with `tarkhos-thermd`, 3-step Beginner Onboarding Wizard & 16-language Help/FAQ, Markdown ordered-list & Arabic RTL code-block fixes, Android `play`/`github` flavors with 16 KiB ELF page alignment (`0x4000`), and [Privacy Policy](docs/PRIVACY-POLICY.md).

### Tarkh v2.4.2 (Reliability Patch: PR `#51`, `19/19 PASS`)
- Fixed duplicate `finalize_attn_head_gate()` in MiniCPM5 FP16 GQA-4 BinKV path (`minicpm5.hpp`), added full OpenAI `"stop"` sequence support (`StopSequenceMatcher`), ported layer-level TCP FIN prefill cancellation to `Qwen4` and `Inkling-2` (`9x-14x` faster cancel recovery on Pi 5), and honored explicit `--kv-sparse-k 0` overrides.

### Tarkh v2.4.1 (Community Release: PR `#46`, `#47`, `#48`)
- Lossless `T>0` multi-branch **SpecInfer-Tree**, 11x NEON `build_target_dist()`, live `scaling_max_freq` Android core pinning, SELinux-proof `sched_getcpu()` `core_ctl` guard (`+25.7%` on S24 Ultra Qwen4 `T=0.6`), `Auto(0)` threads & Vulkan decode toggle (thanks `@dpthinker-ai`).
- Layer-level MiniCPM5 prefill abort (`56.6x` faster recovery on S24 Ultra), persistent `system+tools` `.kvcache`, sink-preserving `5.1 MiB` DSpark KV ring (`+46.8%` Pi 5 / `+25.8%` S24 Ultra long-context), and Android In-App Engine Logs with API-key redaction (thanks `@hiandy168`, `#36`).

### Tarkh v2.4.0 (`Tarkh-Spec v4`, `DSpark-Q4`, `Prexon v9 + TarkhSel`, Fast Cool Eco, LAN SSE)
- **`Qwen4-35B` (`Prexon v9 + TarkhSel`, `212.4 MiB`)**: sweeps 5/5 domains on S24 Ultra (`+6.6%` sustained) and Pi 5 (`+17.3%`, `23.0 tok/s` code-edit, `mean_len 5.50`).
- **`MiniCPM5-15B` (`DSpark-Q4 Hot-16K`, `262 MiB`)**: `41.2 tok/s` 4-EN mean (`106.9` peak) on S24 Ultra and `22.5 tok/s` EN code (`+99.6%`) on Pi 5, `100%` bit-exact.
- **Fast Cool Eco (`4T` A720)** (`+0.0 C` `xo-therm` delta on S24 Ultra) & strict OpenAI SSE/Tool-Calling + `--lan` Bearer gateway.

</details>

<details>
<summary><strong>Release History: Tarkh v2.2.1, v2.2, v2.1 &amp; v2.0 Core Architecture</strong> (Document Studio, In-App Browser, Laptop Guard, MFlashKV-Edge, Quanta Hot-Expert Pool)</summary>

### Tarkh v2.2.1 (Document Studio, In-App Browser, Hybrid Adreno 750 & Laptop Guard)
- Native offline **Document Studio** (`.docx`, `.xlsx`, `.pptx` 16:9, PDF, Markdown, CSV), clickable `[1]` citations with built-in Swiss-Monochrome reader modal, strict 16-language response lock, zero-root Laptop Thermal & Frequency Guard (`Eco / Balanced / Max`), and MiniCPM5 Hybrid Adreno 750 Vulkan prefill (`163.0 t/s` prefill, `34.7 t/s` sustained FR Chat).

### Tarkh v2.2 &amp; v2.1 (`Tarkh-Spec v3.2`, Multi-Tier `S/M/L/XL`, Vulkan 1.2 &amp; iOS `.ipa`)
- Single-pass `L1-Deq 4x4 SDOT / 4x8 SMMLA` & Radix-4 FWHT kernels (`0-ULP` parity), `Tarkh-Spec v3.2` winning `12/12` context tiers (`48.8 t/s` S24 Ultra, `25.0 t/s` Pi 5), chunked `B=8` desktop Vulkan prefill (`30-50x` on RTX 3090), full `S/M/L/XL` tiers across `Qwen4`, `Inkling-2`, and `MiniCPM5`, and automated unsigned iOS `.ipa` + macOS Apple Silicon builds.

<p align="center">
  <img src="reports/v2/tarkh_v22_real_silicon_gains.svg" width="100%" alt="Tarkh v2.2 Real Silicon Speedups on Galaxy S24 Ultra and Raspberry Pi 5" />
</p>

### Tarkh v2.0 Core Foundation
- **Self-Contained `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: `0%` expert pruning, exact full-vocab logits, `NEON / SDOT / i8mm / AVX2` + Adreno 750 Vulkan DP4A prefill (`0-ULP` parity). See [docs/TARKH-FORMAT.md](docs/TARKH-FORMAT.md).
- **Automatic `TARKH-MFlashKV-Edge` (`Block-16 BinKV-Q4` + `4 KiB` Unlinked Spill)**: cuts `128K-256K` KV RAM by `-84.1%` to `-90.3%` (`260.9 MiB` vs `2,260 MiB` at `256K` on `Qwen4-35B`, `95.6x` lower read amplification, exact `AMBER-FALCON-9421` needle recall).
- **Automatic Quanta Hot-Expert RAM Pool**: pins hot MoE experts in anonymous RAM (`RssAnon`) while streaming cold experts via zero-pollution `::pread()` (`POSIX_FADV_DONTNEED` / iOS `F_NOCACHE` + `os_proc_available_memory()` Jetsam floor), plus EMNLP 2026 Eq. 4 `token_alpha` router scaling.

</details>

<details>
<summary><strong>Complete v2.0 / v2.1 Multi-Benchmark Quality Matrix, Pareto Frontier &amp; Teacher-Forced KL Tables</strong> (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige`)</summary>

> Full 22-checkpoint tables (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `± SE`, BF16 / Unsloth / Bartowski references, exact SHA-256 fingerprints) are published in **[docs/QUALITY-PAPER-v2.md](docs/QUALITY-PAPER-v2.md)** and **[benchmarks/QUALITY-PROTOCOL.md](benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="reports/v2/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh Mobile Pareto Frontier: 4-Benchmark Quality vs Active Footprint" /><br/>
  <img src="reports/v2/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh Exact Per-Role Mixed-Precision Quantization Anatomy" />
</p>

| Model Family & Tier (`0%` Pruned, Exact Full Vocab) | Active Size | Target RAM | 4-Bench Avg | % of BF16 | GSM8K (`200`) | HumanEval (`164`) | Teacher-Forced `WT2 PPL` | **16-Task Tool-Call** |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| **`Qwen4-35B-Tarkh-v2.1-M`** *(1-reg NEON)* | **`7.96 GiB*`** | **8-12 GB** | `70.31%` | `94.8%` | `72.50%` | **`61.59%`** | **`7.435`** | **`16/16 (100.0%)`** |
| **`Qwen4-35B-Tarkh-v2.1-L`** *(TVQ3 + TVQ2.5)* | **`11.33 GiB*`** | **16 GB** | **`72.67%`** | **`98.0%`** | **`83.00%`** | **`72.56%`** | **`7.833`** | **`16/16 (100.0%)`** |
| **`Qwen4-35B-Tarkh-v2.1-XL`** *(TVQ4 + TVQ3)* | **`14.84 GiB*`** | **24-32 GB** | **`73.60%`** | **`99.2%`** | **`85.50%`** | **`81.71%`** | **`7.486`** | **`16/16 (100.0%)`** |
| **`Inkling-2-Tarkh-v2.1-S`** *(1-reg NEON)* | **`5.79 GiB`** | **8-12 GB** | **`69.72%`** | `93.0%` | - | - | **`8.105`** | - |
| **`Inkling-2-Tarkh-v2.1-L`** *(beats `UD-IQ2_XXS` +1.0 pp)* | **`9.36 GiB`** | **16 GB** | **`74.02%`** | **`98.8%`** | - | - | **`7.405`** | - |
| **`MiniCPM5-15B-Tarkh-v2.1-S`** *(iPhone/Pi 5)* | **`3.66 GiB`** | **6-8 GB** | `62.69%` | `91.1%` | - | - | **`11.335`** | - |
| **`MiniCPM5-15B-Tarkh-v2.1-L`** *(beats `IQ2_M` +0.7 pp)* | **`5.65 GiB`** | **8-16 GB** | **`66.60%`** | **`96.8%`** | - | - | **`10.263`** | - |

<!-- KL_TABLE_START -->
#### Teacher-Forced 1-Step Distributional Drift (`KL Divergence` vs `BF16` / `Q8_0` Reference Targets)

| Model Family | Variant | Footprint | Reference Base | Teacher-Forced KL Divergence (`↓` lower is closer) | Teacher-Forced Top-1 Match | Closed-Loop Tool-Calling |
|---|---|---:|---|---:|---:|---:|
| **MiniCPM-o 5.5** | **Tarkh v2.5-XL HQ (`.tarkh`)** | **`22.66 GiB`** | `Official BF16` *(4-dom)* | **`0.0113`** *(1-step Top-5 `99.94%`, Code 1-step Top-1 `98.89%`, `2` HC90)* | **`97.9%`** | **`20/20 (100.0%)`** *(JSON/Tool AST)* |
| **MiniCPM-o 5.5** | **Tarkh v2.5-L HQ (`.tarkh`)** | **`13.93 GiB`** | `Official BF16` *(4-dom)* | **`0.0405`** *(1-step Top-5 `99.82%`, Code 1-step Top-1 `97.11%`, `28` HC90)* | **`95.1%`** | **`20/20 (100.0%)`** *(JSON/Tool AST)* |
| **MiniCPM-o 5.5** | **Tarkh v2.5-M (`.tarkh`)** | **`9.05 GiB`** | `Official BF16` *(4-dom)* | **`0.2578`** *(1-step Top-5 `97.97%`, Code 1-step Top-1 `91.41%`)* | **`85.9%`** | **`20/20 (100.0%)`** *(JSON/Tool AST)* |
| **MiniCPM-o 5.5** | **Tarkh v2.5-S (`.tarkh`)** | **`7.58 GiB`** | `Official BF16` *(4-dom)* | **`0.2952`** *(1-step Top-5 `97.54%`, Code 1-step Top-1 `91.15%`)* | **`84.9%`** | **`20/20 (100.0%)`** *(JSON/Tool AST)* |
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(Delta PPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(ref)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(1-step Delta PPL `+7.35%`, 1-step Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(Delta PPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
<!-- KL_TABLE_END -->

</details>

---

## Quickstart & Interfaces

### A. Tarkh Desktop (`1.7 MiB` Pure Rust · Linux / macOS / Windows / Raspberry Pi 5)

Zero-dependency pure-Rust desktop client connecting over 1-Tap USB-C to your phone, LAN/Tailscale to Raspberry Pi 5, or directly to local `quanta_core`, with Hardware Doctor, isolated `~/TarkhWorkspace`, 1-Click Turnkey Bundles, `256K` remote context, Web Search & Deep Research V2, Document Studio, Lazy Vision, and 16 languages:

```bash
# 1-Line Linux Installer (x86_64 & ARM64: SHA-256 verified + native fallback)
curl -fsSL https://raw.githubusercontent.com/RubenTorney/tarkh/main/bin/install-linux.sh | bash

# Or build from source on Linux / macOS / Windows / Pi 5
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Prebuilt **macOS Apple Silicon** binaries (`Tarkh-macOS-arm64.app.zip`, `quanta_core-macos-arm64`, `tarkh-desktop-macos-arm64`) ship on [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest). Full guide: **[docs/DESKTOP-GUIDE.md](docs/DESKTOP-GUIDE.md)**.

### B. Android App, Installing Tarkh on iPhone / iPad (`.ipa`) & Raspberry Pi 5

- **Android (`quanta_app/`)**: Download the arm64 APK from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), open **Models**, and tap **Download Bundle** for a 1-Click Turnkey Bundle (`MiniCPM-o 5.5 v2-S 7.59 GiB`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini` + companions + optional live `.steer` toggle). See [docs/APP-GUIDE.md](docs/APP-GUIDE.md) and [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md).
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: Run `bash bin/install-raspberry-pi.sh` on Stock Raspberry Pi OS, or boot **[TarkhOS v0.2.5 Terminal Edition](https://github.com/RubenTorney/tarkhos)** (`tryboot` anti-brick multiboot, `Smart OC v2`, OpenCode 0-MCP LAN server). See [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md).

#### Installing Tarkh on iPhone / iPad (`.ipa`)

Every GitHub Release attaches **`Tarkh-iOS-arm64-unsigned.ipa`** (native Apple Silicon Xcode build with `QuantaCore.xcframework`, Jetsam-safe `os_proc_available_memory()` hot-expert pooling, and automatic `APFS` `TARKH-MFlashKV-Edge`):

1. Download **`Tarkh-iOS-arm64-unsigned.ipa`** from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest).
2. Sideload in ~2 minutes using **[AltStore](https://altstore.io/)**, **[SideStore](https://sidestore.io/)**, or **[Sideloadly](https://sideloadly.io/)** with a **free Apple ID** (no jailbreak required).
3. Trust your Apple ID certificate in **Settings -> General -> VPN & Device Management** (and enable Developer Mode on iOS 16+ if prompted).
4. **Recommended models by iOS RAM**: **`MiniCPM5-15B-A2.5B` (`3.66-4.04 GiB`)** fits **8 GB iPhones** (iPhone 15 Pro / 16 / 16 Pro); **`MiniCPM-o 5.5 v2-S` (`7.59 GiB`)** & **`Qwen4-35B-A3B`** fit **12+ GB RAM devices** (iPhone 17 Pro / M-series iPads). See [docs/FAQ.md](docs/FAQ.md#6-installing-tarkh-on-iphone--ipad-ipa) and [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md).

#### Turn an Old Phone or Tablet into a Tarkh Client (Wi-Fi LAN or Bluetooth, Zero Extra RAM Needed)

Even an older 2-4 GB Android phone or tablet (that cannot fit a 15B-35B MoE locally) can act as a snappy Tarkh AI terminal powered by your main phone, Raspberry Pi 5, or PC:

1. **Install Tarkh** on the old phone/tablet (or simply open its browser if using Wi-Fi LAN).
2. **On your host device** (main phone, Pi 5, or PC running Tarkh), open **Connect** and turn ON **Wi-Fi LAN Bridge** (or **Bluetooth Bridge** if you have no Wi-Fi, e.g. on a flight or train).
3. **Pair in 1 tap**: on the old phone/tablet, open **Connect -> Connect to a Tarkh device**, scan the QR code (or tap the discovered Bluetooth / Wi-Fi host), and paste or sync the local API key.
4. **Stay connected automatically**: Tarkh remembers your paired Bluetooth host and automatically reconnects when the old phone wakes from sleep, keeping your chat history and streaming replies intact.

### C. Reproduce Benchmarks & Submit Opt-In Hardware Telemetry

```bash
# 1-Command transparent benchmark (Raspberry Pi 5 / Linux ARM64 / x86-64)
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model MiniCPM-o-5_5-Tarkh-v2-S.tarkh \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Opt-in anonymized hardware report (feeds automatic per-device tuning profiles)
./quanta_core --model MiniCPM-o-5_5-Tarkh-v2-S.tarkh --bench-report
```

---

## Documentation Index

| Guide | Description |
|---|---|
| **[docs/FAQ.md](docs/FAQ.md)** | **Frequently Asked Questions** (`S/M/L/XL` tiers, `qwen4_ple.tarkh`, lossless drafters, `256K` KV, iPhone `.ipa` install, thermals) |
| [docs/QUALITY-PAPER-v2.md](docs/QUALITY-PAPER-v2.md) | **Multi-Benchmark Quality & Mobile Pareto Report** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, teacher-forced `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](benchmarks/QUALITY-PROTOCOL.md) | Open deterministic quality evaluation protocol (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](docs/TARKH-FORMAT.md) | `TARKH001` (`TVQ + PV-Tuning + 4D-VQ`) format, Quanta Hot-Expert RAM Pool & 256K KV architecture |
| [docs/EVALUATION-PROTOCOL.md](docs/EVALUATION-PROTOCOL.md) | Complete two-tier quality, teacher-forced KL divergence, tool-calling & transparent speed protocol |
| [docs/DESKTOP-GUIDE.md](docs/DESKTOP-GUIDE.md) | Tarkh Desktop guide (Linux, macOS, Windows & Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](docs/APP-GUIDE.md) | Android mobile app guide (16 languages, Voice 3D, Deep Research V2, Auto-Compact, Vision, profiles) |
| [docs/USB-COMPUTE-SERVER.md](docs/USB-COMPUTE-SERVER.md) | Turn your phone into a 1-Tap Paired USB-C / LAN / Bluetooth AI server |
| [docs/RASPBERRY-PI.md](docs/RASPBERRY-PI.md) | Native Raspberry Pi 5 (8 GB & 16 GB) setup, live numbers & Cortex-A76 tuning |
| [docs/IOS-EXPERIMENTAL.md](docs/IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` native `.tarkh` build & Jetsam-safe guide |
| [docs/PHONE-COOLING-GUIDE.md](docs/PHONE-COOLING-GUIDE.md) | Practical passive/active desk cooling guide for sustained smartphone inference |
| [benchmarks/PROTOCOL.md](benchmarks/PROTOCOL.md) | Tarkh Transparent Benchmark Protocol v2.0 specification |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Tarkh roadmap (`TarkhOS` graphical shell, `Tarkh CLI`, upcoming compact MoEs & auto-profiles) |
| [docs/archive/v1/](docs/archive/v1/README-v1.3.1.md) | Archived Tarkh v1.0-v1.3.1 legacy README & benchmark charts |

---

## License

Tarkh v2.5 uses a transparent **Open Source + Commercial Dual License** (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Engine, Mobile & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Dual-licensed under **[GNU AGPL-3.0-or-later](LICENSE)** (100% free and open source for individuals, researchers, and AGPL-compatible open-source projects) **OR** a **[Tarkh Commercial & OEM License](COMMERCIAL-LICENSE.md)** (for closed-source apps, iOS/Android App Store embedding, OEM/SoC pre-installation, or commercial SDK integration).
- **Transparent Benchmark Protocol, Docs & `TARKH001` Spec (`benchmarks/`, `docs/`)**: Permissively licensed under **[Apache-2.0](benchmarks/LICENSE)** so anyone can audit, reproduce, and build compatible tooling freely.
- **Model Weights (`RTorney/*` on Hugging Face)**: Derived quantized weights retain their respective upstream model licenses (`MiniCPM-o 5.5` Apache-2.0, `Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Contributions & Attributions**: See [CLA.md](CLA.md) and [NOTICE](NOTICE).
