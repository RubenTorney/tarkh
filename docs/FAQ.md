# Tarkh FAQ — Quantization Tiers, Speculative Drafters, 256K Context, iOS `.ipa` & Thermals

> **Author:** [Ruben Torney](https://rubentorney.com) · **Applies to:** Tarkh v2.1 (`quanta_core`, Tarkh Mobile, Tarkh Desktop) · **License:** Apache-2.0

This FAQ answers the most common technical and practical questions from the community with full transparency and verifiable numbers.

---

## 1. How are Tarkh models quantized, and what do the `S / M / L / XL` tiers mean?

Every Tarkh `.tarkh` (`TARKH001`) model uses **0% expert pruning** and **100% exact full-vocabulary logits** — all **256 experts** in `Qwen4-35B-A3B` and all **160 experts** in `MiniCPM5-15B-A2.5B` stay completely intact.

Instead of applying one flat bit-width to the entire network, Tarkh allocates mixed vector-quantized precision (`TVQ1.5`, `TVQ2`, `TVQ2.5`, `TVQ3`, `TVQ4`) explicitly by tensor sensitivity and routing frequency:

- **Sensitive backbone tensors** (attention projections, shared experts, first/last boundary layers `L0`/`L_last`, and `lm_head`): kept at higher precision (`TVQ2.5`, `TVQ3`, or `TVQ4`), while RMSNorms and MoE routers remain exact `BF16`/`FP32` and token embeddings use `INT8`.
- **Frequently routed ("hot") MoE experts**: kept at higher precision (`TVQ2`, `TVQ3`, or `TVQ4` depending on tier).
- **Rarely routed ("cold") MoE experts**: compressed more tightly (`TVQ1.5`, `TVQ2`, `TVQ2.5`, or `TVQ3` depending on tier) while keeping every expert addressable and intact.

### Choosing the Right RAM Tier (`S / M / L / XL`)

| Tier | Target Device RAM | Typical Precision Layout (Sensitive / Hot Experts / Cold Experts) | Recommended Flagship Fit |
|---|---|---|---|
| **`S`** *(Compact)* | **6–8 GB RAM** (8 GB Android phones, iPhone 15/16 Pro, 8 GB Pi 5) | `TVQ2.5–3` / `TVQ2` / `TVQ1.5` *(or `MiniCPM5-15B` at `4.04 GiB`)* | `MiniCPM5-15B-A2.5B` (`4.04 GiB`, fits 100% in RAM on 8 GB devices) |
| **`M`** *(Mobile Flagship)* | **12 GB RAM** (Galaxy S24/S25/S26 Ultra, Pixel 9/10 Pro, 12 GB+ iPads) | `TVQ2.5–3` / `TVQ2` / `TVQ2` *(or `TVQ1.5` cold)* | `Qwen4-35B-A3B` (`8.79 GiB` active + `pread` PLE), `Inkling-2-Mini` (`6.63 GiB`) |
| **`L`** *(High Precision)* | **16 GB RAM** (16 GB phones, Raspberry Pi 5 16 GB, 16 GB laptops / Macs) | `TVQ3` dense & boundary + Top-64 hot / `TVQ2.5` cold (`Qwen4 v2.1-L`: `11.33 GiB`) | `Qwen4-35B-A3B v2.1-L` (`72.67%` 4-Bench, `83.00%` GSM8K, `72.56%` HumanEval, `16/16` TC) |
| **`XL`** *(Near-BF16)* | **24–32+ GB RAM** (24–32 GB workstations, MacBooks, high-RAM mini-PCs) | `TVQ4` dense & boundary + Top-128 hot / `TVQ3` cold (`Qwen4 v2.1-XL`: `14.84 GiB`) | `Qwen4-35B-A3B v2.1-XL` (`73.60%` 4-Bench = `99.2%` BF16, `85.50%` GSM8K, `81.71%` HumanEval, `16/16` TC) |

Full per-layer breakdowns are stored directly inside every `.tarkh` file header and documented in [docs/TARKH-FORMAT.md](TARKH-FORMAT.md).

### Hugging Face Rollout Status (Consolidated `RTorney/*-Tarkh-Mobile-v2` Repos)

All `v2.1` tiers are published inside the **consolidated `RTorney/*-Tarkh-Mobile-v2` repositories** and automatically discovered by Tarkh's **Ed25519 Signed Dynamic Catalog**:

- **[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)**: `Qwen4-35B-A3B-Tarkh-v2-M.tarkh` (`7.96 GiB`, 12 GB mobile & Pi 5 flagship), `Qwen4-35B-A3B-Tarkh-v2.tarkh` (`8.79 GiB`), `Qwen4-35B-A3B-Tarkh-v2-L.tarkh` (`11.33 GiB`, 16 GB, `98.0%` BF16), `Qwen4-35B-A3B-Tarkh-v2-XL.tarkh` (`14.84 GiB`, 24 GB, `99.2%` BF16), plus `qwen4_ple.tarkh`, `qwen4-35b-dflash2-tarkh-v2.5.pack` (default lossless on-policy drafter), and optional `qwen4-35b-dflash2-tarkh-v2.5-ms16.pack` (high-peak `MS-16`).
- **[`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)**: `MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh` (`3.66 GiB`, 6–8 GB phones & Pi 5) and `MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh` (`5.65 GiB`, 12–16 GB, `96.8%` BF16, `36.3 t/s` S24U).
- **[`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)**: `Inkling-2-Mini-Tarkh-v2-S.tarkh` (`5.79 GiB`, 8–12 GB) and `Inkling-2-Mini-Tarkh-v2-L.tarkh` (`9.36 GiB`, 16 GB, `98.75%` BF16).

---

## 2. Why is `qwen4_ple.tarkh` (`5.07 GiB`) a separate file?

`Qwen4-35B-A3B` includes large **Per-Layer Embedding (PLE)** lookup tables (`~5.07 GiB` compressed). In standard GGUF checkpoints, those tables sit inside the single model file and push total active memory requirements above `21 GiB`, making the model impossible to run on 12 GB or 16 GB consumer devices.

Because each generated token only looks up a single row per layer from the PLE table, Tarkh splits `qwen4_ple.tarkh` into a dedicated sidecar file and reads only the exact rows needed on demand via parallel `::pread()` backed by a compact **`8.1 MiB` RAM cache** — saving **`~5.06 GiB` of active RAM** with zero accuracy loss. All `Qwen4-35B` tiers (`M`, `L`, `XL`) share the exact same `qwen4_ple.tarkh` file, so you only download it once.

> **Important (`qwen4_ple.tarkh` is mandatory):** Never download only a `Qwen4-35B-A3B-Tarkh-v2*.tarkh` file manually without `qwen4_ple.tarkh` — without its Per-Layer Embeddings, Qwen4 cannot generate coherent text. When you tap **Download** in **Tarkh → Models → Catalog**, Tarkh downloads **every required file together in 1 click** (base `.tarkh` + `qwen4_ple.tarkh` + `DFLASH-2 v2.1` drafter + Vision `mmproj`). If you side-loaded only the base `.tarkh` file, Tarkh blocks loading with a clear alert and a **1-click `Download missing files` button** that fetches **only** the missing companion files without ever overwriting or re-downloading existing files.

---

## 3. What are the `.pack` drafter files (`DFlash-2`, `EAGLE-3`, `MTP`, `SAM`), and does speculative decoding hurt output quality?

Speculative decoding aims to preserve the target model's output. The drafter proposes several tokens and the target model checks them together. In greedy decoding, each matching token is accepted. At the first mismatch, the target supplies the next token and the remaining proposals are discarded.

The verification and single-token paths need to agree numerically. For Inkling-2-Mini, dense GQA-3× verification batches ending before a context length of 512 now use the single-token attention cutoff and relative-bias accumulation order. This change does not cover split-K, sparse attention or MFlashKV. Run `test_inkling2_tarkh --verify-only` to compare hidden states on a small synthetic checkpoint, including after rollback.

Batching can reduce repeated reads of MoE weights. Speed depends on how many proposals are accepted and the cost of verification. Tarkh automatically discovers matching `.pack` files next to the model. Use `--no-spec` with the same prompt and greedy settings to compare output and speed.

### Quick Comparison of Tarkh Speculative Drafters

| Drafter | Footprint | How It Works | Best For |
|---|---|---|---|
| **`DFlash-2` (`.pack`)** | `144–260 MiB` | Parallel block-diffusion drafter predicting 4–5 tokens in one forward pass | `Qwen4-35B-A3B`, `Inkling-2-Mini` (general prose, code, JSON, math) |
| **`EAGLE-3` (`.pack`)** | `29 MiB` | Lightweight autoregressive tree drafter (`Tree-5`) reusing target hidden taps | `MiniCPM5-15B-A2.5B` (ultra-small footprint, high acceptance) |
| **`MTP` (`.gguf`)** | Native head | Multi-Token Prediction head shipped with compatible upstream checkpoints | Native fallback when no `.pack` drafter is present |
| **`SAM` / Prompt-Lookup** | **`0 MiB`** *(built-in)* | Exact Suffix Automaton matching recurring spans in the prompt & conversation | Zero-overhead boost on code edits, refactoring, structured JSON, RAG |

---

## 4. How does `128K–256K` context fit in 12 GB RAM without OOM?

Long contexts normally blow up memory because KV caches scale linearly with sequence length (exceeding `1.1–2.3 GiB` on `Qwen4-35B` and `3.2 GiB` on `MiniCPM5-15B` at `256K`, on top of model weights).

Tarkh solves this automatically (zero CLI flags required) using **`TARKH-MFlashKV-Edge v2`** paired with **`BinKV-Q4`**:

- **Block-16, `4 KiB`-Aligned Cold Spill**: Older KV history is organized into 16-token, `4 KiB`-aligned blocks spilled to an unlinked temporary file on native flash storage (`f2fs` on Android, `APFS` on iOS/macOS, NVMe/SSD on Linux/Desktop), automatically cleaned up by the OS on exit.
- **Exact-LRU Hot RAM Pool**: The most active KV blocks stay hot in RAM so common attention lookups hit memory directly without disk reads.
- **`BinKV-Q4` Compact Prescoring**: Uses compact rotated keys to score distant blocks before fetching only the exact needed blocks, cutting disk read amplification by **`95.6×`** (`1,559.23 → 16.30 MiB` on our `6,146`-token Needle-in-a-Haystack test).
- **Verified Exactness & Savings**: Verified to **`0-ULP` parity** across all four models. On `Qwen4-35B`, KV RAM drops from `1,130 MiB` to **`170.5 MiB` at `128K` (`-85.0%`)** and from `2,260 MiB` to **`260.9 MiB` at `256K` (`-88.5%`, saving `-2.0 GiB` of RAM)** — enabling **`30.0 tok/s` at `128K`** and **`20.8 tok/s` at `256K`** on a 12 GB Galaxy S24 Ultra.

---

## 5. Why `.tarkh` instead of GGUF, and how can I verify the quality benchmarks myself?

Tarkh still supports standard `.gguf` files out of the box, but **`.tarkh` (`TARKH001`)** was engineered specifically for **memory-bandwidth-bound mobile CPUs and Vulkan GPUs**:

- **Register-Native Lookup Codes**: `TARKH001` stores vector-quantized weights (`TVQ1.5 / TVQ2 / TVQ2.5 / TVQ3 / TVQ4`) in prepacked layouts that map directly onto single-instruction hardware table lookups — ARM64 NEON `vqtbl1q_s8` + `i8mm SMMLA`, x86-64 `AVX2` / `AVX-VNNI` / `AVX-512-VNNI`, and Vulkan 1.2 `OpSDot` DP4A — eliminating scalar dequantization overhead.
- **Self-Contained Metadata**: One file embeds config, tokenizer, exact per-tensor precision metadata, and Zipf-ordered MoE experts for instant demand paging on 8–16 GB devices.

### Verify Every Benchmark Independently

Every published quality score (`MMLU`, `ARC-Challenge`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, WikiText-2 PPL/KLD, and 16-Task Tool-Calling) uses our open, Apache-2.0 evaluation suite and a single frozen deterministic question pack (`seed=42`, `sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229`):

```bash
# 1. Regenerate the exact frozen pack and verify its SHA-256
python3 benchmarks/run_quality_eval_v2.py build-pack --out tarkh_quality_pack_v2.json

# 2. Evaluate your local Tarkh server (or compare directly against any llama-server GGUF)
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8080 --name Qwen4-35B-Tarkh \
  --pack tarkh_quality_pack_v2.json --tasks gsm8k,humaneval --workers 1 --out eval_out.json
```

See the full multi-benchmark report in **[docs/QUALITY-PAPER-v2.md](QUALITY-PAPER-v2.md)** and protocol spec in **[benchmarks/QUALITY-PROTOCOL.md](../benchmarks/QUALITY-PROTOCOL.md)**.

---

## 6. Installing Tarkh on iPhone / iPad (`.ipa`)

Tarkh builds a native **Apple Silicon & iOS** unsigned app package (**`Tarkh-iOS-arm64-unsigned.ipa`**) directly from GitHub Actions (`macos-15`) and attaches it straight to every GitHub Release — no jailbreak and no paid Apple Developer account required.

### 2-Minute Sideload Guide (Free Apple ID)

1. Download **`Tarkh-iOS-arm64-unsigned.ipa`** from the latest [GitHub Release](https://github.com/RubenTorney/tarkh/releases/latest).
2. Install it onto your iPhone or iPad using any standard sideloading tool:
   - **[AltStore](https://altstore.io/)** or **[SideStore](https://sidestore.io/)**: Open the `.ipa` on your device / AltServer and sign in with your free Apple ID.
   - **[Sideloadly](https://sideloadly.io/)** (Windows / macOS): Plug your iPhone/iPad in via USB, drag `Tarkh-iOS-arm64-unsigned.ipa` into Sideloadly, enter your Apple ID, and click **Start**.
3. On your iPhone/iPad, open **Settings → General → VPN & Device Management**, tap your Apple ID certificate, and tap **Trust**. (On iOS 16+, also enable **Settings → Privacy & Security → Developer Mode** if prompted.)
4. Launch **Tarkh** and download a model bundle in the **Models** tab.

### iPhone / iPad RAM & Entitlement Guidance

- **8 GB iPhones (iPhone 15 Pro, iPhone 16 / 16 Pro)**: Best paired with **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** or **`Nanbeige4.3-3B` (`1.65 GiB`)**. Tarkh uses `os_proc_available_memory()` to stay safely under iOS Jetsam limits.
- **12+ GB RAM Devices (iPhone 17 Pro / Pro Max, M-series iPads)**: Capable of running **`Qwen4-35B-A3B`** with Tarkh's automatic Quanta Hot-Expert RAM Pool and `APFS` `TARKH-MFlashKV-Edge v2` spill.
- **Note on Free Apple ID vs. Paid Apple Developer Signing**: Tarkh's `Runner.entitlements` declares `com.apple.developer.kernel.increased-memory-limit` and `com.apple.developer.kernel.extended-virtual-addressing` for maximum memory headroom. Free Apple ID sideloading tools automatically re-sign the `.ipa` without paid-only entitlements, so iOS applies its standard Jetsam memory budget (~4–5 GB on 8 GB iPhones — plenty for `MiniCPM5-15B`). If you sign with a paid Apple Developer profile (or build locally via Xcode using `bin/build-ios-experimental.sh`), iOS grants the expanded memory ceiling for larger 35B working sets. See [docs/IOS-EXPERIMENTAL.md](IOS-EXPERIMENTAL.md) for Xcode build details.

---

## 7. Thermals, Sustained Speed & Helping Optimize Tarkh for Your Device

### Why Do Phones & Thin Laptops Slow Down During Long Sessions?

- **Smartphones (Android / iOS)**: Modern mobile SoCs (Snapdragon 8 Gen 3 / 8 Elite, Apple A-series) burst at full clock speed for short turns, then their thermal governors (such as Samsung SSRM) reduce prime-core frequencies once internal chassis/board sensors (`xo-therm` / skin temperature) warm up — even before battery temperature looks high. For long coding or research sessions on a desk, a simple passive aluminum stand or low-cost phone cooler keeps clocks completely flat; see [docs/PHONE-COOLING-GUIDE.md](PHONE-COOLING-GUIDE.md).
- **Thin Laptops (`15W–28W` PL1)**: Ultrabooks boost briefly (`PL2`) before settling to sustained `PL1` power limits (where x86 CPUs normally run `70–88 °C` safely below `TJmax = 100 °C`).

### Power Profiles & 1-Click Auto-Tune

Tarkh keeps runtime controls simple — no flag clutter:
- **`Eco`**: Lower thread count & duty cycle for cool, quiet, battery-friendly sessions.
- **`Sweet-Spot` (Balanced)**: Optimal tok/s-per-Watt operating point avoiding thermal cliffs.
- **`Max`**: Full peak throughput when plugged in or actively cooled.
- **`Hardware Doctor` (`./quanta_core --doctor` & Tarkh Desktop Onboarding)**: Runs a 2-second hardware audit measuring physical cores (deduplicating x86 SMT siblings), real RAM bandwidth (`GB/s`), free RAM, and Vulkan GPU availability, then automatically recommends **Pure CPU vs. Hybrid Vulkan** compute mode, optimal thread count, power profile, and the exact **Tarkh v2.1 model tier** (`Compact / S / M / L / XL`) — especially helpful for CPU-only laptops and 4 GB tiny-VRAM GPUs.

### Help Tune Tarkh for Your Hardware

Want Tarkh to ship out-of-the-box tuned profiles for your phone, laptop, mini-PC, or SBC? Submit a 1-click anonymized hardware benchmark report (exact SoC/GPU/ISA, frequencies, thermals, KV profile, and `pp`/`tg` timings — **zero prompts, zero personal data**):

```bash
./quanta_core --model <model.tarkh> --bench-report
```

Or click **Share Benchmark (GitHub)** directly inside **Tarkh Mobile** or **Tarkh Desktop** to open a pre-filled [Hardware Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).

---

## 8. Connecting Web UI, Pi, OpenCode, Claude Code or Cline Over USB-C (QR & 1-Click Pairing)

You do **not** need to hand-edit JSON files or copy-paste Bearer tokens manually:

1. **Zero-Copy-Paste Web UI (`http://127.0.0.1:8080/`)**: After `adb forward tcp:8080 tcp:8080`, open `http://127.0.0.1:8080/` in any browser — it automatically displays a **6-digit code** AND a **scannable QR code**. Either tap **Allow** on your phone banner or tap **Connect PC (USB-C) → Scan PC QR** in Tarkh to pair instantly.
2. **Pi Coding Agent *(Fastest on Phone)* & OpenCode in 1 Command**:
   ```bash
   # Fastest ultra-light coding CLI (lean SYSTEM.md + persistent 512-tok .kvcache -> <1s warm starts):
   python3 bin/tarkh-bridge.py --usb --pair-pi

   # Or OpenCode:
   python3 bin/tarkh-bridge.py --usb --pair-opencode
   ```
3. Verify the **6-digit code** (or scan the terminal **QR code** via **Connect PC → Scan PC QR**) and tap **Allow** — Tarkh issues a dedicated revocable per-PC Bearer token and writes `~/.pi/agent/` or `~/.config/opencode/opencode.json` (`chmod 600`) automatically.
4. Tap **OLED screen lock (full speed)** in Tarkh's **Connect PC (USB-C)** panel for a pure `#000000` black touch-locked shield (`~0.1 W` OLED power while keeping Android in `cpuset:/top-app` with full big-core & UFS speeds). Stopping the server always requires explicit confirmation.

See the complete visual step-by-step guide in **[docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md)**.

---

*Authored by **Ruben Torney** ([rubentorney.com](https://rubentorney.com)).*
