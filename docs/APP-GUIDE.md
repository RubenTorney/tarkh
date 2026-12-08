# Tarkh Mobile App Guide — Installation, Setup & Daily Use (`v1.3.0`)

**Tarkh** is a 100% private, offline-first Android workspace app (`quanta_app/`) powered by our zero-dependency C++20 ARM64 inference engine (`quanta_core`, `2.2 MB`). It runs three native MoE model families — **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, and **`Inkling-2-Mini`** — completely on-device with zero cloud accounts, zero telemetry, and zero API keys.

---

## 1. System Requirements & Hardware Dispatch

| Tier | Recommended RAM | Best `v1.3.0` Models | Measured Speed (Galaxy S24 Ultra, `--vk-lock`) |
|---|---:|---|---:|
| **6–8 GB Phones** *(e.g. Galaxy S20 FE, mid-range)* | 6–8 GB | `Inkling-2-Mini v3-Turbo` (`3.17 GiB`) or `v3-Mobile` (`3.27 GiB`) | `12–28.5 tok/s` (`19.3 tok/s` @ `128K`) |
| **12 GB Flagships** *(e.g. Galaxy S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% pruned, `-31%` KLD), **`Qwen4-35B 96E`** (`4.54 GiB` Vulkan-locked) + **`Dec-7 MTP` (`464 MiB`)**, or **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% pruned, `6.06 GiB` Vulkan-locked!) | **`26–28.2 tok/s`** (`MiniCPM5`), **`15.9–20.9 tok/s`** (`Qwen4-96E + MTP`), **`10.6–10.9 tok/s`** (`Qwen4-256E-Unpruned`) |
| **16 GB+ Phones / Tablets / Pi 5 (16 GB) / Macs** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% pruned) + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% pruned `128E`) | `15–30+ tok/s` |

- **Vulkan KGSL Non-Swappable UMA RAM Lock (`--vk-lock`, NEW in `v1.3.0`)**: On unrooted Android devices (`Snapdragon Adreno / Mali`), Tarkh allocates its hot model slab (`4.5–6.1 GiB`) via `VK_MEMORY_PROPERTY_DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` GPU-driver memory. Because Android's `kswapd` / ZRAM cannot swap out KGSL driver pages, **process `RssAnon` drops by ~95% (`5,246 MiB → 214 MiB`)**, **`VmSwap` stays strictly `0.0 MiB`**, and multi-turn HTTP throughput jumps **`+31.5%` to `+53.4%`** with **`2.8×–4.5×` faster TTFT**.
- **Automatic Dual-ISA Dispatch**: The Android ARM64 APK bundles **both** `libquanta_core.so` (portable ARMv8.2-A `dotprod+fp16`) and `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA` for Snapdragon 8 Gen 2/3/Elite & Tensor G3/G4). Tarkh inspects `/proc/cpuinfo` automatically on launch and picks the fastest safe binary for your chip.
- **ADPF PowerHAL Boost**: Tarkh registers all 6 performance-core worker threads with Android's `ADynamicPerformanceHintManager` (`target=10 ms`) so Android's scheduler sustains peak Cortex-X / A720 clocks instead of downclocking mid-response.

---

## 2. Step-by-Step Installation (60 Seconds)

### Step 1 — Install the Android APK
1. Download **`tarkh-v1.3.0-android-arm64.apk`** from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) directly on your phone (or push via `adb install -r tarkh-v1.3.0-android-arm64.apk`).
2. If prompted by Android, allow **Install unknown apps** for your browser or file manager.
3. Open **Tarkh**.

### Step 2 — Download a Model (+ Optional Companions)
Download one `.gguf` file from Hugging Face:

- **Best Coding, Math & Reasoning Quality on 12 GB Phones (0% Pruned, `v1.3.0` Champion)**:
  - From [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF):
    - **`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf`** (`5.74 GiB` — 100% Vulkan-locked at `5.88 GiB`, `KLD 0.2332` (`-31.0%` vs `v1.2.0`), `0.0 MiB` swap, zero pruning).
    - Or **`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`** (`5.10 GiB` — fastest compact `160E`, `28.2 tok/s` warm B=1).
- **Flagship 35B Multimodal MoE (`Qwen4-35B-A3B`)**:
  - From [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF):
    - **`Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`** (`15.42 GiB`, **0% pruned — all 256 experts** — runs live on 12 GB S24 Ultra via `6.06 GiB` Vulkan KGSL lock + UFS 4.0 LRU streaming!).
    - Or **`Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`** (`10.10 GiB` disk / `4.54 GiB` Vulkan-locked — fastest 35B, `20.9 tok/s` B=1, `15.9 tok/s` Python + MTP).
    - **Recommended Mobile Drafter (`v1.3.0`)**: **`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`** (`245.7 MiB` — `-218.5 MiB` RAM vs `Q4K`, **`10.91 tok/s`** Python / **`15.08 tok/s`** Code Edit `2.21×` with lookup on Galaxy S24 Ultra, 100% bit-exact!). High-precision `mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf` (`464.2 MiB`) and `Q40All` (`461.7 MiB`) are also available for 16 GB+ phones and desktop CPUs.
    - Optional Vision projector: **`mmproj-Qwen4-35B-A3B-Q8_0.gguf`** (`586 MiB` — enables on-device image analysis).
- **Ultra-Compact 128K Long-Context (`Inkling-2-Mini`)**:
  - From [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile):
    - **`Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`** (`3.27 GiB`, best compact quality) + **`tarkh-v3-eagle3-48e.q4_0.bin`** (`27.3 MiB`).
    - Or **`Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`** (`3.17 GiB`, max speed `28.5 tok/s` B=1, `19.3 tok/s` at `128K`) + **`tarkh-v3-turbo-eagle3.q4_0.bin`** (`27.3 MiB`).
    - Optional 1-pass LoRA self-speculative packs (`--self-spec-lora`, opt-in): **`inkling-selfspec-p1-q8.pack`** (`31.3 MiB`) / **`inkling-selfspec-p1-q4.pack`** (`16.6 MiB`, credit `@tarat_211`).

### Step 3 — Zero-Copy Model Drop Folder or 1-Tap Import (`v1.3.0`)
Tarkh `v1.3.0` offers two effortless ways to add multi-gigabyte models without running out of storage:
1. **Zero-Copy Drop Folder (Recommended for `5–16 GiB` GGUFs)**:
   - Copy `.gguf` / `.pack` / `eagle3` files directly via USB-C (MTP / `adb push`) or Samsung My Files into:
     ```text
     /Android/media/dev.quanta.quanta_app/models/
     ```
   - Open the **Models** drawer and tap **Rescan** (or copy the exact folder path with 1 tap). **Zero storage permissions required, zero file duplication, instant discovery!**
2. **In-App File Picker**:
   - Tap **Import Model** in the **Models** drawer to pick any `.gguf`, `mtp-*.gguf`, `mmproj-*.gguf`, `.pack`, or `eagle3*.bin`.
   - Tarkh automatically hides companion drafters/projectors from the main model list, pairs them with their matching model family, and displays a live capability badge (`⚡ MTP`, `⚡ Prefetch 2L`, `Vision`) directly on each model card.
   - Use the **Search / Filter bar** at the top of the Models drawer to filter large libraries by name or family.

### Step 4 — Auto-Calibrate (One-Time)
1. In **Models → Engine Calibration**, tap **Auto-Calibrate**.
2. Tarkh measures your phone's real CPU core topology, LPDDR bandwidth, and Vulkan UMA support, then configures optimal thread counts, KV quantization, and Vulkan lock sizing.

---

## 3. Core Features & How to Use Them

### Dedicated Mode & 1-Tap RAM Purge (`v1.3.0`)
Inside **Engine Settings → Phone memory**:
- **Live RAM / ZRAM Meter & Vulkan Lock Pill**: Shows real-time free RAM, active ZRAM pressure, and a green **`Vulkan X.XG`** badge confirming your model weights are locked in non-swappable KGSL memory (`VmSwap = 0`).
- **1-Tap `Purge background RAM`**: Runs `ActivityManager.killBackgroundProcesses()` across cached background apps and immediately refreshes available RAM (typically reclaiming `1.0–2.5 GiB` before loading `Qwen4-256E` or `MiniCPM5-Hybrid8L`).
- **1-Tap `Airplane mode` Shortcut**: Opens Android's Wireless/Airplane panel so you can silence radios, sync daemons, and background network wakeups for maximum sustained RAM and thermal headroom.

### Chat Workspace, Full-Text Search & Bulk Purge (`v1.3.0`)
- **Obsidian Dark / Apple Frost Light**: Toggle instantly via the **Sun/Moon** button in the top bar.
- **Full-Text Chat Search**: Open the **History** drawer and search across both conversation titles **and full message contents** (with matching snippets and instant jump).
- **Swipe-to-Delete, Multi-Select & 1-Tap Purge All**: Swipe any chat left to delete it, long-press to enter **multi-select bulk delete**, or tap **Purge all** to wipe all chat histories and orphaned KV cache slots in one step.
- **Collapsible Reasoning Blocks**: Thinking-capable models (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`) stream reasoning traces inside a collapsible `<think>` card.
- **Exact Code Tokenization**: BPE pre-tokenizer matches upstream `llama.cpp` profiles (`qwen4`, `minicpm5`, `inkling2`) for exact C++, Python, TypeScript, and shell tokenization.

### RAM Reservation Slider (`--ram-reserve-mib` + `--vk-lock`)
- **Auto (Recommended)**: Automatically locks the dense core + hottest experts into non-swappable Vulkan KGSL memory (with a `750 MiB` `MemAvailable` safety floor so `lmkd` never kills the app or thrashes ZRAM).
- **Manual Slider (`OFF` / `2–8 GiB`)**:
  - Set **`OFF`** for pure OS `mmap` (instant cold boot, minimal reserved RAM).
  - Set **`5–6.2 GiB`** on 12 GB flagships to pin `MiniCPM5-Hybrid8L` (`5.74 GiB` — 100% locked!) or `Qwen4-256E-Unpruned` (`6.06 GiB` hot slab) with `0.0 MiB` swap.

### 1-Tap Vision (`mmproj`) Toggle & Pictogram
- When a compatible `mmproj-*.gguf` file is placed in `/Android/media/dev.quanta.quanta_app/models/` or imported, a **Vision eye pictogram** appears in the composer toolbar.
- Keep Vision **OFF** during text-only coding to save `~600–900 MiB` RAM; toggle **ON** to analyze photos, charts, or screenshots 100% offline.

### Multilingual Output Codec (`--codec`)
For `Qwen4-35B-A3B` (`248,320`-token vocabulary), **Settings → Output Language Codec** slices unused cold scripts out of `lm_head` RAM with **100% bit-exact output** on your active scripts (`full`, `latin`, `cyrillic`, `chinese`, `japanese`, `korean`, `arabic`, `indic`, `code`).

### Offline Document Workspace & Export
- **Attach Local Files**: Tap `+` to attach **PDF, `.docx`, `.pptx`, CSV, Markdown, or Source Code** files — parsed completely on-device.
- **Export Anywhere**: Export any response to **A4 PDF, 16:9 PPTX presentation, Markdown (`.md`), or raw Source Code** completely offline.

### Opt-In Zero-Key Web Search
- Toggle **Web** in the composer when you need fresh facts. Tarkh fetches results directly without any API key and renders collapsible cited source cards (`[1]`, `[2]`, …). Keep it **OFF** for 100% airplane-mode privacy.

### 3-Mode Compute Server (USB-C · Wi-Fi LAN · Bluetooth) & Native OpenAI Tool Calling (`v1.3.0`)
Open **Models → Compute Server** to turn your phone into a dedicated local AI compute node (`http://127.0.0.1:8080/v1`, **fixed port `:8080`** + persistent rotatable Bearer API key) via any of three zero-reload transports:
- **USB-C (`adb forward`)**: Lowest latency (~0.3 ms) and rock-solid stability over cable.
- **Wi-Fi LAN (+ mDNS `_tarkh._tcp.`)**: Unplug USB-C to fast-charge your phone while keeping full local OpenAI streaming on the same private Wi-Fi/Hotspot network (never binds to cellular).
- **Bluetooth RFCOMM (`TKBT` v1)**: Full offline fallback when no Wi-Fi network is shared — connect from your laptop with the zero-dependency Python stdlib bridge `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
- **Native OpenAI `tools` + `tool_calls`**: Supports **OpenCode**, **Claude Code**, **Cline / Roo Code**, **Continue.dev**, and **Aider** across Hermes/Qwen JSON, Qwen4 XML, and MiniCPM5 XML+CDATA tool formats automatically.
- **1-Tap Client Presets**: Copy ready-to-paste configs directly from the Compute Server dialog (OpenCode `opencode.json` with `tool_call: true`, Claude/Shell env vars, Cline/Roo base URL, `curl` test, and `tarkh-bridge.py` / `tarkh-usb-boost.sh` commands).
- See [docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md) for the complete 30-second laptop setup guide.

---

## 4. Troubleshooting & Pro Tips

- **Want maximum free RAM for `Qwen4-256E-Unpruned` (`15.42 GiB`) on a 12 GB phone?** Open **Engine Settings → Phone memory**, tap **Purge background RAM**, and optionally enable **Airplane mode**. Tarkh locks up to `6.06 GiB` in non-swappable Vulkan KGSL memory while streaming cold experts smoothly from UFS 4.0 at `0.0 MiB` swap.
- **App killed while loading a `7+ GiB` dense model on a 12 GB phone**: Stock Android + OneUI + GPU reserve `~4.5–5.0 GiB` out of `11.1 GiB` physical RAM, leaving a `~5.8–6.2 GiB` sustained RAM ceiling. Use `MiniCPM5-Hybrid8L` (`5.74 GiB`), `Qwen4-96E` (`4.54 GiB` locked), or `Qwen4-256E-Unpruned` (`6.06 GiB` locked + LRU streaming) on 12 GB phones; reserve `Prism-Max-K6` (`7.26 GiB`) for 16 GB+ devices or Raspberry Pi 5 (16 GB).
- **Thermal throttling during long agentic sessions**: Continuous 10-minute runs warm the SoC (`32°C → 38°C`), trimming ~10–15% peak decode speed; normal interactive pauses keep the SoC cool at full speed.
- **Want instant `0.06 s` cold-boot on `Qwen4`?**: Pre-pack `Q4_0` dense tensors once with `./quanta_core --repack-q4-inplace <model.gguf>` (reversible via `--unpack-q4-inplace`, adds only a 32-byte footer).
