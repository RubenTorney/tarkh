# Tarkh Mobile App Guide — Installation, Setup & Daily Use (`v1.3.1`)

**Tarkh** is a 100% private, offline-first Android workspace app (`quanta_app/`, **`19.68 MB` slim ARM64 APK** · **16 languages** with instant top-bar switching) powered by our zero-dependency C++20 ARM64 inference engine (`quanta_core v6.3`, `2.2 MB`). It runs **four native C++20 architectures** — **`Nanbeige4.3-3B` (Looped 44L)**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, and **`Inkling-2-Mini`** — plus the curated **Tarkh Mobile Agent Gallery** completely on-device with zero cloud accounts, zero telemetry, and zero API keys.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Mobile Models Hub" /><br/>
      <sub><b>RAM-Aware Models Hub</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Share Compute (USB-C &amp; BT)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 Obsidian Dark Chat" /><br/>
      <sub><b>Obsidian Dark Workspace</b></sub>
    </td>
  </tr>
</table>

---

## 1. System Requirements & Hardware Dispatch

| Tier | Recommended RAM | Best `v1.3.1` Models | Measured Speed (Galaxy S24 Ultra, `quanta_core v6.3`) |
|---|---:|---|---:|
| **4–6 GB Phones** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`), **`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX), **`LFM2.5-1.2B`** (`0.70 GB`), **`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **8 GB Phones** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`, **`Ministral-3-3B`** (`94.0 TPAI`), **`Qwen3-4B Apex`** (`95.5 TPAI`), **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`), **`28.5 tok/s`** (`Inkling`) |
| **12 GB Flagships** *(S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% pruned), **`Qwen4-35B 96E-Turbo`** (`4.74 GiB` locked), or **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% pruned, `5.90 GiB` Vulkan-locked!) | **`24.1–29.5 tok/s`** (`MiniCPM5`), **`22.3–32.3 tok/s`** (`Qwen4-96E`), **`16.3–17.8 tok/s`** (`Qwen4-256E`) |
| **16 GB+ Phones / Tablets / Pi 5 (16 GB) / Macs** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% pruned) | **`15.20 tok/s`** CLI (`14.41` live) on Pi 5 · `16–32+ tok/s` mobile |

- **Vulkan KGSL Non-Swappable UMA RAM Lock (`--vk-lock`)**: Allocates the hot model slab (`4.5–6.1 GiB`) in `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` GPU-driver memory on unrooted Android — cutting `RssAnon` by ~95%, keeping **`VmSwap = 0.0 MiB`**, and boosting multi-turn throughput **`+31.5%` to `+53.4%`** with **`2.8×–4.5×` faster TTFT**.
- **Automatic Dual-ISA Dispatch**: Bundles both `libquanta_core.so` (portable ARMv8.2-A `dotprod+fp16`) and `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) and picks the fastest safe binary automatically.
- **ADPF PowerHAL Boost**: Registers performance-core worker threads with Android's `ADynamicPerformanceHintManager` (`target=10 ms`) to sustain peak clocks.

---

## 2. Step-by-Step Installation (60 Seconds)

### Step 1 — Install the Android APK
1. Download **`Tarkh-v1.3.1-arm64.apk`** (`19.68 MB`) from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (or push via `adb install -r Tarkh-v1.3.1-arm64.apk`).
2. Allow **Install unknown apps** if prompted, then open **Tarkh** (your phone's language is auto-detected from 16 built-in languages, or tap the top-bar language badge `EN / 中文 / 日本語 / 한국어 / FR…` anytime to switch instantaneously).

### Step 2 — Choose Models from the RAM-Aware Gallery (or Drop Folder)
Open **Models → Gallery** to browse pre-tested models filtered automatically to your phone's real RAM:
- **Best Compact All-Rounder (0% Pruned, 8 GB+ Phones)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf` (`2.46 GiB`, `80.42%` macro, `100%` Tool-Call) + optional `nanbeige43-dflash2-q4.pack` (`469 MiB`, **`19.9 tok/s`** on S24 Ultra).
- **Ultra-Fast Sub-5B Agents (4–12 GB Phones)**: [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid` (`62 tok/s`), `Tarkh-Slides-0.8B` (offline PowerPoint), `Ministral-3-3B`, `Qwen3-4B Apex` (`95.5 TPAI`), `Phi-4-mini`, `Llama-3.2`, `Gemma-3`, `Granite-4.0-Micro`.
- **Flagship 35B Multimodal MoE (12 GB+ Phones)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2` (`0%` pruned, `8.9/10`) + `246 MiB` Dec-7 `SymQ2` MTP + optional `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`, native Vision `Fixes #6`).
- **Flagship 15B Coding & 32K Long-Context (12 GB Phones)**: [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV` (`5.74 GiB`, `0` swap, `24.13 tok/s`).
- **Compact `128K` Context (6–12 GB Phones)**: [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo` (`3.17 GiB`, `19.3 tok/s @ 128K`).

**Zero-Copy Drop Folder (Recommended for `5–16 GiB` GGUFs)**: Copy `.gguf` / `.pack` / `mmproj-*.gguf` files directly into:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Then tap **Rescan** in **Models → Installed**. Zero storage permissions, zero file duplication!

### Step 3 — Auto-Calibrate (One-Time)
Open **Models → Engine** and tap **Auto-Calibrate** so Tarkh measures your real core topology, LPDDR bandwidth, and Vulkan UMA lock headroom.

---

## 3. Core Features & How to Use Them

### Dedicated Mode & 1-Tap RAM Purge
Inside **Models → Engine → Phone memory**:
- **Live RAM / ZRAM Meter & Vulkan Lock Pill**: Confirms your model weights are pinned in non-swappable KGSL memory (`VmSwap = 0`).
- **1-Tap `Purge background RAM`**: Reclaims `1.0–2.5 GiB` of cached background memory before loading `Qwen4-256E` or `MiniCPM5-Hybrid8L`.
- **1-Tap `Airplane mode` Shortcut**: Silences background radios and sync daemons for maximum sustained thermal & RAM headroom.

### 1-Tap Native Qwen4 Vision (`mmproj`, `Fixes #6`)
- Place `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`) alongside your `Qwen4-35B-A3B` GGUF in `/Android/media/dev.quanta.quanta_app/models/` (or import it).
- A **Vision eye pictogram** appears in the composer toolbar — keep Vision **OFF** during text-only coding to save ~600 MiB RAM, or toggle **ON** to analyze photos, documents, charts, and screenshots 100% offline inside `quanta_core`!

### Simplified 2-Mode Tarkh Continuity (`[ Host | Client ]`)
Tap the **Continuity (`⇄`)** icon in the top bar:
- **`Host`**: Share your phone's local compute engine over **Bluetooth / BLE** (low battery, zero Wi-Fi hotspot drain) or **USB-C** to your PC. Tap **Stop sharing** anytime to disconnect cleanly.
- **`Client`**: Connect a second Android device (e.g., Galaxy Tab) to your phone over Bluetooth — chat on the big tablet screen powered by your phone in your pocket, and tap **Use local** anytime to return to local execution.

### Multi-Turn Context Preservation, Full-Text Search & Offline Export
- **Preserved Multi-Turn Context & Web Search Recall**: Web-search findings, KV prefix checkpoints, and stopped turns remain intact in conversation context across follow-up prompts without wasteful re-searches.
- **Obsidian Dark / Apple Frost Light**, **Full-Text History Search**, **Swipe/Multi-Select Delete**, **Collapsible `<think>` Cards**, **Attach PDF / `.docx` / `.pptx` / CSV / Code**, and **Offline Export to A4 PDF, 16:9 PPTX, Markdown, or Source Code**.
- **Opt-In Zero-Key Web Search**: Toggle **Web** in the composer when you need fresh facts; keep it **OFF** for 100% airplane-mode privacy.

### Share Compute Server (USB-C Web UI · Bluetooth · `tarkh-desktop`)
Open **Models → Share** to serve:
- **Zero-Install USB-C Web UI + Model Gallery** (`http://127.0.0.1:8080/` after `adb forward tcp:8080 tcp:8080`, 16 languages + full CJK/Cyrillic/RTL support).
- **Pure-Rust `tarkh-desktop` Heavy Client** (`700 KB`, 16 languages, `⚡ KV Cache %` telemetry).
- **Bluetooth RFCOMM Bridge** (`python3 bin/tarkh-bridge.py --bt auto --port 8080`) for laptops & Raspberry Pi.
- **1-Tap Client Presets** for **OpenCode**, **Claude Code**, **Cline / Roo**, and **`curl`**.
- See [docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md) and [docs/RASPBERRY-PI.md](RASPBERRY-PI.md).

---

## 4. Troubleshooting & Pro Tips

- **Maximum free RAM for `Qwen4-256E-Unpruned` (`15.42 GiB`) on a 12 GB phone**: Tap **Purge background RAM** (and optionally **Airplane mode**). Tarkh locks `~5.90 GiB` in Vulkan KGSL memory while streaming cold experts smoothly from UFS 4.0 at `0.0 MiB` swap (`16.30` exact JSON · `16.68–17.06 tok/s` live SSE with `quanta_core v6.3`).
- **Instant `0.06 s` cold-boot on `Qwen4`**: Pre-pack `Q4_0` dense tensors once with `./quanta_core --repack-q4-inplace <model.gguf>` (reversible via `--unpack-q4-inplace`).
- **Note on Image Generation & Browser-Use**: Both experimental modules remain intentionally disabled in the `v1.3.1` UI while their mobile engines undergo further optimization.
