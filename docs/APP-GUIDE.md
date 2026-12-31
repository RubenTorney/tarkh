# Tarkh Mobile App Guide: Installation, Setup & Daily Use (`v2.5`)

**Tarkh v2.5** is a 100% private, offline-first mobile AI workspace (`quanta_app/`, **16 languages** with full native localization including **English, Français, 简体中文, العربية (RTL), हिन्दी, ไทย** and instant top-bar switching) powered by our zero-dependency C++20 ARM64 inference engine (`quanta_core` + self-contained **`.tarkh` (`TARKH001`)** native format). It runs our flagship 0%-pruned MoE models (**`MiniCPM-o 5.5`**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, plus compact `Nanbeige4.3-3B`) completely on-device with zero cloud accounts, zero telemetry, and zero API keys.

<table>
  <tr>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-v25-voice-robot.png" width="100%" alt="Tarkh v2.5 Live Voice Robot & Full-Duplex (Android)" /><br/>
      <sub><b>Live Voice Robot (v2.5)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-v25-studio-voices.png" width="100%" alt="Tarkh v2.5 Offline Supertonic 3 Studio Voices & 16-Language Whisper STT" /><br/>
      <sub><b>10 Studio Voices &amp; Whisper STT</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.5 Android Live Workspace (English)" /><br/>
      <sub><b>Live Chat (EN · v2.5)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-ar-live.png" width="100%" alt="Tarkh v2.5 Android Live Workspace (العربية RTL)" /><br/>
      <sub><b>العربية (RTL · LTR Code)</b></sub>
    </td>
  </tr>
</table>

> All 16 native mobile locales (`en, fr, zh-cn, zh-tw, ja, ko, es, pt, ru, de, it, vi, id, th, hi, ar`) are captured directly from the live Flutter workspace in `docs/assets/screenshots/mobile-<lang>-live.png`.

---

## What's New in Tarkh Mobile v2.5 (R2b)

- **New Omni Flagship `MiniCPM-o 5.5 v2.5-S` (`7.59 GiB`, Zero PLE Shard) + Lossless `Q8_0-Pad32` Vision & Official `DSpark-Q4` (`k=3, pmin=0.55`)**:
  - Verified **zero-loss Tier-2 closed-loop parity** at `k=6` (`203/254 = 79.92%` vs `v2-S k=8` `204/254`, McNemar `p = 1.0000`, `0` flips on GSM8K/JSON/IFEval; reference `openbmb/MiniCPM-o-5_5` `Official BF16`).
  - Native **1-Pass `<unit>` Full-Duplex** on Galaxy S24 Ultra (`27.8 C` batt, `0` majflt): **`629 ms` (`6.3x`)** Turn 1 Live Video TTFT at **`25.4 t/s`**, **`223 ms` (`4.7x`)** live frame switch ViT, **`271 ms` (`14.0x`)** mid-sentence Barge-In pivot, **`758 ms`** HD-OCR ViT (`4/4` EXACT at **`25.3 t/s`**), and **`238 ms` (`16.6x`)** pure Voice follow-up TTFT!
  - **Preemptible Open-Media-Prefix KV Prewarm & 4Q-Tiled Flash-ViT**: Attaching a photo in Classic Chat or Live Voice automatically encodes the image and prefills its visual KV + DeltaNet prefix in the background while you type or speak (verified **`6.72x`** faster Classic Chat photo TTFT `2,431 -> 361.7 ms` on Desktop, `< 30 ms` foreground preemption, pre-media checkpoint preserved if photo removed), paired with **4-Query Tiled Flash-ViT MHA (`i8mm SMMLA` / `DOTPROD SDOT`) + `B=128` L2/L3 GEMM tiling** (`2.05x` faster HD ViT on ARM64 Pi 5).
- **Animated Live Voice Robot, Full-Screen Live Video & Offline Neural Voice Stack**:
  - Expressive **animated Tarkh Robot** visualizer with unified model picker modal (identical to classic Chat), **full-screen Live Camera** mode with live streaming caption overlay, unobstructed mini mascot badge, and hybrid auto-routing (Native `<unit>` Full-Duplex for voice/live video/barge-in; Simplex for Auto-HD fine-print OCR, code, and opt-in Web Search).
  - **10 Offline Supertonic 3 Studio Voices (`138 MB`, 44.1 kHz)** with fast 30-char Chunk #0 synthesis (`-34%` Chunk #0 latency at safe `steps=4`, zero clipping) + eager `12/15-char` first-phrase flush + parallel `AudioTrack` pre-warming, paired with **16-Language Offline Whisper STT (`240 MB`)** using race-free speculative silence-overlapped decoding (`-420 to -650 ms`), plus speaker/earpiece routing toggle and mute without cutting ongoing TTS.
- **Opt-In Uncensored Modes (Live `.steer` Sidecars & Standalone Direct-BF16 `Abliterated`)**:
  - Toggle `.steer` (`81-163 KiB`, OFF by default) live in Chat without reloading weights, or download standalone `Abliterated` checkpoints directly from **Models -> Abliterated**.
- **Broader Android Hardware Resilience & Zero-Thrash Memory Pool**:
  - Fixed dirty-RAM expert eviction on short mobile turns (`B < 128` protected unless `< 1,100 MiB` emergency LMK), **automatic Bluetooth SPP reconnect** after wake, **Android Thermal API fallback** + live device temperature display, **MediaTek / Mali GPU & big.LITTLE core-topology guards**, and `LoopGuard` 3-layer repetition protection.
- **Guided 3-Step Beginner Onboarding, Searchable 16-Language Help/FAQ & Google Play Packaging (`16 KiB` ELF Pages)**:
  - Automatic RAM-aware starter recommendations, 1-click Phone Readiness Diagnostic card, and dedicated `play` vs `github` Gradle flavors (`-Wl,-z,max-page-size=16384`).

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_live_duplex_r2b.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 R2b Real-Silicon Live Vision, Full-Duplex and DSpark Benchmarks" />
</p>

<table>
  <tr>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-onboarding-fr.png" width="100%" alt="Tarkh Mobile Onboarding Step 1 (FR)" /><br/>
      <sub><b>Onboarding Step 1 (FR)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-onboarding-step2-en.png" width="100%" alt="Tarkh Mobile Starter Model Picker (EN)" /><br/>
      <sub><b>Starter Model Picker (EN)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-help-faq-en.png" width="100%" alt="Tarkh Mobile In-App Help & FAQ (EN)" /><br/>
      <sub><b>Help & FAQ + Diagnostic (EN)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-help-faq-fr.png" width="100%" alt="Tarkh Mobile Aide & FAQ (FR)" /><br/>
      <sub><b>Aide & FAQ + Diagnostic (FR)</b></sub>
    </td>
  </tr>
</table>

> **Building the Google Play Store AAB**:
> ```bash
> cd quanta_app
> flutter build appbundle --release --flavor play --dart-define=TARKH_DISTRIBUTION=play
> ```
> (GitHub Releases continue using `--flavor github`, which keeps direct in-app APK updates enabled.)

---

## 1. RAM-Aware Model Guide & Verified Galaxy S24 Ultra (`v2.5`) Multi-Context & Live Video Benchmarks

Tarkh v2.5 enforces a **zero-opt-in-flag UX**: **`K4V4 + Adaptive BinKV-Q4`**, **`TARKH-MFlashKV-Edge v3.2 Elastic`** (`Block-16` `4 KiB`-aligned native `f2fs` / `APFS` unlinked spill), **Lazy Vision (`0 ms` / `0 MiB` boot & idle)**, **1-Pass Native `<unit>` Full-Duplex**, the **Quanta Hot-Expert RAM Pool**, lossless **Prompt-Lookup**, **Persistent `.kvcache` prefix caching**, **Adreno 750 Vulkan Hybrid prefill**, and **Adaptive Speculative Guard** are wired **100% automatically by default** behind clean **`Eco / Balanced / Max`** power profiles.

### Verified Galaxy S24 Ultra (`12 GB`, 4-Sensor Thermal Gate `batt <= 35.0 C`, `temp=0.0`)

| Champion (`0%` pruned `.tarkh`) | `0.5K` / Live Video (`pp \| tg` · KV RAM) | `4.6K` 3-Needle / Barge-In | `16K` / `32K` (`pp \| tg`) | `64K` / `128K` / `256K` (`pp \| tg`) |
|---|---|---|---|---|
| **`MiniCPM-o 5.5 v2-S`** (`7.59 GiB`, `k=6` + `Q8_0-Pad32` + `DSpark k=3`) | Live Video TTFT **`629 ms` (`25.4 t/s`)** · Switch ViT **`223 ms`** · Voice TTFT **`238 ms`** | Barge-In Pivot **`271 ms` (`22.0 t/s`)** · HD-OCR **`758 ms` ViT (`4/4` EXACT @ `25.3 t/s`)** | Zero PLE shard · `0` majflt · `27.8 C` batt | Full `262K` native context (`BinKV-Q4` + `MFlashKV-Edge`) |
| **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M` + PLE + `DFlash-2 v2.5`) | `89.79 \| 32.36` (`pk 56.35` · **`50.6 MiB`**, `-28.3%`) | `82.21 \| 15.36` (`pk 32.18` · **`3/3`**, SHA exact) | `74.66 \| 22.46` / **`79.17 \| 31.32`** | `64K`: **`78.76 \| 30.70`** · `128K`: **`69.05 \| 25.12`** · **`256K`**: **`56.64 \| 21.39`** (`hot 61.0 MiB`) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3`, Exact FP16 KV) | **`190.44 \| 77.88`** (`pk 86.96`; opt-in `CoPrune-12`: **`86.49`, `pk 95.10`**) | **`150.81 \| 19.71`** (`pk 37.35` · **`3/3`**, SHA exact) | **`134.38 \| 30.97`** / **`115.05 \| 34.36`** | `64K`: `63.50 \| 9.34` (`hit 100%`) · `128K`: `46.8 \| 11.7` |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFlash-2`, Exact 3-pass default) | **`53.04 \| 23.05`** (`+11.5% pp`, `pk 38.73`) | **`42.54 \| 7.25`** (`pk 15.84` · **`3/3` exact**) | **`39.98 \| 19.20`** / `39.90 \| 8.13` | `64K`: `22.7 \| 14.9` · `128K`: `31.9 \| 9.9` |

| Device RAM Tier | Recommended Tarkh v2.5 1-Click Turnkey Bundle | Bundle Contents & Architecture | Target Notes |
|---|---|---|---|
| **6-8 GB Phones & 8 GB iPhones** | **`MiniCPM5-15B-A2.5B`** *(or compact `Nanbeige4.3-3B` `1.65 GiB` for 4-6 GB devices)* | **`3.66 GiB` (`v2.1-S`) / `4.04 GiB`** `.tarkh` + `EAGLE-3` / `DSpark-Q4` + Auto Hybrid Vulkan + Exact FP16 / `MFlashKV-Q8` | Up to **`77.9-86.5 tok/s`** short-context, **`34.4 tok/s`** @ `32K`, **`150.8 tok/s`** `4.6K` prefill |
| **12 GB Flagships** *(Galaxy S24/S25 Ultra, SD8 Gen 2/3/Elite, Pixel 9 Pro)* | **`MiniCPM-o 5.5 · v2.5-S`** *(Best for Live Voice & Vision)* or **`Qwen4-35B-A3B · v2.1-M`** | **`7.59 GiB`** `.tarkh` (zero PLE shard) + `DSpark-Q4` (`270 MiB`) + **`Q8_0-Pad32` Vision (`568 MiB`)** + optional `.steer` | **`629 ms` Live Video / `25.4 t/s` / `271 ms` Barge-In / `238 ms` Voice** (`MiniCPM-o 5.5`) or **`256K` coding** (`Qwen4-35B`) |
| **16 GB+ Phones / Tablets** | **`MiniCPM-o 5.5 · v2.5-M`** (`9.05 GiB`) or **`Qwen4-35B-A3B · v2.1-L`** (`11.33 GiB`) | Full-RAM resident (`0` page faults) + `DSpark-Q4` / `DFLASH-2` + Lazy Vision | Peak precision (`82%` GSM8K on `MiniCPM-o 5.5 v2-M`, `98.0%` BF16 on `Qwen4-35B v2.1-L`) |

- **Automatic `TARKH-MFlashKV-Edge v3.2` (Zero Opt-In)**: Combines `Block-16 BinKV-Q4` with `4 KiB`-aligned native `f2fs` (Android) / `APFS` (iOS) unlinked spill and **Lazy Geometric KV**, proven **`0-ULP` (`0.000000e+00`) bit-exact** across all `.tarkh` models, recalling exact `AMBER-FALCON-9421` on Vault-7 (`6,146` tokens, `67%` spilled) with **`95.6x` lower read amplification** (`1,559.23 -> 16.30 MiB`).
- **Automatic Quanta Hot-Expert RAM Pool**: On 8-12 GB Android phones and iPhones, Tarkh pins hot MoE experts in anonymous RAM (`RssAnon`) and reads cold experts via zero-pollution `::pread()` (`POSIX_FADV_DONTNEED` on Android; `F_NOCACHE` + `os_proc_available_memory()` strict Jetsam safety floor on iOS), preventing `kswapd` thrashing and OOM kills with `0-ULP` exact parity.
- **Automatic Dual-ISA Dispatch**: Bundles both `libquanta_core.so` (ARMv8.2-A `dotprod+fp16`) and `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) and selects the fastest safe engine automatically.
- **Power Profiles (`Eco` / `Balanced` / `Max`) & Live Thermal Protection**: Defaults to **`Balanced`** (efficiency sweet spot) with live device temperature readout and Android Thermal API fallback. When your phone warms up, Tarkh shows an in-chat thermal banner with a 1-tap **`Switch to Eco`** button to stabilize clocks and keep battery temperature comfortable.

---

## 2. Step-by-Step Installation (60 Seconds)

### Step 1: Install the Android APK (or iOS `.ipa`)
1. Download **`Tarkh-v2.5.0-arm64.apk`** from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (or install via `adb install -r Tarkh-v2.5.0-arm64.apk`).
2. Allow **Install unknown apps** if prompted, then launch **Tarkh**. Your system language is auto-detected across **16 fully localized languages** (tap the top-bar language badge anytime to switch between English, Français, 简体中文, and more).
3. *Using an iPhone?* See [docs/IOS-EXPERIMENTAL.md](IOS-EXPERIMENTAL.md) for the native `QuantaCore.xcframework` iOS Beta build.

### Step 2: 1-Click Turnkey Gallery Bundles (All Companion Files Together · Zero-Overwrite Repair)
Open **Models -> Catalog** (or tap **Install best model** on the empty chat screen) to install complete **1-Click Turnkey Gallery Bundles** filtered to your device's real RAM (also triggerable remotely from **Tarkh Desktop** over USB-C!):
- **All Associated Files in 1 Click (No Guesswork)**: Tapping **Download** automatically queues **every file required for peak speed and quality together in one tap**: **`MiniCPM-o 5.5` (`v2.5-S / v2.5-M`)** pulls Base `.tarkh` + Official **`DSpark-Q4` drafter (`269.6 MiB`)** + lossless **`Q8_0-Pad32` Vision (`568.3 MiB`)** + optional `.steer`; **`Qwen4-35B-A3B`** pulls Base `.tarkh` + mandatory `qwen4_ple.tarkh` (`5.07 GiB` `pread` PLE table) + `DFLASH-2` drafter + Lazy Vision `mmproj`; **`MiniCPM5-15B`** pulls Base `.tarkh` + `EAGLE-3` / `DSpark-Q4` drafter; **`Inkling-2-Mini`** pulls Base `.tarkh` + `DFLASH-2` drafter.
- **Hard Missing-Companion Guard & Zero-Overwrite Repair**: If a model was downloaded manually from Hugging Face without a mandatory companion (such as `qwen4_ple.tarkh`) or without its speculative drafter, Tarkh **blocks loading broken Qwen4 weights** and shows an unmistakable **1-click `Download missing files` button** (both in the error banner and directly on the installed model card). Tapping it downloads **only** the missing companion files, **never overwriting or re-downloading existing files**.
- **Android `ForegroundService` & WakeLock**: Multi-gigabyte downloads run in `ModelDownloadService` (`dataSync` foreground service with partial WakeLock, Wi-Fi lock, and live progress notification with `%`, `MB/s`, `ETA`, and `Cancel`) : downloads continue smoothly with the screen off.
- **Resumable & ETag-Verified (`If-Range`)**: Automatically resumes interrupted transfers, handles HTTP `416` cleanly without re-downloading, retries transient drops with backoff (`2s → 5s → 10s`), and frees `.part` storage immediately on cancel.
- **Locale-Matched Compact Drafters**: Automatically pairs each model with its matching lossless `DFLASH-2` / `EAGLE-3` drafter (substituting compact 8K locale-specialized drafters when available for your active language).

**Zero-Copy Drop Folder (Optional for Local USB Transfers):** Copy `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` files directly into:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Then tap **Rescan** in **Models → Installed**, zero extra storage permissions and zero file duplication.

---

## 3. Core Tarkh v2.0 Features & How to Use Them

### Web Search & Deep Research Harness V2 (Zero API Key)
Keep Web **OFF** for 100% airplane-mode offline privacy, or toggle **Web** / **Deep Research** in the composer when you need fresh facts:
- **Quick Web Search (`8` sources)** & **Deep Research (`12–16` sources, 2-round query expansion)**, completely free with zero API keys required.
- **Harness V2 Intelligence**: Uses **entity-preserving query cleaning**, **strict topic-gated developer/research providers** (querying GitHub, Hacker News, and arXiv only for tech/coding/research prompts instead of polluting general queries), and **query-focused Readability full-page excerpt reranking** on top results.
- **Native Deep Research Completion Notifications**: Start a multi-source Deep Research synthesis, lock your screen or switch apps, and Android posts a native **`Deep Research ready`** notification as soon as the cited report finishes generating.

### Long Context (`256K`) via `TARKH-MFlashKV-Edge v2`, `.kvcache` & Auto-Compact
- **Automatic `TARKH-MFlashKV-Edge v2` (`0.5K → 256K`)**: `Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs`/`APFS` unlinked spill + **Lazy Geometric KV** cut `128K–256K` KV RAM by **`-84.1%` to `-90.3%`** (`0-ULP` bit-exact across all 4 models, **`95.6×` less `pread`** on Vault-7) : unlocking `256K` on 12 GB phones (`Qwen4-35B` `260.9 MiB`, `MiniCPM5-15B` `394.5 MiB`) and `128K` on `Nanbeige4.3-3B` (`-8.84 GiB` RAM) automatically with zero flags.
- **Persistent `.kvcache` Prefix Caching**: Resumes multi-turn conversations after switching apps or restarting in **`159 ms`** on Galaxy S24 Ultra (`46.7×` faster TTFT), with verified `0-ULP` interop with `MFlashKV-Edge v2`.
- **Auto-Compact (`80%` Threshold)**: When a long conversation reaches `80%` of the active context budget, Tarkh automatically compacts older turns into a concise memory block while **preserving the last 2 turns verbatim**, preventing mid-session context crashes.

### Lazy Vision (`--mmproj`, `0 ms` / `0 MiB` Boot & Idle)
- Included directly inside **`Qwen4-35B-A3B`'s 1-Click Turnkey Bundle** (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB` / `586 MiB`), the 27-layer ViT encoder stays completely unmapped at startup and during text-only chat (**`0 ms` boot overhead, `0 MiB` RAM**) until you attach your first photo, screenshot, chart, or document.
- Simply tap the image attachment button in the composer whenever you want 100% offline visual analysis, zero manual toggles or wasted RAM.

### Connect PC (USB-C) & Zero-Copy-Paste QR / 1-Tap Pairing
Tap the USB icon in the top bar (or **Models → Connect PC (USB-C)**):
- **Zero Unauthenticated Access**: Every `/v1/*` and `/tarkh/*` endpoint requires a valid `Authorization: Bearer <token>` header, even on loopback.
- **QR Code & 1-Tap Pairing (Web UI, Pi & OpenCode)**: Open `http://127.0.0.1:8080/` in your browser or run `python3 bin/tarkh-bridge.py --usb --pair-pi` (fastest ultra-light coding CLI with lean `SYSTEM.md` + `512`-token persistent `.kvcache` prefix caching) / `--pair-opencode`, either tap **Allow** on the 6-digit phone banner OR tap **Scan PC QR** in Tarkh to scan the QR code shown in your browser or terminal. Zero manual token copy-paste!
- **OLED Screen Lock (Full Speed) & Stop Guard**: Tap **OLED screen lock (full speed)** for a pure `#000000` black touch-locked shield (`~0.1 W` OLED power, keeping Android in `cpuset:/top-app` with full big-core & UFS speed). Locking the phone or pressing Back never kills the server silently, stopping always asks explicit confirmation.
- **1-Tap USB-C Pairing (Tarkh Desktop)** & **Bluetooth Continuity (`Host | Client`)**: Power a PC or tablet offline with revocable per-PC tokens. See [docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md) and [docs/DESKTOP-GUIDE.md](DESKTOP-GUIDE.md).

### Dual-Mode In-App Benchmarks & 1-Click Opt-In Community Reporting
Open **Models → Benchmark** to run realistic **Real Session KV (`2K→256K`)** or **Cold Lab Stress** tests directly on your phone, then optionally tap **Share my benchmark (GitHub)** to submit an anonymized `tarkh-bench-report-v1` JSON report to [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) (zero prompts, zero serials, zero private data) : helping Tarkh ship automatic per-device tuning profiles for your exact chip.

### Daily Workspace Polish
- **Effortless Copy & Non-Destructive Edit**: Every user message bubble supports free text selection (`SelectableText`), a 1-tap **Copy** button, and non-destructive **Edit** (works on any user message including the first turn, keeps the chat visible with an `Editing message · Cancel` bar until you hit Send).
- **Simple vs. Expert Mode (Persisted)**: Simple mode keeps the UI uncluttered; Expert mode reveals live `tok/s`, `TTFT`, KV cache hit %, ZRAM/RAM gauges, and manual calibration.
- **Memory-Safe Startup**: Checks real available RAM before auto-reloading the last model, showing a safe 1-tap **`Tap to load <model>`** banner if background apps occupy too much RAM.
- **Clean Continuation & Undo New Chat**: **Continue** appends seamlessly to truncated replies without fake user prompts; **New chat** includes an **Undo** snackbar.
- **Offline Attachments & Export**: Attach PDF / `.docx` / `.pptx` / CSV / source code and export responses offline to **A4 PDF**, **16:9 PPTX**, **Markdown**, or **Source Code** in **Obsidian Dark** or **Apple Frost Light**.

### Document Studio, In-App Web Viewer, Continuous Dictation & 16-Language Lock (`v2.2.1`)
- **Document Studio (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: Tap **Export** on any AI reply to open the live in-app preview (formatted A4 Word/PDF page, scrollable multi-sheet Excel table, 16:9 interactive PowerPoint slide carousel, or formatted/raw Markdown) before sharing. Tap any attached `.docx`, `.xlsx`, `.pptx`, `.pdf`, `.md`, `.csv`, or code file chip in the composer or chat to inspect its contents directly inside Tarkh.
- **Clickable Sources & Native In-App Web Browser**: Every Web Search and Deep Research reply surfaces clickable inline `[1]` citation pills, Markdown links `[Title](URL)`, bare URLs, and a bottom source strip. Tapping any link opens Tarkh's lightweight Swiss-monochrome in-app browser (with bottom thumb Back/Forward/Copy/External/Close controls) while keeping the inference engine foreground-protected.
- **Continuous Manual-Stop Voice Dictation**: Dictation accumulates across natural speaking pauses and stays active until you tap the microphone button again to stop, with automatic fallback across Android on-device and system speech recognizers.
- **16-Language Response Lock**: Automatically binds model responses to your chosen app language across all 16 supported languages, even when Web Search or Deep Research retrieves predominantly English pages (while still respecting explicit translation requests).

---

## 4. Troubleshooting & Pro Tips

- **Maximum free RAM for `Qwen4-35B-A3B` on 12 GB phones**: Open **Models → Advanced → Phone memory** and tap **Purge background RAM** (and optionally **Airplane mode**) before loading.
- **Running multi-hour desk coding sessions?** Follow [docs/PHONE-COOLING-GUIDE.md](PHONE-COOLING-GUIDE.md) (case off, 80% USB-C bypass charging, dark OLED at minimum brightness with **Keep screen awake (full speed)** ON, small desk stand/fan) to stay well below `39.5 °C` battery temperature without Android background CPU clamping.
- **Phone warming up mid-chat?** Tap **Switch to Eco** right from the in-chat thermal banner to apply Eco pacing without restarting the engine.
- **New to Tarkh or checking permissions & privacy?** Tap the **`?`** button in the top bar anytime to open the 16-language Beginner Guide & Searchable FAQ, or read the full [Privacy Policy](PRIVACY-POLICY.md) (100% on-device offline AI, zero tracking, zero data collection).
