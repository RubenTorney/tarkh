# Tarkh Mobile App Guide: Installation, Setup & Daily Use (`v2.4.3`)

**Tarkh v2.4.3** is a 100% private, offline-first mobile AI workspace (`quanta_app/`, **16 languages** with full native localization including **English, Français, 简体中文, العربية (RTL), हिन्दी, ไทย** and instant top-bar switching) powered by our zero-dependency C++20 ARM64 inference engine (`quanta_core` + self-contained **`.tarkh` (`TARKH001`)** native format). It runs our flagship 0%-pruned MoE models (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`, plus compact `Nanbeige4.3-3B`) completely on-device with zero cloud accounts, zero telemetry, and zero API keys.

<table>
  <tr>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (English)" /><br/>
      <sub><b>Live Chat (EN · v2.4.3)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (Français)" /><br/>
      <sub><b>Espace Mobile (FR · v2.4.3)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (日本語)" /><br/>
      <sub><b>モバイル (日本語 · v2.4.3)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-ar-live.png" width="100%" alt="Tarkh v2.4.3 Android Live Workspace (العربية RTL)" /><br/>
      <sub><b>العربية (RTL · LTR Code)</b></sub>
    </td>
  </tr>
</table>

> All 16 native mobile locales (`en, fr, zh-cn, zh-tw, ja, ko, es, pt, ru, de, it, vi, id, th, hi, ar`) are captured directly from the live Flutter workspace in `docs/assets/screenshots/mobile-<lang>-live.png`.

---

## What's New in Tarkh Mobile v2.4.3

- **Automatic Native `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` (Zero Opt-In)**: Enabled by default for `Qwen4-35B-A3B` and `MiniCPM5-15B-A2.5B` in `EngineProcess.kt` with **100% SHA-256 bit-exact output parity** (`3/3` needles on `4.6K` recall) and **`-28.1%` to `-28.3%` lower KV RAM** (`70.6 -> 50.6 MiB` on `Qwen4-35B`; `99.8 -> 71.8 MiB` on `MiniCPM5-15B`), unlocking **`256K` `Qwen4-35B-A3B` at `pp 56.64 / tg 21.39 tok/s` (`peak 31.81 tok/s`, `hot_ram 61.0 MiB`)** on Galaxy S24 Ultra (`12 GB`).
- **ARM64 4D-VQ 0-ULP Kernels & `Inkling-2-Mini` `+11.5%` Prefill**: Faster `0.5K` prefill on `Inkling-2-Mini` (`47.56 -> 53.04 tok/s`, `+11.5%`) while keeping exact 3-pass loop prefill as the lossless default (`3/3` needles).
- **Fixed Markdown Ordered Lists (`1, 2, 3, 4`) & Arabic RTL Code Blocks**: Loose numbered lists with blank lines between items now preserve sequential numbering (`1, 2, 3, 4` instead of resetting to `1, 1, 1, 1`), and code cards stay strictly left-to-right (`TextDirection.ltr`) inside RTL Arabic chats.
- **Guided 3-Step Beginner Onboarding & Searchable In-App Help/FAQ Center (16 Languages)**: First-run wizard detects phone RAM & free storage automatically, recommends plain-language tiers (**Quick Test**, **Fast Daily Chat**, **Pro Code & Vision**) with zero acronyms, and adds a **`?` Help & Guide** button in the top bar with a 1-click Phone Readiness Diagnostic card (`Purge RAM`, `Switch to Eco`) and searchable FAQ.
- **Google Play Store Packaging Ready (`play` vs `github` Gradle Flavors & 16 KiB ELF Pages)**: Native ARM64 libraries compile with `-Wl,-z,max-page-size=16384`, and building with `--flavor play --dart-define=TARKH_DISTRIBUTION=play` strips `REQUEST_INSTALL_PACKAGES` / `REQUEST_IGNORE_BATTERY_OPTIMIZATIONS` and disables in-app APK self-updating automatically.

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

## 1. RAM-Aware Model Guide & Verified Galaxy S24 Ultra (`v2.4.3`) Multi-Context Benchmarks

Tarkh v2.4.3 enforces a **zero-opt-in-flag UX**: **`K4V4 + Adaptive BinKV-Q4`**, **`TARKH-MFlashKV-Edge v3.2 Elastic`** (`Block-16` `4 KiB`-aligned native `f2fs` / `APFS` unlinked spill), **Lazy Vision (`0 ms` / `0 MiB` boot & idle)**, the **Quanta Hot-Expert RAM Pool**, lossless **Prompt-Lookup**, **Persistent `.kvcache` prefix caching**, **Adreno 750 Vulkan Hybrid prefill**, and **Adaptive Speculative Guard** are wired **100% automatically by default** behind clean **`Eco / Balanced / Max`** power profiles.

### Verified Galaxy S24 Ultra (`12 GB`, 4-Sensor Thermal Gate `batt <= 35.0 C`, `temp=0.0`)

| Champion (`0%` pruned `.tarkh`) | `0.5K` (`pp \| tg` · KV RAM) | `4.6K` 3-Needle (`pp \| tg` · Recall) | `16K` (`pp \| tg`) | `32K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` / `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M` + PLE + `DFlash-2 v2.5`) | `89.79 \| 32.36` (`pk 56.35` · **`50.6 MiB`**, `-28.3%`) | `82.21 \| 15.36` (`pk 32.18` · **`3/3`**, SHA exact) | `74.66 \| 22.46` (`pk 36.22`) | **`79.17 \| 31.32`** (`pk 38.03`) | **`78.76 \| 30.70`** (`pk 46.23`) | `128K`: **`69.05 \| 25.12`** (`150.6 MiB`, `hot 60.6 MiB`) · **`256K`**: **`56.64 \| 21.39`** (`pk 31.81`, `hot 61.0 MiB`, SHA exact) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3`) | **`190.44 \| 77.88`** (`pk 86.96` · **`71.8 MiB`**, `-28.1%`; opt-in `CoPrune-12`: **`86.49`, `pk 95.10`**, SHA exact) | **`150.81 \| 19.71`** (`pk 37.35` · **`3/3`**, `+3.5%` vs v2.4.1, SHA exact) | **`134.38 \| 30.97`** (`pk 34.26`) | **`115.05 \| 34.36`** (`pk 46.98`) | `63.50 \| 9.34` (`pk 19.99`, `hot 112.9 MiB`, `hit 100%`) | `128K` (`v2.0` MFlashKV): `46.8 \| 11.7` (`-84.1%` KV) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFlash-2`, Exact 3-pass default) | **`53.04 \| 23.05`** (`+11.5% pp` vs v2.4.1, `pk 38.73`) | **`42.54 \| 7.25`** (`pk 15.84` · **`3/3` exact**) | **`39.98 \| 19.20`** (`pk 26.41`, `hot 96.9 MiB`) | `39.90 \| 8.13` (`pk 15.82`, `hot 96.9 MiB`) | `22.7 \| 14.9` (`v2.0`) | `128K` (`v2.0`): `31.9 \| 9.9` (`-84.4%` KV) |

| Device RAM Tier | Recommended Tarkh v2.4.3 1-Click Turnkey Bundle | Bundle Contents & Architecture | Target Notes |
|---|---|---|---|
| **6-8 GB Phones & 8 GB iPhones** | **`MiniCPM5-15B-A2.5B`** *(or compact `Nanbeige4.3-3B` `1.65 GiB` for 4-6 GB devices)* | **`3.66 GiB` (`v2.1-S`) / `4.04 GiB`** `.tarkh` + `EAGLE-3` / `DSpark-Q4` + Auto Hybrid Vulkan + `K4V4 + AdapBinKV` | Up to **`77.9-86.5 tok/s`** short-context, **`34.4 tok/s`** @ `32K`, **`150.8 tok/s`** `4.6K` prefill, **`-28.1%`** KV RAM |
| **12 GB Flagships** *(Galaxy S24/S25 Ultra, SD8 Gen 2/3/Elite, Pixel 9 Pro)* | **`Qwen4-35B-A3B · v2.1-M`** *(or **`Inkling-2-Mini`** `5.79 / 6.63 GiB`)* | **`7.96 GiB`** `.tarkh` (`M-NEON`, 35B MoE `256E`, 0% pruned) + `5.07 GiB` `pread` PLE + `DFLASH-2` + Lazy Vision `mmproj` (`0.57 GiB`) | Full **`0.5K -> 256K`** on 12 GB RAM (`31.3 tok/s` @ `32K`, `25.1 tok/s` @ `128K`, **`21.4 tok/s` @ `256K`**, `61.0 MiB` hot KV RAM, `16/16` tool-calling) |
| **16 GB+ Phones / Tablets** | **`Qwen4-35B-A3B · v2.1-L`** | **`11.33 GiB`** (`TVQ3 + TVQ2.5`, **`98.0%` of BF16**) + PLE + `DFLASH-2` + Lazy Vision | Full-RAM resident (`0` page faults) + `256K` `MFlashKV-Edge v3.2 Elastic` + `159 ms` `.kvcache` restore |

- **Automatic `TARKH-MFlashKV-Edge v2` (Zero Opt-In)**: Combines `Block-16 BinKV-Q4` with `4 KiB`-aligned native `f2fs` (Android) / `APFS` (iOS) unlinked spill and **Lazy Geometric KV**, proven **`0-ULP` (`0.000000e+00`) bit-exact** across all 4 `.tarkh` models, recalling exact `AMBER-FALCON-9421` on Vault-7 (`6,146` tokens, `67%` spilled) with **`95.6×` lower read amplification** (`1,559.23 → 16.30 MiB`).
- **Automatic Quanta Hot-Expert RAM Pool**: On 8–12 GB Android phones and iPhones, Tarkh pins hot MoE experts in anonymous RAM (`RssAnon`) and reads cold experts via zero-pollution `::pread()` (`POSIX_FADV_DONTNEED` on Android; `F_NOCACHE` + `os_proc_available_memory()` strict Jetsam safety floor on iOS) : preventing `kswapd` thrashing and OOM kills with `0-ULP` exact parity.
- **Automatic Dual-ISA Dispatch**: Bundles both `libquanta_core.so` (ARMv8.2-A `dotprod+fp16`) and `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) and selects the fastest safe engine automatically.
- **Power Profiles (`Eco` / `Balanced` / `Max`) & Thermal Protection**: Defaults to **`Balanced`** (efficiency sweet spot). When your phone warms up, Tarkh shows an in-chat thermal banner with a 1-tap **`Switch to Eco`** button to stabilize clocks and keep battery temperature comfortable. *(Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release.)*

---

## 2. Step-by-Step Installation (60 Seconds)

### Step 1: Install the Android APK (or iOS `.ipa`)
1. Download **`Tarkh-v2.4.3-arm64.apk`** from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (or install via `adb install -r Tarkh-v2.4.3-arm64.apk`).
2. Allow **Install unknown apps** if prompted, then launch **Tarkh**. Your system language is auto-detected across **16 fully localized languages** (tap the top-bar language badge anytime to switch between English, Français, 简体中文, and more).
3. *Using an iPhone?* See [docs/IOS-EXPERIMENTAL.md](IOS-EXPERIMENTAL.md) for the native `QuantaCore.xcframework` iOS Beta build.

### Step 2: 1-Click Turnkey Gallery Bundles (All Companion Files Together · Zero-Overwrite Repair)
Open **Models → Catalog** (or tap **Install best model** on the empty chat screen) to install complete **1-Click Turnkey Gallery Bundles** filtered to your device's real RAM (also triggerable remotely from **Tarkh Desktop** over USB-C!):
- **All Associated Files in 1 Click (No Guesswork)**: Tapping **Download** automatically queues **every file required for peak speed and quality together in one tap**, **`Qwen4-35B-A3B` (`v2.1-M / v2.1 / v2.1-L / v2.1-XL`)** pulls Base `.tarkh` + mandatory `qwen4_ple.tarkh` (`5.07 GiB` `pread` PLE table) + `DFLASH-2 v2.1` drafter (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`)**; **`MiniCPM5-15B`** pulls Base `.tarkh` + `EAGLE-3` drafter (`0.03 GiB`); **`Inkling-2-Mini`** pulls Base `.tarkh` + `DFLASH-2` drafter (`0.21 GiB`).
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
