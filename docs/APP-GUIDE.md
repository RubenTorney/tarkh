# Tarkh Mobile App Guide — Installation, Setup & Daily Use (`v2.0`)

**Tarkh v2.0** is a 100% private, offline-first mobile AI workspace (`quanta_app/`, **16 languages** with full native localization including **English, Français, 简体中文** and instant top-bar switching) powered by our zero-dependency C++20 ARM64 inference engine (`quanta_core` + self-contained **`.tarkh` (`TARKH001`)** native format). It runs our four frozen 0%-pruned Tarkh v2.0 champions — **`Qwen4-35B-A3B` (`8.79 GiB`)**, **`Inkling-2-Mini` (`6.63 GiB`)**, **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**, and **`Nanbeige4.3-3B` (`1.65 GiB`)** — completely on-device with zero cloud accounts, zero telemetry, and zero API keys.

<table>
  <tr>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.1 Android Live Workspace (English)" /><br/>
      <sub><b>Live Chat (EN)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.1 Android Live Workspace (Français)" /><br/>
      <sub><b>Espace Mobile (FR)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-share-usbc-v21.png" width="100%" alt="Tarkh v2.1 Unified USB-C & OpenCode Pairing Panel" /><br/>
      <sub><b>USB-C & OpenCode</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="assets/screenshots/mobile-gallery-v21.png" width="100%" alt="Tarkh v2.1 Ed25519 Signed Dynamic Model Hub" /><br/>
      <sub><b>Signed Model Hub</b></sub>
    </td>
  </tr>
</table>

---

## 1. RAM-Aware Model Guide & Automatic Per-Device Tuning

Tarkh v2.0 enforces a **zero-opt-in-flag UX**: **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs` / `APFS` unlinked spill, `0-ULP` bit-exact), **Lazy Geometric KV**, **Lazy Vision (`0 ms` / `0 MiB` boot & idle)**, the **Quanta Hot-Expert RAM Pool**, lossless **Prompt-Lookup**, **Persistent `.kvcache` prefix caching**, **Adreno 750 Vulkan Hybrid prefill**, and **Adaptive Speculative Guard** are wired **100% automatically by default** behind clean **`Eco / Balanced / Max`** power profiles.

| Device RAM Tier | Recommended Tarkh v2.0 1-Click Turnkey Bundle | Bundle Contents & Architecture | Verified Fan-Cooled S24 Ultra (`12 GB`, 2× Fans, `batt 27.0–31.4 °C`, Zero Opt-In) |
|---|---|---|---|
| **4–6 GB Phones & 6 GB iPhones** | **`Nanbeige4.3-3B · Tarkh v2.0`** *(+ optional compact GGUF agents `0.40–1.29 GB`)* | **`1.65 GiB`** `.tarkh` (`3.40 bpw`, 4.17B 2×22L Dense) + `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** Tool-Calling · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`** (`kv 72.5 MiB`) · `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`**) |
| **8 GB Phones & 8 GB iPhones** | **`MiniCPM5-15B-A2.5B · Tarkh v2.2.1`** | **`4.04 GiB`** `.tarkh` (`2.31 bpw`, 15B MoE `160E`, 0% pruned) + `0.03 GiB` `EAGLE-3` Tree-4 + Auto Hybrid Adreno 750 | `131K` MFlashKV (`0-ULP` bit-exact): **FR Chat `34.7 t/s` (`93.6 t/s` peak)** · **EN Code `39.3 t/s` (`83.9 t/s` peak)** · **Code Edit `38.5 t/s`** · **`1.56K` Hybrid Prefill `163.0 t/s`** · **`4.65K` Prefill `154.8 t/s`** (`0` majflt, `106.3 MiB` KV) · `256K`: `28.6 | 8.2 t/s` (`-87.6%` KV) |
| **12 GB Flagships** *(Galaxy S24/S25 Ultra, SD8 Gen 2/3/Elite, Pixel 9 Pro)* | **`Qwen4-35B-A3B · Tarkh v2.0`** *(or **`Inkling-2-Mini · Tarkh v2.0`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`)* | **`8.79 GiB`** `.tarkh` (`2.15 bpw`, 35B MoE `256E`, 0% pruned) + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`pp 69.8 \| tg 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`** (`-35%`) · `32K`: **`65.4 \| 19.6`** (`-64%`) · `64K`: **`60.6 \| 17.4`** (`-78%`, `2.0×`) · `128K`: **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%`**) · **`256K`: `49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`**) · Live JSON **`28.4`** / Code **`22.7 t/s`** · `K=6+Eq.4` **`GSM8K-50 94.0%`** · **Inkling-2**: `0.5K` **`22.9 \| 23.1`**, `64K` **`22.7 \| 14.9`**, `128K` **`31.9 \| 9.9 t/s`** (`-84.4%` KV) |
| **16 GB+ Phones / Tablets** | **`Qwen4-35B-A3B · Tarkh v2.0`** *(Turnkey Bundle w/ Lazy Vision)* | **`8.79 GiB`** full-RAM resident + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision | `0` page faults · Full `256K` context via `TARKH-MFlashKV-Edge v2` + instant `.kvcache` restore (`159 ms`, `46.7×` faster TTFT) |

- **Automatic `TARKH-MFlashKV-Edge v2` (Zero Opt-In)**: Combines `Block-16 BinKV-Q4` with `4 KiB`-aligned native `f2fs` (Android) / `APFS` (iOS) unlinked spill and **Lazy Geometric KV** — proven **`0-ULP` (`0.000000e+00`) bit-exact** across all 4 `.tarkh` models, recalling exact `AMBER-FALCON-9421` on Vault-7 (`6,146` tokens, `67%` spilled) with **`95.6×` lower read amplification** (`1,559.23 → 16.30 MiB`).
- **Automatic Quanta Hot-Expert RAM Pool**: On 8–12 GB Android phones and iPhones, Tarkh pins hot MoE experts in anonymous RAM (`RssAnon`) and reads cold experts via zero-pollution `::pread()` (`POSIX_FADV_DONTNEED` on Android; `F_NOCACHE` + `os_proc_available_memory()` strict Jetsam safety floor on iOS) — preventing `kswapd` thrashing and OOM kills with `0-ULP` exact parity.
- **Automatic Dual-ISA Dispatch**: Bundles both `libquanta_core.so` (ARMv8.2-A `dotprod+fp16`) and `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) and selects the fastest safe engine automatically.
- **Power Profiles (`Eco` / `Balanced` / `Max`) & Thermal Protection**: Defaults to **`Balanced`** (efficiency sweet spot). When your phone warms up, Tarkh shows an in-chat thermal banner with a 1-tap **`Switch to Eco`** button to stabilize clocks and keep battery temperature comfortable. *(Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release.)*

---

## 2. Step-by-Step Installation (60 Seconds)

### Step 1 — Install the Android APK (or iOS Beta)
1. Download **`Tarkh-v2.0-arm64.apk`** from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (or install via `adb install -r Tarkh-v2.0-arm64.apk`).
2. Allow **Install unknown apps** if prompted, then launch **Tarkh**. Your system language is auto-detected across **16 fully localized languages** (tap the top-bar language badge anytime to switch between English, Français, 简体中文, and more).
3. *Using an iPhone?* See [docs/IOS-EXPERIMENTAL.md](IOS-EXPERIMENTAL.md) for the native `QuantaCore.xcframework` iOS Beta build.

### Step 2 — 1-Click Turnkey Gallery Bundles (All Companion Files Together · Zero-Overwrite Repair)
Open **Models → Catalog** (or tap **Install best model** on the empty chat screen) to install complete **1-Click Turnkey Gallery Bundles** filtered to your device's real RAM (also triggerable remotely from **Tarkh Desktop** over USB-C!):
- **All Associated Files in 1 Click (No Guesswork)**: Tapping **Download** automatically queues **every file required for peak speed and quality together in one tap** — **`Qwen4-35B-A3B` (`v2.1-M / v2.1 / v2.1-L / v2.1-XL`)** pulls Base `.tarkh` + mandatory `qwen4_ple.tarkh` (`5.07 GiB` `pread` PLE table) + `DFLASH-2 v2.1` drafter (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`)**; **`MiniCPM5-15B`** pulls Base `.tarkh` + `EAGLE-3` drafter (`0.03 GiB`); **`Inkling-2-Mini`** pulls Base `.tarkh` + `DFLASH-2` drafter (`0.21 GiB`).
- **Hard Missing-Companion Guard & Zero-Overwrite Repair**: If a model was downloaded manually from Hugging Face without a mandatory companion (such as `qwen4_ple.tarkh`) or without its speculative drafter, Tarkh **blocks loading broken Qwen4 weights** and shows an unmistakable **1-click `Download missing files` button** (both in the error banner and directly on the installed model card). Tapping it downloads **only** the missing companion files — **never overwriting or re-downloading existing files**.
- **Android `ForegroundService` & WakeLock**: Multi-gigabyte downloads run in `ModelDownloadService` (`dataSync` foreground service with partial WakeLock, Wi-Fi lock, and live progress notification with `%`, `MB/s`, `ETA`, and `Cancel`) — downloads continue smoothly with the screen off.
- **Resumable & ETag-Verified (`If-Range`)**: Automatically resumes interrupted transfers, handles HTTP `416` cleanly without re-downloading, retries transient drops with backoff (`2s → 5s → 10s`), and frees `.part` storage immediately on cancel.
- **Locale-Matched Compact Drafters**: Automatically pairs each model with its matching lossless `DFLASH-2` / `EAGLE-3` drafter (substituting compact 8K locale-specialized drafters when available for your active language).

**Zero-Copy Drop Folder (Optional for Local USB Transfers):** Copy `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` files directly into:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Then tap **Rescan** in **Models → Installed** — zero extra storage permissions and zero file duplication.

---

## 3. Core Tarkh v2.0 Features & How to Use Them

### Web Search & Deep Research Harness V2 (Zero API Key)
Keep Web **OFF** for 100% airplane-mode offline privacy, or toggle **Web** / **Deep Research** in the composer when you need fresh facts:
- **Quick Web Search (`8` sources)** & **Deep Research (`12–16` sources, 2-round query expansion)** — completely free with zero API keys required.
- **Harness V2 Intelligence**: Uses **entity-preserving query cleaning**, **strict topic-gated developer/research providers** (querying GitHub, Hacker News, and arXiv only for tech/coding/research prompts instead of polluting general queries), and **query-focused Readability full-page excerpt reranking** on top results.
- **Native Deep Research Completion Notifications**: Start a multi-source Deep Research synthesis, lock your screen or switch apps, and Android posts a native **`Deep Research ready`** notification as soon as the cited report finishes generating.

### Long Context (`256K`) via `TARKH-MFlashKV-Edge v2`, `.kvcache` & Auto-Compact
- **Automatic `TARKH-MFlashKV-Edge v2` (`0.5K → 256K`)**: `Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs`/`APFS` unlinked spill + **Lazy Geometric KV** cut `128K–256K` KV RAM by **`-84.1%` to `-90.3%`** (`0-ULP` bit-exact across all 4 models, **`95.6×` less `pread`** on Vault-7) — unlocking `256K` on 12 GB phones (`Qwen4-35B` `260.9 MiB`, `MiniCPM5-15B` `394.5 MiB`) and `128K` on `Nanbeige4.3-3B` (`-8.84 GiB` RAM) automatically with zero flags.
- **Persistent `.kvcache` Prefix Caching**: Resumes multi-turn conversations after switching apps or restarting in **`159 ms`** on Galaxy S24 Ultra (`46.7×` faster TTFT), with verified `0-ULP` interop with `MFlashKV-Edge v2`.
- **Auto-Compact (`80%` Threshold)**: When a long conversation reaches `80%` of the active context budget, Tarkh automatically compacts older turns into a concise memory block while **preserving the last 2 turns verbatim** — preventing mid-session context crashes.

### Lazy Vision (`--mmproj`, `0 ms` / `0 MiB` Boot & Idle)
- Included directly inside **`Qwen4-35B-A3B`'s 1-Click Turnkey Bundle** (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB` / `586 MiB`), the 27-layer ViT encoder stays completely unmapped at startup and during text-only chat (**`0 ms` boot overhead, `0 MiB` RAM**) until you attach your first photo, screenshot, chart, or document.
- Simply tap the image attachment button in the composer whenever you want 100% offline visual analysis — zero manual toggles or wasted RAM.

### Connect PC (USB-C) & Zero-Copy-Paste QR / 1-Tap Pairing
Tap the USB icon in the top bar (or **Models → Connect PC (USB-C)**):
- **Zero Unauthenticated Access**: Every `/v1/*` and `/tarkh/*` endpoint requires a valid `Authorization: Bearer <token>` header — even on loopback.
- **QR Code & 1-Tap Pairing (Web UI, Pi & OpenCode)**: Open `http://127.0.0.1:8080/` in your browser or run `python3 bin/tarkh-bridge.py --usb --pair-pi` (fastest ultra-light coding CLI with lean `SYSTEM.md` + `512`-token persistent `.kvcache` prefix caching) / `--pair-opencode` — either tap **Allow** on the 6-digit phone banner OR tap **Scan PC QR** in Tarkh to scan the QR code shown in your browser or terminal. Zero manual token copy-paste!
- **OLED Screen Lock (Full Speed) & Stop Guard**: Tap **OLED screen lock (full speed)** for a pure `#000000` black touch-locked shield (`~0.1 W` OLED power, keeping Android in `cpuset:/top-app` with full big-core & UFS speed). Locking the phone or pressing Back never kills the server silently — stopping always asks explicit confirmation.
- **1-Tap USB-C Pairing (Tarkh Desktop)** & **Bluetooth Continuity (`Host | Client`)**: Power a PC or tablet offline with revocable per-PC tokens. See [docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md) and [docs/DESKTOP-GUIDE.md](DESKTOP-GUIDE.md).

### Dual-Mode In-App Benchmarks & 1-Click Opt-In Community Reporting
Open **Models → Benchmark** to run realistic **Real Session KV (`2K→256K`)** or **Cold Lab Stress** tests directly on your phone, then optionally tap **Share my benchmark (GitHub)** to submit an anonymized `tarkh-bench-report-v1` JSON report to [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) (zero prompts, zero serials, zero private data) — helping Tarkh ship automatic per-device tuning profiles for your exact chip.

### Daily Workspace Polish
- **Effortless Copy & Non-Destructive Edit**: Every user message bubble supports free text selection (`SelectableText`), a 1-tap **Copy** button, and non-destructive **Edit** (works on any user message including the first turn — keeps the chat visible with an `Editing message · Cancel` bar until you hit Send).
- **Simple vs. Expert Mode (Persisted)**: Simple mode keeps the UI uncluttered; Expert mode reveals live `tok/s`, `TTFT`, KV cache hit %, ZRAM/RAM gauges, and manual calibration.
- **Memory-Safe Startup**: Checks real available RAM before auto-reloading the last model — showing a safe 1-tap **`Tap to load <model>`** banner if background apps occupy too much RAM.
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
