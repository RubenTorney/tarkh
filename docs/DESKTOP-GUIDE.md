# Tarkh Desktop v2.5 Guide (`tarkh-desktop`: Linux, macOS, Windows & Raspberry Pi 5)

**Tarkh Desktop v2.5** (`tarkh-desktop`) is an ultra-light, Swiss-monochrome desktop workspace and local OpenAI-compatible gateway written in **pure Rust `std` (zero external crates, `1.7-2.2 MiB` static binary, `< 6 MiB` RSS, `83/83` Rust unit tests)**. It runs natively on **Linux (`x86_64` / `aarch64` / `armv7`)**, **macOS (Apple Silicon & Intel)**, **Windows (`x86_64`)**, and **Raspberry Pi 5 (`8 GB` & `16 GB`)**, connecting seamlessly to a local `quanta_core v2.5` engine, a Tarkh smartphone over **1-Tap USB-C Pairing** or **Bluetooth**, or a headless LAN Raspberry Pi 5 / **TarkhOS v0.2.5** appliance.

<p align="center">
  <img src="assets/screenshots/desktop-v25-live.png" width="96%" alt="Tarkh Desktop v2.5 Swiss-Monochrome Welcome, Hardware Doctor & Live Workspace" />
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/screenshots/i18n/desktop-fr-live.png" width="100%" alt="Tarkh Desktop v2.5 (Français)" /><br/>
      <sub><b>Français (v2.5)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/i18n/desktop-zh-CN-live.png" width="100%" alt="Tarkh Desktop v2.5 (简体中文)" /><br/>
      <sub><b>简体中文 (v2.5)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="assets/screenshots/i18n/desktop-ar-live.png" width="100%" alt="Tarkh Desktop v2.5 (العربية RTL + LTR Code)" /><br/>
      <sub><b>العربية (RTL + LTR Code)</b></sub>
    </td>
  </tr>
</table>

> All 16 native desktop locales (`en, fr, zh-CN, zh-TW, ja, ko, es, pt, ru, de, it, vi, id, th, hi, ar`) are available in `docs/assets/screenshots/i18n/desktop-<lang>-live.png`.

---

## 1. Key Capabilities in Tarkh Desktop v2.5 (R2b)

- **`MiniCPM-o 5.5` Sub-1s CPU Vision, Open-Media KV Prewarm & 1-Pass Full-Duplex (`AVX2+FMA 4r x B=8` + Official `DSpark-Q4` `k=3, pmin=0.55`)**: Fused AVX2+FMA `Pre32` Vision & Q4 kernels + 4Q-Tiled Flash-ViT MHA cut CPU HD-OCR ViT encoding **`4.75x`** on Ryzen 5 5600X (`4,706 -> 991 ms`, `4/4` EXACT), cut live frame switch ViT **`5.10x`** (`1,731 -> 340 ms`), cut Classic Chat photo TTFT **`6.72x`** (`2,431 -> 361.7 ms`, `91/118` cached tokens) via preemptible `open_media_prefix` KV prewarm, and boost bit-exact 4-domain DSpark decode to **`27.02 t/s` (`33.78 t/s` prose, `+37.2%`)**.
- **Auto-Discovery for `DSpark-Q4`, `Q8_0-Pad32` Vision & Live `.steer` Sidecars**: `tarkh-desktop` automatically pairs `MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk` (`k=3, pmin=0.55`), `MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf`, and `--moe-layer-k 6,6,6` with zero manual flags, and exposes instant live `.steer` (Uncensored) toggling + standalone `Abliterated` bundles.
- **Zero-Opt-In `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2` & Exact MiniCPM5 FP16 KV**: Local `quanta_core` launches automatically wire optimal KV quantization (`K4V4 + BinKV-Q4` on `MiniCPM-o 5.5` and `Qwen4-35B`; exact FP16 / `MFlashKV-Q8` on `MiniCPM5-15B`; lossless 3-pass on `Inkling-2-Mini`).
- **Balanced `2x2` Swiss-Monochrome Welcome Modal & `?` In-App Help/FAQ Center (16 Languages)**: First-run users choose cleanly between **Run on this computer** (with 1-click **2-second Hardware Audit**, fully localized in French & all 16 languages), **Use my Tarkh Phone (USB-C / QR)**, or **Connect Raspberry Pi 5 (TarkhOS v0.2.5 LAN)**.

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_live_duplex_r2b.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 R2b Desktop x86_64, S24 Ultra and Pi 5 Benchmarks" />
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/screenshots/desktop-welcome-fr.png" width="100%" alt="Tarkh Desktop 3-Card Guided Welcome Modal (FR)" /><br/>
      <sub><b>3-Card Guided Welcome (FR)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/screenshots/desktop-help-faq-en.png" width="100%" alt="Tarkh Desktop In-App Help & Searchable FAQ (EN)" /><br/>
      <sub><b>Searchable Help & FAQ (EN)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/screenshots/desktop-welcome-en.png" width="100%" alt="Tarkh Desktop 3-Card Guided Welcome Modal (EN)" /><br/>
      <sub><b>3-Card Guided Welcome (EN)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/screenshots/desktop-help-faq-ar.png" width="100%" alt="Tarkh Desktop In-App Help & FAQ (Arabic RTL)" /><br/>
      <sub><b>Help & FAQ (العربية RTL)</b></sub>
    </td>
  </tr>
</table>
- **Zero-Crate `1.7 MiB` Pure Rust Binary & Clean Desktop Teardown**: Compiles in seconds with standard `cargo build --release` and zero third-party crate dependencies; ships static musl builds for Linux PCs and Raspberry Pi (`aarch64` / `armv7`). On exit or backend switch, **clean Desktop teardown** gracefully stops any managed `quanta_core` child processes, releases local/gateway ports, and closes active USB-C/bridge sessions with zero orphan processes or stale temp files.
- **1-Click Turnkey Gallery Bundles (Local & USB-C Remote Bridge)**: Browse and install complete Tarkh v2.5 champion bundles in a single click, either locally on Linux/macOS/Windows/Pi 5 or remotely onto your paired Android phone over the **USB-C Remote Bridge**. **`MiniCPM-o 5.5`** pulls Base (`7.59` or `9.05 GiB`) + `DSpark-Q4` (`0.27 GiB`) + `Q8_0-Pad32` Vision (`0.57 GiB`); **`Qwen4-35B-A3B`** pulls Base (`7.96` or `8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` (`0.21 GiB`) + Lazy Vision `mmproj` (`0.57 GiB`) all in one step.
- **Automatic `TARKH-MFlashKV-Edge v3.2 Elastic` & `256K` Remote Context Support**: Runs `TARKH-MFlashKV-Edge` (`Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs` / `APFS` / NVMe unlinked spill) **100% automatically (zero opt-in)** locally and supports full **`256K` (`262,144`-token) remote contexts** seamlessly over USB-C, LAN, and Bluetooth without client truncation or timeout stalls.
- **Hardened Local Security**: Per-session Bearer authentication on non-loopback binds (`--server-token`), strict **CSP-sandboxed HTML preview**, and **1-Tap USB-C Pairing** (6-digit confirmation code on your phone minting a revocable per-PC 256-bit Bearer token, zero unauthenticated access).
- **Web Search & Deep Research Harness V2 (Zero API Key, SSRF-Hardened)**:
  - **Quick Search (`8` sources)** & **Deep Research (`12–16` sources, 2-round parallel query expansion)** across DuckDuckGo, Wikipedia, optional user SearXNG, plus **strict topic-gated developer/research providers** (Hacker News, GitHub, arXiv queried only when the prompt is technical/scientific, never cluttering general queries).
  - **Entity-preserving query cleaning**, **query-focused Readability full-page excerpt reranking** on top pages, strict **SSRF IP-blocklist** protection (blocking loopback, private LAN, link-local, cloud metadata, and obfuscated IPs), and **native desktop completion notifications** (`Deep Research ready`) when a long synthesis finishes in the background.
- **Long-Context Productivity (`Auto-Compact` + `/compact`)**: Automatic context compaction at **`80%`** capacity (plus manual **Compact** button and `/compact` command), preserving recent turns verbatim while collapsing older history into a clean memory card.
- **Lazy Vision (`--mmproj`, `0 ms` / `0 MiB` Boot & Idle)**: Automatically wires `mmproj-*.gguf` alongside Qwen4's turnkey bundle while keeping the 27-layer ViT encoder completely unmapped (`0 ms` boot overhead, `0 MiB` idle RAM) until the first image or screenshot is dropped into chat 100% offline.
- **Live Diagnostic Cockpit & 2-Second Hardware Doctor (`./quanta_core --doctor`)**: Click **Run Hardware Audit** right on the Desktop onboarding screen (or run `./quanta_core --doctor`) to measure real RAM bandwidth (`GB/s`), physical cores (deduplicating x86 SMT), free RAM, and Vulkan GPU acceleration, automatically choosing **Pure CPU vs. Hybrid Vulkan**, optimal thread count, power profile (`Eco / Balanced / Max`), and the exact recommended **Tarkh v2.1 model tier** (`Compact / S / M / L / XL`) for CPU-only laptops or 4 GB tiny-VRAM GPUs.
- **1-Click Opt-In GitHub Benchmark & Bug Reporting**: Generates privacy-safe anonymized `tarkh-bench-report-v2` JSON (zero prompts, zero file contents, zero serials) ready for [`hardware-bench.yml`](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) and opens GitHub synchronously (popup-blocker safe on Chromium `--app=` / Wayland / Hyprland).
- **Isolated `~/TarkhWorkspace` + Multi-File Editor + 16-Language UI**: Tabbed code editor (`Ctrl+S`), `@file` context pinning (`+ctx`), 1-click Diff & Apply + Undo, 16-language interface (including **English, Français, 简体中文**), opt-in browser Speech-to-Text (off by default), and a built-in local OpenAI gateway for **OpenCode**, **Claude Code**, **Cline / Roo**, and **`curl`**.

---

## 2. Verified Live, Vision R2b & `TARKH-MFlashKV-Edge v3.2` Throughput (`v2.5`)

| Host / Compute Mode | Model (`.tarkh` 1-Click Bundle) | Verified Throughput (`pp \| tg` / Live Latency) | Notes (`v2.5 R2b`, Zero Opt-In) |
|---|---|---|---|
| **Linux Desktop (`Ryzen 5 5600X`, `6T AVX2+FMA`)** | **`MiniCPM-o 5.5` (`Q8_0-Pad32` + `DSpark k=3`)** | **4-Dom DSpark: `27.02 t/s`** (`33.78` prose, bit-exact) · **HD-OCR ViT: `991 ms` (sub-1s CPU, `4/4`)** · **Live ViT: `340 ms` (`5.1x`)** · **Barge-In: `211 ms`** · **Voice: `239 ms`** | `0.0 MiB` swap · `0` majflt · `35 C` · 1-Pass `<unit>` Duplex |
| **Raspberry Pi 5 (`16 GB`, Stock OS & TarkhOS v0.2.5)** | **`MiniCPM-o 5.5 v2-S`** (`7.59 GiB`, `k=6`) | **Live R2b:** `9.3 t/s` (`+39%`), Barge-In **`465 ms`**, Voice **`521 ms`**, HD-OCR TTFT **`1,847 ms`** · **128K CE:** **`28.94 -> 23.36 t/s`** (`100%` hit) | Zero PLE shard · `0.0 MiB` swap · `70.5 C` |
| **Raspberry Pi 5 (`16 GB`, TarkhOS v0.2.5 `Smart OC v2`)** | **`Qwen4-35B-A3B-Tarkh-v2.1-M`** (`7.96 GiB*`) | `0.5K`: **`40.76 \| 31.92`** (`pk 34.36`, `50.6 MiB`) · `32K`: **`37.68 \| 27.10`** · `128K`: **`32.95 \| 22.61`** (`150.6 MiB`) · **`256K`: `30.28 \| 19.46 t/s`** (JSON `10.53`) | `0%` pruned 256E · `Throt=0x0` 12/12 · `4.6K` `3/3` needles SHA exact · `0 MiB` swap |
| **Desktop via USB-C -> Galaxy S24 Ultra (`12 GB`)** | **`MiniCPM-o 5.5 v2-S`** (`7.59 GiB` + `Pad32` + `DSpark`) | **Turn 1 Live Video: `629 ms` (`25.4 t/s`)** · **Switch ViT: `223 ms`** · **Barge-In: `271 ms` (`22.0 t/s`)** · **HD-OCR: `758 ms` (`4/4` @ `25.3 t/s`)** · **Voice: `238 ms`** | `27.8 C` batt · `0` majflt · Zero-loss Tier-2 `p = 1.0000` at `k=6` |
| **Desktop via USB-C -> Galaxy S24 Ultra (`12 GB`)** | **`Qwen4-35B-A3B`** (`7.96 GiB*`) / **`MiniCPM5-15B`** (`4.04 GiB`) | **Qwen4**: `0.5K` `89.79 \| 32.36`, `128K` **`69.05 \| 25.12`**, **`256K` `56.64 \| 21.39`** · **MiniCPM5**: `0.5K` **`190.44 \| 77.88`**, `32K` **`115.05 \| 34.36`** | 4-sensor gated (`batt <= 35.0 C`), `< 0.3 ms` USB-C overhead · 100% SHA-256 bit-exact |

> *(Note: Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release; Tarkh Desktop, Tarkh Mobile, and TarkhOS Terminal Edition are the official v2.5 interactive workspaces.)*

---

## 3. Installation & Quickstart by Platform

### Linux (`x86_64` PC / Laptop / Chromebook Crostini)
Download the static binary from [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) or build from source in ~3 seconds:
```bash
cd tarkh_desktop
cargo build --release
./target/release/tarkh-desktop --self-test

# Launch connected to a USB-C Tarkh phone (1-Tap Pairing) or local quanta_core:
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

### macOS (Apple Silicon M1–M4 & Intel)
```bash
# Build quanta_core natively + tarkh-desktop
clang++ -std=c++20 -O3 -mcpu=native -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --mode quanta --workspace ~/TarkhWorkspace
```

### Windows (`x86_64`, Native Rust)
Build with MSVC Rust (`rustup`) : zero external crates required:
```powershell
cd tarkh_desktop
cargo build --release
.\target\release\tarkh-desktop.exe --backend http://127.0.0.1:8080 --mode usb
```
*(Connect your Android phone over USB-C with `adb forward tcp:8080 tcp:8080`, or point `--backend` to a Raspberry Pi 5 / local `quanta_core` server on your LAN.)*

### Raspberry Pi 5 (`8 GB` & `16 GB`)
- **Pi 5 8 GB**: Run **`MiniCPM5-15B-A2.5B-Tarkh-v2` (`4.04 GiB`)** or **`Nanbeige4.3-3B-Tarkh-v2` (`1.65 GiB`)** 100% resident in RAM, or let the automatic **Quanta Hot-Expert RAM Pool** stream larger MoE models safely without swap thrashing.
- **Pi 5 16 GB**: Run all four v2.0 `.tarkh` champions (including 0%-pruned **`Qwen4-35B-A3B`** `8.79 GiB`) locally alongside `tarkh-desktop` as a 24/7 LAN workspace & OpenAI gateway:

```bash
# Headless LAN server + dedicated IDE OpenAI gateway on port 8081:
./tarkh-desktop-linux-aarch64 \
  --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```
See [docs/RASPBERRY-PI.md](RASPBERRY-PI.md) for the complete 1-command Raspberry Pi 5 setup.

---

## 4. Command-Line Options Reference

| Flag | Default | Description |
|---|---|---|
| `--host <ADDR>` | `127.0.0.1` | Bind address (use `0.0.0.0` for headless LAN / Raspberry Pi 5; automatically enforces `--server-token`). |
| `--port <N>` | `4173` | Desktop UI + API + OpenAI proxy port. |
| `--gateway-port <N>` | *(none)* | Optional dedicated OpenAI gateway port (e.g. `8081` for VS Code / OpenCode / Claude Code). |
| `--workspace <DIR>` | `~/TarkhWorkspace` | Isolated workspace directory for the multi-file editor. |
| `--backend <URL>` | `http://127.0.0.1:8080` | Upstream `quanta_core` or Tarkh Phone URL. |
| `--mode <MODE>` | `usb` | Backend mode preset: `usb`, `wifi`, `bt`, `quanta`, or `custom`. |
| `--api-key <KEY>` | *(from pairing)* | Bearer API key for Tarkh Phone or upstream OpenAI server (auto-saved after 1-Tap USB-C Pairing). |
| `--server-token <TOK>` | *(auto-generated)* | Bearer token protecting non-loopback binds. |
| `--serve-only` | `off` | Headless OpenAI gateway mode (no UI browser tab). |
| `--no-open` | `off` | Start web UI server without launching a local browser window. |
| `--self-test` | `off` | Run built-in automated end-to-end verification tests and exit. |

---

## 5. Connecting Coding Agents (`OpenCode`, `Claude Code`, `Cline / Roo`)

Open the **Server & IDE** drawer inside Tarkh Desktop to copy ready-to-use snippets pointing at your local gateway (`http://127.0.0.1:4173/v1` or `http://127.0.0.1:8081/v1`). See [docs/USB-COMPUTE-SERVER.md](USB-COMPUTE-SERVER.md) for complete `opencode.json` and `litellm` / Claude Code configurations.

---

## 6. Document Studio, In-App Web Reader & Zero-Root Laptop Guard (`v2.2.1`)
- **Zero-Root Laptop Thermal & Frequency Guard**: Automatically detects laptops (`/sys/class/power_supply/BAT*`, DMI chassis type, or MacBook) with zero overhead on desktops and Raspberry Pi 5. Stays at 100% speed during prefill and cool bursts, then applies smooth C-state micro-breathers, dynamic 1-core shedding at the thermal knee, and RAII `intel_pstate` / `cpufreq` EPP / `powerprofilesctl` curbing on sustained heat (always restored cleanly on exit).
- **Document Studio (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, Markdown `.md`, CSV)**: Click **Document Studio** on any assistant reply to preview formatted Word pages, scrollable Excel tables, or 16:9 PowerPoint slide decks live inside Tarkh Desktop and download real OpenXML files with zero external dependencies. Attach `.docx`, `.xlsx`, `.pptx`, `.md`, or `.csv` files directly from the composer and tap any attachment chip to inspect it in-app.
- **In-App Web Source Reader & 16-Language Response Lock**: Clicking any Web Search or Deep Research source chip opens Tarkh's clean Swiss-monochrome reader modal without leaving your workspace, while locking responses to your selected UI language across all 16 locales.
- **Beginner Welcome Guide, `?` Help/FAQ & RAM-Aware Zero-Write SSD KV Pool (`v2.4.3`)**: Click **`?`** in the header (or **Help & Guide / Starter Guide** in the sidebar) for instant 16-language guidance, and enjoy automatic RAM-aware `MFlashKV-Edge` hot-pool sizing (`>64K` Qwen4 / `>32K` MiniCPM5 in lazy RAM with `0 bytes` written to SSD on `16 GB` Pi 5 & Macs, `>128K` on `24+ GB` workstations). See our [Privacy Policy](PRIVACY-POLICY.md) for full transparency.
