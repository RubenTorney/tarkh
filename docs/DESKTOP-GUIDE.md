# Tarkh Desktop v2.0 Guide (`tarkh-desktop` — Linux, macOS, Windows & Raspberry Pi 5)

**Tarkh Desktop v2.0** (`tarkh-desktop`) is an ultra-light, Swiss-monochrome desktop workspace and local OpenAI-compatible gateway written in **pure Rust `std` (zero external crates, `1.7 MiB` static binary, `< 6 MiB` RSS)**. It runs natively on **Linux (`x86_64` / `aarch64` / `armv7`)**, **macOS (Apple Silicon & Intel)**, **Windows (`x86_64`)**, and **Raspberry Pi 5 (`8 GB` & `16 GB`)** — connecting seamlessly to a local `quanta_core` engine, a Tarkh smartphone over **1-Tap USB-C Pairing** or **Bluetooth**, or a headless LAN Raspberry Pi 5.

<p align="center">
  <img src="assets/screenshots/desktop-live.png" width="96%" alt="Tarkh Desktop v2.0 Live Workspace, Code Editor, Web Search V2 & Live Diagnostic Cockpit" />
</p>

---

## 1. Key Capabilities in Tarkh Desktop v2.0

- **Zero-Crate `1.7 MiB` Pure Rust Binary & Clean Desktop Teardown**: Compiles in seconds with standard `cargo build --release` and zero third-party crate dependencies; ships static musl builds for Linux PCs and Raspberry Pi (`aarch64` / `armv7`). On exit or backend switch, **clean Desktop teardown** gracefully stops any managed `quanta_core` child processes, releases local/gateway ports, and closes active USB-C/bridge sessions with zero orphan processes or stale temp files.
- **1-Click Turnkey Gallery Bundles (Local & USB-C Remote Bridge)**: Browse and install complete Tarkh v2.0 champion bundles in a single click — either locally on Linux/macOS/Windows/Pi 5 or remotely onto your paired Android phone over the **USB-C Remote Bridge**. **`Qwen4-35B-A3B`'s 1-Click Turnkey Bundle** includes Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`)** all in one step.
- **Automatic `TARKH-MFlashKV-Edge v2` & `256K` Remote Context Support**: Runs `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs` / `APFS` / NVMe unlinked spill + **Lazy Geometric KV**) **100% automatically (zero opt-in)** locally and supports full **`256K` (`262,144`-token) remote contexts** seamlessly over USB-C, LAN, and Bluetooth without client truncation or timeout stalls.
- **Hardened Local Security**: Per-session Bearer authentication on non-loopback binds (`--server-token`), strict **CSP-sandboxed HTML preview**, and **1-Tap USB-C Pairing** (6-digit confirmation code on your phone minting a revocable per-PC 256-bit Bearer token — zero unauthenticated access).
- **Web Search & Deep Research Harness V2 (Zero API Key, SSRF-Hardened)**:
  - **Quick Search (`8` sources)** & **Deep Research (`12–16` sources, 2-round parallel query expansion)** across DuckDuckGo, Wikipedia, optional user SearXNG, plus **strict topic-gated developer/research providers** (Hacker News, GitHub, arXiv queried only when the prompt is technical/scientific — never cluttering general queries).
  - **Entity-preserving query cleaning**, **query-focused Readability full-page excerpt reranking** on top pages, strict **SSRF IP-blocklist** protection (blocking loopback, private LAN, link-local, cloud metadata, and obfuscated IPs), and **native desktop completion notifications** (`Deep Research ready`) when a long synthesis finishes in the background.
- **Long-Context Productivity (`Auto-Compact` + `/compact`)**: Automatic context compaction at **`80%`** capacity (plus manual **Compact** button and `/compact` command), preserving recent turns verbatim while collapsing older history into a clean memory card.
- **Lazy Vision (`--mmproj`, `0 ms` / `0 MiB` Boot & Idle)**: Automatically wires `mmproj-*.gguf` alongside Qwen4's turnkey bundle while keeping the 27-layer ViT encoder completely unmapped (`0 ms` boot overhead, `0 MiB` idle RAM) until the first image or screenshot is dropped into chat 100% offline.
- **Live Diagnostic Cockpit & 2-Second Hardware Doctor (`./quanta_core --doctor`)**: Click **Run Hardware Audit** right on the Desktop onboarding screen (or run `./quanta_core --doctor`) to measure real RAM bandwidth (`GB/s`), physical cores (deduplicating x86 SMT), free RAM, and Vulkan GPU acceleration — automatically choosing **Pure CPU vs. Hybrid Vulkan**, optimal thread count, power profile (`Eco / Balanced / Max`), and the exact recommended **Tarkh v2.1 model tier** (`Compact / S / M / L / XL`) for CPU-only laptops or 4 GB tiny-VRAM GPUs.
- **1-Click Opt-In GitHub Benchmark & Bug Reporting**: Generates privacy-safe anonymized `tarkh-bench-report-v2` JSON (zero prompts, zero file contents, zero serials) ready for [`hardware-bench.yml`](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) and opens GitHub synchronously (popup-blocker safe on Chromium `--app=` / Wayland / Hyprland).
- **Isolated `~/TarkhWorkspace` + Multi-File Editor + 16-Language UI**: Tabbed code editor (`Ctrl+S`), `@file` context pinning (`+ctx`), 1-click Diff & Apply + Undo, 16-language interface (including **English, Français, 简体中文**), opt-in browser Speech-to-Text (off by default), and a built-in local OpenAI gateway for **OpenCode**, **Claude Code**, **Cline / Roo**, and **`curl`**.

---

## 2. Verified Live & `TARKH-MFlashKV-Edge v2` Throughput

| Host / Compute Mode | Model (`.tarkh` 1-Click Bundle) | Verified Throughput (`pp \| tg`) | Notes (`TARKH-MFlashKV-Edge v2`, Zero Opt-In) |
|---|---|---|---|
| **Raspberry Pi 5 (`16 GB`, Local `quanta_core`)** | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) | **`128K`: `7.96 t/s` JSON** (`kv 70.6 MiB`, `0` swap) · Live Desktop **`pp 21.6` / `10.58 t/s`** summary | `0%` pruned 256E · `K=6+Eq.4`: `24.00 t/s` Q1 `pp` / `7.19 t/s` `B=1` |
| **Raspberry Pi 5 (`16 GB`, Local `quanta_core`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | **`9.32 t/s` flat** live Desktop (`17.84 t/s` `EAGLE-3`) | Smooth sustained live UI SSE streaming (also fits full-RAM on **Pi 5 8 GB**!) |
| **Desktop via USB-C → Galaxy S24 Ultra (`12 GB`)** | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*` + Lazy Vision) | `0.5K`: **`69.8 \| 22.0`** · `16K`: **`66.6 \| 19.5`** · `64K`: **`60.6 \| 17.4`** · `128K`: **`59.9 \| 17.0`** (`-85.0%` KV) · **`256K`: `49.9 \| 11.2 t/s`** (`-88.5%` / `-2.0 GiB` KV) | Fan-cooled (`batt 27.0–31.4 °C`), `< 0.3 ms` USB-C overhead · Live JSON **`28.4`** / Code **`22.7 t/s`** · `GSM8K-50 94.0%` |
| **Desktop via USB-C → Galaxy S24 Ultra (`12 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | `0.5K`: **`136.8(pk) / 79.0 \| 41.5 (39.9)`** · `16K`: **`87.8 \| 49.3`** · `64K`: **`63.5 \| 32.8`** · `128K`: **`46.8 \| 11.7`** (`-84.1%`) · **`256K`: `28.6 \| 8.2 t/s`** (`-87.6%`) | `< 0.3 ms` USB-C loopback overhead; `256K` remote context supported seamlessly |
| **Desktop via USB-C → Galaxy S24 Ultra (`12 GB`)** | **`Inkling-2-Mini`** (`6.63 GiB`) / **`Nanbeige4.3-3B`** (`1.65 GiB`) | **Inkling-2**: `0.5K` **`22.9 \| 23.1`**, `128K` **`31.9 \| 9.9`** (`-84.4%` KV) · **Nanbeige**: `0.5K` **`72.3 \| 16.0`**, `128K` **`19.1 \| 1.5`** (`-90.3%` / `-8.84 GiB` KV) | `0-ULP` bit-exact parity proven across all 4 `.tarkh` checkpoints |

> *(Note: Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release — Tarkh Desktop and Tarkh Mobile are the official v2.0 interactive workspaces.)*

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

### macOS (Apple Silicon M1-M4 & Older Intel x86_64 Macs, 8 GB / 16 GB+)
Install with the 1-line macOS installer (auto-detects Apple Silicon `arm64`, 2013-2020 Intel `x86_64` AVX2+FMA, or older pre-2013 Intel `x86_64` SSE4.2, and clears macOS Gatekeeper quarantine):
```bash
curl -fsSL https://raw.githubusercontent.com/RubenTorney/tarkh/main/bin/install-macos.sh | bash
```
Or build from source on Apple Silicon or Intel Mac:
```bash
# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 Haswell-Comet Lake, AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Older pre-2013 Intel Mac (no AVX2, SSE4.2 scalar fallback, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
./target/release/tarkh-desktop --mode quanta --workspace ~/TarkhWorkspace
```
- **16 GB Older Intel Macs (2013-2020 MacBook Pro / iMac / Mac mini / Mac Pro)**:
  - **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** and **`Inkling-2-Mini` (`6.63 GiB`)** fit 100% in RAM with smooth interactive decode and `256K`-capable `TARKH-MFlashKV-Edge v2` (`APFS` unlinked spill).
  - **`Qwen4-35B-A3B` (`8.79 GiB` + `pread` PLE)** automatically engages the **Quanta Hot-Expert RAM Pool** with dedicated `F_NOCACHE` cold bypass so macOS stays responsive without swap thrashing.
  - Turn an older 16 GB Mac into a silent home Wi-Fi AI server with `tarkh --lan --no-open`.

### Windows (`x86_64`, Native Rust)
Build with MSVC Rust (`rustup`) — zero external crates required:
```powershell
cd tarkh_desktop
cargo build --release
.\target\release\tarkh-desktop.exe --backend http://127.0.0.1:8080 --mode usb
```
*(Connect your Android phone over USB-C with `adb forward tcp:8080 tcp:8080`, or point `--backend` to a Raspberry Pi 5 / local `quanta_core` server on your LAN.)*

### Raspberry Pi 5 (`8 GB` & `16 GB`)
- **Pi 5 8 GB**: Run **`MiniCPM5-15B-A2.5B-Tarkh-v2` (`4.04 GiB`)** or **`Nanbeige4.3-3B-Tarkh-v2` (`1.65 GiB`)** 100% resident in RAM — or let the automatic **Quanta Hot-Expert RAM Pool** stream larger MoE models safely without swap thrashing.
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
