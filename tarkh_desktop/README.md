# Tarkh Desktop (`tarkh-desktop v1.3.1`)

Ultra-light Swiss-monochrome desktop workspace & OpenAI-compatible local gateway written in **pure Rust `std` (zero external crates)** — **`700 KB` static Linux `x86_64` binary (`684 KB` Raspberry Pi `aarch64`, `659 KB` `armv7`), `~2.1–6 MiB` RSS**.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with live KV Cache telemetry" /></a><br/>
      <sub><b>Light Mode (`v1.3.1`)</b> — Multi-file editor + live <code>⚡ KV Cache %</code> · <a href="../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Watch 1.0× MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Obsidian Dark Mode" /><br/>
      <sub><b>Obsidian Dark Mode (`v1.3.1`)</b> — Zero-crate static binary for Linux PC &amp; Raspberry Pi 5</sub>
    </td>
  </tr>
</table>

## Features (`v1.3.1`)

- **Live `⚡ KV Cache %` Telemetry**: Displays prompt-cache reuse directly alongside tok/s and TTFT metrics, matching the mobile Tarkh app.
- **Clean Workspace & Think OFF Default**: Fast direct responses out of the box (toggleable reasoning card), clean temp-folder workspace isolation (no stray engine cache files cluttering the tree), tabbed editor (`Ctrl+S`), line numbers, `@file` context pinning (`+ctx`), and Markdown code blocks with **Copy** & **Apply to Editor**.
- **Zero Lock-In (100% OpenAI-Compatible)**: Connect to **Tarkh Phone** (**USB-C** or **Bluetooth RFCOMM**), a local **`quanta_core`** engine, a **Raspberry Pi 5** (`13.30 tok/s` Qwen4-35B CLI / `10.59 tok/s` live Desktop), or **any OpenAI-compatible server**.
- **1-Click Local OpenAI Gateway**: Exposes `http://127.0.0.1:<port>/v1` (plus headless `--serve-only` / `--no-open` mode for Raspberry Pi OS Lite) with ready-to-copy presets for **OpenCode**, **VS Code (Cline / Roo)**, **Claude Code**, and **`curl`**.

## Prebuilt Static Linux Binaries

Download directly from [GitHub Releases (`v1.3.1`)](https://github.com/RubenTorney/tarkh/releases/latest) — `chmod +x` and run with zero dependencies:

| Target | Binary | Static musl Size |
|---|---|---:|
| Linux x86_64 (PC / Laptop) | `tarkh-desktop-linux-x86_64` | `700 KB` |
| Linux ARM64 (Raspberry Pi 5 / 4 / 3 64-bit) | `tarkh-desktop-linux-aarch64` | `684 KB` |
| Linux ARMv7 (Raspberry Pi 2 / 3 / Zero 2 W 32-bit) | `tarkh-desktop-linux-armv7` | `659 KB` |

## Quickstart

```bash
# Build (~3s, zero crates!) & run end-to-end self-test
cd tarkh_desktop
cargo build --release
./target/release/tarkh-desktop --self-test

# Or cross-build all 3 static musl Linux release binaries in one command:
../bin/build-desktop-release.sh ../dist/desktop-v1.3.1

# Launch desktop workspace connected to Tarkh Phone (USB-C / BT) or local quanta_core:
./target/release/tarkh-desktop --workspace /path/to/your/project --backend http://127.0.0.1:8080

# Headless Raspberry Pi 5 LAN workspace + gateway:
./tarkh-desktop-linux-aarch64 --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```
