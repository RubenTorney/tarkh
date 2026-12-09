# Using Your Phone as a Compute Server — USB-C Web UI, Tarkh Desktop & Bluetooth Continuity (`v1.3.0`)

**Tarkh `v1.3.0`** turns any modern Android smartphone into a **100% private, zero-cloud, OpenAI-compatible mobile compute & agent server** (fixed port `:8080`, persistent rotatable Bearer API key, **native OpenAI `tools`/`tool_calls`**, embedded **zero-install Web UI + Model Gallery**, and **Vulkan KGSL non-swappable RAM locking up to `6.06 GiB` unrooted**) across **4 native mobile engines (`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`)** plus the full **Tarkh Mobile Agent Gallery**.

<p align="center">
  <img src="../reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.0 Continuity & Compute Server Architecture — USB-C Web UI, Tarkh Desktop, Bluetooth Tablet Pairing, and Raspberry Pi 5" />
</p>

---

## Choose Your Mode (Zero Model Reload!)

In Tarkh `v1.3.0`, `quanta_core` **always binds strictly to `127.0.0.1:8080`** with Bearer API-key authentication enforced on every `/v1/*` call.

| Mode | Where to Open | Latency / Battery | Best For |
|---|---|---|---|
| **Mode 1 · USB-C Web UI + Gallery** | `http://127.0.0.1:8080/` in any PC browser after `adb forward` | `<0.3 ms` · Zero install | Instant browser chat + switching models on your phone |
| **Mode 2 · `tarkh-desktop` Heavy Client** | `./tarkh-desktop-linux-x86_64` (`637 KB` static Rust) | `<0.3 ms` · `⚡ KV Cache %` | Multi-file local code editor + `@file` context + LAN gateway |
| **Mode 3 · Bluetooth Continuity (Phone ↔ Tablet / PC)** | **Tarkh Continuity (`Host \| Client`)** or `bin/tarkh-bridge.py --bt` | `~15 ms` · Low battery, **no Wi-Fi drain** | Phone in pocket powering a Samsung tablet or laptop on 45W PD |
| **Mode 4 · Opt-In Wi-Fi LAN (Continuity Web QR)** | **Tarkh Continuity → Host → Wi-Fi LAN (opt-in)** | `<1 ms` · RFC1918 LAN only | 0-install browser QR pairing on iPad / same home router |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Light Mode" /></a><br/>
      <sub><b>USB-C Web UI (Zero Install)</b> — Floating rounded banners + streaming chat · <a href="screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Watch 1.0× MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Model Gallery" /><br/>
      <sub><b>Embedded Web Model Gallery</b> — Switch loaded models right from your PC browser</sub>
    </td>
  </tr>
</table>

---

## Quick Start (30 Seconds)

### Step 1 — Load a Model on Your Phone
1. *(Optional — +1.5 to +2.5 GiB extra RAM!)* Tap **Models → Engine → Purge background RAM**, or over USB run:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Load any `v1.3.0` model (via **Models → Gallery** or zero-copy drop into `/Android/media/dev.quanta.quanta_app/models/`):
   - **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `0%` pruned, `80.4%` macro, **`19.9 tok/s`** on S24U with `nanbeige43-dflash2-q4.pack`).
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`** (`15.42 GiB` / `6.06 GiB` `--vk-lock`, `8.9/10`, **`10.91–15.08 tok/s`** with `246 MiB` Dec-7 `SymQ2` MTP).
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`** (`5.74 GiB`, `0` swap, **`24.13 tok/s`** short / **`15.69 tok/s` @ `16K`**).
   - **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, **`28.5 tok/s` @ `4K`** / **`19.3 tok/s` @ `128K`**).
3. Open **Models → Share** on your phone to copy your persistent API key and pick **USB-C** or **Bluetooth**.

---

### Mode 1 — USB-C (Web UI + OpenAI API + Model Gallery)

```bash
# One-time USB tunnel (or use ./bin/tarkh-usb-connect.sh 8080 for auto-reconnect)
adb -d forward tcp:8080 tcp:8080

# Open the zero-install Web UI & Model Gallery in any browser:
#   http://127.0.0.1:8080/

# Verify OpenAI API directly:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### Mode 2 — `tarkh-desktop v1.3.0` (Pure-Rust Heavy Client, `637 KB`)

Launch the ultra-light Swiss-monochrome desktop workspace connected directly to your phone (shows live **`⚡ KV Cache %`**, supports `@file` context pinning, Think OFF default, and Light/Dark themes):

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="Tarkh Desktop v1.3.0 Obsidian Dark connected over USB-C with live KV Cache telemetry" /></a><br/>
  <sub><b>Tarkh Desktop `v1.3.0` over USB-C</b> — Live <code>⚡ KV Cache %</code> telemetry + code workspace · <a href="screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Watch 1.0× MP4</a></sub>
</p>

---

### Mode 3 — Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Phone ↔ Tablet & Phone ↔ PC

Works completely offline (trains, planes, restricted Wi-Fi) with **minimal phone battery drain** while your phone fast-charges on USB-PD:

#### Phone ↔ Android Tablet (Tarkh Continuity)
1. Pair your phone and tablet once in Android Bluetooth settings.
2. On the **phone** (compute host): tap the **Continuity (`⇄`)** icon → **`Host`** → toggle **Bluetooth / BLE ON**.
3. On the **tablet** (client): tap **Continuity (`⇄`)** → **`Client`** → select your phone (or scan the pairing QR). Every chat message on the tablet now runs on your phone's local engine and streams live over encrypted Bluetooth! Tap **Use local** anytime to switch back.

#### Phone ↔ PC / Laptop / Raspberry Pi (`bin/tarkh-bridge.py`)
1. Pair your phone and computer once in OS Bluetooth settings.
2. On your phone: open **Models → Share → Bluetooth**, toggle **Bluetooth RFCOMM Bridge ON** (and tap **Make visible (Pair PC)** if needed).
3. On your PC (zero third-party dependencies — pure Python 3.9+ stdlib, uses modern BlueZ 5 D-Bus `ProfileManager1` on Linux):
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # Or specify the phone's Bluetooth MAC explicitly:
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. Both the **Web UI (`http://127.0.0.1:8080/`)** and **OpenAI API (`http://127.0.0.1:8080/v1`)** work identically over multiplexed `TKBT` v1 framed streams (`python3 bin/tarkh-bridge.py --self-test`).

---

## Connect to OpenCode (VS Code Integrated Terminal or CLI)

> **Mobile speed tip (`v1.3.0` Native Tool Calling):** Define a lean `"tarkh-builder"` agent with `"tool_call": true` and core tools (`shell`, `write`, `read`, `edit`, `webfetch`) — cutting prompt overhead by `~7×` while keeping full autonomous tool execution! (Or tap **OpenCode** inside **Models → Share** to copy the pre-filled JSON.)

Add `tarkh-phone` to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PERSISTENT_API_KEY>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh On-Device Engine",
          "tool_call": true,
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "tarkh-builder": {
      "description": "Lean autonomous coding agent powered by Tarkh (USB-C / Bluetooth)",
      "mode": "primary",
      "model": "tarkh-phone/quanta-local",
      "prompt": "You are Tarkh, an expert coding agent running locally on a smartphone. Use tools concisely and write clean, complete code.",
      "tools": {
        "*": false,
        "shell": true,
        "bash": true,
        "read": true,
        "write": true,
        "edit": true,
        "webfetch": true
      }
    }
  }
}
```

```bash
opencode --agent tarkh-builder
```

---

## Connect to Claude Code, Cline, Roo Code, Aider, or Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

For **Claude Code** (via local LiteLLM bridge):
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## Security Architecture

- **`quanta_core` never exposes a public socket**: it always binds to `127.0.0.1:8080` and requires `Authorization: Bearer <tk-...>` on every `/v1/*` request.
- **Bluetooth RFCOMM bridge** is **opt-in**, requires OS-level encrypted Bluetooth pairing (`BLUETOOTH_CONNECT` on Android 12+), and enforces the Bearer API key end-to-end.
- **Opt-in Continuity Wi-Fi LAN** binds exclusively to private RFC1918 Wi-Fi interfaces (never cellular `rmnet*`) and rejects non-private remote IPs.
- All remote bridges shut down automatically when you tap **Stop sharing**, unload the model, or close Tarkh.
