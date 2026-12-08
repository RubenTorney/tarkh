# Using Your Phone as a Compute Server — USB-C · Wi-Fi LAN · Bluetooth (OpenCode, Claude Code, Cline, VS Code)

**Tarkh `v1.3.0`** turns any modern Android smartphone into a **100% private, zero-cloud, OpenAI-compatible mobile compute & agent server** (fixed port `:8080`, persistent rotatable Bearer API key, **native OpenAI `tools`/`tool_calls`**, and **Vulkan KGSL non-swappable RAM locking up to `6.06 GiB` unrooted**) across **3 native mobile engines**:
- **`Qwen4-35B-A3B` (0% pruned 256E-Unpruned v2 + Dec-7 `Q40Core-SymQ2` MTP `246 MiB`)** — `8.9/10` live quality, `10.91 tok/s` pure MTP Python / `15.08 tok/s` (`2.21×`) Code Edit, `16K` Native 40-Tensor QSA sparse (`28.0 pp / 6.56 tg`), `12.9×` multi-turn TTFT.
- **`MiniCPM5-15B-A2.5B` (Hybrid8L-1KChat, 0% pruned 160E)** — `8.8/10` live quality, `24.13 tok/s` short / `15.69 tok/s @ 16K` (`3.23×`) / `12.84 tok/s @ 32K` (`pp 28.8 t/s`) via MiniMax MSA2 (`k=64`) + K8V4 KV, `100%` needle recall (`8K–32K`), `0 kB` swap.
- **`Inkling-2-Mini` (`128K` context, `0` spill)** — `28.5 tok/s @ 4K`, `19.3 tok/s @ 128K`, plus opt-in `inkling-selfspec` 1-pass LoRA (`89.5–92.6%` acceptance).

![Tarkh v1.3 3-Mode Wireless & USB-C Compute Bridge](../reports/v13/tarkh_v13_wireless_compute_bridge.svg)

---

## Choose Your Transport Mode (Zero Model Reload!)

In Tarkh `v1.3.0`, `quanta_core` **always binds strictly to `127.0.0.1:8080`** with Bearer API-key authentication enforced on every request. Inside **Models → Compute Server (USB-C · Wi-Fi · BT)**, you can toggle **Wi-Fi LAN** or **Bluetooth RFCOMM** on or off **live without unloading your model**, freeing your USB-C port for **25W–45W USB-PD fast charging**!

| Transport Mode | Free USB-C for 45W PD? | Requires Wi-Fi? | Latency / Throughput | Best For |
|---|:---:|:---:|---|---|
| **Mode 1 · USB-C ADB Loopback** | No (PC USB 4.5 W) | No | `<0.3 ms` | Air-gapped local sessions & `tarkh-usb-boost.sh` |
| **Mode 2 · Wi-Fi LAN + mDNS** | **Yes (45W PD)** | Same Wi-Fi / Hotspot | `<1 ms` SSE | Desk / home / office coding while fast-charging |
| **Mode 3 · Bluetooth RFCOMM (`TKBT` v1)** | **Yes (45W PD)** | **No** | `~15 ms` · `~50k tok/s` | Trains, planes, restricted Wi-Fi + power bank |

---

## Quick Start (30 Seconds)

### Step 1 — Load a Model on Your Phone
1. *(Optional — +1.5 to +2.5 GiB extra RAM!)* Tap **Models → Phone memory → Purge background RAM**, or over USB run:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Load a `v1.3.0` model (via Import or zero-copy drop into `/Android/media/dev.quanta.quanta_app/models/`):
   - **Flagship 0%-Pruned 35B MoE (`Qwen4-35B-A3B`)**: `Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf` (`15.42 GiB`) + companion `mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf` (`246 MiB`, `-218 MiB` RAM vs Q4K, auto-detected!).
   - **Fastest 0%-Pruned 15B Coding & 32K Long-Context (`MiniCPM5-15B-A2.5B`)**: `MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf` (`5.74 GiB`, `0` swap).
   - **Compact `128K` Context (`Inkling-2-Mini`)**: `Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf` (`3.17 GiB`).
3. Tap **Models → Compute Server (USB-C · Wi-Fi · BT)** and pick your mode:

---

### Mode 1 — USB-C (ADB Loopback)
```bash
adb -d forward tcp:8080 tcp:8080
# Verify:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```
*(Or `./bin/tarkh-usb-connect.sh 8080`. Tear down with `adb -d forward --remove tcp:8080`.)*

---

### Mode 2 — Wi-Fi LAN + mDNS Auto-Discovery (USB-C Free for 45W Fast Charging!)
1. Connect your phone and laptop to the same Wi-Fi network (or enable your phone's Wi-Fi Hotspot).
2. Unplug USB-C and plug your phone into a **25W–45W USB-PD wall charger**.
3. In **Compute Server → Wi-Fi**, toggle **Expose on local Wi-Fi** ON.
   - Tarkh binds **strictly to your private LAN IPv4** (`192.168.x.x` / `10.x.x.x` — never cellular WAN!), enforces the Bearer API key on every request, and advertises `_tarkh._tcp.local.` via mDNS.
   - Copy the live URL (`http://192.168.x.x:8080/v1`) or 1-tap OpenCode/Cline/curl preset, or auto-discover from your PC:
     ```bash
     python3 bin/tarkh-bridge.py --wifi-discover
     ```

---

### Mode 3 — Bluetooth RFCOMM Bridge (Zero Wi-Fi & Zero USB-C!)
Works even in airplane-safe / corporate-isolated networks while charging on a 45W USB-PD power bank:
1. Pair your phone and computer once in OS Bluetooth settings.
2. In **Compute Server → Bluetooth**, toggle **Bluetooth RFCOMM Bridge** ON (grant Nearby Devices / `BLUETOOTH_CONNECT` on Android 12+).
3. On your PC (zero third-party dependencies — pure Python 3.9+ stdlib):
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # Or specify the phone's Bluetooth MAC explicitly:
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. Your PC now serves the exact same local endpoint **`http://127.0.0.1:8080/v1`** over a single encrypted RFCOMM socket using our multiplexed **`TKBT` v1 framed stream protocol** (unlimited concurrent HTTP + live SSE streaming, `~50,000 tok/s` wire capacity). All existing OpenCode / Claude Code / Cline configs work with **zero changes**!

*(Verify the desktop bridge protocol anytime with `python3 bin/tarkh-bridge.py --self-test`.)*

---

## Connect to OpenCode (VS Code Integrated Terminal or CLI)

> **Mobile speed tip (`v1.3.0` Native Tool Calling):** OpenCode's default `build` agent injects ~10–12K tokens of 15+ tool schemas on every turn. Define a lean `"tarkh-builder"` agent below with `"tool_call": true` and only core tools (`shell`, `write`, `read`, `edit`, `webfetch`) — cutting prompt size by `~7×` while keeping full autonomous tool execution! (Or tap **OpenCode** inside **Compute Server** to copy the pre-filled JSON for your active USB/Wi-Fi/BT endpoint.)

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
          "name": "Tarkh On-Device MoE",
          "tool_call": true,
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "tarkh-builder": {
      "description": "Lean autonomous coding agent powered by Tarkh (USB-C / Wi-Fi / BT)",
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
*(In Wi-Fi LAN mode, replace `"baseURL"` with `"http://<phone-lan-ip>:8080/v1"` — the app's 1-tap **OpenCode** button already fills it in automatically!)*

```bash
opencode --agent tarkh-builder
```

---

## Connect to Claude Code, Cline, Roo Code, Aider, or Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"   # or http://<phone-lan-ip>:8080/v1 in Wi-Fi mode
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
- **Wi-Fi LAN bridge** is **opt-in**, binds exclusively to private RFC1918 Wi-Fi/Hotspot interfaces (never cellular `rmnet*`), rejects non-private remote IPs, and forwards straight to `127.0.0.1:8080` so Bearer auth is always enforced.
- **Bluetooth RFCOMM bridge** is **opt-in**, requires OS-level encrypted Bluetooth pairing (`BLUETOOTH_CONNECT` on Android 12+), and also enforces the Bearer API key end-to-end.
- Both wireless bridges shut down automatically when you unload the model or close Tarkh.
