# Using Your Phone as a Compute Server — 1-Tap USB-C Pairing, OpenCode, Tarkh Desktop & Bluetooth Continuity (`v2.1`)

**Tarkh v2.1** turns any modern Android smartphone into a **100% private, zero-cloud, OpenAI-compatible mobile compute & agent server** (loopback `:8080`, strict per-PC Bearer authentication via **1-Tap USB-C Pairing**, native OpenAI `tools`/`tool_calls`, **Lazy Vision `--mmproj` (`0 ms`/`0 MiB` boot)**, automatic **Quanta Hot-Expert RAM Pool**, automatic **`TARKH-MFlashKV-Edge v2`** up to **`256K` remote context**, and **Ed25519 Signed 1-Click Turnkey Bundles**) running our 0%-pruned **`.tarkh` (`TARKH001`)** Edge MoE champions (**`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**).

<p align="center">
  <img src="../reports/v2/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 Unified Compute Server & Multi-Device Continuity Architecture (Tarkh CLI — To Be Announced)" /><br/>
  <sub><i>Note: Interactive <b>Tarkh CLI</b> shown in the overview is <b>To Be Announced (TBA)</b> for a future release.</i></sub>
</p>

---

## 1. Choose Your Connection Mode (Zero Model Reload)

In Tarkh v2.0, `quanta_core` **always binds strictly to `127.0.0.1:8080`** and enforces `Authorization: Bearer <token>` on every `/v1/*` and `/tarkh/*` endpoint — even on loopback — so no other app on your phone can access your local engine without your explicit approval.

| Mode | Where to Open | Latency / Battery | Best For |
|---|---|---|---|
| **Mode 1 · `tarkh-desktop v2.0` (1-Tap USB-C Pairing)** | `./tarkh-desktop` (`1.7 MiB` pure Rust; Linux / macOS / Windows / Pi 5) | `< 0.3 ms` · Live Cockpit + Web Search V2 | Multi-file local code editor, Deep Research V2, Auto-Compact, `@file` context & IDE gateway |
| **Mode 2 · Zero-Install USB-C Web UI** | `http://127.0.0.1:8080/` in any desktop browser after `adb forward` | `< 0.3 ms` · Zero install | Instant browser chat + switching models on your phone |
| **Mode 3 · Bluetooth Continuity (Phone ↔ Tablet / PC)** | **Tarkh Continuity (`Host \| Client`)** or `bin/tarkh-bridge.py --bt` | `~15 ms` · Low battery, **no Wi-Fi drain** | Phone in pocket powering a tablet or laptop completely offline |

---

## 2. Quick Start (30 Seconds)

### Step 1 — Load a 1-Click Turnkey Tarkh v2.0 Bundle on Your Phone (or Remotely from Tarkh Desktop)
1. *(Optional for 12 GB phones)* Tap **Models → Advanced → Phone memory → Purge background RAM**, or over USB run:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Install & load any **1-Click Turnkey Tarkh v2.0 Bundle** from **Models → Catalog** on your phone OR directly via the **USB-C Remote Bridge** inside **Tarkh Desktop** (`TARKH-MFlashKV-Edge v2` activates **100% automatically** up to `256K` with `0-ULP` parity and `-84.1%` to `-90.3%` KV RAM):
   - **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**, `0 ms`/`0 MiB` idle until first image) — fan-cooled S24 Ultra: `0.5K` **`69.8 | 22.0 t/s`**, `16K` **`66.6 | 19.5`**, `64K` **`60.6 | 17.4`**, `128K` **`59.9 | 17.0 t/s`** (`-85.0%` KV), **`256K` `49.9 | 11.2 t/s`** (`-88.5%` / `-2.0 GiB` KV), live JSON **`28.4 t/s`** / Code **`22.7 t/s`**, `15/16 (93.8%)` Tool-Calling, `GSM8K-50 94.0%`.
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5) — `0.5K` **`136.8(pk) / 79.0 | 41.5 (39.9) t/s`**, `16K` **`87.8 | 49.3 t/s`**, `64K` **`63.5 | 32.8 t/s`**, `128K` **`46.8 | 11.7 t/s`** (`-84.1%` KV), **`256K` `28.6 | 8.2 t/s`** (`-87.6%` / `-2.73 GiB` KV).
   - **`Inkling-2-Mini-Tarkh-v2`** (`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K, Exact `K=8`) — `KL 0.135`, `14/16 (87.5%)` Tool-Calling, `0.5K` **`22.9 | 23.1 t/s`**, `64K` **`22.7 | 14.9`**, `128K` **`31.9 | 9.9 t/s`** (`-84.4%` KV).
   - **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K) — `16/16 (100%)` Tool-Calling, `0.5K` **`72.3 | 16.0 t/s`**, `128K` **`19.1 | 1.5 t/s`** (`-90.3%` / `-8.84 GiB` KV), fits 4–6 GB phones.

### Step 2 — Pair Your PC via 1-Tap USB-C Pairing (Recommended)
1. Plug your Android phone into your PC over USB-C (with **USB Debugging** enabled once) and launch **`tarkh-desktop`**:
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. Click **Pair Phone** in Tarkh Desktop (`POST /tarkh/pair/request`).
3. Your phone displays a clear 6-digit confirmation prompt:
   **`Allow <PC name> to connect? Code: 123-456` `[Allow]` `[Deny]`**
4. Tap **Allow** — Tarkh mints a dedicated 256-bit per-PC Bearer token and delivers it once to your desktop client. You can revoke any paired PC individually or tap **`Revoke all`** anytime in **Models → Connect PC (USB-C)**.

<p align="center">
  <img src="assets/screenshots/mobile-share-usbc-v21.png" width="34%" alt="Tarkh v2.1 Unified USB-C & OpenCode Pairing Panel on Android" />
  &nbsp;&nbsp;
  <img src="assets/screenshots/desktop-live.png" width="60%" alt="Tarkh Desktop v2.1 connected over USB-C with live diagnostic cockpit" />
</p>

### Manual USB-C Tunnel (Browser Web UI or Direct `curl`)
```bash
# Forward port 8080 over USB-C (or use ./bin/tarkh-usb-connect.sh 8080 for auto-reconnect)
adb -d forward tcp:8080 tcp:8080

# Open zero-install Web UI in your browser:
#   http://127.0.0.1:8080/

# Verify OpenAI API directly with your Bearer token:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Phone ↔ Tablet & Phone ↔ PC

Works 100% offline (trains, flights, restricted Wi-Fi) with minimal phone battery drain:

- **Phone ↔ Android Tablet (Tarkh Continuity)**: Pair once in Android Bluetooth settings → tap **Continuity (`⇄`) → `Host`** on your phone → tap **Continuity (`⇄`) → `Client`** on your tablet and pick your phone (or scan the pairing QR). Tap **Use local** anytime to switch back.
- **Phone ↔ PC / Laptop / Raspberry Pi (`bin/tarkh-bridge.py`)**: Pair once in OS Bluetooth settings → toggle **Bluetooth RFCOMM Bridge ON** on your phone → run on your PC (pure Python 3 stdlib):
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. Connect Coding Agents (`OpenCode`, `Claude Code`, `Cline / Roo`)

> **Full-speed tip (Android OEM schedulers):** Keep **Keep screen awake (full speed)** turned **ON** inside Tarkh's **Connect PC (USB-C)** sheet (and dim screen brightness + enable 80% USB-C bypass charging per [docs/PHONE-COOLING-GUIDE.md](PHONE-COOLING-GUIDE.md)). Turning the display completely off causes OEM schedulers (such as Samsung One UI `cpuset:/moderate`) to clamp background processes onto little cores and cut decode speed by 2–3×.

### OpenCode — 1-Command Auto-Pair (Recommended)
Run one command on your PC while Tarkh is open with a model loaded over USB-C:

```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```

What this does automatically (100% stdlib Python, zero dependencies):
1. Opens the USB-C loopback tunnel (`adb -s <device> forward tcp:8080 tcp:8080`) and checks `/health`.
2. Calls Tarkh's local pairing endpoint (`POST http://127.0.0.1:8080/tarkh/pair/request`), displaying a **6-digit code** in your terminal and triggering a 1-tap **`Allow / Deny`** prompt on your phone.
3. Once you tap **Allow**, receives a dedicated revocable per-PC Bearer token (`GET /tarkh/pair/status`), merges the `tarkh-phone` provider cleanly into `~/.config/opencode/opencode.json` (`chmod 600`, preserving your existing providers), and verifies `/v1/models`.
4. Launch **`opencode`** — both `model` and `small_model` point straight to your phone over USB-C.

*(Or tap the USB icon in Tarkh's top bar → **OpenCode JSON** to copy the pre-filled config directly.)*

### OpenCode Manual Config (`~/.config/opencode/opencode.json`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "small_model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh USB-C Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PAIRING_TOKEN>",
        "timeout": 300000
      },
      "models": {
        "quanta-local": {
          "name": "Qwen4-35B-A3B · Tarkh v2.1 (USB-C)",
          "tool_call": true,
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

### Claude Code / Cline / Roo Code / Aider
```bash
# 1-command auto-pair that prints ready-to-eval shell exports:
eval "$(python3 bin/tarkh-bridge.py --usb --pair-env)"

# Or set manually:
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PAIRING_TOKEN>"
export OPENAI_MODEL="quanta-local"

# For Claude Code via local LiteLLM bridge:
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. Security Architecture

- **Loopback-Only Engine + Mandatory Bearer Auth**: `quanta_core` binds exclusively to `127.0.0.1:8080` and requires `Authorization: Bearer <token>` on every request.
- **Per-PC Revocable Pairing Tokens**: Each paired desktop receives its own 256-bit token after explicit 6-digit approval on the phone screen; revoking a PC immediately invalidates its token.
- **Encrypted Bluetooth Bridge**: Opt-in only, requires OS-level Bluetooth pairing (`BLUETOOTH_CONNECT`), and enforces Bearer authentication end-to-end.
- **Clean Shutdown & Desktop Teardown**: All USB-C/Bluetooth bridges and managed Desktop processes terminate cleanly when you tap **Stop sharing**, unload the model, or exit Tarkh Desktop — leaving zero orphan processes or stale locks. *(Note: Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release.)*
