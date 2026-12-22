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
| **Mode 3 · Wi-Fi / LAN OpenAI API (Opt-In, OFF by default)** | `http://<phone-lan-ip>:<port>/v1` on the same trusted Wi-Fi / LAN | `~1–3 ms` · No USB cable required | Connecting OpenCode, Cline, Pi, DeepSeek Harness, or `curl` from laptops/workstations over Wi-Fi |
| **Mode 4 · Bluetooth Continuity (Phone ↔ Tablet / PC)** | **Tarkh Continuity (`Host \| Client`)** or `bin/tarkh-bridge.py --bt` | `~15 ms` · Low battery, **no Wi-Fi drain** | Phone in pocket powering a tablet or laptop completely offline |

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

### Zero-Install Web UI (Instant QR Code & 1-Click Pairing — Zero Copy-Paste)
```bash
# Forward port 8080 over USB-C (or use ./bin/tarkh-usb-connect.sh 8080 for auto-reconnect)
adb -d forward tcp:8080 tcp:8080

# Open zero-install Web UI in any browser:
#   http://127.0.0.1:8080/
```
Opening `http://127.0.0.1:8080/` in your browser **automatically generates a 6-digit code AND a scannable QR code** (`tarkh://approve?id=...&code=...` — zero secret token in the QR!):
1. **Option 1 (1-Tap):** Tap **Allow** directly on the confirmation banner on your phone screen.
2. **Option 2 (Camera QR Scan):** Tap **Connect PC (USB-C) → Scan PC QR** in Tarkh and point your phone camera at the browser QR code — your browser signs in automatically with a dedicated revocable Bearer token (zero manual copy-paste!).

<p align="center">
  <img src="assets/screenshots/webui-qr-pair-v21.png" width="52%" alt="Tarkh v2.1 Web UI 1-Click & QR Code Pairing Screen" />
  &nbsp;&nbsp;
  <img src="assets/screenshots/mobile-oled-lock-v21.png" width="21%" alt="Tarkh v2.1 OLED Server Lock Full-Speed Shield" />
  &nbsp;&nbsp;
  <img src="assets/screenshots/mobile-stop-confirm-v21.png" width="21%" alt="Tarkh v2.1 Stop Server Confirmation Dialog" />
</p>

```bash
# Optional: verify OpenAI API directly with your Bearer token:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. Wi-Fi / LAN Compute Server (Phone, Raspberry Pi & PC: Opt-In, Default OFF)

If you want to call your **Android phone**, **Raspberry Pi 5**, or **PC / old laptop** as a private OpenAI-compatible server from any other device on the same trusted Wi-Fi router or local network (without a USB-C cable), Tarkh provides the **exact same opt-in Wi-Fi / LAN gateway** across mobile (`Tarkh Android`) and desktop/Pi (`tarkh-desktop`), staying **strictly OFF (`127.0.0.1` loopback only) by default**.

### Security Model & Caveats

- **Safe default (`OFF`)**: Until you explicitly toggle **Allow Wi-Fi / LAN access** ON and confirm the security warning dialog (or pass `--lan-share` on headless servers), the API gateway binds strictly to `127.0.0.1`. Turning it OFF immediately closes the `0.0.0.0` listener, disconnects active LAN sockets, and returns to loopback-only.
- **OpenAI API isolation**: Only OpenAI inference endpoints (`/v1/*`, `/health`, `/tarkh/models`) are exposed on the LAN port. Loopback-only 1-Tap Pairing (`/tarkh/pair/*`) and Tarkh Desktop's local file/workspace control plane (`/api/*`) stay strictly blocked (`403 loopback_only`) over LAN.
- **Mandatory Bearer token authentication**: Every LAN request MUST include `Authorization: Bearer <LAN_TOKEN>`. Missing or invalid tokens return `401 Unauthorized` JSON. Dedicated LAN tokens are stored as SHA-256 hashes only (`0600` on desktop/Pi; never written in plaintext to disk) and can be **Generated, Rotated, or Revoked** instantaneously without reloading the model or disrupting local in-app chat.
- **Optional IP / CIDR allowlist**: Restrict LAN access to specific devices or subnets (for example `192.168.1.42, 192.168.1.0/24` or `192.168.1.*`). Leave empty to allow any LAN IP that presents a valid Bearer token. Non-matching client IPs are rejected with `403 Forbidden` JSON (`access_denied`).
- **Plain HTTP on trusted local networks only**: Traffic over local Wi-Fi uses plain HTTP. **Never expose this port directly to the public internet** (no router port-forwarding) without placing it behind HTTPS / a reverse proxy or a private VPN tunnel (such as WireGuard or Tailscale).

### Enable Wi-Fi / LAN Access on Your Phone

1. Load a model in **Tarkh → Models**.
2. Open **AI Engine → Connect PC** (or **AI Engine → API**) and select the **Wi-Fi / LAN** tab.
3. *(Optional)* Adjust the **LAN Port** (default `8080`, validated `1024-65535`) and **Allowed LAN IPs / CIDRs** (`192.168.1.42, 192.168.1.0/24`), then tap **Apply LAN settings**.
4. Toggle **Allow Wi-Fi / LAN access** ON and confirm the security warning dialog.
5. Tarkh binds its gateway to `0.0.0.0:<port>` (keeping `quanta_core` isolated on `127.0.0.1:<enginePort>`), detects your phone's private Wi-Fi/LAN IPv4 address automatically, and displays:
   - Live Base URL: `http://<phone-lan-ip>:<port>/v1` (with 1-tap **Copy Base URL**)
   - Dedicated LAN Bearer token (`Generate` / `Show` / `Copy` / `Rotate` / `Revoke`)
   - 1-tap **Copy curl example** and live telemetry (active clients, total requests, blocked 401/403 count)

### Enable Wi-Fi / LAN Access on PC or Raspberry Pi (`tarkh-desktop` & `quanta_core`)

#### Option A: Tarkh Desktop UI (Linux / macOS / Windows / Raspberry Pi)
1. Start your local model in **Server & IDE → Local `quanta_core`** (or connect any local backend).
2. Switch to the **IDE Gateway** tab and open the **Share on Wi-Fi / LAN (PC · Raspberry Pi)** card.
3. *(Optional)* Set **LAN Port** (`1024-65535`, default `8080`) and **Allowed LAN IPs / CIDRs**, then click **Apply LAN settings**.
4. Toggle **Allow Wi-Fi / LAN access** ON and confirm the security dialog. Tarkh Desktop opens `0.0.0.0:<port>`, auto-mints a revocable SHA-256 Bearer token, displays `http://<lan-ip>:<port>/v1`, and automatically switches the **OpenCode / Pi / DSH Go / Claude Code / Cline / curl** snippets to your live LAN URL.

#### Option B: Headless Raspberry Pi 5 or Old PC Server (CLI)
```bash
# 1. Start local quanta_core engine strictly on loopback with an internal key:
./quanta_core --server --host 127.0.0.1 --port 18081 --api-key "<INTERNAL_KEY>" \
  --model ~/models/Qwen4-35B-A3B-Tarkh-v2.tarkh --ctx 32768 --kv-k8v4 --kv-binkv-q4 --kv-mflash

# 2. Expose authenticated OpenAI API over Wi-Fi / LAN with optional IP allowlist:
./tarkh-desktop --serve-only --no-open \
  --backend http://127.0.0.1:18081 --api-key "<INTERNAL_KEY>" \
  --lan-share --lan-port 8080 --lan-allowlist "192.168.1.0/24"
```
`tarkh-desktop` prints your live `http://<lan-ip>:8080/v1` URL and generates a revocable `tkp-...` LAN Bearer token on first run (stored as SHA-256 hash only in `~/.config/tarkh-desktop/lan_tokens.json` with `0600` permissions). Alternatively, for minimal single-binary headless setups, `quanta_core` itself accepts `--host 0.0.0.0 --port 8080 --api-key "<LAN_TOKEN>"`.

### Client Setup Examples over Wi-Fi / LAN

#### `curl` Verification

```bash
# List available models (requires Bearer token; returns 401 without it)
curl -s http://192.168.1.42:8080/v1/models \
  -H "Authorization: Bearer <LAN_TOKEN>"

# Streaming chat completion
curl -sN http://192.168.1.42:8080/v1/chat/completions \
  -H "Authorization: Bearer <LAN_TOKEN>" \
  -H "Content-Type: application/json" \
  -d '{"model":"quanta-local","stream":true,"messages":[{"role":"user","content":"Write a one-line Python Fibonacci function."}]}'
```

#### OpenCode (`~/.config/opencode/opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-lan/quanta-local",
  "small_model": "tarkh-lan/quanta-local",
  "provider": {
    "tarkh-lan": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Wi-Fi LAN",
      "options": {
        "baseURL": "http://192.168.1.42:8080/v1",
        "apiKey": "<LAN_TOKEN>",
        "timeout": 300000
      },
      "models": {
        "quanta-local": {
          "name": "Qwen4-35B-A3B · Tarkh (Wi-Fi LAN)",
          "tool_call": true,
          "limit": { "context": 131072, "output": 16384 }
        }
      }
    }
  }
}
```

#### Cline / Roo Code / DeepSeek Harness / OpenAI SDK

- **API Provider**: `OpenAI Compatible`
- **Base URL**: `http://192.168.1.42:8080/v1`
- **API Key**: `<LAN_TOKEN>`
- **Model ID**: `quanta-local`

```bash
export OPENAI_BASE_URL="http://192.168.1.42:8080/v1"
export OPENAI_API_KEY="<LAN_TOKEN>"
export OPENAI_MODEL="quanta-local"
```

### Network Switching & Performance Notes

- **Wi-Fi roaming / router switches**: While Wi-Fi / LAN mode is ON, Tarkh listens on `0.0.0.0:<port>` and monitors Android network link changes (`ConnectivityManager.NetworkCallback`). When your phone switches Wi-Fi networks or enables Personal Hotspot, the displayed `http://<phone-lan-ip>:<port>/v1` address refreshes automatically (you can also tap the refresh icon next to the URL). Update your client's `baseURL` if your router assigns a new DHCP IP, or assign a static DHCP lease on your router.
- **Keep screen awake & cooling**: Keep **Keep screen awake (full speed)** ON (or activate **OLED screen lock**) so Android does not throttle big CPU cores during long LAN coding sessions.

---

## 4. Bluetooth Classic SPP / RFCOMM (`TKBT` v1): Phone ↔ Tablet & Phone ↔ PC

Works 100% offline (trains, flights, restricted Wi-Fi) with minimal phone battery drain:

- **Phone ↔ Android Tablet (Tarkh Continuity)**: Pair once in Android Bluetooth settings → tap **Continuity (`⇄`) → `Host`** on your phone → tap **Continuity (`⇄`) → `Client`** on your tablet and pick your phone (or scan the pairing QR). Tap **Use local** anytime to switch back.
- **Phone ↔ PC / Laptop / Raspberry Pi (`bin/tarkh-bridge.py`)**: Pair once in OS Bluetooth settings → toggle **Bluetooth RFCOMM Bridge ON** on your phone → run on your PC (pure Python 3 stdlib):
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 5. Step-by-Step Guide: Connect Coding Agents (`Pi`, `OpenCode`, `Claude Code`, `Cline / Roo`, `Aider`)

> **Full-speed & Lock protection (Android OEM schedulers):** Keep **Keep screen awake (full speed)** turned **ON** inside Tarkh's **Connect PC (USB-C)** sheet, or tap **OLED screen lock (full speed)** for a pure `#000000` black touch-locked shield (`~0.1 W` OLED power, `0` accidental touches, while keeping Android in `cpuset:/top-app` with all big cores + full UFS speed!). Pressing the hardware Power button or pressing **Back** never kills the server silently: `EngineForegroundService` keeps serving while locked, and stopping the server always requires explicit confirmation (**Keep active (background)** vs **Stop server**). Pair with 80% USB-C bypass charging ([docs/PHONE-COOLING-GUIDE.md](PHONE-COOLING-GUIDE.md)).

| Coding CLI | Turn-1 System Prompt | Hidden Title Request? | Best For | 1-Command USB-C Setup |
|---|---:|---|---|---|
| **Pi** (`@earendil-works/pi-coding-agent`) *(Fastest on phone)* | **`~700` tokens** (`SYSTEM.md` + 4 tools; `< 1s` warm `.kvcache` reload!) | **No (keeps KV cache hot!)** | Instant TTFT & snappiest multi-turn phone / Pi 5 coding | `python3 tarkh-bridge.py --usb --pair-pi` |
| **OpenCode** | `~6K–10K+` tokens (full toolset + skills) | Yes (`small_model` title call) | Full-featured agent TUI with skills & project workflows | `python3 tarkh-bridge.py --usb --pair-opencode` |
| **Aider / Claude Code / Cline** | `~1.5K–4K` tokens | No | Diff-based git edits / IDE sidebar workflows | `eval "$(python3 tarkh-bridge.py --usb --pair-env)"` |

---

### Prerequisites (Do This Once — 2 Minutes)

1. **On your Android phone (enable USB Debugging once)**:
   - Open Android **Settings → About phone → Software information** and tap **Build number** 7 times.
   - Go back to **Settings → Developer options** and enable **USB debugging**.
   - Plug your phone into your PC with a USB-C data cable and tap **Allow** (*Always allow from this computer*) on the RSA fingerprint dialog.
2. **On your PC (install `adb` once)**:
   ```bash
   # Linux (Debian / Ubuntu)
   sudo apt install -y adb
   # macOS (Homebrew)
   brew install --cask android-platform-tools
   # Windows (winget)
   winget install Google.PlatformTools

   # Confirm your phone shows up as "device" (not "unauthorized"):
   adb devices
   ```
3. **On your Android phone (prepare Tarkh)**:
   - *(Recommended on 12 GB phones)* Close heavy background apps (or tap **Models → Advanced → Purge background RAM**) so Tarkh gets 5–6 GiB of clean RAM.
   - Open **Tarkh → Models → Catalog** and load a **`.tarkh`** model (e.g. `Qwen4-35B-A3B-Tarkh-v2-M.tarkh` or `MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh`).
   - Tap the **USB icon** in the top bar → verify **Server ready** (green dot) and **Keep screen awake (full speed)** is **ON**.
4. **Download `tarkh-bridge.py` on your PC** *(pure Python 3 stdlib, zero pip installs — skip if you already cloned the repo)*:
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/RubenTorney/tarkh/main/bin/tarkh-bridge.py
   ```

---

### Track A — Step-by-Step: Connect **Pi Coding Agent** *(Fastest & Lightest on Phone)*

[Pi](https://pi.dev) (`@earendil-works/pi-coding-agent`) injects only **`~1.3K` tokens** (`read`, `write`, `edit`, `bash`) and fires **zero background title requests** that would evict your phone's KV cache — **7–10× smaller cold prefill** than heavy multi-skill agents.

1. **Install Pi once** (requires Node.js 20+):
   ```bash
   npm install -g @earendil-works/pi-coding-agent
   pi --version
   ```
2. **Pair your PC with your phone in 1 command**:
   ```bash
   python3 tarkh-bridge.py --usb --pair-pi
   ```
   - The script automatically runs `adb forward tcp:8080 tcp:8080`, checks `/health`, calls `POST /tarkh/pair/request`, and displays a **6-digit verification code** in your terminal.
3. **Approve on your phone (Tap Allow OR Scan Terminal QR)**:
   - Your terminal displays both a **6-digit code** AND a **scannable terminal QR code**.
   - Either tap **Allow** on Tarkh's phone banner OR tap **Connect PC (USB-C) → Scan PC QR** in Tarkh to scan the terminal QR directly.
   - Within 1 second, the script receives your revocable 256-bit Bearer token (`GET /tarkh/pair/status`), verifies `/v1/models`, and automatically writes:
     - `~/.pi/agent/models.json` (`chmod 600`, preserving any existing providers)
     - `~/.pi/agent/settings.json` (`defaultProvider: "tarkh-phone"`, `defaultModel: "quanta-local"`, `defaultThinkingLevel: "off"`, `skills: ["!**/*"]`)
     - `~/.pi/agent/SYSTEM.md` (lean 288-byte prompt that cuts Turn-1 prefill by 2× and pairs with Tarkh's `512`-token persistent `.kvcache` so new Pi sessions reload the entire system + tool prefix in `< 1 s`!)
4. **Launch Pi inside any code repository**:
   ```bash
   cd /path/to/your/project
   pi --offline --no-skills --no-mcp
   ```
   - Type a prompt (e.g. `"Inspect this repo and add a unit test"`). Turn 1 prefills only `~1.3K` tokens; Turn 2+ and every `read`/`edit`/`bash` tool call reuse your phone's warm KV cache directly.
   - Want extended reasoning on a hard bug? Type `/thinking` inside Pi anytime (defaults to `off` for maximum speed).
5. **Reconnecting later (after unplugging USB-C)**:
   - Your Bearer token stays valid until you revoke it in Tarkh! Simply re-establish the USB tunnel:
     ```bash
     adb forward tcp:8080 tcp:8080
     # Or run the auto-reconnecting watchdog in a separate terminal:
     python3 tarkh-bridge.py --usb
     ```

<details>
<summary>Manual Pi config (<code>~/.pi/agent/models.json</code>) if you prefer editing by hand</summary>

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "tarkh-phone": {
      "name": "Tarkh USB-C Compute",
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "<PAIRING_TOKEN>",
      "authHeader": true,
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "supportsFinishReason": true,
        "maxTokensField": "max_tokens"
      },
      "models": [
        {
          "id": "quanta-local",
          "name": "Qwen4-35B-A3B · Tarkh v2.1 (USB-C)",
          "reasoning": true,
          "input": ["text"],
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 },
          "contextWindow": 131072,
          "maxTokens": 16384
        }
      ]
    }
  }
}
```
</details>

---

### Track B — Step-by-Step: Connect **OpenCode**

1. **Install OpenCode once** (if not already installed):
   ```bash
   curl -fsSL https://opencode.ai/install | bash
   opencode --version
   ```
2. **Pair your PC with your phone in 1 command**:
   ```bash
   python3 tarkh-bridge.py --usb --pair-opencode
   ```
   - Opens the USB-C tunnel (`adb forward tcp:8080 tcp:8080`), verifies `/health`, sends `POST /tarkh/pair/request`, and displays a **6-digit code**.
3. **Approve on your phone screen**:
   - Tap **Allow** on Tarkh's confirmation dialog.
   - The script automatically merges the `tarkh-phone` provider (`baseURL`, Bearer `apiKey`, `model`, `small_model`, `tool_call: true`, `context: 131072`, `output: 16384`, `timeout: 300000`) into `~/.config/opencode/opencode.json` (`chmod 600`, preserving your existing providers).
4. **Launch OpenCode inside any project**:
   ```bash
   cd /path/to/your/project
   opencode
   ```
   - *Note on Turn-1 latency:* OpenCode's default `Build` agent sends a `~6K–10K+` token prompt (all built-in tools + installed skills) plus a background title request, so Turn 1 takes longer than Pi. Subsequent turns in the same session reuse Tarkh's KV cache. For instant Turn-1 responsiveness on a phone, prefer **Track A (Pi)**.
5. **Alternative — Manual Copy-Paste (Zero Python)**:
   - Run `adb forward tcp:8080 tcp:8080` → tap the USB icon in Tarkh → tap **OpenCode JSON** → paste into `~/.config/opencode/opencode.json` (`chmod 600`).

<details>
<summary>Manual OpenCode config (<code>~/.config/opencode/opencode.json</code>)</summary>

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
</details>

---

### Track C — Claude Code / Cline / Roo Code / Aider
```bash
# 1-command auto-pair that prints ready-to-eval shell exports:
eval "$(python3 tarkh-bridge.py --usb --pair-env)"

# Or set manually:
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PAIRING_TOKEN>"
export OPENAI_MODEL="quanta-local"

# For Claude Code via local LiteLLM bridge:
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

### Troubleshooting (Quick Fixes)

| Symptom | Cause | Fix |
|---|---|---|
| `adb devices` shows `unauthorized` | USB RSA key not accepted yet | Unlock your phone and tap **Allow** on the USB debugging dialog |
| `ECONNREFUSED` on `127.0.0.1:8080` | USB cable re-plugged or model not loaded | Load a model in Tarkh and re-run `adb forward tcp:8080 tcp:8080` (or `python3 tarkh-bridge.py --usb`) |
| `401 Unauthorized` | Token revoked in Tarkh | Re-run `python3 tarkh-bridge.py --usb --pair-pi` (or `--pair-opencode`) and tap **Allow** |
| Slow speed (`2–5 tok/s`) | Phone screen turned off (Android `cpuset:/moderate` little-core clamp) or RAM pressure | Unlock Tarkh, keep **Keep screen awake (full speed)** ON, dim brightness, and close background apps |

---

## 6. Security Architecture

- **Loopback-Only Engine + Mandatory Bearer Auth**: `quanta_core` binds exclusively to `127.0.0.1:<enginePort>` and requires `Authorization: Bearer <token>` on every request.
- **Opt-In Wi-Fi / LAN Gateway (OFF by Default)**: The Android API gateway defaults strictly to `127.0.0.1:8080`. Enabling Wi-Fi / LAN requires explicit confirmation of the security warning, enforces mandatory revocable Bearer tokens (`401` on failure) and optional IP/CIDR allowlisting (`403` on mismatch), keeps loopback-only 1-Tap Pairing disabled over LAN, and never leaks the internal loopback engine key onto the LAN.
- **Per-PC Revocable Pairing Tokens**: Each paired desktop or LAN client receives its own 256-bit token stored as a SHA-256 hash; rotating or revoking a token immediately invalidates it without reloading the model.
- **Encrypted Bluetooth Bridge**: Opt-in only, requires OS-level Bluetooth pairing (`BLUETOOTH_CONNECT`), and enforces Bearer authentication end-to-end.
- **Clean Shutdown & Desktop Teardown**: All USB-C/Bluetooth bridges and managed Desktop processes terminate cleanly when you tap **Stop sharing**, unload the model, or exit Tarkh Desktop — leaving zero orphan processes or stale locks. *(Note: Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release.)*
