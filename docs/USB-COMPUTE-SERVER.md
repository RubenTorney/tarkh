# Using Your Phone as a USB-C Compute Server (VS Code, OpenCode, Claude Code)

**Tarkh `v1.2.0`** turns any modern Android smartphone into a **100% private, zero-cloud, OpenAI-compatible USB inference server** (`20–30+ tok/s` on Snapdragon 8 Gen 3, up to `128k` context) across **3 native mobile engines**: **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`** (0% pruned), and **`Inkling-2-Mini`**.

Plug your phone in via USB-C and point **OpenCode (in VS Code or terminal)**, **Claude Code**, **Continue.dev**, **Aider**, or any OpenAI SDK straight at your phone.

---

## Quick Start (30 Seconds)

### 1. Enable USB Debugging & Open Tarkh on Your Phone
1. Enable **Settings → Developer Options → USB Debugging** on Android and plug in USB-C.
2. Open **Tarkh**, load a model for your workload:
   - **Flagship 35B MoE (`Qwen4-35B-A3B`)**: `Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf` (+ optional `qwen4-dflash2-q4.pack`, up to `28.8 tok/s` HTTP + `58 tok/s` prefill).
   - **Zero-Pruning 15B MoE (`MiniCPM5-15B-A2.5B`)**: `MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf` (`5.10 GiB`, `27.8–29.5 tok/s` pure `B=1`, `0%` pruned).
   - **Compact `128K` Context (`Inkling-2-Mini`)**: `Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf` (`3.27 GiB`) or `Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf` (`3.17 GiB`, `27.7–28.5 tok/s`, `128K` with `0` disk spill).
3. Tap **Models → USB Server**. Tarkh shows:
   - The **ADB forward command**: `adb -d forward tcp:8080 tcp:<phone_port>`
   - The **OpenAI Base URL**: `http://127.0.0.1:8080/v1`
   - A fresh per-session **API Key** (RAM-only, never written to disk) + 1-tap copy for OpenCode config.

### 2. Open the USB Tunnel on Your Laptop (1 Command)
```bash
./bin/tarkh-usb-connect.sh <phone_port>
```
*(Or manually: `adb -d forward tcp:8080 tcp:<phone_port>`)*

Verify the connection:
```bash
curl -s http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer <SESSION_API_KEY>"
```

---

## Connect to OpenCode (VS Code Integrated Terminal or CLI)

> **Important tip for mobile speed:** OpenCode's default `build` agent injects ~10,000–12,000 tokens of cloud tool schemas on every turn. Define a lightweight `"phone"` agent below (`"tools": { "*": false }`) so your phone answers in **1–2 seconds** instead of waiting on a huge cloud tool prompt.

Add `tarkh-phone` and the `phone` agent to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/Qwen4-35B-A3B-Tarkh-Mobile",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone USB Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<SESSION_API_KEY>"
      },
      "models": {
        "Qwen4-35B-A3B-Tarkh-Mobile": {
          "name": "Qwen4-35B-A3B Tarkh (S24 Ultra USB)",
          "limit": { "context": 32768, "output": 4096 }
        },
        "Inkling-2-Mini-Tarkh-v3-Mobile": {
          "name": "Inkling-2-Mini Tarkh-v3 (S24 Ultra 128K USB)",
          "limit": { "context": 131072, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "phone": {
      "description": "Fast low-overhead coding assistant powered by Tarkh over USB-C",
      "model": "tarkh-phone/Qwen4-35B-A3B-Tarkh-Mobile",
      "prompt": "You are Tarkh, a fast, direct coding assistant running locally on a smartphone over USB-C. Give concise, accurate answers.",
      "tools": { "*": false }
    }
  }
}
```

Then open VS Code's terminal (or any terminal) and run:
```bash
# Interactive TUI chat
opencode --agent phone

# Or single-shot CLI question
opencode run --agent phone "Explain how RateLimiter works in app.py"
```

---

## Connect to Claude Code, Aider, or Continue.dev

For tools that speak OpenAI Chat Completions directly (`Aider`, `Continue.dev`, `Codex CLI`, OpenAI Python/JS SDKs):

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<SESSION_API_KEY>"
export OPENAI_MODEL="Qwen4-35B-A3B-Tarkh-Mobile"
```

For **Claude Code** (via a local Anthropic-to-OpenAI LiteLLM bridge):
```bash
litellm --model openai/Qwen4-35B-A3B-Tarkh-Mobile \
  --api_base http://127.0.0.1:8080/v1 \
  --api_key "<SESSION_API_KEY>" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

> **Tip (`enable_thinking`):** Tarkh `v1.2.0` supports both `"reasoning_effort": "none" | "medium"` and `"chat_template_kwargs": {"enable_thinking": false | true}` on `/v1/chat/completions`.

---

## Security & Teardown

- The phone server binds **strictly to `127.0.0.1`** — it is never exposed on Wi-Fi or LAN.
- Access is only possible over the physical USB cable via `adb forward` and requires the per-session bearer token (when started from the Tarkh app).
- When finished, tear down the tunnel cleanly:
  ```bash
  adb -d forward --remove tcp:8080
  ```
