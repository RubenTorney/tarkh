# Using Your Phone as a USB-C Compute Server (VS Code, OpenCode, Claude Code, Cline)

**Tarkh `v1.3.0`** turns any modern Android smartphone into a **100% private, zero-cloud, OpenAI-compatible USB inference & agent server** (fixed port `:8080`, persistent rotatable API key, **native OpenAI `tools`/`tool_calls`**, and **Vulkan KGSL non-swappable RAM locking up to `6.06 GiB` unrooted**) across **3 native mobile engines**: **`Qwen4-35B-A3B` (up to 0%-pruned 256E + Stripped Dec-7 MTP)**, **`MiniCPM5-15B-A2.5B` (Hybrid8L-1KChat, 0% pruned, `28.2 tok/s`)**, and **`Inkling-2-Mini` (`128K` context, `0` spill)**.

Plug your phone in via USB-C and point **OpenCode (in VS Code or terminal)**, **Claude Code**, **Cline / Roo Code**, **Continue.dev**, **Aider**, or any OpenAI SDK straight at your phone.

---

## Quick Start (30 Seconds)

### 1. Prepare Dedicated Mode & Load a Model on Your Phone
1. Enable **Settings → Developer Options → USB Debugging** on Android and plug in USB-C.
2. *(Optional — +1.5 to +2.5 GiB extra RAM!)* Tap **Models → Phone memory → Purge background RAM** (and **Airplane mode** if you want zero background sync), OR from your laptop run:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
3. Load a `v1.3.0` model (either via Import or zero-copy drop into `/Android/media/dev.quanta.quanta_app/models/`):
   - **Flagship 0%-Pruned 35B MoE (`Qwen4-35B-A3B`)**: `Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf` (`15.42 GiB`, `EN PPL 9.53`) + optional `mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf` (`464 MiB`, `10.6 tok/s` code on 12 GB S24 Ultra, `1.92×` on CPU).
   - **Fastest 0%-Pruned 15B Coding & Reasoning (`MiniCPM5-15B-A2.5B`)**: `MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf` (`5.74 GiB`, `KLD 0.233`, `28.2 tok/s` B=1, `5.88 GiB` Vulkan-locked, `0` swap).
   - **Compact `128K` Context (`Inkling-2-Mini`)**: `Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf` (`3.17 GiB`, `28.5 tok/s` @ 4K, `19.3 tok/s` @ 128K with `0` disk spill).
4. Tap **Models → USB Server (:8080)**. Tarkh binds **fixed loopback port `8080`** with a **persistent per-device API key** (rotatable in 1 tap), so switching models NEVER breaks your OpenCode / Claude Code / Cline config!

### 2. Open the USB Tunnel Once (1 Command)
```bash
adb -d forward tcp:8080 tcp:8080
```
*(Or `./bin/tarkh-usb-connect.sh 8080`)*

Verify the connection:
```bash
curl -s http://127.0.0.1:8080/v1/models \
  -H "Authorization: Bearer <SESSION_API_KEY>"
```

---

## Connect to OpenCode (VS Code Integrated Terminal or CLI)

> **Important tip for mobile speed (`v1.3.0` Native Tool Calling):** OpenCode's default `build` agent injects ~10,000–12,000 tokens of 15+ cloud tool schemas on every turn. Define a lean `"tarkh-builder"` agent below with `"tool_call": true` and only the core tools you need (`shell`, `write`, `read`, `edit`, `webfetch`) — cutting prompt size by `~7×` while unlocking full autonomous web search + file editing over USB-C! (Or copy the ready-to-paste JSON directly from **Models → USB Server (:8080)** in the Tarkh app.)

Add `tarkh-phone` and the `tarkh-builder` agent to `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone USB Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PERSISTENT_API_KEY>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh On-Device MoE (S24 Ultra USB)",
          "tool_call": true,
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "tarkh-builder": {
      "description": "Lean autonomous coding agent powered by Tarkh over USB-C",
      "mode": "primary",
      "model": "tarkh-phone/quanta-local",
      "prompt": "You are Tarkh, an expert coding agent running locally on a smartphone over USB-C. Use tools concisely and write clean, complete code.",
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

Then open VS Code's terminal (or any terminal) and run:
```bash
# Interactive TUI coding session with native tool calling
opencode --agent tarkh-builder

# Or single-shot autonomous CLI build
opencode run --standalone --auto --agent tarkh-builder "Build an interactive booking app in index.html"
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

> **Tip (`enable_thinking` & OpenAI compatibility):** Tarkh `v1.3.0` supports `tools` / `tool_calls` (Hermes/Qwen JSON, Qwen4 XML, MiniCPM5 XML+CDATA), `max_completion_tokens` / `max_tokens` (default `4096`), SSE keepalive comments during long multi-KB `write` tool calls, and both `"reasoning_effort": "none" | "medium"` and `"chat_template_kwargs": {"enable_thinking": false | true}` on `/v1/chat/completions`.

---

## Security & Teardown

- The phone server binds **strictly to `127.0.0.1`** — it is never exposed on Wi-Fi or LAN.
- Access is only possible over the physical USB cable via `adb forward` and requires the per-session bearer token (when started from the Tarkh app).
- When finished, tear down the tunnel cleanly:
  ```bash
  adb -d forward --remove tcp:8080
  ```
