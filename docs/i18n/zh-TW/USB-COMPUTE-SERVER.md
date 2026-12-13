# 將手機作為運算伺服器 — USB-C Web UI、Tarkh Desktop 與藍牙接力（`v1.3.0`）

**Tarkh `v1.3.1`** 可將任何現代化 Android 智慧型手機化身為 **100% 隱私、零雲端、相容 OpenAI 的行動運算與 Agent 伺服器**（固定連接埠 `:8080`、支援持久可輪換 Bearer API 金鑰、**原生 OpenAI `tools`/`tool_calls`**、內建**免安裝 Web UI + 模型庫**，以及**免 Root 最高可達 `6.06 GiB` 的 Vulkan KGSL 不可置換記憶體鎖定**），完整支援**四大原生行動引擎（`Nanbeige4.3-3B`、`Qwen4-35B-A3B`、`MiniCPM5-15B-A2.5B`、`Inkling-2-Mini`）**與完整的 **Tarkh 行動端 Agent 模型庫**。

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity 與運算伺服器架構 — USB-C Web UI、Tarkh Desktop、藍牙平板配對與 Raspberry Pi 5" />
</p>

---

## 選擇使用模式（切換免重載模型！）

在 Tarkh `v1.3.1` 中，`quanta_core` **永遠嚴格繫結至 `127.0.0.1:8080`**，並針對每一筆 `/v1/*` 請求強制執行 Bearer API 金鑰驗證。

| 模式 | 開啟方式 | 延遲 / 電量消耗 | 最適合的情境 |
|---|---|---|---|
| **模式 1 · USB-C Web UI + 模型庫** | 執行 `adb forward` 後於任意電腦瀏覽器開啟 `http://127.0.0.1:8080/` | `<0.3 ms` · 免安裝 | 即開即用的瀏覽器對話 + 在電腦端直接切換手機上的模型 |
| **模式 2 · `tarkh-desktop` 重用戶端** | `./tarkh-desktop-linux-x86_64`（`700 KB` 靜態 Rust） | `<0.3 ms` · `⚡ KV Cache %` | 多檔案本機程式碼編輯器 + `@file` 上下文釘選 + 區域網路閘道器 |
| **模式 3 · 藍牙 Continuity 接力（手機 ↔ 平板 / 電腦）** | **Tarkh Continuity (`Host \| Client`)** 或 `bin/tarkh-bridge.py --bt` | `~15 ms` · 低電量，**無 Wi-Fi 耗電** | 手機放口袋，或插著 45W PD 快充驅動三星平板或筆記型電腦 |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 淺色模式" /></a><br/>
      <sub><b>USB-C Web UI（免安裝）</b> — 圓角浮動橫幅 + 即時串流對話 · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">觀看 1.0× MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 模型庫" /><br/>
      <sub><b>內建 Web 模型庫</b> — 直接從電腦瀏覽器切換已載入的模型</sub>
    </td>
  </tr>
</table>

---

## 快速入門（30 秒）

### 步驟 1 — 在手機上載入模型
1. *（選用 — 額外釋放 +1.5 至 +2.5 GiB 記憶體！）* 點擊 **Models → Engine → Purge background RAM（模型 → 引擎 → 清理背景記憶體）**，或透過 USB 執行：
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. 載入任意 `v1.3.0` 模型（透過 **Models → Gallery** 下載，或零複製放入 `/Android/media/dev.quanta.quanta_app/models/`）：
   - **`Nanbeige4.3-3B Tarkh Boost`**（`2.46 GiB`，`0%` 剪枝，`80.4%` macro，搭配 `nanbeige43-dflash2-q4.pack` 在 S24U 達 **`19.9 tok/s`**）。
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`**（`15.42 GiB` / `--vk-lock` 鎖定 `6.06 GiB`，`8.9/10`，搭配 `246 MiB` Dec-7 `SymQ2` MTP 達 **`10.91–15.08 tok/s`**）。
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`**（`5.74 GiB`，`0` swap，短文本 **`24.13 tok/s`** / **`16K` 達 `15.69 tok/s`**）。
   - **`Inkling-2-Mini v3-Turbo`**（`3.17 GiB`，**`4K` 達 `28.5 tok/s`** / **`128K` 達 `19.3 tok/s`**）。
3. 在手機開啟 **Models → Share（模型 → 共享）**，複製你的持久 API 金鑰，並選擇 **USB-C** 或 **藍牙（Bluetooth）**。

---

### 模式 1 — USB-C（Web UI + OpenAI API + 模型庫）

```bash
# 建立一次性 USB 通道（或使用 ./bin/tarkh-usb-connect.sh 8080 實現斷線自動重連）
adb -d forward tcp:8080 tcp:8080

# 在任意瀏覽器開啟免安裝 Web UI 與模型庫：
#   http://127.0.0.1:8080/

# 直接驗證 OpenAI API：
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### 模式 2 — `tarkh-desktop v1.3.1`（純 Rust 重用戶端，`700 KB`）

啟動直連手機的超輕量瑞士單色極簡桌面工作區（顯示即時 **`⚡ KV Cache %`** 遙測、支援 `@file` 上下文釘選、預設關閉 Think 模式及淺/深色主題）：

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="透過 USB-C 連線的 Tarkh Desktop v1.3.0 曜石黑模式與即時 KV Cache 遙測" /></a><br/>
  <sub><b>USB-C 連線的 Tarkh Desktop `v1.3.0`</b> — 即時 <code>⚡ KV Cache %</code> 遙測 + 程式碼工作區 · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">觀看 1.0× MP4</a></sub>
</p>

---

### 模式 3 — 傳統藍牙 SPP / RFCOMM（`TKBT` v1）— 手機 ↔ 平板 與 手機 ↔ 電腦

可在火車、飛機或受限網路環境下完全離線運作；當手機接著 USB-PD 充電時，**手機本身的電力消耗極低**：

#### 手機 ↔ Android 平板（Tarkh Continuity）
1. 先在 Android 藍牙設定中將手機與平板配對一次。
2. 在**手機**（運算主機）上：點擊 **Continuity（`⇄`）** 圖示 → **`Host`** → 開啟 **Bluetooth / BLE**。
3. 在**平板**（用戶端）上：點擊 **Continuity（`⇄`）** → **`Client`** → 選擇你的手機（或掃描配對 QR Code）。平板上的每一筆對話訊息現在都會交由手機的本機引擎執行，並透過加密藍牙即時串流回傳！隨時點擊 **Use local（使用本機）** 即可切回本機運行。

#### 手機 ↔ 電腦 / 筆電 / Raspberry Pi（`bin/tarkh-bridge.py`）
1. 先在作業系統的藍牙設定中將手機與電腦配對一次。
2. 在手機上：開啟 **Models → Share → Bluetooth**，開啟 **Bluetooth RFCOMM Bridge**（必要時點擊 **Make visible (Pair PC)**）。
3. 在電腦端執行（零第三方相依套件——純 Python 3.9+ 標準函式庫，在 Linux 上使用現代化 BlueZ 5 D-Bus `ProfileManager1`）：
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # 或明確指定手機的藍牙 MAC 位址：
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. **Web UI（`http://127.0.0.1:8080/`）**與 **OpenAI API（`http://127.0.0.1:8080/v1`）**皆可透過多工 `TKBT` v1 訊框串流提供完全一致的功能（可執行 `python3 bin/tarkh-bridge.py --self-test` 自我測試）。

---

## 連接至 OpenCode（VS Code 內建終端機或 CLI）

> **行動端加速訣竅（`v1.3.0` 原生工具呼叫）：** 定義一個精簡的 `"tarkh-builder"` Agent，設定 `"tool_call": true` 並僅保留核心工具（`shell`、`write`、`read`、`edit`、`webfetch`）——可將提示詞開銷減少約 **`~7×`**，同時保有完整的自主工具執行能力！（也可直接在 **Models → Share** 中點擊 **OpenCode** 複製預填完成的 JSON。）

將 `tarkh-phone` 加入 `~/.config/opencode/opencode.json`：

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

## 連接至 Claude Code、Cline、Roo Code、Aider 或 Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

連接 **Claude Code**（透過本機 LiteLLM 橋接）：
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 安全性架構

- **`quanta_core` 絕不開放公開網路通訊端**：引擎永遠僅繫結 `127.0.0.1:8080`，並在每一筆 `/v1/*` 請求強制要求 `Authorization: Bearer <tk-...>`。
- **藍牙 RFCOMM 橋接採手動啟用（opt-in）設計**：必須完成作業系統層級的加密藍牙配對（Android 12+ 需具備 `BLUETOOTH_CONNECT` 權限），且全程端到端強制驗證 Bearer API 金鑰。
- 當你點擊 **Stop sharing（停止共享）**、卸載模型或關閉 Tarkh 時，所有遠端橋接服務皆會自動關閉。
