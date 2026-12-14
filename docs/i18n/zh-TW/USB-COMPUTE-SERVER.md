# 將手機化為算力伺服器 — 一鍵 USB-C 配對、Tarkh Desktop 與藍牙接力（`v2.0`）

**Tarkh v2.0** 能將任何現代 Android 智慧型手機轉化為 **100% 隱私、零雲端、相容 OpenAI 協定的隨身算力與代理伺服器**（本機回環 `:8080`、透過 **一鍵 USB-C 配對** 實施每台電腦專屬 Bearer 驗證、原生 OpenAI `tools`/`tool_calls`、**Lazy Vision `--mmproj`（啟動 `0 ms`/`0 MiB`）**、全自動 **Quanta 熱專家記憶體池**、全自動 **`TARKH-MFlashKV-Edge v2`** 支援高達 **`256K` 遠端上下文**，以及直接於 Tarkh Desktop 透過 USB-C 遠端橋接管理的 **一鍵交鑰匙模型庫套組**），流暢運作四大 0% 專家剪枝 **`.tarkh`（`TARKH001`）** 旗艦模型（**`Qwen4-35B-A3B`**、**`MiniCPM5-15B-A2.5B`**、**`Inkling-2-Mini`**、**`Nanbeige4.3-3B`**）。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 統一算力伺服器與多裝置接力架構（Tarkh CLI — 敬請期待）" /><br/>
  <sub><i>說明：架構總覽中的互動式 <b>Tarkh CLI</b> 為 <b>敬請期待 (TBA)</b>，將於後續版本推出。</i></sub>
</p>

---

## 1. 選擇連線模式（零模型重載）

於 Tarkh v2.0 中，`quanta_core` **嚴格僅綁定 `127.0.0.1:8080`** 且所有 `/v1/*` 與 `/tarkh/*` 端點一律強制檢查 `Authorization: Bearer <token>`——即便在本機回環也不例外，確保手機上其他應用程式未經你的明確授權絕無法存取本機引擎。

| 模式 | 開啟位置 | 延遲 / 電量 | 最適合 |
|---|---|---|---|
| **模式 1 · `tarkh-desktop v2.0`（一鍵 USB-C 配對）** | `./tarkh-desktop`（`1.7 MiB` 純 Rust；Linux / macOS / Windows / Pi 5） | `< 0.3 ms` · 即時儀表板 + 網路搜尋 V2 | 多檔本機程式碼編輯器、深度研究 V2、Auto-Compact、`@file` 上下文與 IDE 閘道器 |
| **模式 2 · 免安裝 USB-C Web UI** | 執行 `adb forward` 後於任意桌面瀏覽器開啟 `http://127.0.0.1:8080/` | `< 0.3 ms` · 零安裝 | 即開即用瀏覽器對話與切換手機模型 |
| **模式 3 · 藍牙接力（手機 ↔ 平板 / 電腦）** | **Tarkh Continuity（`主機 \| 用戶端`）** 或 `bin/tarkh-bridge.py --bt` | `~15 ms` · 低耗電、**零 Wi-Fi 耗電** | 手機放口袋即可全程離線驅動平板或筆電 |

---

## 2. 快速開始（30 秒）

### 步驟 1 — 於手機載入一鍵交鑰匙 Tarkh v2.0 套組（或從 Tarkh Desktop 遠端載入）
1. *（12 GB 手機選用）* 點擊 **模型 → 進階 → 手機記憶體 → 清理背景 RAM**，或經 USB 執行：
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. 於手機 **模型 → 目錄** 或直接在 **Tarkh Desktop** 內透過 **USB-C 遠端橋接** 安裝並載入任一 **一鍵交鑰匙 Tarkh v2.0 套組**（`TARKH-MFlashKV-Edge v2` 自動啟用至 `256K`，`0-ULP` 一致且 KV RAM 縮減 `-84.1%` 至 `-90.3%`）：
   - **`Qwen4-35B-A3B-Tarkh-v2`**（`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**，附加首圖前閒置 `0 ms`/`0 MiB`）— 雙風扇 S24 Ultra：`0.5K` **`69.8 | 22.0 t/s`**、`16K` **`66.6 | 19.5`**、`64K` **`60.6 | 17.4`**、`128K` **`59.9 | 17.0 t/s`**（`-85.0%` KV）、**`256K` `49.9 | 11.2 t/s`**（`-88.5%` / `-2.0 GiB` KV），實機 JSON **`28.4 t/s`** / 程式碼 **`22.7 t/s`**，`15/16 (93.8%)` 工具呼叫，`GSM8K-50 94.0%`。
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5）— `0.5K` **`136.8(pk) / 79.0 | 41.5 (39.9) t/s`**、`16K` **`87.8 | 49.3 t/s`**、`64K` **`63.5 | 32.8 t/s`**、`128K` **`46.8 | 11.7 t/s`**（`-84.1%` KV）、**`256K` `28.6 | 8.2 t/s`**（`-87.6%` / `-2.73 GiB` KV）。
   - **`Inkling-2-Mini-Tarkh-v2`**（`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K，精確 `K=8`）— `KL 0.135`，`14/16 (87.5%)` 工具呼叫，`0.5K` **`22.9 | 23.1 t/s`**、`64K` **`22.7 | 14.9`**、`128K` **`31.9 | 9.9 t/s`**（`-84.4%` KV）。
   - **`Nanbeige4.3-3B-Tarkh-v2`**（`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K）— `16/16 (100%)` 工具呼叫，`0.5K` **`72.3 | 16.0 t/s`**、`128K` **`19.1 | 1.5 t/s`**（`-90.3%` / `-8.84 GiB` KV），適配 4–6 GB 手機。

### 步驟 2 — 透過一鍵 USB-C 配對連接電腦（推薦）
1. 以 USB-C 將 Android 手機連接電腦（僅需開啟一次 **USB 偵錯**）並啟動 **`tarkh-desktop`**：
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. 於 Tarkh Desktop 點擊 **配對手機**（`POST /tarkh/pair/request`）。
3. 手機顯示清楚的 6 位驗證碼確認提示：
   **`允許 <電腦名稱> 連線？驗證碼：123-456` `[允許]` `[拒絕]`**
4. 點擊 **允許** — Tarkh 會簽發專屬的 256-bit 每台電腦 Bearer 權杖並一次性交付桌面用戶端。隨時可於 **模型 → 連接電腦（USB-C）** 單獨撤銷任一已配對電腦或點擊 **`全部撤銷`**。

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-zh-TW-live.png" width="90%" alt="Tarkh Desktop v2.0 透過 USB-C 連接手機並顯示即時診斷儀表板" />
</p>

### 手動 USB-C 通道（瀏覽器 Web UI 或直接 `curl`）
```bash
# 透過 USB-C 轉發 8080 埠（或使用 ./bin/tarkh-usb-connect.sh 8080 自動重連）
adb -d forward tcp:8080 tcp:8080

# 於瀏覽器開啟免安裝 Web UI：
#   http://127.0.0.1:8080/

# 以 Bearer 權杖直接驗證 OpenAI API：
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. 藍牙傳統 SPP / RFCOMM（`TKBT` v1）— 手機 ↔ 平板與手機 ↔ PC

100% 離線運作（火車、班機、受限 Wi-Fi 環境），手機耗電量極低：

- **手機 ↔ Android 平板（Tarkh Continuity）**：於 Android 藍牙設定完成一次配對 → 手機點擊 **接力（`⇄`）→ `主機`** → 平板點擊 **接力（`⇄`）→ `用戶端`** 並選取手機（或掃描配對 QR）。隨時點擊 **使用本機** 即可切回。
- **手機 ↔ PC / 筆電 / Raspberry Pi（`bin/tarkh-bridge.py`）**：於作業系統藍牙設定完成一次配對 → 手機開啟 **藍牙 RFCOMM 橋接** → 於電腦執行（純 Python 3 標準函式庫）：
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. 連接程式開發代理（`OpenCode`、`Claude Code`、`Cline / Roo`）

> **全速秘訣：** 請在 **連接電腦（USB-C）** 開啟 **保持螢幕常亮（全速模式）** 並搭配最低亮度與 80% 旁路充電（[docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)），避免休眠時 Android 限制高效能 CPU 核心。

### Pi Coding Agent 一行指令自動配對（手機端最快・`~1.3K` 精簡提示詞）
```bash
npm install -g @earendil-works/pi-coding-agent
python3 bin/tarkh-bridge.py --usb --pair-pi
pi --offline --no-skills --no-mcp
```
*（僅載入 `read` / `write` / `edit` / `bash` 四大核心工具，無背景標題產生請求，全程維持熱 KV 快取。）*

### OpenCode 一行指令自動配對
```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```
*（自動建立 `adb forward`、於手機彈出 6 位數驗證碼並以 `chmod 600` 寫入 `~/.config/opencode/opencode.json`。）*

### OpenCode（`~/.config/opencode/opencode.json`）
```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "small_model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PAIRING_TOKEN>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh v2.0 On-Device Engine (MFlashKV-Edge v2)",
          "tool_call": true,
          "limit": { "context": 262144, "output": 4096 }
        }
      }
    }
  }
}
```

### Claude Code / Cline / Roo Code / Aider
```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PAIRING_TOKEN>"
export OPENAI_MODEL="quanta-local"

# 透過本機 LiteLLM 橋接連接 Claude Code：
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. 安全架構

- **僅限本機回環引擎 + 強制 Bearer 驗證**：`quanta_core` 僅綁定 `127.0.0.1:8080`，每個請求均強制驗證 `Authorization: Bearer <token>`。
- **每台電腦專屬可撤銷配對權杖**：每部配對桌機皆於手機螢幕明確核准 6 位驗證碼後方核發專屬 256-bit 權杖；撤銷任一電腦即刻令其權杖失效。
- **加密藍牙橋接**：僅於手動啟用時運作，要求系統級藍牙配對（`BLUETOOTH_CONNECT`），並全程實施端對端 Bearer 驗證。
- **乾淨關機與桌面端退出清理**：點擊 **停止分享**、卸載模型或關閉 Tarkh Desktop 時，所有 USB-C／藍牙橋接與受管桌面子處理程序皆乾淨終止，不留任何孤兒處理程序或陳舊鎖定檔。*（說明：互動式 **Tarkh CLI** 為 **敬請期待 (TBA)**，將於後續版本推出。）*
