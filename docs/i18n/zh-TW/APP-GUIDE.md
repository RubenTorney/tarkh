# Tarkh 行動應用程式指南 — 安裝、設定與日常使用（`v1.3.0`）

**Tarkh** 是一款 100% 隱私、離線優先的 Android 工作區應用程式（`quanta_app/`，**`19.68 MB` 輕量 ARM64 APK**），由我們零相依性的 C++20 ARM64 推論引擎（`quanta_core`，`2.2 MB`）驅動。它可在裝置端完整執行**四大原生 C++20 模型架構**——**`Nanbeige4.3-3B`（44 層迴圈）**、**`Qwen4-35B-A3B`**、**`MiniCPM5-15B-A2.5B`** 與 **`Inkling-2-Mini`**——並整合精選 **Tarkh 行動端 Agent 模型庫**，全程零雲端帳號、零遙測傳輸、零 API 金鑰。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 行動端模型中心" /><br/>
      <sub><b>記憶體感知模型中心</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 透過 USB-C 與藍牙共享運算資源" /><br/>
      <sub><b>共享算力（USB-C 與藍牙）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 曜石黑對話介面" /><br/>
      <sub><b>曜石黑工作區</b></sub>
    </td>
  </tr>
</table>

---

## 1. 系統需求與硬體調度

| 裝置等級 | 建議記憶體 | 最佳 `v1.3.0` 模型 | 實測速度（Galaxy S24 Ultra，`--vk-lock`） |
|---|---:|---|---:|
| **4–6 GB 手機** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`)、**`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX)、**`LFM2.5-1.2B`** (`0.70 GB`)、**`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **8 GB 手機** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` 工具呼叫) + `DFlash2`、**`Ministral-3-3B`** (`94.0 TPAI`)、**`Qwen3-4B Apex`** (`95.5 TPAI`)、**`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`)、**`28.5 tok/s`** (`Inkling`) |
| **12 GB 旗艦機** *（S24 Ultra、Snapdragon 8 Gen 2/3/Elite）* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% 剪枝)、**`Qwen4-35B 96E`** (`4.54 GiB` 鎖定) 或 **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% 剪枝, `6.06 GiB` Vulkan 鎖定！) | **`24.1–29.5 tok/s`** (`MiniCPM5`)、**`15.9–20.9 tok/s`** (`Qwen4-96E`)、**`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **16 GB+ 手機 / 平板 / Pi 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**、**`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% 剪枝) | Pi 5 達 **`15.20 tok/s`** CLI（`14.41` 即時）· 行動裝置 `15–30+ tok/s` |

- **Vulkan KGSL 不可置換 UMA 記憶體鎖定（`--vk-lock`）**：在未 Root 的 Android 裝置上將熱門模型記憶體區段（`4.5–6.1 GiB`）配置於 `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` GPU 驅動程式記憶體中——將 `RssAnon` 大幅削減約 95%、維持 **`VmSwap = 0.0 MiB`**，並使多輪吞吐量提升 **`+31.5%` 至 `+53.4%`**，TTFT 加速 **`2.8×–4.5×`**。
- **自動雙 ISA 調度**：套件內同時封裝 `libquanta_core.so`（通用 ARMv8.2-A `dotprod+fp16`）與 `libquanta_core_i8mm.so`（ARMv8.6-A `i8mm SMMLA`），自動挑選最快速且安全相容的二進位執行檔。
- **ADPF PowerHAL 效能加速**：將效能核心工作執行緒註冊至 Android `ADynamicPerformanceHintManager`（`target=10 ms`），以維持持續穩定的峰值時脈。

---

## 2. 逐步安裝教學（60 秒完成）

### 步驟 1 — 安裝 Android APK
1. 從 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下載 **`Tarkh-v1.3.1-arm64.apk`**（`19.68 MB`）（或使用 `adb install -r Tarkh-v1.3.1-arm64.apk` 安裝）。
2. 若系統出現提示，請允許**安裝未知應用程式**，接著開啟 **Tarkh**。

### 步驟 2 — 從記憶體感知模型庫挑選模型（或使用零複製資料夾）
開啟 **Models → Gallery（模型 → 模型庫）**，即可瀏覽依據你手機實際記憶體自動篩選並通過測試的模型：
- **最佳精巧全能首選（0% 剪枝，8 GB+ 手機）**：[`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`（`2.46 GiB`，`80.42%` 綜合評分，`100%` 工具呼叫）+ 可選 `nanbeige43-dflash2-q4.pack`（`469 MiB`，S24 Ultra 達 **`19.9 tok/s`**）。
- **極速 5B 以下 Agent（4–12 GB 手機）**：[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid`（`62 tok/s`）、`Tarkh-Slides-0.8B`（離線 PowerPoint）、`Ministral-3-3B`、`Qwen3-4B Apex`（`95.5 TPAI`）、`Phi-4-mini`、`Llama-3.2`、`Gemma-3`、`Granite-4.0-Micro`。
- **旗艦級 35B 多模態 MoE（12 GB+ 手機）**：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2`（`0%` 剪枝，`8.9/10`）+ `246 MiB` Dec-7 `SymQ2` MTP + 可選 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`586 MiB`，原生視覺 `Fixes #6`）。
- **旗艦級 15B 程式設計與 32K 長上下文模型（12 GB 手機）**：[`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV`（`5.74 GiB`，`0` swap，`24.13 tok/s`）。
- **精巧 `128K` 上下文（6–12 GB 手機）**：[`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo`（`3.17 GiB`，`128K` 下仍達 `19.3 tok/s`）。

**零複製拖放資料夾（強烈建議用於 `5–16 GiB` GGUF）**：直接將 `.gguf` / `.pack` / `mmproj-*.gguf` 檔案複製到以下路徑：
```text
/Android/media/dev.quanta.quanta_app/models/
```
然後在 **Models → Installed（模型 → 已安裝）** 點擊 **Rescan（重新掃描）**。無須儲存空間權限，也完全不會重複複製檔案！

### 步驟 3 — 自動校準（僅需執行一次）
進入 **Models → Engine（模型 → 引擎）** 並點擊 **Auto-Calibrate（自動校準）**，讓 Tarkh 量測裝置實際的核心拓撲、LPDDR 頻寬與 Vulkan UMA 鎖定可用餘裕。

---

## 3. 核心功能與操作方式

### 專屬模式與一鍵記憶體清理
進入 **Models → Engine → Phone memory（模型 → 引擎 → 手機記憶體）**：
- **即時 RAM / ZRAM 儀表與 Vulkan 鎖定狀態**：確認模型權重已確實鎖定於不可置換的 KGSL 記憶體中（`VmSwap = 0`）。
- **一鍵 `Purge background RAM`（清理背景記憶體）**：在載入 `Qwen4-256E` 或 `MiniCPM5-Hybrid8L` 前先回收 `1.0–2.5 GiB` 背景快取記憶體。
- **一鍵 `Airplane mode`（飛航模式）捷徑**：關閉背景無線電與同步常駐服務，爭取最大的持續散熱與記憶體餘裕。

### 一鍵原生 Qwen4 視覺（`mmproj`，`Fixes #6`）
- 將 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`586 MiB`）與你的 `Qwen4-35B-A3B` GGUF 一併放置於 `/Android/media/dev.quanta.quanta_app/models/`（或透過 App 匯入）。
- 輸入工具列會顯示一個**視覺眼睛圖示**——純文字寫程式時將視覺維持**關閉**可省下約 600 MiB 記憶體；需要分析照片、文件、圖表或螢幕截圖時再切換**開啟**，即可在 `quanta_core` 內部 100% 離線處理！

### 簡化雙模式 Tarkh Continuity 接力（`[ Host | Client ]`）
點擊頂部工具列的 **Continuity（`⇄`）** 圖示：
- **`Host`（算力主機）**：透過**藍牙 / BLE**（低耗電、零 Wi-Fi 熱點耗電）或 **USB-C** 將手機的本機運算引擎分享給你的電腦。隨時點擊 **Stop sharing（停止共享）** 即可俐落中斷連線。
- **`Client`（用戶端）**：將第二台 Android 裝置（例如 Galaxy Tab）透過藍牙連線至手機——在平板大螢幕上聊天，運算則完全交由口袋裡的手機執行；隨時點擊 **Use local（使用本機）** 即可切回本機執行。

### 多輪上下文保留、全文搜尋與離線匯出
- **保留多輪上下文與網路搜尋記憶**：網路搜尋結果、KV 前綴檢查點以及中途停止的回應都會完整保留於對話上下文中，後續追問無須浪費時間重新搜尋。
- **曜石黑 / Apple Frost 淺色主題**、**全文歷史搜尋**、**滑動/多選刪除**、**可摺疊 `<think>` 思考卡片**、**附加 PDF / `.docx` / `.pptx` / CSV / 程式碼檔案**，以及**離線匯出為 A4 PDF、16:9 PPTX、Markdown 或原始碼**。
- **選用免金鑰網路搜尋**：需要最新資訊時在輸入列開啟 **Web**；維持**關閉**即可保持 100% 飛航模式級別隱私。

### 共享運算伺服器（USB-C Web UI · 藍牙 · `tarkh-desktop`）
開啟 **Models → Share（模型 → 共享）** 即可啟用以下服務：
- **免安裝 USB-C Web UI + 模型庫**（執行 `adb forward tcp:8080 tcp:8080` 後開啟 `http://127.0.0.1:8080/`）。
- **純 Rust `tarkh-desktop` 重用戶端**（`700 KB`，提供 `⚡ KV Cache %` 遙測）。
- **藍牙 RFCOMM 橋接**（`python3 bin/tarkh-bridge.py --bt auto --port 8080`），適用於筆記型電腦與 Raspberry Pi。
- **一鍵用戶端預設配置**：支援 **OpenCode**、**Claude Code**、**Cline / Roo** 與 **`curl`**。
- 詳見 [docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) 與 [docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)。

---

## 4. 疑難排解與進階技巧

- **為 12 GB 手機釋放最大可用記憶體以執行 `Qwen4-256E-Unpruned`（`15.42 GiB`）**：點擊 **Purge background RAM（清理背景記憶體）**（亦可搭配 **Airplane mode（飛航模式）**）。Tarkh 會在 Vulkan KGSL 記憶體中鎖定高達 `6.06 GiB`，同時以 `0.0 MiB` swap 從 UFS 4.0 順暢串流讀取冷門專家權重。
- **`Qwen4` 實現 `0.06 s` 極速冷啟動**：使用 `./quanta_core --repack-q4-inplace <model.gguf>` 一次性預先打包 `Q4_0` 稠密張量（可隨時以 `--unpack-q4-inplace` 還原）。
- **關於影像生成與 Browser-Use 的說明**：在 `v1.3.0` 使用者介面中，這兩個實驗性模組仍暫時保持停用狀態，以待行動端引擎進一步最佳化。
