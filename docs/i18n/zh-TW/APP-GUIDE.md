# Tarkh 行動應用指南: 安裝、設定與日常使用 (`v2.4.3`)

**Tarkh v2.0** 是一款 100% 注重隱私、離線優先的行動端 AI 工作區應用程式（`quanta_app/`，完整提供 **16 種語言原生在地化**，涵蓋 **繁體中文、简体中文、English、Français、日本語** 並支援頂部列即時切換），由零相依性 C++20 ARM64 推論引擎（`quanta_core` + 單檔自包含 **`.tarkh`（`TARKH001`）** 原生格式）驅動。它可在裝置本機完整運作四大 0% 專家剪枝的 Tarkh v2.0 旗艦模型——**`Qwen4-35B-A3B`（`8.79 GiB`）**、**`Inkling-2-Mini`（`6.63 GiB`）**、**`MiniCPM5-15B-A2.5B`（`4.04 GiB`）** 與 **`Nanbeige4.3-3B`（`1.65 GiB`）**——無需雲端帳號、零遙測回傳、零 API 金鑰。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-tw-live.png" width="100%" alt="Tarkh v2.0 Android 中文實機工作區" /><br/>
      <sub><b>行動端工作區（中文）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.0 Android 英文實機工作區" /><br/>
      <sub><b>Live Mobile Workspace (EN)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.0 Android 日文實機工作區" /><br/>
      <sub><b>モバイルワークスペース（JA）</b></sub>
    </td>
  </tr>
</table>

---

## Tarkh Mobile v2.4.3 新功能

- **預設自動啟用 `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` (零開關)**: 為 `Qwen4-35B-A3B` 與 `MiniCPM5-15B-A2.5B` 預設啟用，維持 **SHA-256 100% 位元精確** (`4.6K` 三針檢索 `3/3`) 同時節省 **`-28.1%` 至 `-28.3%`** KV 記憶體 (`70.6 -> 50.6 MiB` / `99.8 -> 71.8 MiB`)。
- **Galaxy S24 Ultra 多上下文實測 (`12 GB`, `batt <= 35.0 C`, `temp=0.0`)**:
  - **`Qwen4-35B-A3B` (`7.96 GiB`)**: `0.5K` `pp 89.79 / tg 32.36` (`pk 56.35`) · `32K` **`79.17 / 31.32 t/s`** · `64K` **`78.76 / 30.70 t/s`** · `128K` **`69.05 / 25.12 t/s`** · **`256K` `56.64 / 21.39 t/s`** (`hot 61.0 MiB`, SHA 一致)。
  - **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**: `0.5K` **`190.44 / 77.88 t/s`** (可選 `CoPrune-12` 達 `86.49`) · `4.6K` **`150.81 / 19.71 t/s`** (`3/3`) · `16K` **`134.38 / 30.97 t/s`** · `32K` **`115.05 / 34.36 t/s`**。
  - **`Inkling-2-Mini` (`6.63 GiB`, 預設精確 3-pass)**: `0.5K` **`53.04 / 23.05 t/s`** (`+11.5%` prefill) · `16K` **`39.98 / 19.20 t/s`**。
- **修復 Markdown 有序清單 (`1, 2, 3, 4`) 與阿拉伯語 RTL 程式碼區塊**: 修復空行分隔的編號清單重設為 `1, 1, 1, 1` 的問題，並確保 RTL 介面中的程式碼區塊維持 `LTR` 方向。

---

## 1. 依裝置記憶體選型與全自動裝置調校

Tarkh v2.0 堅持 **零參數開關體驗**：**`TARKH-MFlashKV-Edge v2`**（`Block-16 BinKV-Q4` + `4 KiB` 對齊原生 `f2fs` / `APFS` 無連結溢寫，`0-ULP` 位元精確）、**Lazy Geometric KV**、**Lazy Vision（啟動與閒置 `0 ms` / `0 MiB`）**、**Quanta 熱專家記憶體池**、無損 **Prompt-Lookup**、**持久化 `.kvcache` 前綴快取**、**Adreno 750 Vulkan 混合 Prefill** 以及 **自適應推測守衛** 皆預設 **100% 自動運作**，使用者介面僅保留簡潔的 **`省電 / 平衡 / 極致`（`Eco / Balanced / Max`）** 效能檔位。

| 裝置記憶體等級 | 推薦 Tarkh v2.0 一鍵交鑰匙套組 | 套組內容與架構 | 雙風扇散熱 S24 Ultra 實測（`12 GB`，2× 風扇，`batt 27.0–31.4 °C`，零開關） |
|---|---|---|---|
| **4–6 GB 手機與 6 GB iPhone** | **`Nanbeige4.3-3B · Tarkh v2.0`** *（另可選精巧 Agent GGUF `0.40–1.29 GB`）* | **`1.65 GiB`** `.tarkh`（`3.40 bpw`，4.17B 2×22L 稠密）+ `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** 工具呼叫 · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`**（`kv 72.5 MiB`）· `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`**（`978.1 vs 10,032 MiB`，**`-90.3%` / `-8.84 GiB`**） |
| **8 GB 手機與 8 GB iPhone** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4.04 GiB`** `.tarkh`（`2.31 bpw`，15B MoE `160E`，0% 剪枝）+ `0.03 GiB` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136.8 (峰) / 79.0 \| tg 41.5 (39.9) t/s`** · `16K`: **`87.8 \| 49.3 t/s`**（`acc 89.0%`）· `64K`: **`63.5 \| 32.8 t/s`**（`-77%` KV）· `128K`: **`46.8 \| 11.7 t/s`**（`-84.1%` KV，`+13.9×` Block-16）· `256K`: **`28.6 \| 8.2 t/s`**（`394.5 vs 3,194 MiB`，**`-87.6%`**） |
| **12 GB 旗艦機** *（Galaxy S24/S25 Ultra、SD8 Gen 2/3/Elite、Pixel 9 Pro）* | **`Qwen4-35B-A3B · Tarkh v2.0`** *（或 **`Inkling-2-Mini · Tarkh v2.0`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`）* | **`8.79 GiB`** `.tarkh`（`2.15 bpw`，35B MoE `256E`，0% 剪枝）+ `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`pp 69.8 \| tg 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`**（`-35%`）· `32K`: **`65.4 \| 19.6`**（`-64%`）· `64K`: **`60.6 \| 17.4`**（`-78%`，`2.0×`）· `128K`: **`59.9 \| 17.0 t/s`**（`170.5 vs 1,130 MiB`，**`-85.0%`**）· **`256K`: `49.9 \| 11.2 t/s`**（`260.9 vs 2,260 MiB`，**`-88.5%` / `-2.0 GiB`**）· 實機 JSON **`28.4`** / 程式碼 **`22.7 t/s`** · `K=6+Eq.4` **`GSM8K-50 94.0%`** · **Inkling-2**：`0.5K` **`22.9 \| 23.1`**、`64K` **`22.7 \| 14.9`**、`128K` **`31.9 \| 9.9 t/s`**（`-84.4%` KV） |
| **16 GB+ 手機 / 平板** | **`Qwen4-35B-A3B · Tarkh v2.0`** *（含 Lazy Vision 交鑰匙套組）* | **`8.79 GiB`** 全記憶體常駐 + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision | `0` 缺頁中斷 · 透過 `TARKH-MFlashKV-Edge v2` 跑滿 `256K` 上下文 + 即時 `.kvcache` 還原（`159 ms`，TTFT 加速 `46.7×`） |

- **全自動 `TARKH-MFlashKV-Edge v2`（零開關）**：結合 `Block-16 BinKV-Q4`、`4 KiB` 對齊原生 `f2fs`（Android）／`APFS`（iOS）無連結溢寫與 **Lazy Geometric KV**——四大 `.tarkh` 模型皆通過 **`0-ULP`（`0.000000e+00`）位元精確驗證**，於 Vault-7（`6,146` tokens，`67%` 溢寫）精準召回 `AMBER-FALCON-9421` 並使讀取放大降低 **`95.6×`**（`1,559.23 → 16.30 MiB`）。
- **全自動 Quanta 熱專家記憶體池**：在 8–12 GB Android 手機與 iPhone 上，將熱門 MoE 專家釘選於匿名記憶體（`RssAnon`），並透過零快取汙染 `::pread()` 讀取冷門專家（Android 使用 `POSIX_FADV_DONTNEED`；iOS 使用 `F_NOCACHE` + `os_proc_available_memory()` 嚴格 Jetsam 安全下限），杜絕 `kswapd` 抖動與 OOM 閃退，維持 `0-ULP` 精確一致。
- **全自動雙 ISA 排程**：同時打包 `libquanta_core.so`（ARMv8.2-A `dotprod+fp16`）與 `libquanta_core_i8mm.so`（ARMv8.6-A `i8mm SMMLA`），自動選用晶片支援的最快安全引擎。
- **效能設定檔（`省電 / 平衡 / 極致`）與溫控保護**：預設採用 **`平衡`**（最佳能效甜點）。手機溫度升高時，對話畫面會顯示溫控橫幅並提供一鍵 **`切換至省電`** 按鈕，平穩控頻並保持電池溫度舒適。*（互動式 **Tarkh CLI** 為 **敬請期待 (TBA)**，將於後續版本推出。）*

---

## 2. 分步安裝教學（60 秒完成）

### 步驟 1 — 安裝 Android APK（或 iOS Beta）
1. 前往 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下載 **`Tarkh-v2.0-arm64.apk`**（或執行 `adb install -r Tarkh-v2.0-arm64.apk`）。
2. 若系統提示請允許**安裝未知應用程式**，接著啟動 **Tarkh**。應用程式會自動偵測系統語系（支援 **16 種完整在地化語言**，隨時點擊頂部語言徽章即可切換繁體中文、English、日本語等）。
3. *使用 iPhone？* 請見 [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) 取得原生 `QuantaCore.xcframework` iOS Beta 建置說明。

### 步驟 2 — 一鍵交鑰匙模型庫套組（穩定背景續傳或零複製拖放資料夾）
開啟 **模型 → 目錄（Models → Catalog）**（或在空白對話頁點擊 **安裝最佳模型**），即可依裝置真實記憶體安裝完整 **一鍵交鑰匙模型庫套組**（亦可透過 USB-C 從 **Tarkh Desktop** 遠端觸發！）：
- **完整一鍵套組**：每款旗艦皆原子化一次拉取全部必備檔案——**`Qwen4-35B-A3B`** 自動下載 Base（`8.79 GiB`）+ `pread` PLE（`5.07 GiB`）+ `DFLASH-2` ML-24K（`0.14 GiB`）+ **Lazy Vision `mmproj`（`0.57 GiB`）**；**`MiniCPM5-15B`** 下載 Base（`4.04 GiB`）+ `EAGLE-3` Tree-5（`0.03 GiB`）；**`Inkling-2-Mini`** 下載 Base（`6.63 GiB`）+ `DFLASH-2` 16K（`0.21 GiB`）；**`Nanbeige4.3-3B`** 下載 Base（`1.65 GiB`）+ `DFLASH-2` 16K（`0.26 GiB`）。
- **Android `ForegroundService` 與 WakeLock**：大型模型透過 `ModelDownloadService`（`dataSync` 前景服務搭配局部 WakeLock、Wi-Fi 鎖定與即時通知列 `%`、`MB/s`、`ETA`、`取消`）穩定下載，關閉螢幕依然順暢執行。
- **斷點續傳與 `ETag` 驗證（`If-Range`）**：自動接續中斷的傳輸、妥善處理 HTTP `416` 不重複下載、遇暫時斷線自動退避重試（`2s → 5s → 10s`），取消時立即釋放 `.part` 暫存空間。
- **語系配對精巧草稿模型**：自動為模型配對無損 `DFLASH-2` / `EAGLE-3` 草稿模型（並依當前語言選用精巧 8K 語系專用草稿包）。

**零複製拖放資料夾（適合本機 USB 傳輸）：** 直接將 `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` 檔案複製到：
```text
/Android/media/dev.quanta.quanta_app/models/
```
接著在 **模型 → 已安裝** 點擊 **重新掃描（Rescan）**——無需額外儲存權限、零檔案重複複製。

---

## 3. Tarkh v2.0 核心功能與使用方式

### 網路搜尋與深度研究引擎 V2（零 API 金鑰）
將 **Web** 保持**關閉**即可享有 100% 飛航模式離線隱私；需要即時資訊時，在輸入列開啟 **Web** 或 **深度研究**：
- **快速網路搜尋（`8` 來源）** 與 **深度研究（`12–16` 來源，雙輪查詢擴展）**——完全免費且無需任何 API 金鑰。
- **引擎 V2 智慧檢索**：採用**保留實體之查詢清理**、**嚴格依主題門控之開發／科研來源**（僅於技術、程式與科研提問查詢 GitHub、Hacker News 與 arXiv，避免干擾一般搜尋），並於頂部結果執行**以查詢為焦點的 Readability 全文摘錄重排**。
- **原生深度研究完成通知**：啟動多來源深度研究後即可鎖定螢幕或切換其他 App，附引用的完整報告一產生完畢，Android 立即推播原生 **`深度研究已完成`** 通知。

### `256K` 長上下文（`TARKH-MFlashKV-Edge v2`）、`.kvcache` 與自動壓縮
- **全自動 `TARKH-MFlashKV-Edge v2`（`0.5K → 256K`）**：結合 `Block-16 BinKV-Q4` + `4 KiB` 對齊原生 `f2fs`/`APFS` 無連結溢寫 + **Lazy Geometric KV**，將 `128K–256K` KV 記憶體縮減 **`-84.1%` 至 `-90.3%`**（四大模型全數 `0-ULP` 位元精確，Vault-7 `pread` 降低 **`95.6×`**）——免設定即於 12 GB 手機解鎖 `256K`（`Qwen4-35B` `260.9 MiB`、`MiniCPM5-15B` `394.5 MiB`）並讓 `Nanbeige4.3-3B` 支援 `128K`（`-8.84 GiB` RAM）。
- **持久化 `.kvcache` 前綴快取**：切換 App 或重啟後，於 Galaxy S24 Ultra 僅需 **`159 ms`** 即可恢復多輪對話（TTFT 提速 `46.7×`），並與 `MFlashKV-Edge v2` 達成 `0-ULP` 互通。
- **自動壓縮（`80%` 門檻）**：當長對話達到上下文額度 `80%` 時，Tarkh 會自動將較早輪次濃縮為精簡記憶區塊，同時**逐字保留最近 2 輪對話**，避免中途爆窗崩潰。

### Lazy Vision 惰性視覺（`--mmproj`，啟動與閒置 `0 ms` / `0 MiB`）
- 直接內附於 **`Qwen4-35B-A3B` 一鍵套組**（`mmproj-Qwen4-35B-A3B-Q8_0.gguf`，`0.57 GiB` / `586 MiB`），27 層 ViT 編碼器於啟動及純文字對話期間完全不映射記憶體（**`0 ms` 啟動開銷、`0 MiB` RAM**），直到你附加第一張相片、截圖、圖表或文件才即時載入。
- 隨時點擊輸入列的圖片附件圖示即可 100% 離線視覺分析——零手動開關、不浪費記憶體。

### 連接電腦（USB-C）與一鍵安全配對（嚴格 Bearer 驗證）
從頂部列或 **模型 → 連接電腦（USB-C）** 進入：
- **零未授權存取**：每個 `/v1/*` 與 `/tarkh/*` 端點一律要求有效 `Authorization: Bearer <token>` 標頭——即使於本機回環亦然。
- **一鍵 USB-C 配對**：以 USB-C 連接電腦並啟動 **`tarkh-desktop`**，手機將顯示 6 位驗證碼確認對話框（**`允許 <client> 連線？驗證碼：123-456`** `[允許]` `[拒絕]`），核准後簽發該電腦專屬的 256-bit 權杖，並可隨時單獨撤銷或全部撤銷。
- **藍牙接力（`主機 | 用戶端`）**：透過加密藍牙 RFCOMM/BLE 驅動平板或筆電，完全無 Wi-Fi 熱點耗電。
- **一鍵 IDE 預設組態**：內建 **OpenCode**、**Claude Code**、**Cline / Roo** 與 **`curl`** 預設範本。詳見 **[USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)** 與 **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**。

### 雙模式內建基準測試與一鍵社群匿名回報
前往 **模型 → 基準測試**，可直接於手機執行貼近實境的 **真實工作階段 KV（`2K→256K`）** 或 **冷機壓力測試**，並可自願點擊 **分享我的基準測試（GitHub）** 上傳匿名化 `tarkh-bench-report-v1` JSON 至 [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)（零提示詞、零序號、零私密資料），協助 Tarkh 針對你的晶片推送自動調校設定檔。

### 日常工作區細節打磨
- **簡潔／專家模式（自動記憶）**：簡潔模式保持畫面清爽；專家模式顯示即時 `tok/s`、`TTFT`、KV 命中率、ZRAM/RAM 儀表與手動校準。
- **記憶體安全啟動**：自動重新載入上次模型前檢查真實可用記憶體，若背景 App 佔用過高則改以安全的一鍵 **`點擊載入 <model>`** 橫幅提示。
- **無縫續寫與復原新對話**：**繼續**可無痕接續截斷回覆而不插入假使用者訊息；點擊**新對話**時提供**復原**提示條。
- **離線附件與匯出**：支援附加 PDF / `.docx` / `.pptx` / CSV / 原始碼，並將回覆離線匯出為 **A4 PDF**、**16:9 PPTX**、**Markdown** 或 **原始碼**，提供 **Obsidian Dark** 與 **Apple Frost Light** 雙主題。

---

## 4. 疑難排解與進階技巧

- **於 12 GB 手機為 `Qwen4-35B-A3B` 騰出最大可用 RAM**：載入前開啟 **模型 → 進階 → 手機記憶體**，點擊 **清理背景 RAM**（亦可選開 **飛航模式**）。
- **進行數小時桌面開發工作階段？** 請參閱 [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)（拆保護殼、80% USB-C 旁路充電、深色 OLED 最低亮度並開啟**保持螢幕常亮（全速）**、小型桌面立架／風扇），輕鬆維持電池溫度遠低於 `39.5 °C`。
- **對話中手機升溫？** 直接點擊對話內溫控橫幅的 **切換至省電**，無需重啟引擎即可平穩降溫。

---

## v2.2.1 新特性：文件工作室、內建網頁瀏覽、連續語音輸入與 16 語言鎖定

- **文件工作室（Word `.docx`、Excel `.xlsx`、PowerPoint `.pptx`、PDF `.pdf`、Markdown `.md`）**：匯出前可在應用內即時預覽文件、多表 Excel 表格與 16:9 簡報，點擊附件即可直接檢視內容。
- **可點擊來源與內建網頁瀏覽器**：網頁搜尋與深度研究回覆中的 `[1]` 引用徽章、Markdown 連結與底部來源列皆可一鍵在應用內瀏覽器開啟並快速關閉。
- **手動停止的連續語音聽寫**：自然停頓不會中斷錄音，再次點擊麥克風按鈕才結束輸入。
- **16 種語言回覆鎖定**：即使檢索來源多為英文，回覆仍會自動維持介面所選語言。
- **筆電零 Root 溫控護航（桌面版）**：自動偵測筆電並平滑控溫降頻，桌機與樹莓派 5 零負擔。
