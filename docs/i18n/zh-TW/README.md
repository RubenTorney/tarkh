<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Tarkh 單色極簡應用程式圖示" />
</p>

<h1 align="center">Tarkh v2.4.3: 原生裝置端 AI 推論引擎、行動端、桌面端與 Raspberry Pi 5 生態系統</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <strong>繁體中文</strong> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <a href="../es/README.md">Español</a> ·
  <a href="../pt/README.md">Português</a> ·
  <a href="../ru/README.md">Русский</a> ·
  <a href="../de/README.md">Deutsch</a> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="下載 Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-%E6%95%AC%E8%AB%8B%E6%9C%9F%E5%BE%85%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — 敬請期待 (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-%E9%80%8F%E6%98%8E%E5%9F%BA%E6%BA%96%E5%8D%94%E5%AE%9A%20v2.0-2D6A4F?style=for-the-badge" alt="透明基準協定 v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20%E4%B8%8B%E8%BC%89-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ 下載"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"將前沿等級的本機智慧裝進你口袋裡的手機與眼前的桌面——無需獨立顯示卡、無需雲端、無需 DGX B200。"***

**Tarkh v2.0** 是一套開源、零外部相依性的 C++20 本機 AI 推論引擎（`quanta_core`）與多裝置邊緣生態系統，核心圍繞單檔自包含的 **`.tarkh`（`TARKH001`）** 硬體預打包權重格式（`TVQ + PV-Tuning`）打造——讓 **0% 專家剪枝的 35B MoE、26.1B 迴圈推理模型、15B MoE 與 4.17B 稠密模型**在 **Android**、**iPhone（iOS Beta）**、**Raspberry Pi 5（8 GB 與 16 GB）** 以及 **Tarkh Desktop（Linux / macOS / Windows / Pi 5）** 上原生離線運作。*（互動式 **Tarkh CLI** — **敬請期待 (TBA)**，將於後續更新推出。）*

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 統一本機推論生態系統（Tarkh CLI — 敬請期待）" /><br/>
  <sub><i>說明：生態架構圖中的互動式 <b>Tarkh CLI</b> 為 <b>敬請期待 (TBA)</b> — 未隨 v2.0 同步發佈，將於後續版本推出。</i></sub>
</p>

---

## Tarkh v2.4.3 新功能 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 與 Markdown 修復)

- **預設自動啟用 `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: 在 Galaxy S24 Ultra 與 Raspberry Pi 5 上維持 **`3/3` 三針檢索與 SHA-256 100% 位元精確**，KV 記憶體降低 **`-28.1%` 至 `-28.3%`** (`Qwen4` `50.6 MiB`, `MiniCPM5` `71.8 MiB`)。
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** 支援至 **`256K` (`pp 56.64 / tg 21.39 t/s`, `hot 61.0 MiB`)**, `32K` `31.32 t/s`, `128K` `25.12 t/s` · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`CoPrune-12`: `86.49`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (預設精確 3-pass)。
- **Raspberry Pi 5 (`16 GB`, 原生系統與 [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: TarkhOS v0.2 實測 **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON (`256K`, 較 v0.1 `+32.3%`, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**。
- **Markdown 介面修復與 16 語言截圖**: 修復有序清單 (`1, 2, 3, 4`) 與阿拉伯語 RTL 程式碼區塊方向，全面更新 16 種語言截圖。

---

## Tarkh v2.0 核心革新亮點

- **原生自包含 `.tarkh`（`TARKH001`，`TVQ + PV-Tuning`）格式**：單一檔案內嵌硬體預打包向量量化權重（`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`）、`INT8` 詞嵌入、`BF16/FP32` 精確歸一化與路由層、分詞器及模型組態。原生 `NEON / SDOT / i8mm`（ARM64）、**Adreno 750 Vulkan 1.1 DP4A 混合 Prefill**（依記憶體自動切換 CPU/GPU）與 `AVX2`（x86-64）核心皆通過 `0-ULP` 精度一致驗證。四大旗艦模型全數維持 **0% 專家剪枝**與 **100% 精確完整詞表 Logits**。詳見 [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)。
- **全自動 `TARKH-MFlashKV-Edge v2`（`Block-16 BinKV-Q4` + `4 KiB` 對齊原生 `f2fs` / `APFS` 無連結溢寫）— 零參數開關直達 `256K`**：於四大旗艦模型與 Android、iOS、Raspberry Pi 5、Tarkh Desktop 上 **100% 預設自動啟用**——經實測證明 **`0-ULP`（`0.000000e+00`）位元級精確一致**（涵蓋全新 `MFlashKV`、`.kvcache` 存讀互通、截斷／部分還原與 `128K`）；**Vault-7 `6,146`-token 大海撈針（`67%` 溢寫至磁碟）**精準召回 `AMBER-FALCON-9421`，讀取放大暴降 **`95.6×`**（`1,559.23 → 16.30 MiB`）。將 `128K–256K` KV 記憶體大幅縮減 **`-84.1%` 至 `-90.3%`**——首度在 **12 GB 手機上實現 `256K` 35B MoE**（`Qwen4-35B`：`pp 49.9 / tg 11.2 t/s`，`260.9 MiB` 對比 `2,260 MiB`，**節省 `-2.0 GiB` RAM**），`128K` `Qwen4-35B` 達 **`pp 59.9 / tg 17.0 t/s`**（`170.5 MiB`）且在 **Raspberry Pi 5 16 GB** 跑出 **`7.96 t/s` JSON**（`70.6 MiB`，`0` swap），`128K` `Nanbeige4.3-3B` 更狂省 **`-8.84 GiB` RAM**（`978.1 vs 10,032 MiB`）！搭配 **Lazy Geometric KV**、持久化 `.kvcache`（S24 Ultra `159 ms`、Pi 5 `34.9 ms`）與 **Auto-Compact（`80%` + `/compact`）**。
- **全自動 Quanta 熱專家記憶體池與 Qwen4 v2.0 執行期加速（零開關、零品質損失）**：在記憶體受限裝置（`8–12 GB` Android/iPhone、`8 GB` Raspberry Pi 5）上，`quanta_core` 自動將熱門 MoE 專家釘選於匿名記憶體（`RssAnon`），冷門專家則透過零快取汙染 `::pread()` 旁路串流讀取（Linux/Android 使用 `POSIX_FADV_DONTNEED`，iOS 使用 `F_NOCACHE` + `os_proc_available_memory()` 嚴格 Jetsam 安全下限）。結合 **20/80 工作竊取 `ThreadPool`**、**原生 `.tarkh` PLE 記憶體快取與平行 `QD=6` `::pread()`** 以及 **EMNLP 2026 *"Watch Your Norms"*（公式 4）`token_alpha` 路由縮放**（`K=6` 下 `GSM8K-50 = 94.0%`、`26/26` `100%` `TC16 + Math10`）。在 `>=16 GB` 裝置上模型維持 100% 全記憶體常駐，零額外開銷。**無需任何 CLI 參數。**
- **一鍵交鑰匙模型庫套組 + Lazy Vision 惰性視覺（啟動 `0 ms` / 閒置 `0 MiB`）**：於 **Tarkh 行動端** 或 **Tarkh Desktop / USB-C 遠端橋接** 單擊即可安裝完整即用套組——**`Qwen4-35B-A3B` 一鍵套組**完整包含 Base（`8.79 GiB`）+ `pread` PLE（`5.07 GiB`）+ `DFLASH-2` ML-24K（`0.14 GiB`）+ **Lazy Vision `mmproj`（`0.57 GiB`，27 層 ViT）**，在附加第一張圖片前維持 **`0 ms` 啟動開銷與 `0 MiB` 閒置記憶體**！四大套組皆隨附對應無損草稿模型（`DFLASH-2` / `EAGLE-3`）與全自動 **無損 Prompt-Lookup**（S24 Ultra `+38.0%`、Pi 5 `+87.5%`，`100%` 位元精確）。
- **網路搜尋與深度研究引擎 V2（零 API 金鑰、嚴格 SSRF 防護）**：聯邦多來源檢索（快速搜尋 `8` 來源／深度研究 `12–16` 來源），具備**保留實體之查詢清理**、**嚴格依主題門控之開發／科研來源**（僅於相關提問查詢 GitHub、Hacker News、arXiv）、**以查詢為焦點的 Readability 全文摘錄重排**，以及 Android 與 Tarkh Desktop 雙平台**原生深度研究完成通知**。
- **Tarkh Desktop（`1.7 MiB` 純 Rust）與行動端全面進化（16 種語言）**：零外部 crate 純 Rust 桌面用戶端，橫跨 **Linux、macOS、Windows 與 Raspberry Pi 5（8 GB & 16 GB）**，具備 **一鍵 USB-C 配對**、**桌面端乾淨退出清理**（零孤兒殘留處理程序）、**`256K` 遠端上下文支援**、即時診斷儀表板、Android **`ForegroundService`** 續傳下載器、原生 iOS `QuantaCore.xcframework` Beta、直覺 **`省電 / 平衡 / 極致`（`Eco / Balanced / Max`）** 效能設定檔，以及 **自願參與的社群硬體基準回報（`hardware-bench.yml`）**。*（互動式 **Tarkh CLI** — **敬請期待 (TBA)**。）*

---

## v2.0 實機介面預覽

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-tw-live.png" width="100%" alt="Tarkh v2.0 Android 中文實機工作區" /><br/>
      <sub><b>行動端實機（中文）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.0 Android 英文實機工作區" /><br/>
      <sub><b>Mobile Live (English)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.0 Android 日文實機工作區" /><br/>
      <sub><b>行動端實機（日本語）</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-zh-TW-live.png" width="92%" alt="Tarkh Desktop v2.4.3 繁體中文桌面工作區與即時診斷儀表板" /><br/>
      <sub><b>Tarkh Desktop v2.4.3（純 Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5）</b> · <i>Tarkh CLI: 敬請期待 (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. 四大凍結版 Tarkh v2.0 旗艦模型

四款旗艦模型皆採用 **0% 專家剪枝**、**100% 精確完整詞表 Logits**（無損詞表截斷），以及統一的 **`TARKH001`（`TVQ + PV-Tuning`）** 權重格式：

| 旗艦模型 | 架構 | 一鍵交鑰匙套組 | 等效 bpw | 配套無損草稿模型 | 6 領域對比 BF16 保真度 | **16 項即時工具呼叫** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE（`256E`，0% 剪枝） | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K（`0.14 GiB`） | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *（持平 21.79 GiB `UD-IQ2_XXS`）* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 三迴圈 48L（精確 `K=8`） | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K（`0.21 GiB`） | `KL 0.1353` · `Top-1 88.1%` · `0% JSON 翻轉` | **`14/16 (87.5%)`** *（勝過 7.90 GiB `UD-IQ2_XXS` 的 12/16）* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE（`160E`，top-16，0% 剪枝） | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5（`0.03 GiB`） | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *（持平 5.41 GiB `IQ2_M`；`92.3%` JSON，`100%` 拒答）* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 雙迴圈 44L 稠密 | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K（`0.26 GiB`） | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *（對比 `BF16` 與 `Q4_K_M`：15/16）* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **為何 Tarkh v2.0 僅釋出完整 TVQ 的 `8.79 GiB` `Qwen4-35B-A3B`（不釋出有損 1-bit `S` 變體）：** 在我們的品質稽核中，將冷門專家壓縮為 1-bit 的 `Qwen4-S`（`7.52 GiB`）實驗使 `GSM8K` 從 `73.0%` 暴跌至 `10.0%`，因此已從 v2.0 隔離撤除。我們拒絕妥協品質：Tarkh v2.0 釋出毫無妥協的 **`8.79 GiB` `TVQ2 + PV-Tuning`** Qwen4 版本，搭配全自動 **Quanta 熱專家記憶體池**（`0%` 品質損失）服務 12 GB 手機與 8–16 GB Pi 5，同時針對 8 GB 手機推薦 **`MiniCPM5-15B-A2.5B`（`4.04 GiB`）**。通過品質門禁的精巧 `S` 變體（`>=1.5 bpw` `TVQ1.5`，保護程式碼與數學專家）規劃於 v2.1 推出，詳見 [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)。

### 按層角色分配的精確混合精度量化結構

由於各類張量角色對量化誤差的敏感度截然不同，Tarkh v2.0 依角色明確配置位元精度，並直接由每個檔案的 `TARKH001` 標頭完全透明揭露：

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 按層角色分配的混合精度量化結構" />
</p>

---

## 2. 多基準品質評測、帕累托前緣與工具呼叫（對比可信參考基準）

> **評測理念：** 我們的目標**不是**「打敗」Unsloth、Bartowski 或 `llama.cpp`，而是將全精度 **BF16 / Q8_0** 權重與廣受驗證的社群 GGUF（**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**、**Bartowski `IQ2_M`**、官方 **`Q4_K_M` / `Q3_K_M`**）作為**可信品質參照目標**，於完全相同的凍結決定性測試集（`seed=42`，`sha256=e5a5ec12...`）上如實衡量 Tarkh v2.0 在手機與 Raspberry Pi 記憶體限額內保留了多少原生保真度。完整多基準論文與精確 `± SE` 表格請見 **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · 開源重現腳本請見 **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 行動端帕累托前緣：4 項基準品質對比活躍記憶體佔用" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 多基準品質對比 BF16 與社群 GGUF" />
</p>

### 總品質評測摘要（`凍結測試集 seed=42`，`temp=0.0`，精確完整詞表）

Tarkh v2.0 的生成類任務（`GSM8K`、`HumanEval`、`16 項工具呼叫`）全數直接於真實 C++20 **`quanta_core`** 執行期載入凍結版 `.tarkh` 檔案執行：

| 模型家族 | 變體 | 活躍大小 | MMLU (`1,140`) | 4 基準均分 | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16 項工具呼叫** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *（上限）* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *（參考）* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *（精巧參考）* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *（上限）* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *（參考）* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *（精巧參考）* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | 官方 `BF16` *（上限）* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | 官方 `Q4_K_M` *（參考）* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *（精巧參考）* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | 官方 `BF16` *（上限）* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 官方 `Q4_K_M` *（參考）* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 社群 `Q3_K_M` *（精巧參考）* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *完整 `ARC-Challenge (1,172)`、`HellaSwag (1,000)`、`WinoGrande (1,267)`、`± SE` 誤差界、選項一致率及方法說明（`†` imatrix WikiText-2 銳化、`‡` 逐區塊 BOS 對齊）均公開於 [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) 與 [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md)。*

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 16 項多語言即時工具呼叫與體積對比參考基準" />
</p>

### 分佈保真度（`KL Divergence` 對比 `BF16` / `Q8_0` 參考基準）

為在無挑選偏差下透明量化權重壓縮保真度，我們於保留集上報告 **KL 散度**（`KL(P_ref || P_quant)`）與 **Top-1 一致率**，並列對照主流社群 GGUF 參考目標（`llama-perplexity --kl-divergence` 於 `wikitext-2-raw-v1` test）：

| 模型家族 | 變體 | 佔用空間 | 參考基準 | KL 散度（`↓` 越低越接近） | Top-1 一致率 | 16 項工具呼叫 |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *（參考目標）* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *（精巧參考）* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *（參考目標）* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *（精巧參考）* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`，Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | 官方 `Q4_K_M` *（參考目標）* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *（精巧參考）* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | 官方 `Q4_K_M` *（參考目標）* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 社群 `Q3_K_M` *（精巧參考）* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *說明：`6-dom` KL 係於 6 個保留領域（散文、程式碼、數學、JSON、工具呼叫、多語言）上以執行期 `INT8` 啟用模擬（`a8=True`）對照完整 `BF16` 量測。`WT2` KL 於 `wikitext-2-raw-v1` test（`512`-token 區塊，計分後半段 token，對齊 `llama-perplexity --kl-divergence`）量測。`*` Qwen4-35B 常駐權重為 `8.79 GiB` + `5.07 GiB` 零預讀 `::pread()` PLE 表。*

---

## 3. 可重現硬體效能基準（`透明基準協定 v2.0` 與實機多輪對話）

以下每項基準測試皆嚴格分離預填充（`pp`）與解碼（`tg`），絕不計入遭拒草稿 token，並完整公開二進位檔／模型 SHA256、RAM/swap、溫控讀數、純 `B=1` 對比無損推測，以及**不重複多上下文擴展與 3 欄位大海撈針事實召回門禁**。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Galaxy S24 Ultra 與 Raspberry Pi 5 多上下文透明效能基準" />
</p>

### A. 四大旗艦 Galaxy S24 Ultra（`12 GB`）擴展彙整 — `TARKH-MFlashKV-Edge v2`（零開關全自動）

於 **雙主動風扇散熱 Galaxy S24 Ultra（`12 GB`，2× 主動風扇，4 感測器冷機門禁 `batt 27.0–31.4 °C`）** 零參數開關實測：全自動 `TARKH-MFlashKV-Edge v2`（`Block-16 BinKV-Q4` + `4 KiB` 對齊原生 `f2fs`/`APFS` 無連結溢寫），四大 `.tarkh` 模型皆證明 **`0-ULP`（`0.000000e+00`）位元精確一致**，且 **Vault-7 `6,146`-token 大海撈針（`67%` 溢寫）**精準召回 `AMBER-FALCON-9421` 並降低讀取放大 **`95.6×`**（`1,559.23 → 16.30 MiB`）：

| 旗艦模型（`0%` 剪枝，一鍵套組） | `0.5K`（`pp \| tg`） | `16K`（`pp \| tg`） | `64K`（`pp \| tg`） | `128K`（`pp \| tg` · KV RAM） | `256K`（`pp \| tg` · KV RAM） |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`**（`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision，Adreno 750 Vulkan + `K=6+Eq.4`） | **`69.8 \| 22.0 t/s`**（`kv 6.1 MiB`，`0` spill）· `4K`: **`67.1 \| 20.1`**（`41.1 MiB`） | **`66.6 \| 19.5 t/s`**（`kv 91.8 MiB`，`-35%`）· `32K`: **`65.4 \| 19.6`**（`103.0 MiB`，`-64%`） | **`60.6 \| 17.4 t/s`**（`kv 125.5 MiB`，`-78%`，`2.0×`） | **`59.9 \| 17.0 t/s`**（`170.5 vs 1,130 MiB`，**`-85.0%` / `-960 MiB`**） | **`49.9 \| 11.2 t/s`**（`260.9 vs 2,260 MiB`，**`-88.5%` / `-2.0 GiB`** — 全球首見 12 GB 手機跑通 256K 35B MoE！） |
| **`MiniCPM5-15B-A2.5B`**（`4.04 GiB` + `EAGLE-3` Tree-5） | **`136.8 (峰) / 79.0 \| 41.5 (39.9) t/s`**（`kv 13.2 MiB`，`0` spill） | **`87.8 \| 49.3 t/s`**（`acc 89.0%`，`kv 130.9 MiB`） | **`63.5 \| 32.8 t/s`**（`acc 88.0%`，`kv 183.4 MiB`，`-77%`） | **`46.8 \| 11.7 t/s`**（`253.4 vs 1,597 MiB`，**`-84.1%` / `-1.31 GiB`**，`+13.9×` Block-16） | **`28.6 \| 8.2 t/s`**（`394.5 vs 3,194 MiB`，**`-87.6%` / `-2.73 GiB`**） |
| **`Inkling-2-Mini`**（`6.63 GiB` + `DFLASH-2` 16K，精確 `K=8`） | **`22.9 \| 23.1 t/s`**（`acc 68.8%`，`kv 56.3 MiB`，`0` spill） | **`36.0 \| 13.9 t/s`**（`kv 244.6 MiB`） | **`22.7 \| 14.9 t/s`**（`kv 304.6 MiB`，`-77%`） | **`31.9 \| 9.9 t/s`**（`384.6 vs 2,464 MiB`，**`-84.4%` / `-2.03 GiB`**） | — |
| **`Nanbeige4.3-3B`**（`1.65 GiB` + `DFLASH-2` 16K，Adreno 750 Vulkan） | **`72.3 \| 16.0 t/s`**（`kv 72.5 MiB`，`0` spill） | **`43.1 \| 7.1 t/s`**（`kv 208.1 MiB`） | **`27.8 \| 2.8 t/s`**（`kv 538.1 MiB`） | **`19.1 \| 1.5 t/s`**（`978.1 vs 10,032 MiB`，**`-90.3%` / `-8.84 GiB`** — 先前於 12 GB 裝置無法執行！） | — |

- **Galaxy S24 Ultra 實機領域峰值（`Qwen4-35B`）**：結構化 JSON **`28.4 t/s`** ／ 程式碼 **`22.7 t/s`**；搭配 `K=6 + EMNLP 2026 Eq. 4` 達成 **`GSM8K-50 = 94.0%`** 與 **`26/26（100% TC16 + Math10）`**。
- **Raspberry Pi 5（`16 GB`，`0.5K → 256K` `MFlashKV-Edge v2` 全自動）**：**`Qwen4-35B-A3B`** 維持 **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`**（`pp 22.8 → 22.2 → 19.5`，`170.5–260.9 MiB` KV，`0` swap）；**`MiniCPM5-15B`** 達 **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`**（`pp 32.9 → 19.8 → 14.0`）；**`Inkling-2-Mini`** 維持 **`5.2 → 3.8 t/s @ 128K`**（`pp 21.1 → 15.5`，`384.6 MiB` KV）！

### B. Raspberry Pi 5（`16 GB` / `8 GB`）、純 `B=1` 基線與實機多輪對話

| 旗艦模型（`0%` 剪枝，精確完整詞表） | 裝置 | 純 `B=1` 解碼 / 預填充 (t/s) | 無損推測 / 實機亮點 | 已驗證多上下文 + 大海撈針 `3/3` | 報告 |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B**（`8.79 GiB*`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`19.43`** · `pp 77.2` | **`28.4`** 實機 JSON / **`22.7`** 程式碼（協定峰值 `41.76`） | **`256K` tok** @ **`11.2 t/s`**（`128K` @ **`17.0 t/s`**，`kv 170.5 MiB`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B**（`8.79 GiB*`） | **Raspberry Pi 5**（`4T`） | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** 程式碼 / **`10.58`** 實機 Desktop 摘要 | **`256K` tok** @ **`6.3 t/s`**（`128K` @ **`7.4 t/s`**，`pp 22.2` 平直，`0` swap） | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B**（`4.04 GiB`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K`（`acc 89%`）· **`31.20`** App 首輪實測 | **`256K` tok** @ **`8.2 t/s`**（`128K` @ `11.7`，`64K` @ **`32.8 t/s`**） | — |
| **MiniCPM5-15B-A2.5B**（`4.04 GiB`） | **Raspberry Pi 5**（`4T`） | **`12.04`** · **`pp 45.6`** | **`17.84`** 持續（`EAGLE-3`）· **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`**（`128K` @ **`10.3 t/s`**，`kv 253.4 MiB`） | — |
| **Inkling-2-Mini**（`6.63 GiB`） | **Galaxy S24 Ultra**（`6T`） | **`14.62`** *(峰 `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K`（`27.16` JSON 峰，`acc 69%`） | **`128K` tok** @ **`9.8 t/s`**（`kv 384.6 MiB`，`-84.4%`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini**（`6.63 GiB`） | **Raspberry Pi 5**（`4T`） | **`5.18`** · `pp 20.4` | **`5.76`**（`acc 72%`，`0 majflt`） | **`128K` tok** @ **`3.8 t/s`**（`pp 15.5`，`kv 384.6 MiB`） | — |
| **Nanbeige4.3-3B**（`1.65 GiB`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`9.95`** *(峰 `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** 程式碼（`16.0` @ `0.5K`） | **`128K` tok** @ **`1.5 t/s`**（`kv 978.1 MiB`，`-90.3%` / `-8.84 GiB`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B**（`1.65 GiB`） | **Raspberry Pi 5**（`4T`） | **`4.61`** · `pp 19.3` | **`6.21`** JSON（`0 majflt`） | **`2,468` tok** @ `2.46 t/s`（`3/3` 大海撈針） | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **EMNLP 2026 *"Watch Your Norms"*（公式 4 `token_alpha`）`K=6` 驗證（`Qwen4-35B-A3B`）：** 實測驗證 **`GSM8K-50 = 94.0%`** 與 **`26/26（100% TC16 + Math10）`**（對比樸素版 `25/26`）——降低 UFS 讀取達 `-27%`，同時於 **Galaxy S24 Ultra** 穩定維持 `128K` **`pp 59.9 / tg 17.0 t/s`** 與 `256K` **`pp 49.9 / tg 11.2 t/s`**，於 **Raspberry Pi 5（`16 GB`）** 達成 **`24.00 t/s` Q1 `pp`（`+48%`）／`7.19 t/s` 純 `B=1`／`7.96 t/s` `128K` JSON**。

### 在你的裝置上單指令重現

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# 透過 USB-C 連接 Android 智慧型手機（例如 Galaxy S24 Ultra）
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### 自願參與社群硬體基準與自動裝置設定檔

執行 `./quanta_core --model <model.tarkh> --bench-report`（或在 Tarkh Mobile / Desktop 點擊 **分享我的基準測試（GitHub）**），即可透過 [GitHub 硬體基準回報表單](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) 提交匿名化 JSON 報告（`tarkh-bench-report-v2` — 僅含裝置／SoC、溫度感測器、CPU 頻率上限、電量、KV/MFlashKV 設定與耗時；零提示詞、零個資）。社群資料將持續回饋至各款 Android 旗艦機、iPhone、Pixel、Raspberry Pi 5 與 Chromebook 的自動預設調校檔，讓使用者介面維持簡潔（**`省電 / 平衡 / 極致`**）而無需繁雜 CLI 參數。

---

## 4. 用戶端介面與快速開始

### A. Tarkh Desktop v2.4.3（純 Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5）

零外部相依性的 **`1.7 MiB`** 純 Rust 執行檔，可透過 USB-C（一鍵配對）連接手機、透過區網連接 Raspberry Pi 5（`8 GB` & `16 GB`），或直連本機 `quanta_core`——內建隔離工作區 `~/TarkhWorkspace`、**一鍵交鑰匙模型庫套組**（含 USB-C 遠端手機下載）、**`256K` 遠端上下文支援**、**乾淨退出清理**（零孤兒殘留子處理程序）、**網路搜尋與深度研究引擎 V2**、**Auto-Compact（`80%` + `/compact`）**、一鍵 GitHub 基準與問題回報、即時診斷儀表板（解碼曲線、單核 MHz、KV RAM、功耗／溫度）、**Lazy Vision（`mmproj`，啟動 `0 ms`/`0 MiB`）**，以及 16 種語言介面與選用 STT：

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

完整桌面端指南（Linux / macOS / Windows / Pi 5）：**[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**。

### B. Android 應用程式、iPhone / iOS Beta 與 Raspberry Pi 5

- **Android（`quanta_app/`）**：從 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下載 **`Tarkh-v2.0-arm64.apk`**，開啟 **模型 → Tarkh v2 旗艦** 並點擊 **下載套組** 安裝 **一鍵交鑰匙模型庫套組**（`ForegroundService` 斷點續傳——Qwen4 套組自動涵蓋 Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`**，純文字閒置 `0 ms`/`0 MiB`）。詳見 **[行動端完整指南](./APP-GUIDE.md)** 與 **[USB-C / 藍牙算力伺服器指南](./USB-COMPUTE-SERVER.md)**。
- **iPhone / iOS（Beta）**：透過 `bin/build-ios-experimental.sh` 原生建置 `QuantaCore.xcframework`——完整支援 `.tarkh` 引擎、全自動 Quanta 熱專家記憶體池（`os_proc_available_memory()` 嚴格 Jetsam 保護）與全自動 **`TARKH-MFlashKV-Edge v2`**（`APFS` `4 KiB` 對齊無連結溢寫）。詳見 [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md)。
- **Raspberry Pi 5（`8 GB` & `16 GB`）**：單指令安裝 `bash bin/install-raspberry-pi.sh` 或於本機執行 `quanta_core --serve` + `tarkh-desktop`（內建全自動 `TARKH-MFlashKV-Edge v2`——Pi 5 16 GB 上 `128K` 達 **`7.96 t/s` JSON**、`kv 70.6 MiB`、`0` swap）。詳見 **[Raspberry Pi 5 原生指南](./RASPBERRY-PI.md)**。

### C. Tarkh CLI — 敬請期待 (TBA)

互動式終端機對話介面（**Tarkh CLI**）暫不隨 Tarkh v2.0 同步發佈，將於後續更新推出（**敬請期待**）。於 v2.0 請使用 **Tarkh Mobile**、**Tarkh Desktop** 或本機 OpenAI 相容推論伺服器（`quanta_core --serve`）。詳見 [docs/ROADMAP.md](../../ROADMAP.md)。

---

## 文件索引

| 指南 | 說明 |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **多基準品質與行動端帕累托報告**（`MMLU`、`ARC-C`、`HellaSwag`、`WinoGrande`、`GSM8K`、`HumanEval`、`WT2 KLD/PPL`） |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | 開放決定性品質評測協定（`seed=42`、`run_quality_eval_v2.py`） |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | `TARKH001`（`TVQ + PV-Tuning`）格式、Quanta 熱專家記憶體池與 256K KV 架構 |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | 完整品質、KL 散度、16 項工具呼叫與透明速度評測協定 |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Tarkh Desktop v2.4.3 指南（Linux、macOS、Windows 與 Raspberry Pi 5 8 GB / 16 GB） |
| [APP-GUIDE.md](./APP-GUIDE.md) | Android 行動應用指南（16 語系、深度研究 V2、Auto-Compact、一鍵視覺、效能模式） |
| [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) | 將手機化為一鍵配對的 USB-C / 區網 / 藍牙 AI 算力伺服器 |
| [RASPBERRY-PI.md](./RASPBERRY-PI.md) | Raspberry Pi 5（8 GB & 16 GB）原生部署、實測數據與 Cortex-A76 調校 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` 原生 `.tarkh` 建置與 Jetsam 安全指南 |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | 桌面長時間手機推論之被動／主動散熱實務指南 |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Tarkh 透明基準協定 v2.0 規格書 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Tarkh v2.x 路線圖（`Tarkh CLI` TBA、v2.1 速度與品質門禁精巧版、自動設定檔） |

---

## 授權條款

Tarkh v2.0 採用透明的 **開源 + 商業雙授權**（Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)）：

- **引擎、行動端與桌面端（`quanta_core/`、`quanta_app/`、`tarkh_desktop/`）**：採 **[GNU AGPL-3.0-or-later](../../../LICENSE)**（個人、研究人員及相容 AGPL 之開源專案 100% 免費開源）**或** **[Tarkh 商業與 OEM 授權](../../../COMMERCIAL-LICENSE.md)**（適用於閉源應用程式、iOS/Android 商店內嵌、OEM/SoC 預載或商業 SDK 整合）。
- **透明基準協定、文件與 `TARKH001` 規格（`benchmarks/`、`docs/`）**：採用寬鬆的 **[Apache-2.0](../../../benchmarks/LICENSE)** 授權，供任何人自由稽核、重現及開發相容工具。
- **模型權重（Hugging Face `RTorney/*`）**：衍生量化權重沿用各自上游模型原始授權條款（`Qwen4`、`Inkling-2`、`MiniCPM5`、`Nanbeige4.3`）。
- **貢獻與致謝**：請見 [CLA.md](../../../CLA.md) 與 [NOTICE](../../../NOTICE)。
