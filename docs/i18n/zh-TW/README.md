<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh 單色極簡應用程式圖示" />
</p>

<h1 align="center">Tarkh — 本機端隱私 AI 推論引擎、行動應用程式、桌面用戶端與 Raspberry Pi 5 完整方案</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <b>繁體中文</b> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="下載 Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B 行動端模型"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B 行動端模型"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini 行動端模型"/></a>
</p>

**Tarkh `v1.3.1`** 是一套完全獨立運作的本機端隱私 AI 生態系統，由零相依性 C++20 ARM64 推論引擎（`quanta_core/`，`2.2 MiB`）、瑞士單色極簡風格 Android 應用程式（`quanta_app/`，`19.68 MB` 輕量 ARM64 APK）、免安裝內建 **USB-C Web UI**、**純 Rust 開發的 `tarkh-desktop`（`700–747 KB` 靜態二進位檔）**以及 **Raspberry Pi 5（16 GB）原生加速**共同驅動——內建**四大原生 C++20 模型架構**、全面超越官方 Unsloth Dynamic 2.0 的精選**行動端模型庫**、**Vulkan KGSL 不可置換 UMA 記憶體鎖定（`0.0 MiB` swap）**與 **USB-C / 藍牙接力（Continuity）**，**全程零雲端連線、零 API 金鑰**：

1. **`Nanbeige4.3-3B`（全新原生 44 層迴圈引擎 + Tarkh Boost）** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)：零剪枝 `2.46 GiB` `Mobile-GSQ-Q4_0` + `469 MiB` 預打包 DFlash2 block-8 草稿模型（`0.01 s` 啟動，`0-ULP` 無損精度），達成 **`80.42%` 綜合總分**（**`100%` 工具呼叫**、**`84.2%` MBPP+**、**`87.3%` GSM8K**），Galaxy S24 Ultra 實測 **`19.9 tok/s`**，Raspberry Pi 5 實測 **`6.61 tok/s`**。
2. **`Qwen4-35B-A3B`（0% 剪枝 `256E-Unpruned-v2` + 原生視覺 + Raspberry Pi 5 `v6.3` Turbo）** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)：在原廠 **12 GB Galaxy S24 Ultra** 上實測生成品質高達 **`8.9 / 10`**（`6.06 GiB` Vulkan KGSL 鎖定 + `246 MiB` Dec-7 `SymQ2` MTP → Python **`10.91 tok/s`** / 程式碼編輯 **`15.08 tok/s`** `2.21×`），於 **Raspberry Pi 5（16 GB）**原生執行達 **`15.20 tok/s` CLI / `14.41 tok/s` 即時 SSE**（較 `v4` 提升 `+95%`，`0` swap），並支援原生 `quanta_core --mmproj` **Qwen4 視覺**切換開關（`Fixes #6`）。
3. **`MiniCPM5-15B-A2.5B`（0% 剪枝 `160E-Hybrid8L-1KChat-v13PV`）** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)：`5.74 GiB` 權重 100% 鎖定於 Vulkan KGSL 記憶體（KLD 降低 `-31.0%`，**`8.8 / 10`**），透過 MSA-2 + `K8V4` 達成短文本 **`24.13 tok/s`** · **`16K` 達 `15.69 tok/s`**（`3.23×`） · **`32K` 達 `12.84 tok/s`**。
4. **`Inkling-2-Mini`（`128K` 常駐記憶體 `Q4_0` KV）** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)：精巧 `3.17–3.27 GiB` 迴圈 MoE 模型（`B=1` 達 `28.5 tok/s`，**`128K` 下仍維持 `19.3 tok/s`** 且零磁碟溢寫 `0 MiB`）+ 可選單步 LoRA 自我推測套件（`89.5%–92.6%` 精確接受率）。
5. **Tarkh 行動端 Agent 模型庫（10+ 專為行動裝置訓練的 5B 以下模型）** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF)：涵蓋 Qwen3、Qwen3.5、Ministral-3、Granite-4.0、Phi-4-mini、Llama-3.2、Gemma-3、SmolLM3、LFM2.5 與 `Tarkh-Slides-0.8B`（離線製作 PPTX）的蒸餾與 QAT 訓練行動端 GGUF（`0.40–5.03 GB`），在相同或更小檔案體積下超越官方 Unsloth Dynamic 2.0 達 **`+11.6` 至 `+35.6` TPAI 分**。

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 發行重點" />
</p>

---

## `v1.3.0` 全新亮點

- **原生 `Nanbeige4.3-3B` 44 層迴圈引擎（`quanta_core/nanbeige.hpp`）+ Tarkh Boost**：完整實作 22×2 迴圈 Transformer（`44` 個邏輯層），搭配 `148× TileQ4_0_4r` NEON SDOT / `i8mm` 運算核心與預打包 `DF2P` DFlash2 block-8 推測解碼（`0.01 s` 啟動，`0-ULP` 無損）——在 Galaxy S24 Ultra 跑出 **`19.9 tok/s`**（較 `B=1` 加速 `3.67×`），在 Raspberry Pi 5 跑出 **`6.61 tok/s`**（加速 `3.46×`）。
- **原生 Raspberry Pi 5（16 GB）支援與 `v6.3` Turbo 引擎**：在原廠 Pi 5 ARM Cortex-A76（`2.4 GHz`）上透過區塊交錯 DOTPROD 核心、Flat-6 MoE 路由、三階段延遲 `lm_head` 以及完整伺服器端 MTP 提示詞 KV 同步，讓 `Qwen4-35B-A3B 256E-Unpruned`（`0%` 剪枝）達到 **`15.20 tok/s`** CLI 峰值與 **`14.41 tok/s`** 即時 HTTP SSE（`0.32 s` TTFT，`77.5%–87.5%` MTP 接受率，`0` swap）。隨附單一指令安裝腳本 [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) 以及預編譯靜態 musl `aarch64`（`684 KB`）與 `armv7`（`659 KB`）二進位檔。
- **純 Rust 開發 `tarkh-desktop v1.3.1`（`700 KB` Linux 靜態執行檔，零外部 crate）**：三欄式瑞士單色極簡桌面工作區與 OpenAI 閘道器，提供**即時 `⚡ KV Cache %` 遙測**、預設關閉 Think 模式、`@file` 上下文釘選、乾淨的暫存資料夾工作區隔離，並可一鍵連線至你的手機（USB-C / 藍牙）、Raspberry Pi 5 或本機 `quanta_core`。
- **全面升級的內建 USB-C Web UI 與模型庫**：透過 USB-C 傳輸線將手機接上任何電腦，在瀏覽器開啟 `http://127.0.0.1:8080/` 即可直接使用——免安裝任何軟體、圓角浮動瑞士單色橫幅、完整深/淺色切換，以及內建 **11 款模型庫**，可直接從電腦瀏覽器檢視與切換模型。
- **簡化的雙模式 Tarkh Continuity 接力（`[ Host | Client ]`）**：透過 **傳統藍牙 SPP / BLE** 連接兩台 Android 裝置（例如 Galaxy S24 Ultra → Galaxy Tab）——極低電量消耗、零 Wi-Fi 熱點耗電，即使在飛航模式下也能正常運作。
- **`Qwen4-35B` 原生視覺能力（`quanta_core/qwen4_vision.hpp`，`Fixes #6`）**：`quanta_core` 直接內建 27 層 ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf` 影像編碼支援（Pi 5 上影像編碼僅需 `2.93 s`），在輸入列提供一鍵「視覺之眼」開關。
- **Vulkan KGSL 不可置換 UMA 記憶體鎖定（`--vk-lock`）**：在未 Root 的 Android 裝置上將 `4.5–6.06 GiB` 權重鎖定於 GPU 驅動程式 `HOST_CACHED` UMA 記憶體中（`VmSwap = 0.0 MiB`，吞吐量提升 `+31.5%` 至 `+53.4%`，TTFT 加速 `2.8×–4.5×`）。
- **多輪上下文與網路搜尋記憶保留**：在後續追問中完整保留網路搜尋事實、KV 前綴檢查點與中斷生成的對話脈絡，避免重複浪費搜尋資源。
- **Apple Silicon（macOS / iOS — *實驗性建置 · 可供測試*）**：行程內 C-ABI（`QuantaCore.xcframework`）已於 `macos-15` CI 完成四大引擎（`Qwen4`、`MiniCPM5`、`Inkling-2`、`Nanbeige4.3`）的編譯與驗證。請參閱 [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)。

---

## 全新介面與 `1.0×` 原速即時實錄

### 1. 原生 Raspberry Pi 5（16 GB）— `Qwen4-35B-A3B`（`256E-Unpruned`，`0%` 剪枝）達 `15.20 tok/s` CLI / `14.41 tok/s` 即時 SSE

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB 即時串流 0% 剪枝 Qwen4-35B-A3B 達 14.41 tok/s（1.0x 原速，quanta_core v6.3）" />
  </a><br/>
  <sub><b>Raspberry Pi 5（16 GB）· 1.0× 原速即時 SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> 伺服器即時串流速度達 <code>14.41 tok/s</code>（<code>0.32 s</code> TTFT，<code>77.5%</code> MTP 接受率，<code>15.20 tok/s</code> CLI 峰值，<code>0</code> swap，<code>2400 MHz</code>） · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">觀看 1.0× 遙測影片 MP4</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">觀看完整 v1.3.0 發表影片</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="0% 剪枝 Qwen4-35B-A3B 於 Raspberry Pi 5 從 quanta_core v4 到 v6.3 的加速表現" />
</p>

### 2. 免安裝 USB-C Web UI 與內建模型庫（直接由手機端提供服務）

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 淺色模式與圓角浮動橫幅" /></a><br/>
      <sub><b>USB-C Web UI（淺色模式）</b> — 透過 USB-C 提供服務的免安裝瀏覽器工作區 · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">觀看 1.0× 即時 MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 內建模型庫" /><br/>
      <sub><b>內建 Web 模型庫</b> — 直接從電腦瀏覽器瀏覽並切換 Tarkh 行動端模型（<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">深色模式截圖</a>）</sub>
    </td>
  </tr>
</table>

### 3. 純 Rust `tarkh-desktop v1.3.1`（`700 KB` 靜態執行檔，`⚡ KV Cache %` 遙測）

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 淺色模式與 KV Cache 遙測" /></a><br/>
      <sub><b>Tarkh Desktop（淺色模式）</b> — 三欄工作區 + 即時 <code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">觀看 1.0× 即時 MP4</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 深色模式" /><br/>
      <sub><b>Tarkh Desktop（曜石黑模式）</b> — 純 Rust std 打造，x86_64 僅 <code>700 KB</code> / Pi 5 aarch64 僅 <code>684 KB</code>（<a href="../../../tarkh_desktop/README.md">桌面版文件</a>）</sub>
    </td>
  </tr>
</table>

### 4. 全新 Tarkh Android 應用程式介面（`19.68 MB` 輕量 ARM64 APK）

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android 模型中心與記憶體感知模型庫" /><br/>
      <sub><b>記憶體感知模型中心</b> — 自動適配 6–24 GB 裝置並顯示即時能力標籤</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 透過 USB-C 與藍牙共享運算資源" /><br/>
      <sub><b>共享算力（USB-C 與藍牙）</b> — 一鍵連接 OpenCode、Cline、Claude Code 與 Web UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 曜石黑對話介面" /><br/>
      <sub><b>曜石黑工作區</b> — 離線對話、視覺開關、PDF/PPTX 匯出與 Continuity 接力</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — 品質與速度基準測試

原生內建於 `quanta_core/nanbeige.hpp`（`22×2 = 44` 個迴圈層，`TileQ4_0_4r` + `DF2P` DFlash2 block-8 草稿模型，`0%` 剪枝，`2.46 GiB`）：

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 與官方基礎版在 5 項基準測試的比較" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 在 Samsung Galaxy S24 Ultra 的實測速度（19.9 tok/s）" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 在 Raspberry Pi 5 的實測速度（6.61 tok/s）" />
    </td>
  </tr>
</table>

---

## Tarkh 行動端 Agent 模型庫 vs. 官方 Unsloth Dynamic 2.0

[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) 中的每一個精簡 Agent 模型皆採用 Tarkh 量化感知蒸餾與模型融合（model-soup）管線訓練，並與官方 Unsloth Dynamic 2.0 GGUF 進行直接對比測試（亦可觀看 [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)）：

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh 行動端 Agent 模型庫與官方 Unsloth Dynamic 2.0 柏拉圖前緣比較" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="與 Unsloth Dynamic 2.0 直接對比長條圖分數" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="橫跨 10 個模型家族的跨架構驗證" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides 離線企業級 PPTX 模型基準測試" />
</p>

---

## 模型陣容（與 Hugging Face 100% 同步）

### 1. `Nanbeige4.3-3B`（44 層迴圈架構）— [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *（`v1.3.0` 新增）*

| HF 線上檔案 | 容量 | 剪枝率 | 5 項基準品質（`Macro` / `Tool-Call` / `MBPP+`） | Galaxy S24 Ultra（`--vk-lock`） | Raspberry Pi 5（16 GB） |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` 無損** | `0.01 s` 啟動 · `acc 66–77%` | `0.01 s` 啟動 · `520 ms` 驗證 |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B 混合 MoE + Gated DeltaNet + Flash 串流 PLE（1.6 億列 n-gram 表僅佔用 `0 MiB` 記憶體）+ 原生 Dec-7 MTP / DFlash2 / 原生視覺（`quanta_core/qwen4_vision.hpp`）：

| 模型 / 搭配檔案（HF 線上） | 磁碟 / 活躍記憶體 | 剪枝率 | 品質（`Live` / `Blind PPL`） | S24 Ultra（`quanta_core v1.3.0`） | Raspberry Pi 5（`v6.3` Turbo） |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%`** (`256E`) | **`8.9 / 10`** *(0% 剪枝)* | **`10.91`** Python · **`15.08`** 編輯 (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** 即時 SSE (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | 適用於 8–16 GB ARM64 |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` 記憶體) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16 GB 手機 / GPU / Apple Silicon | RTX 3090 達 `132.6–168.0 tok/s` |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% 位元精確** | **`10.91`** Python · **`15.08`** 編輯 (`-218 MiB`) | 行動端推薦 MTP 草稿模型 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% 位元精確** | `1.92×` CPU | Pi 5 達 **`15.20 tok/s`** (`87.5%` 接受率 · `23.6 ms` 草稿) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | 原生視覺 / DF2 | 一鍵視覺 (`Fixes #6`) · `2.02×` DF2 | Pi 5 256×256 ViT 編碼 **`2.93 s`** |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| 模型 / 搭配檔案（HF 線上） | 容量 / 活躍記憶體 | 剪枝率 / `K` | 盲測 KLD | S24 Ultra 短文本 / `16K` / `32K`（`0` swap） | 實測品質 | 目標裝置 |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB 旗艦機 — 程式設計與 `32K` 主力** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12 GB 手機 — 峰值極速表現** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | 前瞻預取 | 雙層專家預取器 | 無損 | 可選串流預取器 |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| 模型 / 搭配檔案（HF 線上） | 容量 | 剪枝率 / `K` | 盲測 KLD / Top-1 | S24 Ultra `4K`（`B=1` / `pp256`） | S24 Ultra `128K`（`0` 磁碟溢寫） | 目標裝置 |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(可用 `5.18 GiB`)* | **6–12 GB 手機（`128K` 極速）** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(可用 `4.97 GiB`)* | **8–12 GB 手機（輕巧高品質）** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | RTX 3090 達 `61.7 tok/s` | *僅限 16 GB+* | **16 GB+ 手機、Pi 5、桌面 GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% 無損** (`@tarat_211`) | CPU 接受率 **`89.5%–92.6%`** · S24U **`83.5%`** | 位元精確 SWA KV 回溯 | 可選 `--self-spec-lora` |

---

### 5. 精選 5B 以下行動端 Agent 模型庫 — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *（`v1.3.0` 新增）*

| 模型（於 Tarkh 模型中心與 USB-C Web 模型庫一鍵安裝） | 容量 | 領先 Unsloth Dynamic 2.0 亮點成績 | 記憶體級距 |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`**（勝過 Unsloth 0.6B `+35.6` — 更超越 Unsloth 2B！）· S24U `62 tok/s` | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20（`98.5` FR）· S24U `47.9 tok/s` | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · S24U `37 tok/s` | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · S24U `22 tok/s` | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · 精巧混合型 Agent | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`**（超越 Unsloth `+11.6` 至 `+26.2`） | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`**（超越 Unsloth `+13.4`） | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · HumanEval `90%`（`Phi-4-mini`） | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Continuity 接力與運算架構（USB-C · 藍牙 · Raspberry Pi 5 · Tarkh Desktop）

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity 架構 — USB-C Web UI、藍牙平板配對、Tarkh Desktop 與 Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 與 QSA 於 Samsung Galaxy S24 Ultra 的長上下文擴展效能" />
</p>

- **完整應用程式使用者指南**：[docs/APP-GUIDE.md](./APP-GUIDE.md)
- **運算伺服器指南（USB-C Web UI、藍牙 RFCOMM、OpenCode / Claude Code / Cline）**：[docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 指南（原生 `15.20 tok/s` Qwen4 + `6.61 tok/s` Nanbeige + 閘道器）**：[docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **純 Rust 桌面重用戶端（`tarkh-desktop`）**：[tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon（iOS / iPadOS / macOS — *實驗性建置 · 可供測試*）**：[docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## 60 秒安裝與啟動

1. **Android 應用程式（`19.68 MB` 輕量 ARM64 APK）**：從 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下載 `Tarkh-v1.3.1-arm64.apk`（支援雙 ISA `i8mm` + 可攜式 ARM64 自動調度）。
2. **新增模型（模型庫或零複製拖放資料夾）**：開啟 **Tarkh → Models**，從記憶體感知模型庫下載（`Nanbeige4.3-3B Tarkh Boost`、`Tarkh-Agent-Mobile-GGUF`、`Qwen4-35B`、`MiniCPM5-15B`、`Inkling-2-Mini`），或將 `.gguf` 檔案直接放入 `/Android/media/dev.quanta.quanta_app/models/` 並點擊 **Rescan（重新掃描）**。
3. **連線至電腦、平板或 Raspberry Pi 5**：
   - **USB-C Web UI（免安裝）**：透過 USB-C 接上手機，執行 `adb forward tcp:8080 tcp:8080`，接著在任意桌面瀏覽器開啟 `http://127.0.0.1:8080/`。
   - **Tarkh Desktop（`700 KB` Linux 靜態執行檔）**：`./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **藍牙 Continuity（手機 ↔ 平板 / 電腦）**：開啟 **Tarkh Continuity (`Host | Client`)**，或執行 `python3 bin/tarkh-bridge.py --bt auto --port 8080`。
   - **Raspberry Pi 5（16 GB）**：執行 `./bin/install-raspberry-pi.sh`，或原生啟動 `quanta_core`（Qwen4-35B 達 `15.20 tok/s` CLI / `14.41 tok/s` 即時 SSE，Nanbeige4.3-3B 達 `6.61 tok/s`）。

---

## 從原始碼建置與驗證關卡

```bash
# 1. 建置雙 ISA ARM64 Android 推論引擎（libquanta_core.so + libquanta_core_i8mm.so，NDK 28）
./bin/build-quanta-core.sh

# 2. 執行主機端 C++20 單元測試（35/35 運算核心 + Nanbeige 44 層迴圈 + BPE + Qwen4 視覺 + Inkling 自我推測）
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. 驗證 Apple Silicon C-ABI 語法、藍牙 TKBT 橋接與純 Rust Tarkh Desktop 自我測試
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. 執行 Flutter 靜態分析（0 問題）、測試套件（75/75 PASS）及 <20 MB 輕量 ARM64 APK 建置
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
