<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Tarkh 单色极简应用图标" />
</p>

<h1 align="center">Tarkh v2.4.3: 原生端侧 AI 推理引擎、移动端、桌面端与树莓派 5 生态</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <strong>简体中文</strong> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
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
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="下载 Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS 测试版"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-%E6%95%AC%E8%AF%B7%E6%9C%9F%E5%BE%85%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — 敬请期待 (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-%E9%80%8F%E6%98%8E%E5%9F%BA%E5%87%86%E5%8D%8F%E8%AE%AE%20v2.0-2D6A4F?style=for-the-badge" alt="透明基准协议 v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20%E4%B8%8B%E8%BD%BD-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ 下载"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"把前沿级本地智能装进你口袋里的手机与面前的桌面——无需独立显卡，无需云端，无需 DGX B200。"***

**Tarkh v2.0** 是一套开源、零外部依赖的 C++20 本地 AI 推理引擎（`quanta_core`）与多设备端侧生态，核心基于自包含硬件预打包权重格式 **`.tarkh`（`TARKH001`，`TVQ + PV-Tuning`）**——让 **0% 专家剪枝的 35B MoE、26.1B 循环推理模型、15B MoE 以及 4.17B 稠密模型**在 **Android 手机**、**iPhone（iOS Beta）**、**树莓派 5（8 GB 与 16 GB）** 与 **Tarkh Desktop（Linux / macOS / Windows / 树莓派 5）** 上实现 100% 离线原生运行。*（交互式 **Tarkh CLI** — **敬请期待 (TBA)**，将于后续版本回归。）*

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 统一本地推理生态架构（Tarkh CLI — 敬请期待）" /><br/>
  <sub><i>说明：架构图中的交互式 <b>Tarkh CLI</b> 为 <b>敬请期待 (TBA)</b> — 暂不随 v2.0 首发，计划在后续更新中推出。</i></sub>
</p>

---

## Tarkh v2.4.3 新特性 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 与 Markdown 修复)

- **默认自动启用 `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: 在 Galaxy S24 Ultra 与树莓派 5 上保持 **`3/3` 针检索与 SHA-256 100% 比特精确**，KV 内存降低 **`-28.1%` 至 `-28.3%`** (`Qwen4` `50.6 MiB`, `MiniCPM5` `71.8 MiB`)。
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** 支持至 **`256K` (`pp 56.64 / tg 21.39 t/s`, `hot 61.0 MiB`)**, `32K` `31.32 t/s`, `128K` `25.12 t/s` · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`CoPrune-12`: `86.49`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (默认精确 3-pass)。
- **树莓派 5 (`16 GB`, 原生系统与 [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: TarkhOS v0.2 实测 **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON (`256K`, 较 v0.1 `+32.3%`, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**。
- **Markdown 界面修复与 16 语言截图**: 修复有序列表 (`1, 2, 3, 4`) 与阿拉伯语 RTL 代码块方向，全面更新 16 种语言实机截图。

---

## Tarkh v2.0 核心升级亮点

- **原生自包含 `.tarkh`（`TARKH001`，`TVQ + PV-Tuning`）格式**：单文件内嵌硬件预打包矢量量化权重（`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`）、`INT8` 词嵌入、`BF16/FP32` 精确归一化与路由层、分词器及模型配置。原生 `NEON / SDOT / i8mm`（ARM64）、**Adreno 750 Vulkan 1.1 DP4A 混合 Prefill** 与 `AVX2`（x86-64）算子均通过 `0-ULP` 精度一致性校验。四大旗舰模型全部做到 **0% 专家剪枝**与 **100% 完整词表精确 Logits**。详见 [`docs/TARKH-FORMAT.md`](../../TARKH-FORMAT.md)。
- **全自动 `TARKH-MFlashKV-Edge v2`（`Block-16 BinKV-Q4` + `4 KiB` 对齐原生 `f2fs` / `APFS` 无链接溢出）— 零开关直达 `256K`**：在四大旗舰模型以及 Android、iOS、树莓派 5 与 Tarkh Desktop 上 **100% 默认自动启用**——四大 `.tarkh` 模型全部通过 **`0-ULP`（`0.000000e+00`）比特级精确校验**（涵盖全新 `MFlashKV`、`.kvcache` 存读互通、截断恢复与 `128K`）；**Vault-7 `6,146` token 大海捞针（67% 溢出至闪存）**精准召回 `AMBER-FALCON-9421`，读放大暴降 **`95.6×`**（`1,559.23 → 16.30 MiB`）。将 `128K–256K` KV 内存直降 **`-84.1%` 至 `-90.3%`**——首次在 12 GB 手机上跑通 **`256K` 35B MoE**（`Qwen4-35B`：`pp 49.9 / tg 11.2 t/s`，`260.9 vs 2,260 MiB`，**节省 `-2.0 GiB` 内存**），`128K` 达 **`pp 59.9 / tg 17.0 t/s`**（`170.5 MiB`）且在 **树莓派 5 16 GB** 上达 **`7.96 t/s` JSON**（`70.6 MiB`，`0` swap），`Nanbeige4.3-3B` `128K` 更是狂省 **`-8.84 GiB`（`-90.3%`）**！叠加 **Lazy Geometric KV**、持久化 `.kvcache`（S24 Ultra `159 ms`、树莓派 5 `34.9 ms`）与 **Auto-Compact（`80%` + `/compact`）**。
- **全自动 Quanta 热专家内存池与 Qwen4 v2.0 运行时加速（零命令行开关、零质量损失）**：在 `8–12 GB` 手机与 `8 GB` 树莓派 5 上自动将热专家固定于匿名内存（`RssAnon`），冷专家经零污染 `::pread()` 旁路读取（Linux/Android `POSIX_FADV_DONTNEED`，iOS `F_NOCACHE` + `os_proc_available_memory()` Jetsam 下限），配合 **20/80 工作窃取 `ThreadPool`**、**原生 `.tarkh` PLE 内存缓存 + `QD=6` 并行 `::pread()`** 及 **EMNLP 2026《Watch Your Norms》（公式 4）`token_alpha`**（`K=6` 下 `GSM8K-50 = 94.0%`、`26/26` `100%` `TC16 + Math10`）。
- **一键交钥匙模型库套装 + 惰性视觉（Lazy Vision，启动 `0 ms` / 空闲 `0 MiB`）**：在 **Tarkh 移动端** 与 **Tarkh Desktop / USB-C 远程桥接** 内一键下载完整套装——**`Qwen4-35B-A3B` 一键套装**完整打包 Base（`8.79 GiB`）+ PLE（`5.07 GiB`）+ `DFLASH-2` ML-24K（`0.14 GiB`）+ **惰性视觉 `mmproj`（`0.57 GiB`，27 层 ViT）**，纯文本对话下 **启动 `0 ms` 延迟、空闲 `0 MiB` 内存**，直到发送首张图片才按需加载！全部套装自动配套无损草稿模型与 **无损 Prompt-Lookup**（S24 Ultra `+38.0%`，树莓派 5 `+87.5%`）。
- **联网搜索与深度研究引擎 V2（零 API 密钥、严格 SSRF 防护）**：联邦多源检索（快速 `8` 源 / 深度 `12–16` 源），实体保留查询清洗、按主题门控开发/科研来源（GitHub、HN、arXiv）、Readability 正文重排及 Android/Desktop 原生完成通知。
- **Tarkh Desktop（`1.7 MiB` 纯 Rust）与 16 语言全平台体验**：简洁 **`节能 / 均衡 / 性能`** 三档、**一键 USB-C 配对**、**桌面端干净退出清理**（零残留孤儿进程）、**远程 `256K` 上下文支持**、Android **`ForegroundService` 后台断点续传**、iOS `QuantaCore.xcframework` Beta 与 **可选社区硬件基准（`hardware-bench.yml`）**。*（**Tarkh CLI** — **敬请期待 (TBA)**。）*

---

## v2.0 实机界面预览

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android 简体中文实机界面" /><br/>
      <sub><b>移动端实机（简体中文）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.0 Android 英文实机界面" /><br/>
      <sub><b>移动端实机（English）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android 法语实机界面" /><br/>
      <sub><b>移动端实机（Français）</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-zh-CN-live.png" width="92%" alt="Tarkh Desktop v2.4.3 桌面工作区与实时诊断面板" /><br/>
      <sub><b>Tarkh Desktop v2.4.3（纯 Rust · 1.7 MiB · Linux / macOS / Windows / 树莓派 5）</b> · <i>Tarkh CLI: 敬请期待 (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. 四大冻结版 Tarkh v2.0 旗舰模型

四款旗舰模型全部采用 **0% 专家剪枝**、**100% 完整词表精确输出** 以及统一的 **`TARKH001`（`TVQ + PV-Tuning`）** 原生格式：

| 旗舰模型 | 架构 | 一键交钥匙套装 | 等效 bpw | 配套无损草稿模型 | 6 域相对 BF16 保真度 | **16 项多语言工具调用** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE（`256E`，0% 剪枝） | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K（`0.14 GiB`） | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *（持平 21.79 GiB `UD-IQ2_XXS`）* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 三循环 48 层（精确 `K=8`） | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K（`0.21 GiB`） | `KL 0.1353` · `Top-1 88.1%` · `0% JSON 翻转` | **`14/16 (87.5%)`** *（优于 7.90 GiB `UD-IQ2_XXS` 的 12/16）* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE（`160E`，top-16，0% 剪枝） | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5（`0.03 GiB`） | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *（持平 5.41 GiB `IQ2_M`，100% 正确拒答）* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 双循环 44 层稠密模型 | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K（`0.26 GiB`） | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *（对比 `BF16` 与 `Q4_K_M`：15/16）* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **关于 Qwen4-35B 体积与质量取舍的透明说明：** 在质量审计中，我们将非代码冷门专家压缩至 1-bit 的 `7.52 GiB` `Qwen4-S` 实验版导致 `GSM8K` 从 `73.0%` 骤降至 `10.0%`，因此已将其从 v2.0 隔离撤回。秉持 Tarkh **零质量退化**原则，v2.0 正式版仅发布完整 `TVQ2 + PV-Tuning` 的 **`8.79 GiB` `Qwen4-35B-A3B-Tarkh-v2`**，通过全自动 **Quanta 热专家内存池**在 12 GB 手机与 8–16 GB 树莓派 5 上实现零质量损失流畅运行；**8 GB 手机**用户推荐首选 100% 全内存常驻的 **`MiniCPM5-15B-A2.5B`（`4.04 GiB`）**。后续 v2.1 面向小内存机型的紧凑版 `S` 将采用 `>=1.5 bpw`（`TVQ1.5`）保护代码与数学专家并通过严格的 `GSM8K >= 70%` 门禁。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 按层角色分配的混合精度量化结构" />
</p>

---

## 2. 多基准质量评测与帕累托前沿（对比 BF16 与社区参考 GGUF）

> **评测理念：** 我们的目标**不是**去“击败” Unsloth、Bartowski 或 `llama.cpp`，而是将原版 **BF16 / Q8_0** 与成熟社区 GGUF（`UD-Q4_K_M`、`UD-IQ2_XXS`、`IQ2_M`、`Q4_K_M`、`Q3_K_M`）作为**可信赖的基准参照系**，在同一份固定测试集（`seed=42`，`sha256=e5a5ec12...`）上公开呈现 Tarkh v2.0 在手机与树莓派内存预算内保留了多少原生智能。完整论文与 `± SE` 数据见 **[`docs/QUALITY-PAPER-v2.md`](../../QUALITY-PAPER-v2.md)**，开源复现脚本见 **[`benchmarks/QUALITY-PROTOCOL.md`](../../../benchmarks/QUALITY-PROTOCOL.md)**。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 移动端帕累托前沿：4 项基准质量对比活跃内存占用" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 多基准质量对比 BF16 与社区 GGUF" />
</p>

Tarkh v2.0 的生成类指标（`GSM8K`、`HumanEval`、`16 项多语言工具调用`）全部直接在真实 C++20 **`quanta_core`** 引擎加载冻结版 `.tarkh` 文件执行（`temp=0.0, top_k=1`，零模拟器误差）：

| 模型家族 | 版本 | 活跃体积 | MMLU (`1,140`) | 4 项均分 | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16 项工具调用** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *（上限参考）* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *（参考）* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *（紧凑参考）* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(保留 96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *（上限参考）* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *（参考）* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *（紧凑参考）* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(保留 92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | 官方 `BF16` *（上限参考）* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | 官方 `Q4_K_M` *（参考）* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *（紧凑参考）* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(保留 92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | 官方 `BF16` *（上限参考）* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 官方 `Q4_K_M` *（参考）* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 社区 `Q3_K_M` *（紧凑参考）* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(保留 86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *完整 `ARC-Challenge (1,172)`、`HellaSwag (1,000)`、`WinoGrande (1,267)`、`± SE` 误差界、选项一致率及方法说明（`†` imatrix WikiText-2 锐化、`‡` 逐块 BOS 对齐）详见 [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) 与 [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md)。*

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 16 项多语言工具调用与体积对比参考基准" />
</p>

---

## 3. 可复现硬件性能实测（`透明基准协议 v2.0` 与真实多轮对话）

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Galaxy S24 Ultra 与树莓派 5 多上下文透明基准" />
</p>

### A. 四大旗舰 Galaxy S24 Ultra（`12 GB`）汇总表 — `TARKH-MFlashKV-Edge v2`（零命令行开关全自动）

于 **双主动风扇散热 Galaxy S24 Ultra（`12 GB`，4 传感器冷启动门禁 `batt 27.0–31.4 °C`）** 实测，四大 `.tarkh` 模型全部通过 **`0-ULP`（`0.000000e+00`）比特级精确校验**，**Vault-7 `6,146` token 大海捞针（67% 磁盘溢出）**精准召回 `AMBER-FALCON-9421` 且读放大直降 **`95.6×`**（`1,559.23 → 16.30 MiB`）：

| 旗舰模型（`0%` 剪枝，一键套装） | `0.5K`（`pp \| tg`） | `16K`（`pp \| tg`） | `64K`（`pp \| tg`） | `128K`（`pp \| tg` · KV 内存） | `256K`（`pp \| tg` · KV 内存） |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`**（`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision，Vulkan + `K=6+Eq.4`） | **`69.8 \| 22.0 t/s`**（`6.1 MiB`）· `4K`: **`67.1 \| 20.1`**（`41.1 MiB`） | **`66.6 \| 19.5 t/s`**（`91.8 MiB`，`-35%`）· `32K`: **`65.4 \| 19.6`**（`103.0 MiB`，`-64%`） | **`60.6 \| 17.4 t/s`**（`125.5 MiB`，`-78%`，`2.0×`） | **`59.9 \| 17.0 t/s`**（`170.5 vs 1,130 MiB`，**`-85.0%` / `-960 MiB`**） | **`49.9 \| 11.2 t/s`**（`260.9 vs 2,260 MiB`，**`-88.5%` / `-2.0 GiB`** — 首次 12 GB 手机 256K 35B MoE！） |
| **`MiniCPM5-15B-A2.5B`**（`4.04 GiB` + `EAGLE-3` Tree-5） | **`136.8 (峰) / 79.0 \| 41.5 (39.9) t/s`**（`13.2 MiB`） | **`87.8 \| 49.3 t/s`**（`acc 89.0%`，`130.9 MiB`） | **`63.5 \| 32.8 t/s`**（`acc 88.0%`，`183.4 MiB`，`-77%`） | **`46.8 \| 11.7 t/s`**（`253.4 vs 1,597 MiB`，**`-84.1%` / `-1.31 GiB`**，`+13.9×` Block-16） | **`28.6 \| 8.2 t/s`**（`394.5 vs 3,194 MiB`，**`-87.6%` / `-2.73 GiB`**） |
| **`Inkling-2-Mini`**（`6.63 GiB` + `DFLASH-2` 16K，精确 `K=8`） | **`22.9 \| 23.1 t/s`**（`acc 68.8%`，`56.3 MiB`） | **`36.0 \| 13.9 t/s`**（`244.6 MiB`） | **`22.7 \| 14.9 t/s`**（`304.6 MiB`，`-77%`） | **`31.9 \| 9.9 t/s`**（`384.6 vs 2,464 MiB`，**`-84.4%` / `-2.03 GiB`**） | — |
| **`Nanbeige4.3-3B`**（`1.65 GiB` + `DFLASH-2` 16K，Vulkan） | **`72.3 \| 16.0 t/s`**（`72.5 MiB`） | **`43.1 \| 7.1 t/s`**（`208.1 MiB`） | **`27.8 \| 2.8 t/s`**（`538.1 MiB`） | **`19.1 \| 1.5 t/s`**（`978.1 vs 10,032 MiB`，**`-90.3%` / `-8.84 GiB`** — 此前在 12 GB 手机根本无法运行！） | — |

- **Galaxy S24 Ultra 实机领域峰值（`Qwen4-35B`）**：结构化 JSON **`28.4 t/s`** / 代码 **`22.7 t/s`**；`K=6 + EMNLP 2026 Eq. 4` 验证 **`GSM8K-50 = 94.0%`** 与 **`26/26（100% TC16 + Math10）`**。
- **树莓派 5（`16 GB`，`128K` `MFlashKV-Edge v2`）**：**`Qwen4-35B-A3B`** 在 **`128K`** 达 **`7.96 t/s` JSON**，KV 内存仅 **`70.6 MiB`（`0` swap）**！

### B. 树莓派 5（`8 GB` & `16 GB`）、纯 `B=1` 基线与真实多轮对话

| 旗舰模型（`0%` 剪枝，完整词表） | 设备 | 纯 `B=1` 解码 / Prefill (`t/s`) | 无损投机 / 实机亮点 | 长上下文与大海捞针 `3/3` | 原始报告 |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B**（`8.79 GiB*`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`19.43`** · `pp 77.2` | **`28.4`** 实机 JSON / **`22.7`** 代码 | **`256K`** @ **`11.2 t/s`**（`128K` **`17.0 t/s`**，`kv 170.5 MiB`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B**（`8.79 GiB*`） | **树莓派 5**（`4T`） | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** 代码 / **`10.58`** Desktop 总结 | **`128K`** @ **`7.96 t/s` JSON**（`kv 70.6 MiB`，`0` swap；`pp 20.9` 平直） | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B**（`4.04 GiB`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` · **`31.20`** App 首轮 | **`256K`** @ **`8.2 t/s`**（`128K` `11.7`，`64K` **`32.8 t/s`**） | — |
| **MiniCPM5-15B-A2.5B**（`4.04 GiB`） | **树莓派 5**（`4T`） | **`12.04`** · **`pp 45.6`** | **`17.84`** 持续 · **`9.32`** Desktop 平稳 | **`4K`** @ **`17.84 t/s`**（`pp 31.9`，`3/3` PASS） | — |
| **Inkling-2-Mini**（`6.63 GiB`） | **Galaxy S24 Ultra**（`6T`） | **`14.62`** *(峰 `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K`（`27.16` JSON 峰） | **`128K`** @ **`9.9 t/s`**（`kv 384.6 MiB`，`-84.4%`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini**（`6.63 GiB`） | **树莓派 5**（`4T`） | **`5.18`** · `pp 20.4` | **`5.76`**（接受率 `72%`，`0 majflt`） | `216` tok @ `5.76 t/s`（`3/3` PASS） | — |
| **Nanbeige4.3-3B**（`1.65 GiB`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`9.95`** *(峰 `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** 代码 | **`128K`** @ **`1.5 t/s`**（`kv 978.1 MiB`，`-90.3%` / `-8.84 GiB`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B**（`1.65 GiB`） | **树莓派 5**（`4T`） | **`4.61`** · `pp 19.3` | **`6.21`** JSON（`0 majflt`） | **`2,468`** tok @ `2.46 t/s`（`3/3` PASS） | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **EMNLP 2026《Watch Your Norms》（公式 4 `token_alpha`）`K=6` 实测验证（`Qwen4-35B-A3B`）：** 达到 **`GSM8K-50 = 94.0%`** 与 **`26/26（100% TC16 + Math10）`**（对比朴素版 `25/26`）——**Galaxy S24 Ultra** 实现 `128K` **`pp 59.9 / tg 17.0 t/s`**、`256K` **`pp 49.9 / tg 11.2 t/s`**（UFS 读取减少 `-27%`）；**树莓派 5（`16 GB`）**实现 **`24.00 t/s` Q1 `pp`（`+48%`）/ `7.19 t/s` 纯 `B=1` / `7.96 t/s` `128K` JSON**。

---

## 4. 快速上手与各平台指南

- **Android 手机与 iPhone（iOS Beta）**：前往 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下载 **`Tarkh-v2.0-arm64.apk`**，进入 **模型 → Tarkh v2 旗舰** 安装**一键交钥匙套装**（`Qwen4-35B` 一键套装完整包含 Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`**，纯文本启动 `0 ms` / `0 MiB`；全平台零开关自动启用 `TARKH-MFlashKV-Edge v2`）。详见 **[移动端完整指南](./APP-GUIDE.md)** 与 [iOS Beta 构建指南](../../IOS-EXPERIMENTAL.md)。
- **Tarkh Desktop v2.4.3（`1.7 MiB` 纯 Rust，零依赖）**：支持 **Linux / macOS / Windows / 树莓派 5（8 GB & 16 GB）**，内置**一键套装库**（含 USB-C 远程下发）、**远程 `256K` 上下文支持**、**干净退出清理**（零残留进程）、一键 USB-C 配对、深度研究引擎 V2 + 完成通知、自动压缩（`80%` + `/compact`）、实时诊断面板与隔离工作区 `~/TarkhWorkspace`。详见 **[Tarkh Desktop 指南](../../DESKTOP-GUIDE.md)** 与 **[USB-C / 蓝牙算力服务指南](./USB-COMPUTE-SERVER.md)**。
- **树莓派 5（8 GB & 16 GB）**：零开关自动启用 `TARKH-MFlashKV-Edge v2`（`Qwen4-35B` `128K` 达 **`7.96 t/s` JSON**，`kv 70.6 MiB`，`0` swap），详见 **[树莓派 5 原生指南](./RASPBERRY-PI.md)**。
- **Tarkh CLI — 敬请期待 (TBA)**：交互式终端界面暂未随 v2.0 首发，计划在后续版本推出（详见 [`docs/ROADMAP.md`](../../ROADMAP.md)）。
- **自愿参与社区硬件基准共建**：运行 `quanta_core --model <model.tarkh> --bench-report` 或在 App/Desktop 内一键点击**分享我的基准测试（GitHub）**，提交零隐私匿名 JSON 到 [`hardware-bench.yml`](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)，帮助我们为更多机型自动推送最佳默认参数。

---

## 开源与商业双许可

Tarkh v2.0 采用透明的 **开源 + 商业双许可**（Copyright © 2026 [Ruben Torney](https://rubentorney.com)）：

- **引擎、移动端与桌面端（`quanta_core/`、`quanta_app/`、`tarkh_desktop/`）**：采用 **[GNU AGPL-3.0-or-later](../../../LICENSE)**（个人、科研与 AGPL 开源项目 100% 免费开源）**或** **[Tarkh 商业 / OEM 许可](../../../COMMERCIAL-LICENSE.md)**。
- **透明基准协议、文档与 `TARKH001` 格式规范（`benchmarks/`、`docs/`）**：采用宽松的 **[Apache-2.0](../../../benchmarks/LICENSE)** 许可。
- **模型权重（Hugging Face `RTorney/*`）**：沿用对应上游模型原始许可协议。
