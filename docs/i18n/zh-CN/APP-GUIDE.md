# Tarkh 移动应用指南: 安装、配置与日常使用 (`v2.4.3`)

**Tarkh v2.0** 是一款 100% 隐私、离线优先的移动端 AI 工作区应用（`quanta_app/`，完整支持 **16 种语言原生本地化**，包含 **简体中文、English、Français** 等，并支持顶部栏随时一键切换），由自研零依赖 C++20 ARM64 推理引擎（`quanta_core` + 原生 **`.tarkh`（`TARKH001`）** 格式）强力驱动。它可在手机本地完整运行四大 0% 剪枝 Tarkh v2.0 旗舰模型——**`Qwen4-35B-A3B`（`8.79 GiB`）**、**`Inkling-2-Mini`（`6.63 GiB`）**、**`MiniCPM5-15B-A2.5B`（`4.04 GiB`）** 与 **`Nanbeige4.3-3B`（`1.65 GiB`）**——无需云端账号、零遥测上报、零 API 密钥。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android 简体中文实机工作区" /><br/>
      <sub><b>移动端工作区（简体中文）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.0 Android 英文实机工作区" /><br/>
      <sub><b>Mobile Workspace (EN)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android 法语实机工作区" /><br/>
      <sub><b>Espace Mobile (FR)</b></sub>
    </td>
  </tr>
</table>

---

## Tarkh Mobile v2.4.3 新特性

- **默认自动启用 `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` (零开关)**: 为 `Qwen4-35B-A3B` 与 `MiniCPM5-15B-A2.5B` 默认开启，保持 **SHA-256 100% 比特精确** (`4.6K` 三针检索 `3/3`) 同时降低 **`-28.1%` 至 `-28.3%`** KV 显存/内存 (`70.6 -> 50.6 MiB` / `99.8 -> 71.8 MiB`)。
- **Galaxy S24 Ultra 多上下文实测 (`12 GB`, `batt <= 35.0 C`, `temp=0.0`)**:
  - **`Qwen4-35B-A3B` (`7.96 GiB`)**: `0.5K` `pp 89.79 / tg 32.36` (`pk 56.35`) · `32K` **`79.17 / 31.32 t/s`** · `64K` **`78.76 / 30.70 t/s`** · `128K` **`69.05 / 25.12 t/s`** · **`256K` `56.64 / 21.39 t/s`** (`hot 61.0 MiB`, SHA 一致)。
  - **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**: `0.5K` **`190.44 / 77.88 t/s`** (可选 `CoPrune-12` 达 `86.49`) · `4.6K` **`150.81 / 19.71 t/s`** (`3/3`) · `16K` **`134.38 / 30.97 t/s`** · `32K` **`115.05 / 34.36 t/s`**。
  - **`Inkling-2-Mini` (`6.63 GiB`, 默认精确 3-pass)**: `0.5K` **`53.04 / 23.05 t/s`** (`+11.5%` prefill) · `16K` **`39.98 / 19.20 t/s`**。
- **修复 Markdown 有序列表 (`1, 2, 3, 4`) 与阿拉伯语 RTL 代码块**: 修复空行分隔的编号列表重置为 `1, 1, 1, 1` 的问题，并强制 RTL 界面中的代码块保持 `LTR` 对齐。

---

## 1. 按手机内存选型与全自动底层优化（零参数门槛）

Tarkh v2.0 坚持**面向大众的零参数负担体验**：**`TARKH-MFlashKV-Edge v2`**（`Block-16 BinKV-Q4` + `4 KiB` 对齐原生 `f2fs` / `APFS` 无链接溢出，`0-ULP` 比特精确）、**Lazy Geometric KV**、**Lazy Vision（启动 `0 ms` / 空闲 `0 MiB`）**、**Quanta 热专家内存池**、**无损 Prompt-Lookup**、**持久化 `.kvcache` 前缀缓存**、**Vulkan 混合 Prefill** 以及**自适应投机守卫**全部默认自动开启，界面上仅保留简洁明了的 **`节能 / 均衡 / 性能`** 三档模式。

| 手机内存档位 | 推荐 Tarkh v2.0 一键交钥匙套装 | 套装内容与架构 | 双风扇 S24 Ultra 实测（`12 GB`，4 传感器冷启动 `batt 27.0–31.4 °C`，零开关） |
|---|---|---|---|
| **4–6 GB 手机与 6 GB iPhone** | **`Nanbeige4.3-3B · Tarkh v2.0`** *（另附紧凑智能体 GGUF）* | **`1.65 GiB`** `.tarkh`（`3.40 bpw`）+ `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** TC · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`** · `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`**（`978.1 vs 10,032 MiB`，**`-90.3%` / `-8.84 GiB`**） |
| **8 GB 手机与 8 GB iPhone** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4.04 GiB`** `.tarkh`（`2.31 bpw`，0% 剪枝）+ `0.03 GiB` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136.8(峰)/79.0 \| tg 41.5(39.9) t/s`** · `16K`: **`87.8 \| 49.3 t/s`**（`acc 89%`）· `64K`: **`63.5 \| 32.8 t/s`**（`-77%` KV）· `128K`: **`46.8 \| 11.7 t/s`**（`-84.1%`，`+13.9×` Block-16）· **`256K`: `28.6 \| 8.2 t/s`**（`-87.6%`） |
| **12 GB 旗舰手机** *（S24/S25 Ultra、骁龙 8 Gen 2/3/至尊版等）* | **`Qwen4-35B-A3B · Tarkh v2.0`** *（或 **`Inkling-2-Mini`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`）* | **`8.79 GiB`** `.tarkh`（`2.15 bpw`，0% 剪枝）+ `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`69.8 \| 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`** · `32K`: **`65.4 \| 19.6`** · `64K`: **`60.6 \| 17.4`**（`2.0×`）· `128K`: **`59.9 \| 17.0 t/s`**（`-85.0%` KV）· **`256K`: `49.9 \| 11.2 t/s`**（`260.9 vs 2,260 MiB`，**`-88.5%` / `-2.0 GiB`**）· 实机 JSON **`28.4`** / 代码 **`22.7 t/s`** · `GSM8K-50 94.0%` · **Inkling-2**：`0.5K` **`22.9 \| 23.1`**、`128K` **`31.9 \| 9.9 t/s`**（`-84.4%`） |
| **16 GB+ 手机 / 平板** | **`Qwen4-35B-A3B · Tarkh v2.0`** *（一键套装含 Lazy Vision）* | **`8.79 GiB`** 全内存常驻 + PLE + `DFLASH-2` + Lazy Vision | `0` 缺页中断 · `TARKH-MFlashKV-Edge v2` 完整 `256K` 上下文 + `.kvcache` **`159 ms`** 秒级恢复（TTFT 提速 `46.7×`） |

- **全自动 Quanta 热专家内存池**：在 8–12 GB Android 手机与 iPhone 上，自动将热门 MoE 专家常驻于匿名内存（`RssAnon`），并通过零污染 `::pread()` 流式读取冷专家（Android 使用 `POSIX_FADV_DONTNEED`；iOS 使用 `F_NOCACHE` 与 `os_proc_available_memory()` 严格 Jetsam 安全下限），杜绝 `kswapd` 抖动与闪退，精度 `0-ULP` 完全一致。
- **双 ISA 自动调度**：安装包同时内置 `libquanta_core.so`（ARMv8.2-A `dotprod+fp16`）与 `libquanta_core_i8mm.so`（ARMv8.6-A `i8mm SMMLA`），自动匹配当前芯片的最快安全引擎。
- **三档性能模式（`节能 / 均衡 / 性能`）与温控保护**：默认启用 **`均衡`**（能效甜点）。当手机持续运算升温时，对话页会自动弹出温控横幅并提供一键 **`切换至节能`**，平滑稳频降温。

---

## 2. 分步安装指南（60 秒完成）

### 第 1 步 — 安装 Android APK（或 iOS Beta）
1. 从 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下载 **`Tarkh-v2.0-arm64.apk`**（或执行 `adb install -r Tarkh-v2.0-arm64.apk`）。
2. 如系统提示，请允许**安装未知应用**，然后打开 **Tarkh**。应用会自动识别系统语言（完整支持 16 种语言，随时可点击顶部语言徽章切换为**简体中文**、English、Français 等）。
3. *使用 iPhone？* 请参阅 [`docs/IOS-EXPERIMENTAL.md`](../../IOS-EXPERIMENTAL.md) 了解原生 `QuantaCore.xcframework` iOS 测试版。

### 第 2 步 — 一键交钥匙模型库套装（后台断点续传或零拷贝拖放目录）
打开 **模型 → 目录（Models → Catalog）**（或通过 **Tarkh Desktop USB-C 远程桥接**触发下载），系统会根据手机真实内存一键安装完整套装：
- **一键交钥匙套装**：**`Qwen4-35B-A3B`** 一次自动拉取 Base（`8.79 GiB`）+ `pread` PLE（`5.07 GiB`）+ `DFLASH-2` ML-24K（`0.14 GiB`）+ **Lazy Vision `mmproj`（`0.57 GiB`）**；**`MiniCPM5-15B`** 自动含 `EAGLE-3` Tree-5（`0.03 GiB`）；**`Inkling-2-Mini`** 含 `DFLASH-2` 16K（`0.21 GiB`）；**`Nanbeige4.3-3B`** 含 `DFLASH-2` 16K（`0.26 GiB`）。
- **Android `ForegroundService` 与唤醒锁**：大模型通过 `ModelDownloadService` 前台服务下载（带部分唤醒锁、Wi-Fi 锁及实时通知栏进度 `%`、`MB/s`、预计剩余时间与 `取消` 按钮），锁屏或切换应用均不会中断。
- **断点续传与 `ETag` 校验（`If-Range`）**：网络波动自动指数退避重试（`2s → 5s → 10s`），自动完成 HTTP `416` 校验，取消下载时立即清理 `.part` 临时空间。
- **分语种紧凑草稿自动匹配**：按需自动匹配对应语言的紧凑 8K 无损草稿包（含 `zh` 简体中文专用草稿包），兼顾内存占用与接受率。

**零拷贝拖放目录（适合电脑 USB 本地拷贝）：** 直接将 `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` 拷入：
```text
/Android/media/dev.quanta.quanta_app/models/
```
然后在 **模型 → 已安装** 点击 **重新扫描（Rescan）**，零额外存储权限、零重复拷贝。

---

## 3. Tarkh v2.0 核心功能详解

### 联网搜索与深度研究引擎 V2（零 API 密钥）
默认关闭 **Web** 即可享受 100% 飞行模式级离线隐私；需要最新信息时在输入栏开启 **联网搜索** 或 **深度研究**：
- **快速联网搜索（`8` 源）** 与 **深度研究（`12–16` 源，双轮并行扩查）**——完全免费、零 API 密钥。
- **V2 检索引擎增强**：内置**实体保留型查询清洗**、**严格按主题门控的开发/科研来源**（仅在编程、技术与科研问题时检索 GitHub、Hacker News、arXiv，不干扰常规百科/新闻搜索），以及**基于正文的 Readability 全页摘录重排**。
- **Android 原生深度研究完成通知**：发起深度研究后即可切到其他应用或锁屏，综合报告生成完毕时 Android 会立刻推送原生 **`深度研究已完成`** 通知。

### `256K` 超长上下文（`TARKH-MFlashKV-Edge v2`）、持久化 `.kvcache` 与自动压缩
- **全自动 `TARKH-MFlashKV-Edge v2`（`0.5K → 256K`）**：`Block-16 BinKV-Q4` + `4 KiB` 对齐原生 `f2fs`/`APFS` 无链接溢出 + **Lazy Geometric KV**，将 `128K–256K` KV 内存降低 **`-84.1%` 至 `-90.3%`**（四大模型均经 **`0-ULP`** 精确验证，Vault-7 读放大直降 **`95.6×`**）。
- **持久化 `.kvcache` 前缀缓存**：切出应用或重启后，Galaxy S24 Ultra 仅需 **`159 ms`** 即可恢复对话前缀（TTFT 提速 `46.7×`），并与 `MFlashKV-Edge v2` 达成 `0-ULP` 无损互通。
- **自动压缩（`80%` 阈值）**：当对话占用达到上下文窗口的 `80%` 时，自动将较早轮次提炼为紧凑记忆卡片，并**原文保留最近 2 轮对话**，避免长会话中途中断。

### 惰性视觉 Lazy Vision（`--mmproj`，启动 `0 ms` / 空闲 `0 MiB`）
随 **`Qwen4-35B-A3B` 一键套装**直接内置（`0.57 GiB` 27 层 ViT），纯文本聊天或编码时保持完全未映射（**启动 `0 ms` 延迟、空闲 `0 MiB` 内存**），直到您附加首张照片、截图或图表时按需离线加载。*（**Tarkh CLI** — **敬请期待 (TBA)**。）*

### 连接电脑（USB-C）与一键安全配对
点击顶部栏或 **模型 → 连接电脑（USB-C）**：
- **全程强制 Bearer 认证**：即使在本地回环，所有 `/v1/*` 与 `/tarkh/*` 接口均强制校验 Bearer 令牌，杜绝手机上其他应用越权访问。
- **一键 USB-C 配对**：手机通过 USB-C 连接电脑并启动 **`tarkh-desktop`** 后，手机会弹出带 6 位验证码的确认窗（**`允许 <电脑名> 连接？验证码：123-456`** `[允许]` `[拒绝]`），点击允许即颁发独立 256 位令牌，并支持随时单独撤销或一键 **`全部撤销`**。
- **蓝牙接力（`主机 | 客户端`）**：通过加密蓝牙 RFCOMM/BLE 将手机算力分享给平板或电脑，无需耗电的 Wi-Fi 热点。
- **一键开发工具预设**：内置 **OpenCode**、**Claude Code**、**Cline / Roo** 与 **`curl`** 配置。详见 [`USB-COMPUTE-SERVER.md`](./USB-COMPUTE-SERVER.md)。

### 双模式内置基准测试与一键社区匿名上报
进入 **模型 → 基准测试**，可运行贴近日常的 **真实会话 KV（`2K→256K`）** 或 **冷机压力测试**，并可自愿点击 **分享我的基准测试（GitHub）** 提交匿名 `tarkh-bench-report-v1` JSON 至 [`hardware-bench.yml`](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)（不含任何提示词、聊天内容或设备序列号），帮助 Tarkh 为更多机型推送自动默认调优方案。

### 日常体验与隐私细节
- **简洁 / 专家模式（自动记忆）**：简洁模式隐藏底层参数；专家模式完整显示实时 `tok/s`、`TTFT`、KV 命中率、ZRAM/RAM 与硬件校准。
- **内存安全启动**：重启时检查真实可用内存，若后台占用过高则安全跳过自动加载并展示一键 **`点击加载 <模型>`** 横幅。
- **无痕续写与撤销清空**：点击 **继续** 无缝续写截断内容；误点 **新对话** 可通过底部 **撤销** 一键恢复。
- **离线文档附件与导出**：支持附加 PDF / `.docx` / `.pptx` / CSV / 代码文件，并将回答离线导出为 **A4 PDF**、**16:9 PPTX**、**Markdown** 或 **源代码**，支持 **曜石黑 / Apple Frost 浅色** 双主题。

---

## 4. 故障排查与实用技巧

- **在 12 GB 手机上为 `Qwen4-35B-A3B` 释放最大可用内存**：加载前先进入 **模型 → 高级 → 手机内存**，点击 **清理后台内存**（可选开启 **飞行模式**）。
- **将手机放在桌面长时间写代码？** 推荐阅读 [桌面手机散热指南](../../PHONE-COOLING-GUIDE.md)（取下保护壳、开启 80% USB-C 旁路供电、深色 OLED 最低亮度并保持**保持屏幕常亮（全速）**开启、搭配简易支架与 5V 静音小风扇），轻松保持电池温度低于 `39.5 °C`。
- **长时间生成机身变热？** 直接点击对话内温控提示条上的 **切换至节能**，无需重启引擎即可平滑降温。

---

## v2.2.1 新特性：文档工作室、内置网页浏览、连续语音输入与 16 语言锁定

- **文档工作室（Word `.docx`、Excel `.xlsx`、PowerPoint `.pptx`、PDF `.pdf`、Markdown `.md`）**：导出前可在应用内实时预览文档、多表 Excel 网格和 16:9 幻灯片，点击聊天中的附件芯片即可直接查看文件内容。
- **可点击来源与内置网页浏览器**：联网搜索与深度研究回答中的 `[1]` 引用徽章、Markdown 链接及底部来源栏均可一键在应用内浏览器中打开，底部导航栏支持返回、前进、复制与一键关闭。
- **手动停止的连续语音听写**：自然停顿不会中断录音，再次点击麦克风按钮才结束输入。
- **16 种语言回复锁定**：即使检索到的网页来源主要为英文，回复也会自动保持当前界面所选语言。
- **笔记本零 Root 温控护航（桌面端）**：自动识别笔记本并在长负载解码时平滑控制频率与发热，台式机和树莓派 5 零开销。
