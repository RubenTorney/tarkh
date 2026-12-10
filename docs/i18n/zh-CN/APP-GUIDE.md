# Tarkh 移动应用指南 — 安装、配置与日常使用（`v1.3.0`）

**Tarkh** 是一款 100% 隐私、离线优先的 Android 智能工作区应用（`quanta_app/`，**`19.68 MB` 精简 ARM64 APK**），由自研零依赖 C++20 ARM64 推理引擎（`quanta_core`，`2.2 MB`）强力驱动。它完整运行**四大原生 C++20 架构**——**`Nanbeige4.3-3B`（44 层循环）**、**`Qwen4-35B-A3B`**、**`MiniCPM5-15B-A2.5B`** 与 **`Inkling-2-Mini`**——并附带精选 **Tarkh 移动端智能体模型库**，全部在设备本地执行，零云端账号、零遥测上报、零 API 密钥。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 移动端模型中心" /><br/>
      <sub><b>内存感知模型中心</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 通过 USB-C 与蓝牙共享算力" /><br/>
      <sub><b>共享算力（USB-C 与蓝牙）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 曜石黑对话界面" /><br/>
      <sub><b>曜石黑对话工作区</b></sub>
    </td>
  </tr>
</table>

---

## 1. 系统要求与硬件调度

| 设备档位 | 推荐内存 | `v1.3.0` 最佳适配模型 | 实测速度（Galaxy S24 Ultra，`--vk-lock`） |
|---|---:|---|---:|
| **4–6 GB 手机** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`)、**`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX)、**`LFM2.5-1.2B`** (`0.70 GB`)、**`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **8 GB 手机** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` 工具调用) + `DFlash2`、**`Ministral-3-3B`** (`94.0 TPAI`)、**`Qwen3-4B Apex`** (`95.5 TPAI`)、**`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`)、**`28.5 tok/s`** (`Inkling`) |
| **12 GB 旗舰手机** *（S24 Ultra、骁龙 8 Gen 2/3/至尊版）* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% 剪枝)、**`Qwen4-35B 96E`** (`4.54 GiB` 锁存) 或 **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% 剪枝, `6.06 GiB` Vulkan 锁存！) | **`24.1–29.5 tok/s`** (`MiniCPM5`)、**`15.9–20.9 tok/s`** (`Qwen4-96E`)、**`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **16 GB+ 手机 / 平板 / 树莓派 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**、**`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% 剪枝) | 树莓派 5 达 **`15.20 tok/s`** CLI（`14.41` 实时）· 移动端 `15–30+ tok/s` |

- **Vulkan KGSL 不可换出 UMA 内存锁定（`--vk-lock`）**：在未 Root 的 Android 设备上，将热点模型内存区（`4.5–6.1 GiB`）分配在 `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` GPU 驱动内存中——使 `RssAnon` 降低约 95%、保持 **`VmSwap = 0.0 MiB`**，并将多轮对话吞吐量提升 **`+31.5%` 至 `+53.4%`**，TTFT 提速 **`2.8×–4.5×`**。
- **双 ISA 自动调度**：安装包内同时内置 `libquanta_core.so`（通用 ARMv8.2-A `dotprod+fp16`）与 `libquanta_core_i8mm.so`（ARMv8.6-A `i8mm SMMLA`），自动选择当前芯片安全可用的最快二进制引擎。
- **ADPF PowerHAL 性能加速**：将大核工作线程注册到 Android `ADynamicPerformanceHintManager`（`target=10 ms`），以维持持续稳定的峰值主频。

---

## 2. 分步安装指南（60 秒完成）

### 第 1 步 — 安装 Android APK
1. 从 [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) 下载 **`Tarkh-v1.3.1-arm64.apk`**（`19.68 MB`）（或通过 `adb install -r Tarkh-v1.3.1-arm64.apk` 推送安装）。
2. 如系统弹出提示，请允许**安装未知应用**，随后打开 **Tarkh**。

### 第 2 步 — 从内存感知模型库挑选模型（或使用零拷贝目录）
进入 **Models → Gallery（模型 → 模型库）**，系统会根据你手机的真实可用内存自动筛选已验证的模型：
- **最佳紧凑全能模型（0% 剪枝，8 GB+ 手机）**：[`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`（`2.46 GiB`，`80.42%` 综合分，`100%` 工具调用）+ 可选 `nanbeige43-dflash2-q4.pack`（`469 MiB`，S24 Ultra 实测 **`19.9 tok/s`**）。
- **超快 5B 以下智能体（4–12 GB 手机）**：[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid`（`62 tok/s`）、`Tarkh-Slides-0.8B`（离线 PowerPoint）、`Ministral-3-3B`、`Qwen3-4B Apex`（`95.5 TPAI`）、`Phi-4-mini`、`Llama-3.2`、`Gemma-3`、`Granite-4.0-Micro`。
- **旗舰级 35B 多模态 MoE（12 GB+ 手机）**：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2`（`0%` 剪枝，`8.9/10`）+ `246 MiB` Dec-7 `SymQ2` MTP + 可选 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`586 MiB`，原生视觉 `Fixes #6`）。
- **旗舰级 15B 编程与 32K 长上下文模型（12 GB 手机）**：[`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV`（`5.74 GiB`，`0` swap，`24.13 tok/s`）。
- **轻量 `128K` 长上下文（6–12 GB 手机）**：[`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo`（`3.17 GiB`，`128K` 下仍达 `19.3 tok/s`）。

**零拷贝拖放目录（推荐用于 `5–16 GiB` 大体积 GGUF）**：直接将 `.gguf` / `.pack` / `mmproj-*.gguf` 文件复制进以下路径：
```text
/Android/media/dev.quanta.quanta_app/models/
```
然后在 **Models → Installed（模型 → 已安装）** 中点击 **Rescan（重新扫描）**。无需额外存储权限，零文件重复拷贝！

### 第 3 步 — 自动校准（仅需一次）
进入 **Models → Engine（模型 → 引擎）** 并点击 **Auto-Calibrate（自动校准）**，让 Tarkh 实测你手机的真实核心拓扑、LPDDR 带宽以及 Vulkan UMA 内存锁定可用余量。

---

## 3. 核心功能与使用技巧

### 专属性能模式与一键内存清理
在 **Models → Engine → Phone memory（模型 → 引擎 → 手机内存）** 中：
- **实时 RAM / ZRAM 仪表盘与 Vulkan 锁定指示**：确认模型权重已钉死在不可换出的 KGSL 内存中（`VmSwap = 0`）。
- **一键 `Purge background RAM`（清理后台内存）**：在加载 `Qwen4-256E` 或 `MiniCPM5-Hybrid8L` 前，快速释放 `1.0–2.5 GiB` 后台缓存内存。
- **一键 `Airplane mode`（飞行模式）快捷入口**：静默后台射频与同步守护进程，最大化持续散热与内存余量。

### 一键启用原生 Qwen4 视觉（`mmproj`，`Fixes #6`）
- 将 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`586 MiB`）与你的 `Qwen4-35B-A3B` GGUF 一同放入 `/Android/media/dev.quanta.quanta_app/models/`（或通过应用导入）。
- 对话输入栏将出现一个**视觉“眼睛”图标**——纯文本编程时保持视觉**关闭**可节省约 600 MiB 内存；需要识别照片、文档、图表和截图时点击**开启**，即可在 `quanta_core` 内部 100% 离线解析！

### 极简双模式 Tarkh Continuity 接力（`[ Host | Client ]`）
点击顶部栏的 **Continuity（`⇄`）** 图标：
- **`Host`（算力主机）**：通过**蓝牙 / BLE**（低功耗、零 Wi-Fi 热点耗电）或 **USB-C** 将手机本地算力引擎共享给你的电脑或平板。随时点击 **Stop sharing（停止共享）** 即可干净断开连接。
- **`Client`（客户端）**：让另一台 Android 设备（如 Galaxy Tab）通过蓝牙连接你的手机——在平板大屏上畅聊，由口袋里的手机负责本地运算；随时点击 **Use local（使用本地）** 即可切回平板自身运行。

### 多轮上下文记忆保留、全文检索与离线导出
- **多轮上下文与联网搜索记忆留存**：联网搜索结果、KV 前缀检查点以及中途停止的回复均会完整保留在会话上下文中，后续追问无需浪费时间重新搜索。
- **曜石黑 / Apple Frost 浅色主题**、**全文历史检索**、**滑动/多选删除**、**可折叠 `<think>` 思考卡片**、**支持附加 PDF / `.docx` / `.pptx` / CSV / 代码文件**，以及**离线导出为 A4 PDF、16:9 PPTX、Markdown 或源代码**。
- **可选零密钥联网搜索**：需要获取实时事实时在输入栏开启 **Web**；保持**关闭**则维持 100% 飞行模式级离线隐私。

### 共享算力服务端（USB-C Web UI · 蓝牙 · `tarkh-desktop`）
打开 **Models → Share（模型 → 共享）** 即可开启以下服务：
- **免安装 USB-C Web UI + 模型库**（执行 `adb forward tcp:8080 tcp:8080` 后访问 `http://127.0.0.1:8080/`）。
- **纯 Rust `tarkh-desktop` 桌面重客户端**（`700 KB`，提供 `⚡ KV Cache %` 实时遥测）。
- **蓝牙 RFCOMM 桥接**（`python3 bin/tarkh-bridge.py --bt auto --port 8080`），适配笔记本电脑与树莓派。
- **一键客户端配置预设**：直接适配 **OpenCode**、**Claude Code**、**Cline / Roo** 与 **`curl`**。
- 详见 [docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) 与 [docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)。

---

## 4. 故障排查与进阶技巧

- **在 12 GB 手机上为 `Qwen4-256E-Unpruned`（`15.42 GiB`）腾出最大可用内存**：先点击 **Purge background RAM（清理后台内存）**（并可视情况开启 **Airplane mode（飞行模式）**）。Tarkh 会将高达 `6.06 GiB` 的核心权重锁定在 Vulkan KGSL 内存中，同时从 UFS 4.0 闪存以 `0.0 MiB` swap 流畅流式加载冷门专家权重。
- **`Qwen4` 实现 `0.06 s` 闪电冷启动**：使用 `./quanta_core --repack-q4-inplace <model.gguf>` 对 `Q4_0` 稠密张量进行一次原地预打包即可（可通过 `--unpack-q4-inplace` 无损还原）。
- **关于图像生成与 Browser-Use 模块的说明**：在 `v1.3.0` 版本中，这两个实验性模块的移动端引擎仍在持续深度优化中，因此界面上暂保持禁用状态。
