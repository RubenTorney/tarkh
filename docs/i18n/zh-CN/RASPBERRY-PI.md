# 在树莓派上运行 Tarkh（Pi 5 原生 16 GB 推理 + Pi 4 / Pi 3 / Pi 2 / Zero 2 W 客户端）

直接在 **16 GB 树莓派 5** 上原生运行 **`Qwen4-35B-A3B`（`0%` 剪枝 `256E-Unpruned`），速度高达 `15.20 tok/s`**，以及 **`Nanbeige4.3-3B Tarkh Boost`（`44L` 循环架构 + DFlash2）达 `6.61 tok/s`**——或者将任意树莓派（低至 `512 MB` 内存的 Pi Zero 2 W）变成 **7×24 小时无头（Headless）局域网 AI 工作区与 OpenAI 网关**，由你的 Tarkh 智能手机通过 **USB-C** 或 **经典蓝牙 SPP** 提供算力支撑。

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="树莓派 5 16GB 运行 0% 剪枝 Qwen4-35B-A3B 实时流式输出达 14.41 tok/s（quanta_core v6.3）" />
  </a><br/>
  <sub><b>树莓派 5（16 GB）· 1.0× 实时 SSE 实录</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + 原生 MTP 实时 HTTP SSE 流式输出 <code>14.41 tok/s</code>（<code>0.32 s</code> TTFT，<code>77.5%</code> MTP 接受率，<code>15.20 tok/s</code> CLI 峰值，<code>0</code> swap，<code>2400 MHz</code>） · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">观看 1.0× 遥测实录 MP4</a></sub>
</p>

---

## 支持的开发板与预编译静态二进制文件（`v1.3.0`）

`tarkh-desktop v1.3.0` 完全使用纯 Rust `std` 编写（零外部 crate 依赖），编译为 **100% 静态链接 musl 的 `<700 KB` 二进制文件（约 `6 MiB RSS` 内存占用）**，附带实时 **`⚡ KV Cache %`** 遥测，彻底摆脱 glibc 版本绑定问题：

| 树莓派系统 | 架构 | 预编译二进制文件 | 体积 |
|---|---|---|---:|
| **64 位**（Pi 5、Pi 4、Pi 3、Zero 2 W） | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32 位**（Pi 2、Pi 3、Pi 4、Zero 2 W） | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **桥接工具（全系树莓派通用）** | 纯 Python 3 | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## 方案 A — 在树莓派 5（16 GB）上原生本地运行 `Qwen4-35B-A3B` 与 `Nanbeige4.3-3B`

在 **16 GB 树莓派 5**（4 核 ARM Cortex-A76 `armv8.2-a+fp16+dotprod` @ `2.4 GHz`，`performance` 调度模式）上，直接原生编译并运行 **`quanta_core`** 及 `tarkh-desktop v1.3.0`——**完全无需智能手机或蓝牙**：

```bash
# 1. 在树莓派 5 上编译原生 ARMv8.2+DOTPROD quanta_core（v6.3 引擎）
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. 极致速度冠军：0% 剪枝 Qwen4-35B-A3B-256E + 原生 MTP（CLI 峰值 15.20 tok/s · v6.3）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. 或 Tier-1 0-ULP 无损精度 Qwen4-35B-A3B-256E（完整 K=8，最高 11.69 tok/s）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. 或启动 Nanbeige4.3-3B Tarkh Boost（44 层循环，0% 剪枝，2.46 GiB）+ DFlash2（6.61 tok/s，0-ULP）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. 启动 Tarkh Desktop v1.3.0 界面 + 局域网 OpenAI 网关（684 KB 静态 musl 二进制）
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

直接从 Hugging Face 下载树莓派 5 专用模型：
- **`Qwen4-35B-A3B`（`256E-Unpruned-v2` + `Dec-7 Q40All` MTP）**：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost`（`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`）**：[`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### 树莓派 5（16 GB，`2.4 GHz`，`0` 缺页中断，`throttled=0x0`）实测基准数据

#### 1. `Qwen4-35B-A3B`（`256E-Unpruned`，`0%` 剪枝）— 峰值对决与 `v6.3` Turbo 性能跃升

<p align="center">
  <img src="../../../reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="0% 剪枝 Qwen4-35B-A3B 在树莓派 5 上从 quanta_core v4 到 v6.3 的速度对比" />
</p>

`v6.3` 在 `v5`（`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT、双扫描 DeltaNet WY 提交、零内存融合 `HC=4` 混合）基础上，进一步引入覆盖全部 344 个 `Q4_0` 稠密矩阵的**连续块交错 ARMv8.2 DOTPROD 内核**、**灵敏度加权 Flat-6 MoE 路由（`--moe-layer-k 6,6,6`）**、**三阶段惰性 `lm_head`（`16K → 64K → 248K`）**以及**完整的 HTTP 服务端 MTP prompt KV 同步与活跃线程池自旋**：

| 配置（树莓派 5 16 GB 上的 `Qwen4-35B-A3B`） | 剪枝率 | Prefill | Decode (`tok/s`) | 投机解码 / 接受率 | 内存（`majflt`） |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP（`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`）** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(CLI 峰值 · 较 `v4` `+95%`)* · **`14.41 tok/s`** *(实时 SSE)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2（`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`）** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(实时桌面端)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2（`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`）** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP`（`P3_JSON`，完整 `K=8`）** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(较 `v4` `+18.1%`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP`（4 组英文提示词均值，完整 `K=8`）** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(较 `v4` `7.78` `+20.2%`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **原生视觉 `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, 27L ViT) | — | — | **`2.93 s`** *(由 `4.64 s` 降至 `2.93 s`，`1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B`（`22×2=44L` 循环，`0%` 剪枝）— `v4.1` Mobile-GSQ-Q4_0 + DFlash2（`0-ULP` 无损）

<p align="center">
  <img src="../../../reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 在树莓派 5 上的实测速度" />
</p>

| 模型 / 模式（树莓派 5 16 GB 上的 `Nanbeige4.3-3B`） | Prompt Prefill | Decode (`tok/s`) | 校验耗时 / 轮 | 内存（`majflt`） |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, 代码, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(热状态, `acc=66.4%`, 较 `v1 B=1` **`3.46×`**)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` df2 启动) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, 高难度散文, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(热状态 `acc=40.0%`, 较固定 `k=7` **`+66%`**)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (`v4.1` `B=1` 基线, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(较 `v1` `+29.8%`)* | — | `2.46 GiB` (`0` majflt) |

---

## 方案 B — 一键安装客户端与局域网网关（Pi 2 / 3 / 4 / 5 / Zero 2 W）

将任意树莓派变成**无头局域网 OpenAI 网关 + `tarkh-desktop` 工作区**，算力由你的 Tarkh 智能手机通过 **USB-C**（若希望在树莓派上保持蓝牙关闭，推荐使用此模式）或 **经典蓝牙 SPP** 实时提供：

```bash
# USB-C 即插即用（每当插入手机即自动重连；无需蓝牙）
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# 或经典蓝牙 SPP（仅适用于主动启用 BlueZ 的树莓派）
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

安装完成后立即执行自检：

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### USB-C 有线模式（最低延迟且零无线开销）

将你的 Android 手机插入树莓派任意 USB 接口（首次使用需在手机上开启 **USB 调试**并同意 RSA 授权弹窗）：

```bash
# 通过内置零缓冲 SSE TCP 中继，将手机算力暴露给整个局域网：
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# 启动 Tarkh Desktop 界面 + 局域网 OpenAI 网关：
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **工作区界面**：`http://raspberrypi.local:4173/`
- **OpenAI API 地址**：`http://raspberrypi.local:8080/v1`（直连桥接）或 `http://raspberrypi.local:8081/v1`（桌面网关）
- 兼容 **OpenCode、Claude Code、Cline、Home Assistant Extended OpenAI Conversation、curl** 及任意 OpenAI SDK。

### 在任意 Linux 电脑上构建树莓派预编译静态二进制文件

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.0
```

仅需安装 `rustup`（包含 `rustc` 与内置 `rust-lld`），无需任何外部 C 交叉编译工具链，即可一次性产出 `x86_64`（`637 KB`）、`aarch64`（`684 KB`）和 `armv7`（`659 KB`）静态 musl 二进制文件。
