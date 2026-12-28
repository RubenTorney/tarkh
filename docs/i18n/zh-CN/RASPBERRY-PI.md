# Tarkh v2.4.3 树莓派 5 指南（`8 GB` 与 `16 GB` 原生运行 + Pi 4 / 3 / Zero 2 W 网关）

在 **树莓派 5（`8 GB` 或 `16 GB`，4 核 ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`）** 上直接原生运行 **Tarkh v2.0** `.tarkh`（`TARKH001`，0% 专家剪枝，完整词表，**零开关自动启用 `TARKH-MFlashKV-Edge v2`**）——**Qwen4-35B-A3B（256E 零剪枝）**在 **`128K` 上下文下达 `7.96 t/s` JSON 且仅占 `70.6 MiB` KV 内存（`0` swap）**（Tarkh Desktop 实测 `pp 21.6 t/s`、`10.58 t/s` 总结），**MiniCPM5-15B-A2.5B** 持续推理高达 **`17.84 tok/s`**（Tarkh Desktop **`9.32 t/s` 平稳持续**）；也可将任意老款树莓派（低至 `512 MB` 的 Pi Zero 2 W）变成支持 **`256K` 远程上下文** 与 **桌面端干净退出清理** 的 **7×24 小时局域网 AI 工作区与 OpenAI 网关**。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-CN/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 树莓派 5 与 Galaxy S24 Ultra 多上下文性能基准" />
</p>

---

## Tarkh v2.4.3 与 TarkhOS v0.2 更新 (树莓派 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos) 实测: `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` vs v0.1, `Throt=0x0`)**。Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**。
- **`MiniCPM5-15B-S` (`3.66 GiB`) 与 `Inkling-2-Mini-S` (`5.79 GiB`)**: TarkhOS v0.2 实测: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**。

---

## 1. 树莓派 5 `8 GB` 与 `16 GB` 选型指南

Tarkh v2.0 通过全自动 **Quanta 热专家内存池**根据系统真实可用内存自适应运行（无需任何额外命令行开关）：

| 开发板 | 推荐 Tarkh v2.0 `.tarkh` 旗舰 | 内存调度策略 | 核心亮点 |
|---|---|---|---|
| **树莓派 5（`8 GB`）** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB`）· **`Nanbeige4.3-3B-Tarkh-v2`**（`1.65 GiB`） | MiniCPM5 与 Nanbeige **100% 全内存常驻（`0` swap）**；加载 `Inkling-2-Mini`（`6.63 GiB`）或 `Qwen4-35B`（`8.79 GiB`）时自动启用 **Quanta 热专家内存池**（`RssAnon` 热池 + 零污染 `::pread()`），防止 OOM 抖动 | **`12.04–17.84 t/s`**（`MiniCPM5`）· Desktop **`9.32 t/s` 平稳** · **`16/16`** 工具调用（`Nanbeige`） |
| **树莓派 5（`16 GB`）** | **四大旗舰全系支持**：**`Qwen4-35B-A3B`**（`8.79 GiB` + `pread` PLE）、**`Inkling-2-Mini`**（`6.63 GiB`）、**`MiniCPM5-15B`**（`4.04 GiB`）、**`Nanbeige4.3-3B`**（`1.65 GiB`） | **100% 全内存常驻（`0` swap）** + NVMe/SD `.kvcache` 前缀缓存（**`34.9 ms` 极速恢复**，TTFT 提速 `49.2×`） | **`Qwen4-35B`**：`pp 21.6 t/s`、Desktop **`10.58 t/s`** 总结、**`128K` `4.87 t/s`**（`pp 20.9` 零衰减）、Prompt-Lookup **`19.93 t/s`**（`+87.5%`） |
| **Pi 4 / 3 / 2 / Zero 2 W** | 无头版 **`tarkh-desktop v2.0`**（`1.7 MiB` 纯 Rust musl 静态二进制）+ `tarkh-bridge` 连接 Tarkh 手机 | `< 6 MiB` 内存占用 | 完整 Web UI + 局域网 OpenAI 网关（`:4173` / `:8081`） |

---

## 2. 树莓派 5 实测基准（`Tarkh v2.0`，`Cortex-A76 2.4 GHz`，`4T DOTPROD`）

### A. Tarkh Desktop 实机流式输出与 `MFlashKV-Edge v2`（`128K`）
- **`Qwen4-35B-A3B-Tarkh-v2`**（`8.79 GiB*` + Lazy Vision `0 ms`/`0 MiB` 启动）：**`128K` 达 `7.96 t/s` JSON（`kv 70.6 MiB`，`0` swap）** · **`pp 21.6 t/s`** / **`10.58 t/s` 总结** · **`K=6 + EMNLP 2026 Eq. 4`**：**`24.00 t/s`** Q1 `pp`（`+48%`）/ **`7.19 t/s`** 纯 `B=1` 解码（**`GSM8K-50 = 94.0%`**、`26/26` `100% TC16 + Math10`）。
- **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB`）：**`9.32 t/s` 平稳持续**（完美适配 8 GB 与 16 GB 树莓派 5）。

### B. 透明基准协议 v2.0（`temp=0.0`，完整词表，大海捞针 `3/3`）

| 旗舰模型（`.tarkh`） | 纯 `B=1` 解码 / Prefill | 无损投机解码 | 长上下文与大海捞针 `3/3` | 原始报告 |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`**（`4.04 GiB`） | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** 持续（`EAGLE-3 Tree-5`） | **`4K`** @ **`17.84 t/s`**（`pp 31.9`，`3/3` PASS） | — |
| **`Qwen4-35B-A3B`**（`8.79 GiB*`） | **`6.48 t/s`**（`K=6+Eq.4` `7.19`）· `pp 24.2` | **`9.93 t/s`** 代码 / **`9.17 t/s`** JSON | **`128K`** @ **`7.96 t/s` JSON**（`kv 70.6 MiB`，`0` swap；**`pp 20.9` 全程平直**） | [MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`**（`6.63 GiB`） | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`**（`acc 72%`） | `216` tok @ `5.76 t/s`（`3/3` PASS） | — |
| **`Nanbeige4.3-3B`**（`1.65 GiB`） | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON | **`2,468`** tok @ `2.46 t/s`（`3/3` PASS） | [MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **代码编辑无损 Prompt-Lookup**：**`10.63 → 19.93 tok/s`（`+87.5%`，100% 比特精确）**。
- **持久化 `.kvcache` 恢复**：**`34.9 ms`**（TTFT 提速 `49.2×`，与 `MFlashKV-Edge v2` `0-ULP` 互通）。*（**Tarkh CLI** — **敬请期待 (TBA)**。）*

---

## 3. 树莓派 5 快速部署命令

```bash
# 1. 原生编译 quanta_core（Cortex-A76 DOTPROD）
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm

# 2. 启动 MiniCPM5-15B（适配 8 GB / 16 GB 树莓派 5）或 Qwen4-35B 服务
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-k8v4 --kv-binkv-q4 --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# 3. 启动 Tarkh Desktop v2.0（Web 工作区 + 局域网 OpenAI 网关）
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-zh-CN-live.png" width="90%" alt="Tarkh Desktop v2.0 运行于树莓派 5" />
</p>

若使用老款树莓派连接手机构建 USB-C / 蓝牙网关，运行：`./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd`。
