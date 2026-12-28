# Tarkh v2.4.3 於 Raspberry Pi 5（`8 GB` & `16 GB` 原生執行 + Pi 4 / 3 / Zero 2 W 閘道器）

在 **Raspberry Pi 5（`8 GB` 或 `16 GB`，4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`）** 上原生本機運作 **Tarkh v2.0** `.tarkh`（`TARKH001`，`0%` 專家剪枝、精確完整詞表、**零開關全自動 `TARKH-MFlashKV-Edge v2`**）——**Qwen4-35B-A3B（256E 零剪枝）** 於 **`128K` 上下文僅用 `70.6 MiB` KV RAM（`0` swap）即達 `7.96 t/s` JSON**，實機 Desktop 同步展現 **`pp 21.6 t/s`、`10.58 t/s` 摘要**，而 **MiniCPM5-15B-A2.5B** 持續達 **`17.84 tok/s`**（實機 Desktop **`9.32 t/s` 平穩輸出**）——或將任何舊款 Raspberry Pi（低至 `512 MB` 的 Pi Zero 2 W）化為由 Tarkh 手機透過 **USB-C** 或 **藍牙** 驅動的 **24/7 無頭區網 AI 工作區與 OpenAI 閘道器**（支援 **`256K` 遠端上下文** 與 **桌面端乾淨退出清理**）。

<p align="center">
  <img src="../../../reports/v2/i18n/zh-TW/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Raspberry Pi 5 與 Galaxy S24 Ultra 多上下文速度基準" />
</p>

---

## Tarkh v2.4.3 與 TarkhOS v0.2 更新 (Raspberry Pi 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos) 實測: `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` vs v0.1, `Throt=0x0`)**。Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**。
- **`MiniCPM5-15B-S` (`3.66 GiB`) 與 `Inkling-2-Mini-S` (`5.79 GiB`)**: TarkhOS v0.2 實測: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**。

---

## 1. Raspberry Pi 5 `8 GB` vs `16 GB` 相容性指南

Tarkh v2.0 透過 **Quanta 熱專家記憶體池** 與 **`TARKH-MFlashKV-Edge v2`**（`Block-16 BinKV-Q4` + `4 KiB` 對齊無連結溢寫 + **Lazy Geometric KV**，`0-ULP` 位元精確）依開發板真實 `MemAvailable` 自動調適——**零 CLI 參數需求**：

| 開發板 | 推薦 Tarkh v2.0 `.tarkh` 旗艦 | 記憶體行為 | 亮點 |
|---|---|---|---|
| **Raspberry Pi 5（`8 GB`）** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB`）· **`Nanbeige4.3-3B-Tarkh-v2`**（`1.65 GiB`） | MiniCPM5 與 Nanbeige **100% 全記憶體常駐**（`0` swap）；全自動 **Quanta 熱專家記憶體池** + **`TARKH-MFlashKV-Edge v2`**（KV RAM 省 `-84%` 至 `-90.3%`）亦可安全執行 `Inkling-2-Mini`（`6.63 GiB`）與 `Qwen4-35B`（`8.79 GiB`）而不發生 OOM 抖動 | **`12.04–17.84 t/s`**（`MiniCPM5`）· **`9.32 t/s`** 平穩實機 Desktop · **`16/16`** 工具呼叫（`Nanbeige`） |
| **Raspberry Pi 5（`16 GB`）** | **四大凍結旗艦全支援**：**`Qwen4-35B-A3B`**（`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`）、**`Inkling-2-Mini`**（`6.63 GiB`）、**`MiniCPM5-15B`**（`4.04 GiB`）、**`Nanbeige4.3-3B`**（`1.65 GiB`） | **100% 全記憶體常駐**（`0` swap，自動旁路 Quanta Pool）+ 全自動 **`TARKH-MFlashKV-Edge v2`** + NVMe/SD `.kvcache` 前綴快取（**`34.9 ms` 還原**，TTFT 加速 `49.2×`） | **`Qwen4-35B`**：**`7.96 t/s` JSON @ `128K`（`kv 70.6 MiB`，`0` swap）** · `pp 21.6 t/s`、**`10.58 t/s`** 實機摘要 · `pp 20.9` 平直達 `128K` · Prompt-Lookup **`19.93 t/s`**（`+87.5%`） |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | 無頭版 **`tarkh-desktop v2.0`** + `tarkh-bridge` 經 USB-C / 藍牙連接 Tarkh 手機 | `< 6 MiB` RSS（`1.7 MiB` 靜態 musl Rust 執行檔）· 桌面端乾淨退出清理 | 完整 Web UI + `256K` 遠端上下文 + 由手機驅動的區網 OpenAI 閘道器（`:4173` / `:8081`） |

---

## 2. 已驗證 Raspberry Pi 5 基準測試（`Tarkh v2.0`，`Cortex-A76 2.4 GHz`，`4T DOTPROD`）

### A. 實機 Tarkh Desktop 串流與 `MFlashKV-Edge v2`（`128K`）

| 模型（`0%` 剪枝 `.tarkh`） | 已驗證實機與 `MFlashKV-Edge v2` 吞吐量 | 備註 |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`**（`8.79 GiB*`） | **`128K` `MFlashKV-Edge v2`：`7.96 t/s` JSON（`kv 70.6 MiB`，`0` swap）** · 實機 Desktop **`pp 21.6 t/s`** / **`10.58 t/s`** 摘要 | 0% 剪枝 256E · `0-ULP` 一致 · Vault-7 `pread` 降 `95.6×` · Lazy Vision 啟動 `0 ms`/`0 MiB` |
| **`Qwen4-35B-A3B-Tarkh-v2`**（`K=6 + EMNLP 2026 Eq. 4`） | **`24.00 t/s`** Q1 `pp`（`+48%`）· **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** 純 `B=1` 解碼 | 驗證 **`GSM8K-50 = 94.0%`** 與 **`26/26（100% TC16 + Math10）`**（對比樸素版 `25/26`） |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB`） | **`9.32 t/s` 平穩持續** | 流暢實機 Desktop UI 串流（完美適配 **8 GB** 與 **16 GB** Pi 5！） |

### B. 透明基準協定 v2.0 套件（`temp=0.0`，精確完整詞表，`3/3` 大海撈針）

| 旗艦模型（`.tarkh`，`0%` 剪枝） | 純 `B=1` 解碼 / 預填充 | 無損推測峰值 / 持續 | 多上下文擴展（`3/3` 大海撈針） | 報告 |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`**（`4.04 GiB`） | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** 持續（`EAGLE-3 Tree-5`，`0 majflt`） | **`4K` tok** @ **`17.84 t/s`**（`pp 31.9`，`3/3` PASS） | — |
| **`Qwen4-35B-A3B`**（`8.79 GiB*`） | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** 程式碼 / **`9.17 t/s`** JSON（`DF2` / `E3`） | **`128K` tok** @ **`7.96 t/s` JSON**（`kv 70.6 MiB`，`0` swap；MFlashKV 前 `4.87 t/s`；**`pp 20.9` 100% 平直**） | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`**（`6.63 GiB`） | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`**（`acc 72%`，`0 majflt`） | `216` tok @ `5.76 t/s`（`3/3` PASS） | — |
| **`Nanbeige4.3-3B`**（`1.65 GiB`） | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON（`0 majflt`） | **`2,468` tok** @ `2.46 t/s`（`3/3` PASS） | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **無損 Prompt-Lookup 字尾比對（程式碼編輯與重構）**：於 Raspberry Pi 5 達 **`10.63 → 19.93 tok/s`（`+87.5%`，`100%` 位元精確）**！
- **持久化 `.kvcache` 前綴還原（`TKVC0001`）**：自 NVMe/SD 於 **`34.9 ms`** 還原多輪上下文（**TTFT 加速 `49.2×`**），並與 `TARKH-MFlashKV-Edge v2` 達成已驗證之 `0-ULP` 互通。
- **原生 Qwen4 Lazy Vision（`mmproj-Qwen4-35B-A3B-Q8_0.gguf`，`0.57 GiB`，27L ViT）**：傳送首張圖片前保持 **`0 ms` / `0 MiB` 啟動與閒置**（於 Pi 5 編碼 `256×256` 影像僅 `2.93 s`）。

---

## 3. 方案 A — 於 Raspberry Pi 5（`8 GB` & `16 GB`）原生本機推論

### 步驟 1 — 原生編譯 `quanta_core`（`Cortex-A76 DOTPROD`）
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*（提示：執行 `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` 切換 CPU 效能調控器，並建議安裝官方 Raspberry Pi Active Cooler。）*

### 步驟 2 — 從 Hugging Face 下載 Tarkh v2.0 `.tarkh` 旗艦模型
- **Qwen4-35B-A3B**（`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + 選用 `586 MiB` `mmproj`）：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B**（`4.04 GiB` + `29 MiB` `EAGLE-3`，**8 GB & 16 GB** Pi 5 首選）：[`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini**（`6.63 GiB` + `210 MiB` `DFLASH-2`）：[`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B**（`1.65 GiB` + `264 MiB` `DFLASH-2`，`16/16` 工具呼叫）：[`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### 步驟 3 — 啟動 `quanta_core --serve` + `tarkh-desktop v2.0`
*（`TARKH-MFlashKV-Edge v2` 與 Quanta 熱專家記憶體池會 **100% 自動啟用**——無需任何 KV 溢寫旗標！互動式 **Tarkh CLI** 為 **敬請期待 (TBA)**，將於後續版本推出——於 v2.0 請搭配 `quanta_core --serve` 與 `tarkh-desktop` 或任意 OpenAI 用戶端使用。）*
```bash
# 範例 1：MiniCPM5-15B-A2.5B（於 Pi 5 8 GB 與 16 GB 皆可 100% 全記憶體常駐）
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# 範例 2：Qwen4-35B-A3B（Pi 5 16 GB 全記憶體常駐，或 Pi 5 8 GB 自動啟用 Quanta Pool + MFlashKV-Edge v2）
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# 啟動 Tarkh Desktop v2.0（1.7 MiB 純 Rust UI + 一鍵套組 + 網路搜尋 V2 + 區網 OpenAI 閘道器）：
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-zh-TW-live.png" width="90%" alt="Tarkh Desktop v2.0 於 Raspberry Pi 5 執行畫面" />
</p>

- **工作區 UI**：`http://raspberrypi.local:4173/`（區網綁定時由自動產生之 `--server-token` 保護）
- **OpenAI 閘道器**：`http://raspberrypi.local:8081/v1` — 相容 **OpenCode、Claude Code、Cline / Roo、Home Assistant** 及任何 OpenAI SDK。

---

## 4. 方案 B — 單指令無頭用戶端與區網閘道器（Pi 2 / 3 / 4 / 5 / Zero 2 W）

將任意 Raspberry Pi 打造為由 Tarkh 手機經 **USB-C**（推薦）或 **藍牙傳統 SPP** 驅動的 **24/7 區網 AI 閘道器與 `tarkh-desktop` 工作區**：

```bash
# USB-C 隨插即用（手機插入時自動重連；無需藍牙）
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# 或藍牙傳統 SPP（已啟用 BlueZ 時）
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# 驗證安裝狀態
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### 從任意 Linux PC 交叉編譯靜態 Raspberry Pi 執行檔
```bash
./bin/build-desktop-release.sh dist/desktop-v2.0
```
僅需 `rustup`（`rustc` + 內建 `rust-lld`）即可產出純 Rust 靜態 musl 執行檔（`~1.7 MiB`，零外部 crate），支援 `x86_64`、`aarch64`（Pi 5/4/3 64-bit）與 `armv7`（Pi 2/3/Zero 2 W 32-bit）。

---

## 5. 分享你的 Raspberry Pi 基準測試

協助我們針對不同 Pi 5 散熱配置、NVMe HAT 與 8 GB / 16 GB 主板校準 Tarkh v2.0 自動設定檔：
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
將輸出的匿名化 JSON 提交至 [硬體基準回報表單](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)。
