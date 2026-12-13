# 在 Raspberry Pi 上執行 Tarkh（Pi 5 原生 16 GB + Pi 4 / Pi 3 / Pi 2 / Zero 2 W 用戶端）

在 **16 GB Raspberry Pi 5** 上直接原生執行 **`Qwen4-35B-A3B`（`0%` 剪枝 `256E-Unpruned`）最高達 `15.20 tok/s`**，以及 **`Nanbeige4.3-3B Tarkh Boost`（`44L` 迴圈 + DFlash2）達 `6.61 tok/s`**——或者將任何型號的 Raspberry Pi（甚至僅 `512 MB` 記憶體的 Pi Zero 2 W）化身為 **24/7 無頭模式（Headless）區域網路 AI 工作區與 OpenAI 閘道器**，由你的 Tarkh 智慧型手機透過 **USB-C** 或 **傳統藍牙 SPP** 提供運算能力。

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB 即時串流 0% 剪枝 Qwen4-35B-A3B 達 14.41 tok/s（quanta_core v6.3）" />
  </a><br/>
  <sub><b>Raspberry Pi 5（16 GB）· 1.0× 即時 SSE 實錄</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + 原生 MTP 即時 HTTP SSE 串流達 <code>14.41 tok/s</code>（<code>0.32 s</code> TTFT，<code>77.5%</code> MTP 接受率，<code>15.20 tok/s</code> CLI 峰值，<code>0</code> swap，<code>2400 MHz</code>） · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">觀看 1.0× 遙測影片 MP4</a></sub>
</p>

---

## 支援的開發板與預編譯靜態執行檔（`v1.3.0`）

`tarkh-desktop v1.3.1` 採用純 Rust `std` 撰寫（零外部 crate 相依性），可編譯為 **100% 靜態 musl `<700 KB` 二進位執行檔（約 `6 MiB RSS`）**，內建即時 **`⚡ KV Cache %`** 遙測，且完全不受 glibc 版本限制：

| Raspberry Pi OS | 架構 | 預編譯執行檔 | 檔案大小 |
|---|---|---|---:|
| **64 位元**（Pi 5、Pi 4、Pi 3、Zero 2 W） | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32 位元**（Pi 2、Pi 3、Pi 4、Zero 2 W） | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **橋接程式（所有 Pi 機型適用）** | 純 Python 3 | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## 方案 A — 在 Raspberry Pi 5（16 GB）原生本機執行 `Qwen4-35B-A3B` 與 `Nanbeige4.3-3B`

在 **16 GB Raspberry Pi 5**（4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` @ `2.4 GHz`，`performance` 電源調控器）上直接編譯並執行原生 **`quanta_core`** 與 `tarkh-desktop v1.3.1`——**無須智慧型手機，也無須藍牙**：

```bash
# 1. 在 Pi 5 上編譯原生 ARMv8.2+DOTPROD quanta_core（v6.3 引擎）
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. 峰值極速首選：0% 剪枝 Qwen4-35B-A3B-256E + 原生 MTP（CLI 峰值 15.20 tok/s · v6.3）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. 或 Tier-1 0-ULP 無損 Qwen4-35B-A3B-256E（完整 K=8，最高 11.69 tok/s）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. 或啟動 Nanbeige4.3-3B Tarkh Boost（44 層迴圈，0% 剪枝，2.46 GiB）+ DFlash2（6.61 tok/s，0-ULP）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. 啟動 Tarkh Desktop v1.3.0 UI + 區域網路 OpenAI 閘道器（684 KB 靜態 musl 執行檔）
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

直接從 Hugging Face 下載 Pi 5 模型：
- **`Qwen4-35B-A3B`（`256E-Unpruned-v2` + `Dec-7 Q40All` MTP）**：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost`（`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`）**：[`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Raspberry Pi 5（16 GB，`2.4 GHz`，`0` 分頁錯誤，`throttled=0x0`）實測基準數據

#### 1. `Qwen4-35B-A3B`（`256E-Unpruned`，`0%` 剪枝）— 峰值對決與 `v6.3` Turbo 加速效益

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="0% 剪枝 Qwen4-35B-A3B 在 Raspberry Pi 5 從 quanta_core v4 到 v6.3 的速度提升" />
</p>

`v6.3` 建立在 `v5`（`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT、雙掃描 DeltaNet WY 提交、零記憶體融合 `HC=4` 混合）之上，新增涵蓋所有 344 個 `Q4_0` 稠密矩陣的**連續區塊交錯 ARMv8.2 DOTPROD 核心**、**敏感度加權 Flat-6 MoE 路由（`--moe-layer-k 6,6,6`）**、**三階段延遲 `lm_head`（`16K → 64K → 248K`）**以及**完整 HTTP 伺服器 MTP 提示詞 KV 同步與活躍執行緒池自旋**：

| 設定（Pi 5 16 GB 上的 `Qwen4-35B-A3B`） | 剪枝率 | Prefill | Decode (`tok/s`) | 推測解碼 / 接受率 | 記憶體（`majflt`） |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP（`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`）** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(CLI 峰值 · 較 `v4` `+95%`)* · **`14.41 tok/s`** *(即時 SSE)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2（`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`）** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(即時桌面版)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2（`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`）** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP`（`P3_JSON`，完整 `K=8`）** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(較 `v4` `+18.1%`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP`（4 組英文提示詞平均，完整 `K=8`）** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(較 `v4` `7.78` `+20.2%`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **原生視覺 `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, 27L ViT) | — | — | **`2.93 s`** *(自 `4.64 s` 縮短，`1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B`（`22×2=44L` 迴圈，`0%` 剪枝）— `v4.1` Mobile-GSQ-Q4_0 + DFlash2（`0-ULP` 無損）

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost 在 Raspberry Pi 5 的實測速度" />
</p>

| 模型 / 模式（Pi 5 16 GB 上的 `Nanbeige4.3-3B`） | Prompt Prefill | Decode (`tok/s`) | 驗證耗時 / 輪 | 記憶體（`majflt`） |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, 程式碼, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(暖機狀態, `acc=66.4%`, 較 `v1 B=1` **`3.46×`**)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` df2 啟動) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, 高難度散文, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(暖機 `acc=40.0%`, 較固定 `k=7` **`+66%`**)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (`v4.1` `B=1` 基準線, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(較 `v1` `+29.8%`)* | — | `2.46 GiB` (`0` majflt) |

---

## 方案 B — 單一指令安裝用戶端與區域網路閘道器（Pi 2 / 3 / 4 / 5 / Zero 2 W）

將任何 Raspberry Pi 變成由你的 Tarkh 智慧型手機透過 **USB-C**（若想讓 Pi 維持關閉藍牙狀態，強烈推薦此方式）或**傳統藍牙 SPP** 提供算力的**無頭模式區域網路 OpenAI 閘道器 + `tarkh-desktop` 工作區**：

```bash
# USB-C 隨插即用（只要插上手機即自動重新連線；無須藍牙）
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# 或傳統藍牙 SPP（僅限你有刻意啟用 BlueZ 的 Pi）
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

立即驗證安裝結果：

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### USB-C 有線模式（最低延遲與零無線開銷）

將你的 Android 手機插入任何 Raspberry Pi USB 連接埠（僅需在手機上啟用一次 **USB 偵錯**並接受 RSA 授權提示）：

```bash
# 透過內建零緩衝 SSE TCP 中繼，將手機算力開放給整個區域網路：
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# 啟動 Tarkh Desktop 介面 + 區域網路 OpenAI 閘道器：
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **工作區介面**：`http://raspberrypi.local:4173/`
- **OpenAI API**：`http://raspberrypi.local:8080/v1`（直連橋接）或 `http://raspberrypi.local:8081/v1`（閘道器）
- 相容於 **OpenCode、Claude Code、Cline、Home Assistant Extended OpenAI Conversation、curl** 及任何 OpenAI SDK。

### 從任意 Linux 電腦建置預編譯靜態 Pi 執行檔

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

僅需 `rustup`（`rustc` + 內附 `rust-lld`）——無須任何外部 C 交叉編譯工具鏈，即可產出適用於 `x86_64`（`700 KB`）、`aarch64`（`684 KB`）與 `armv7`（`659 KB`）的靜態 musl 執行檔。
