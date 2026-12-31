# Tarkh v2.5 on Raspberry Pi 5 (`8 GB` & `16 GB` Native + TarkhOS v0.2.5 + Pi 4 / 3 / Zero 2 W Gateway)

Run **Tarkh v2.5 (R2b)** native `.tarkh` (`TARKH001`, `0%` expert pruning, exact full vocabulary, **zero-opt-in automatic `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` + Official `DSpark-Q4` & `Q8_0-Pad32` Vision**) locally on a **Raspberry Pi 5 (`8 GB` or `16 GB`, 4x ARM Cortex-A76 `DOTPROD`)**, either on **Stock Raspberry Pi OS (`2.40 GHz`)** or inside our bare-metal anti-brick multiboot OS [**`TarkhOS v0.2.5 Terminal Edition`**](https://github.com/RubenTorney/tarkhos) (`FixedScreen`, `[U]` live `.steer` toggle, `[C]` QR/JSON toggle, `Smart OC v2` `3.00 GHz / core 1000 MHz`, `0` swap, `throttled=0x0`):
- **`MiniCPM-o 5.5` (`7.59 GiB` `v2-S`, Zero PLE Shard, `k=6` Zero-Loss Flagship + `Q8_0-Pad32` + `DSpark-Q4 k=3`)**: **`9.3 tok/s`** (`+39%`) live multimodal decode, **`465 ms`** (`4.3x`) Barge-In pivot, **`521 ms`** (`5.3x`) Voice TTFT, **`2.05x`** faster 27-layer HD Vision via 4Q-Tiled INT8+FP16 Flash-ViT MHA + `B=128` cache tiling (`10,452 -> 5,107 ms` high, `5,375 -> 3,553 ms` medium, `cos = 0.9986-0.9988`), **`1,847 ms`** (`2.0x`) HD-OCR TTFT (`70.5 C`, `0.0 MiB` swap), plus **`28.94 tok/s` (`pk 35.18`) @ `0.5K` -> `23.36 tok/s` @ `128K`** (`100.0%` `MFlashKV-Edge` hit rate) on `codeedit`!
- **`Qwen4-35B-A3B` (`7.96 GiB` `v2.1-M`, 256E Unpruned)**: **`31.92 tok/s` (`pk 34.36`) @ `0.5K`**, **`27.10 tok/s` @ `32K`**, **`22.61 tok/s` @ `128K`**, **`19.46 tok/s` (`pk 23.04`) @ `256K`** Code-Edit (JSON API `256K` **`10.53 tok/s`**) on **TarkhOS**, and **`25.31 -> 21.24 tok/s` @ `128K`** (`pp 31.21`, **`-28.3%` KV RAM**) on **Stock RPi OS `2.40 GHz`**.
- **`MiniCPM5-15B-A2.5B` (`3.66 GiB` `v2.1-S`)**: **`29.09-32.58 tok/s` (`pk 35.79`, `pp 60.01`) @ `0.5K`**, **`47.31 pp / 9.92 tg`** (`3/3` needles, SHA exact) @ `4.6K`, **`13.47 tok/s` @ `16K`**, **`12.94 tok/s` @ `32K`** on **TarkhOS** (with exact FP16 / `MFlashKV-Q8` KV protection in v2.5), fitting 100% resident in RAM on both **Pi 5 8 GB and 16 GB**!
- **`Inkling-2-Mini` (`5.79 GiB` `v2.1-S`, Exact 3-Pass Default)**: **`27.84 pp / 12.21 tg` (`pk 16.89`) @ `0.5K`**, **`18.94 pp` (`3/3` needles) @ `4.6K`**, and **`10.03 tok/s` @ `16K`** on **TarkhOS**.
- Or turn any older Raspberry Pi (down to a `512 MB` Pi Zero 2 W) into a **24/7 headless LAN AI workspace & OpenAI gateway** (`256K` remote context) powered by your Tarkh smartphone over **USB-C** or **Bluetooth**.

<p align="center">
  <img src="assets/screenshots/tarkhos-v25-console.png" width="96%" alt="TarkhOS v0.2.5 FixedScreen Terminal Edition on Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_live_duplex_r2b.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 R2b Raspberry Pi 5, Desktop and S24 Ultra Live Benchmarks" />
</p>

<p align="center">
  <img src="../reports/v2/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh Raspberry Pi 5 and Galaxy S24 Ultra Multi-Context Speed Benchmarks" />
</p>

---

## 1. Raspberry Pi 5 `8 GB` vs `16 GB` Compatibility Guide

Tarkh v2.5 adapts automatically to your board's real `MemAvailable` and thermal daemon via **Quanta Hot-Expert RAM Pool**, **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**, and **SBC `PowerGovernor`** (auto-detecting TarkhOS `tarkhos-thermd` in `mode=8` so engine thermal pacing never conflicts with `Smart OC v2`):

| Board | Recommended Tarkh v2.5 `.tarkh` Champions | Memory Behavior | Highlights |
|---|---|---|---|
| **Raspberry Pi 5 (`8 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) · **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`) | **100% full-RAM resident** (`0` swap) for MiniCPM5 & Inkling-2-S; automatic **Quanta Hot-Expert RAM Pool** + **`MFlashKV v3.2`** prevent OOM thrashing | **`MiniCPM5`**: up to **`30.2-32.6 tok/s`** (`0.5K`), **`12.9-13.5 tok/s`** (`16K-32K`), `3/3` needles SHA exact |
| **Raspberry Pi 5 (`16 GB`)** | **All 4 Edge MoE Champions**: **`MiniCPM-o 5.5`** (`7.59 GiB` `v2-S` zero PLE + `DSpark-Q4` + `Q8_0-Pad32` Vision), **`Qwen4-35B-A3B`** (`7.96 GiB` `v2.1-M` / `11.33 GiB` `v2.1-L` + PLE), **`MiniCPM5-15B`**, **`Inkling-2-Mini`** | **100% full-RAM resident** (`0` swap) + automatic **`K4V4 + AdapBinKV + MFlashKV v3.2`** + NVMe `.kvcache` prefix caching (**`34.9 ms` restore**) | **`MiniCPM-o 5.5`**: **`28.9 -> 23.4 t/s @ 128K`**, **`9.3 t/s` live R2b**, **`465 ms` Barge-In** · **`Qwen4-35B`**: **`31.9 -> 19.5 t/s @ 256K`** |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | Headless **`tarkh-desktop v2.5`** + `tarkh-bridge` client connected to your Tarkh Phone via USB-C / Bluetooth | `< 6 MiB` RSS (`1.7-2.2 MiB` static musl Rust binary) · clean Desktop teardown | Full Web UI + `256K` remote context + LAN OpenAI gateway (`:4173` / `:8081`) powered by your phone |

---

## 2. Verified Raspberry Pi 5 `16 GB` Benchmarks (`Tarkh v2.4.3` Final: Stock RPi OS `2.40 GHz` vs `TarkhOS v0.2` `Smart OC v2`)

All runs execute the identical final `quanta_core v2.4.3` binary (`--temp 0` greedy deterministic, `QUANTA_PRELOAD=1`, `QUANTA_PROMPT_LOOKUP=1`, `QUANTA_SBC_ADAPT_THREADS=1`, RAM-aware `MFlashKV-Edge v3.2` auto-sizing up to `512 MiB` lazy RAM on 16 GB hosts), verifying **`3/3` exact needles on `4.6K` recall** and **`0.0 MiB` SSD writes** through `64K` (`Qwen4`), `32K` (`MiniCPM5`), and `16K` (`Inkling-2`):

### A. `Qwen4-35B-A3B` (`7.96 GiB` `v2.1-M` + `DFlash-2 v2.5` + `K4V4 + AdapBinKV + RAM-Aware MFlashKV v3.2`)

| Context Tier | Stock RPi OS `2.40 GHz` CE (`pp \| tg` · pk) | **`TarkhOS v0.2` CE (`pp \| tg` · pk)** | Stock vs **`TarkhOS v0.2`** JSON API (`tg` · pk) | SSD Writes (`v2.4.3` vs `v2.4.1`) & Quality |
|---|---:|---:|---:|---|
| **`0.5K`** (`50.6 MiB` KV, `-28.3%`) | **`32.32 \| 26.86`** (`pk 28.96`, `+6.8%` vs `v2.4.1`) | **`38.72 \| 28.58`** (cold **`40.76 \| 31.92`**, `pk 34.36`) | `13.70` vs **`13.66`** (`pk 22.71`) | **`0.0 MiB`** · `maj=0` · SHA exact |
| **`4.6K` 3-Needle** (`50.6 MiB`) | `31.30 \| 12.85` (`pk 20.75`, **`3/3`**) | **`34.12 \| 12.93`** (`pk 19.99`, **`3/3`**) | *(4.6K 3-Needle Recall)* | **`0.0 MiB`** · **`3/3` exact** · SHA exact |
| **`16K`** (`hot 121.9/511.3M`) | **`32.47 \| 24.91`** (`pk 28.81`) | **`34.91 \| 25.57`** (`pk 29.44`) | *(Code-Edit tier)* | **`0.0 MiB`** (`evicts=0`, `dir=none`) · SHA exact |
| **`32K`** (`hot 241.9/511.3M`) | **`28.02 \| 24.38`** (`pk 27.55`, `+9.1%` vs `v2.2`) | **`33.76 \| 24.90`** (`pk 28.29`) | *(Code-Edit tier)* | **`0.0 MiB`** (`evicts=0`, `dir=none`) · SHA exact |
| **`64K`** (`hot 481.9/511.3M`) | **`31.69 \| 23.05`** (`pk 26.22`) | **`30.56 \| 23.30`** (`pk 26.91`) | `8.59` vs **`11.81`** (`pk 20.60`, **`+37.5%`**) | **`0.0 MiB`** vs **`560.8 MiB` (`v2.4.1`, `-100%` SSD wear!)** |
| **`128K`** (`hot 511.3/511.3M`) | **`29.21 \| 21.30`** (`pk 24.76`) | **`32.85 \| 22.01`** (`pk 25.41`) | `10.80` vs `8.99` (`pk 18.98`) | **`431.8 MiB`** (`-51%` vs fixed-512, `-63%` vs `v2.4.1`) |
| **`256K`** (`hot 511.8/511.8M`) | **`24.46 \| 18.07`** (`pk 21.28`) | **`29.82 \| 18.86`** (`pk 22.75`) | `8.03` vs **`10.49`** (`pk 17.43`, **`+30.6%`**) | **`1369.3 MiB`** (`-25%` vs fixed-512) · `0M` swap · SHA exact |

### B. `MiniCPM5-15B-A2.5B` (`3.66 GiB` `v2.1-S`) & `Inkling-2-Mini` (`5.79 GiB` `v2.1-S`) on Pi 5

| Model & Benchmark | Stock RPi OS `2.40 GHz` (`pp \| tg` · pk) | **`TarkhOS v0.2` (`pp \| tg` · pk)** | SSD Writes & Quality Gate |
|---|---:|---:|---|
| **`MiniCPM5` `0.5K`** (`K4V4+Adap` default) | **`52.78 \| 27.29`** (`pk 30.11`, `+4.0% pp` vs `v2.4.1`) | **`58.87 \| 28.72`** (`pk 31.28`, `+11.5% pp`) | **`0.0 MiB`** · **`71.8 MiB` KV (`-28.1%`)** · SHA exact |
| **`MiniCPM5` `0.5K` + `CoPrune-12`** *(opt-in)* | **`53.59 \| 30.83`** (`pk 33.38`, `+13.0% tg`) | **`58.15 \| 31.74`** (`pk 33.78`) | **`0.0 MiB`** · **SHA exact** · `sleep=0.0ms` |
| **`MiniCPM5` `4.6K` 3-Needle** (`K4V4+Adap`) | `42.77 \| 9.47` (`pk 18.64`, **`3/3`**) | **`46.28 \| 9.47`** (`pk 18.19`, **`3/3`**) | **`0.0 MiB`** · **`3/3` needles** · SHA exact |
| **`MiniCPM5` `16K` / `32K`** (`hot 506.4 MiB`) | `41.57 \| 12.56` / `35.69 \| 11.96` (`pk 19.18`) | **`44.14 \| 13.18`** / **`39.75 \| 12.54`** (`pk 19.59`) | **`0.0 MiB` SSD** (`evicts=0` through `32K`!) · SHA exact |
| **`MiniCPM5` `64K`** (`hot 506.4 MiB`) | `35.42 \| 10.10` (`pk 14.54`) | **`36.94 \| 10.55`** (`pk 15.61`) | **`379.1 MiB`** (`-51%` vs fixed-512 `769.8M`) · SHA exact |
| **`Inkling-2-Mini` `0.5K`** (Exact 3-pass) | `23.73 \| 9.17` (`pk 15.21`, `+5.2% pp` vs `v2.4.1`) | **`26.20 \| 11.81`** (`pk 16.02`, `+28.8% tg`) | **`0.0 MiB`** · `112.0 MiB` KV · SHA exact |
| **`Inkling-2-Mini` `4.6K` 3-Needle** (Exact 3-pass) | `18.61 \| 4.99` (`pk 12.93`, **`3/3`**) | `18.54 \| 4.91` (`pk 12.46`, **`3/3`**) | **`0.0 MiB`** · **`3/3` needles** (lossless 3-pass default) |
| **`Inkling-2-Mini` `16K` / `32K`** (`hot 504.4 MiB`) | `19.37 \| 9.49` / `18.64 \| 8.67` (`pk 12.55`) | **`19.96 \| 9.60`** / **`19.96 \| 9.23`** (`pk 12.84`) | **`16K`: `0.0 MiB` SSD** · **`32K`: `66.1 MiB` (`-85.8%` SSD!)** |

- **Lossless Prompt-Lookup Suffix Matcher (Code Edits & Refactoring)**: Automatic on all 3 MoEs (`100%` bit-exact).
- **Persistent `.kvcache` Prefix Restore (`TKVC0001`)**: Restores multi-turn context from NVMe/SD in **`34.9 ms`** (`49.2x` faster TTFT), with verified `0-ULP` interop with `MFlashKV-Edge v3.2`.
- **Native Qwen4 Lazy Vision (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB`, 27L ViT)**: **`0 ms` / `0 MiB` boot & idle** until the first image is sent (`2.93 s` `256x256` encode on Pi 5).

---

## 3. Option A: Native Local Inference on Raspberry Pi 5 (`8 GB` & `16 GB`)

### Step 1: Compile `quanta_core` Natively (`Cortex-A76 DOTPROD`)
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*(Tip: set the CPU governor to `performance` with `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` and use the official Raspberry Pi Active Cooler.)*

### Step 2: Download Tarkh v2.5 `.tarkh` Champions from Hugging Face
- **MiniCPM-o 5.5 (NEW v2.5 Flagship, Zero PLE Shard)** (`7.59 GiB` `v2-S` + `269.6 MiB` `DSpark-Q4` + `568.3 MiB` `Q8_0-Pad32` Vision): [`RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM-o-5_5-Tarkh-Mobile-v2) · [Abliterated](https://huggingface.co/RTorney/MiniCPM-o-5_5-Abliterated-Tarkh-Mobile-v2)
- **Qwen4-35B-A3B** (`7.96 GiB` `v2.1-M` + `5.07 GiB` `qwen4_ple.tarkh` + `DFLASH-2` + optional `mmproj`): [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B** (`3.66 GiB` `v2.1-S` + `DSpark-Q4` / `EAGLE-3`, best for **8 GB & 16 GB** Pi 5): [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini** (`5.79 GiB` `v2.1-S` + `DFLASH-2`): [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)

### Step 3: Launch `quanta_core --serve` + `tarkh-desktop v2.5`
*(`TARKH-MFlashKV-Edge v3.2`, `DSpark-Q4`, `Q8_0-Pad32` Vision, and the Quanta Hot-Expert RAM Pool activate **100% automatically**!)*
```bash
# Example 1: MiniCPM-o 5.5 v2-S (16 GB Pi 5 full-RAM, Live Vision + 1-Pass Full-Duplex + 128K)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM-o-5_5-Tarkh-v2-S.tarkh \
  --moe-layer-k 6,6,6 \
  --dspark MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk --dspark-q4 --dspark-k 3 --dspark-pmin 0.55 \
  --mmproj MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf \
  --kv-k4v4 --kv-binkv-adaptive \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Example 2: MiniCPM5-15B-A2.5B (fits both Pi 5 8 GB and 16 GB 100% in RAM, exact FP16 KV)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.1-S.tarkh \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 65536

# Launch Tarkh Desktop v2.5 (pure Rust UI + 1-Click Bundles + Web Search V2 + LAN OpenAI Gateway):
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="assets/screenshots/desktop-v25-live.png" width="90%" alt="Tarkh Desktop v2.5 running on Raspberry Pi 5" />
</p>

- **Workspace UI**: `http://raspberrypi.local:4173/` (protected by auto-generated `--server-token` on LAN binds)
- **OpenAI Gateway**: `http://raspberrypi.local:8081/v1`, compatible with **OpenCode, Claude Code, Cline / Roo, Home Assistant**, and any OpenAI SDK.

---

## 4. Option B: 1-Command Headless Client & LAN Gateway (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Turn any Raspberry Pi into a **24/7 LAN AI gateway & `tarkh-desktop` workspace** powered by your Tarkh smartphone over **USB-C** (recommended) or **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (auto-reconnects whenever phone is plugged in; no Bluetooth required)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Or Bluetooth Classic SPP (when BlueZ is enabled)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# Verify installation
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Cross-Building Static Raspberry Pi Binaries from Any Linux PC
```bash
./bin/build-desktop-release.sh dist/desktop-v2.5.0
```
Requires only `rustup` (`rustc` + bundled `rust-lld`) : produces pure-Rust static musl binaries (`~1.7 MiB`, zero crates) for `x86_64`, `aarch64` (Pi 5/4/3 64-bit), and `armv7` (Pi 2/3/Zero 2 W 32-bit).

---

## 5. Share Your Raspberry Pi Benchmark

Help calibrate Tarkh v2.0 automatic profiles across Pi 5 cooling setups, NVMe HATs, and 8 GB / 16 GB boards:
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
Submit the printed anonymized JSON via [Hardware Benchmark Report](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).
