# Tarkh on Raspberry Pi (Pi 5 Native 16 GB + Pi 4 / Pi 3 / Pi 2 / Zero 2 W Client)

Run **`Qwen4-35B-A3B` (`0%` pruned `256E-Unpruned`) up to `15.20 tok/s`** and **`Nanbeige4.3-3B Tarkh Boost` (`44L` Looped + DFlash2) at `6.61 tok/s`** natively on a **16 GB Raspberry Pi 5** — OR turn any Raspberry Pi (down to a `512 MB` Pi Zero 2 W) into a **24/7 headless LAN AI workspace & OpenAI gateway** powered by your Tarkh smartphone over **USB-C** or **Bluetooth Classic SPP**.

<p align="center">
  <a href="screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · 1.0× Live SSE Capture</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + Native MTP streaming at <code>14.41 tok/s</code> live HTTP SSE (<code>0.32 s</code> TTFT, <code>77.5%</code> MTP accept, <code>15.20 tok/s</code> CLI peak, <code>0</code> swap, <code>2400 MHz</code>) · <a href="screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Watch 1.0× Telemetry MP4</a></sub>
</p>

---

## Supported Boards & Prebuilt Static Binaries (`v1.3.1`)

`tarkh-desktop v1.3.1` is written in pure Rust `std` (zero external crates) and compiles to a **100% static musl `<700 KB` binary (`~6 MiB RSS`)** with live **`⚡ KV Cache %`** telemetry and zero glibc version coupling:

| Raspberry Pi OS | Architecture | Prebuilt Binary | Size |
|---|---|---|---:|
| **64-bit** (Pi 5, Pi 4, Pi 3, Zero 2 W) | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32-bit** (Pi 2, Pi 3, Pi 4, Zero 2 W) | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **Bridge (All Pis)** | Pure Python 3 | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## Option A — Native `Qwen4-35B-A3B` & `Nanbeige4.3-3B` Local Inference on Raspberry Pi 5 (16 GB)

On a **16 GB Raspberry Pi 5** (4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` @ `2.4 GHz`, `performance` governor), compile and run **`quanta_core`** natively on the Pi alongside `tarkh-desktop v1.3.1` — **no smartphone and no Bluetooth required**:

```bash
# 1. Compile native ARMv8.2+DOTPROD quanta_core (v6.3 engine) on Pi 5
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. Peak Speed Champion: 0%-pruned Qwen4-35B-A3B-256E + Native MTP (15.20 tok/s CLI Peak · v6.3)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. Or Tier-1 0-ULP Lossless Qwen4-35B-A3B-256E (full K=8, up to 11.69 tok/s)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. Or launch Nanbeige4.3-3B Tarkh Boost (Looped 44L, 0% pruned, 2.46 GiB) + DFlash2 (6.61 tok/s, 0-ULP)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Launch Tarkh Desktop v1.3.0 UI + LAN OpenAI Gateway (684 KB static musl binary)
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Download the Pi 5 models directly from Hugging Face:
- **`Qwen4-35B-A3B` (`256E-Unpruned-v2` + `Dec-7 Q40All` MTP)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost` (`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Verified Measured Benchmarks on Raspberry Pi 5 (16 GB, `2.4 GHz`, `0` page faults, `throttled=0x0`)

#### 1. `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` Pruned) — Peak Shootout & `v6.3` Turbo Gains

<p align="center">
  <img src="../reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speed on Raspberry Pi 5" />
</p>

`v6.3` builds on `v5` (`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT, 2-sweep DeltaNet WY commit, fused zero-RAM `HC=4` mix) with **contiguous block-interleaved ARMv8.2 DOTPROD kernels** across all 344 dense `Q4_0` matrices, **sensitivity-weighted Flat-6 MoE routing (`--moe-layer-k 6,6,6`)**, **3-stage lazy `lm_head` (`16K → 64K → 248K`)**, and **full HTTP server MTP prompt KV-sync + active thread-pool spinning**:

| Configuration (`Qwen4-35B-A3B` on Pi 5 16 GB) | Pruning | Prefill | Decode (`tok/s`) | Spec / Acceptance | RAM (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP (`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`)** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(CLI Peak · `+95%` vs `v4`)* · **`14.41 tok/s`** *(Live SSE)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(Live Desktop)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (`P3_JSON`, full `K=8`)** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`+18.1%` vs `v4`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (4-Prompt English Mean, full `K=8`)** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`+20.2%` vs `v4` `7.78`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **Native Vision `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, 27L ViT) | — | — | **`2.93 s`** *(down from `4.64 s`, `1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B` (Looped `22×2=44L`, `0%` Pruned) — `v4.1` Mobile-GSQ-Q4_0 + DFlash2 (`0-ULP` Lossless)

<p align="center">
  <img src="../reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Measured Speed on Raspberry Pi 5" />
</p>

| Model / Mode (`Nanbeige4.3-3B` on Pi 5 16 GB) | Prompt Prefill | Decode (`tok/s`) | Verify / rd | RAM (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Code, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(warm, `acc=66.4%`, **`3.46×`** vs `v1 B=1`)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` df2 boot) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Hard Prose, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(warm `acc=40.0%`, **`+66%`** vs fixed `k=7`)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (`v4.1` `B=1` baseline, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`+29.8%` vs `v1`)* | — | `2.46 GiB` (`0` majflt) |

---

## Option B — 1-Command Client & LAN Gateway Install (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Turn any Raspberry Pi into a **headless LAN OpenAI Gateway + `tarkh-desktop` workspace** powered by your Tarkh smartphone over **USB-C** (recommended when keeping Bluetooth disabled on the Pi) or **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (auto-reconnects whenever phone is plugged in; no Bluetooth required)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Or Bluetooth Classic SPP (only on Pis where you intentionally enable BlueZ)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

Verify installation immediately:

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### USB-C Cable Mode (Fastest Latency & Zero Wireless Overhead)

Plug your Android phone into any Raspberry Pi USB port (enable **USB Debugging** once on the phone and accept the RSA prompt):

```bash
# Expose phone compute to your whole LAN via built-in zero-buffering SSE TCP relay:
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Launch Tarkh Desktop UI + LAN OpenAI Gateway:
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **Workspace UI**: `http://raspberrypi.local:4173/`
- **OpenAI API**: `http://raspberrypi.local:8080/v1` (direct bridge) or `http://raspberrypi.local:8081/v1` (gateway)
- Compatible with **OpenCode, Claude Code, Cline, Home Assistant Extended OpenAI Conversation, curl**, and any OpenAI SDK.

### Building Prebuilt Static Pi Binaries from Any Linux PC

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

Requires only `rustup` (`rustc` + bundled `rust-lld`) — produces static musl binaries for `x86_64` (`700 KB`), `aarch64` (`684 KB`), and `armv7` (`659 KB`) with zero external C cross-toolchains.
