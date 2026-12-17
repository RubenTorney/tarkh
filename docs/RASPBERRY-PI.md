# Tarkh v2.0 on Raspberry Pi 5 (`8 GB` & `16 GB` Native + Pi 4 / 3 / Zero 2 W Gateway)

Run **Tarkh v2.0** native `.tarkh` (`TARKH001`, `0%` expert pruning, exact full vocabulary, **zero-opt-in automatic `TARKH-MFlashKV-Edge v2`**) locally on a **Raspberry Pi 5 (`8 GB` or `16 GB`, 4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`)** — with **Qwen4-35B-A3B (256E Unpruned)** delivering **`7.96 t/s` JSON at `128K` context using only `70.6 MiB` KV RAM (`0` swap)** alongside **`pp 21.6 t/s`, `10.58 t/s` live Desktop summary** and **MiniCPM5-15B-A2.5B** hitting **`17.84 tok/s`** sustained (`9.32 t/s` flat live Desktop) — OR turn any older Raspberry Pi (down to a `512 MB` Pi Zero 2 W) into a **24/7 headless LAN AI workspace & OpenAI gateway** (with **`256K` remote context** and **clean Desktop teardown**) powered by your Tarkh smartphone over **USB-C** or **Bluetooth**.

<p align="center">
  <img src="../reports/v2/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Raspberry Pi 5 and Galaxy S24 Ultra Multi-Context Speed Benchmarks" />
</p>

---

## 1. Raspberry Pi 5 `8 GB` vs `16 GB` Compatibility Guide

Tarkh v2.0 adapts automatically to your board's real `MemAvailable` via our **Quanta Hot-Expert RAM Pool** and **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + `4 KiB`-aligned unlinked spill + **Lazy Geometric KV**, `0-ULP` bit-exact) — **zero CLI flags required**:

| Board | Recommended Tarkh v2.0 `.tarkh` Champions | Memory Behavior | Highlights |
|---|---|---|---|
| **Raspberry Pi 5 (`8 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) · **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) | **100% full-RAM resident** (`0` swap) for MiniCPM5 & Nanbeige; automatic **Quanta Hot-Expert RAM Pool** + **`TARKH-MFlashKV-Edge v2`** (`-84%` to `-90.3%` KV RAM) enable `Inkling-2-Mini` (`6.63 GiB`) and `Qwen4-35B` (`8.79 GiB`) safely without OOM thrashing | **`12.04–17.84 t/s`** (`MiniCPM5`) · **`9.32 t/s`** flat live Desktop · **`16/16`** Tool-Calling (`Nanbeige`) |
| **Raspberry Pi 5 (`16 GB`)** | **All 4 Frozen Champions**: **`Qwen4-35B-A3B`** (`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`), **`Inkling-2-Mini`** (`6.63 GiB`), **`MiniCPM5-15B`** (`4.04 GiB`), **`Nanbeige4.3-3B`** (`1.65 GiB`) | **100% full-RAM resident** (`0` swap, Quanta Pool auto-bypassed) + automatic **`TARKH-MFlashKV-Edge v2`** + NVMe/SD `.kvcache` prefix caching (**`34.9 ms` restore**, `49.2×` faster TTFT) | **`Qwen4-35B`**: **`7.96 t/s` JSON @ `128K` (`kv 70.6 MiB`, `0` swap)** · `pp 21.6 t/s`, **`10.58 t/s`** live summary · `pp 20.9` flat to `128K` · Prompt-Lookup **`19.93 t/s`** (`+87.5%`) |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | Headless **`tarkh-desktop v2.0`** + `tarkh-bridge` client connected to your Tarkh Phone via USB-C / Bluetooth | `< 6 MiB` RSS (`1.7 MiB` static musl Rust binary) · clean Desktop teardown | Full Web UI + `256K` remote context + LAN OpenAI gateway (`:4173` / `:8081`) powered by your phone |

---

## 2. Verified Raspberry Pi 5 Benchmarks (`Tarkh v2.0`, `Cortex-A76 2.4 GHz`, `4T DOTPROD`)

### A. Real-World Live Tarkh Desktop Streaming & `MFlashKV-Edge v2` (`128K`)

| Model (`0%` pruned `.tarkh`) | Verified Live & `MFlashKV-Edge v2` Throughput | Notes |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) | **`128K` `MFlashKV-Edge v2`: `7.96 t/s` JSON (`kv 70.6 MiB`, `0` swap)** · Live Desktop **`pp 21.6 t/s`** / **`10.58 t/s`** summary | 0%-pruned 256E · `0-ULP` parity · Vault-7 `95.6×` less `pread` · Lazy Vision `0 ms`/`0 MiB` boot |
| **`Qwen4-35B-A3B-Tarkh-v2`** (`K=6 + EMNLP 2026 Eq. 4`) | **`24.00 t/s`** Q1 `pp` (`+48%`) · **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** pure `B=1` decode | Validated **`GSM8K-50 = 94.0%`** & **`26/26 (100% TC16 + Math10)`** vs `25/26` naive |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | **`9.32 t/s` flat** | Smooth sustained live Desktop UI streaming (fits both **8 GB** & **16 GB** Pi 5!) |

### B. Transparent Benchmark Protocol v2.0 Suite (`temp=0.0`, Exact Full Vocab, `3/3` Needle)

| Champion (`.tarkh`, `0%` pruned) | Plain `B=1` Decode / Prefill | Lossless Speculative Peak / Sustained | Multi-Context Scaling (`3/3` Needle) | Report |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** sustained (`EAGLE-3 Tree-5`, `0 majflt`) | **`4K` tok** @ **`17.84 t/s`** (`pp 31.9`, `3/3` PASS) | — |
| **`Qwen4-35B-A3B`** (`8.79 GiB*`) | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** Code / **`9.17 t/s`** JSON (`DF2` / `E3`) | **`128K` tok** @ **`7.96 t/s` JSON** (`kv 70.6 MiB`, `0` swap; `4.87 t/s` pre-MFlashKV; **`pp 20.9` 100% flat**) | [JSON/MD](../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`** (`6.63 GiB`) | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`** (`acc 72%`, `0 majflt`) | `216` tok @ `5.76 t/s` (`3/3` PASS) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB`) | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` PASS) | [JSON/MD](../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **Lossless Prompt-Lookup Suffix Matcher (Code Edits & Refactoring)**: **`10.63 → 19.93 tok/s` (`+87.5%`, `100%` bit-exact)** on Raspberry Pi 5!
- **Persistent `.kvcache` Prefix Restore (`TKVC0001`)**: Restores multi-turn context from NVMe/SD in **`34.9 ms`** (**`49.2×` faster TTFT**), with verified `0-ULP` interop with `TARKH-MFlashKV-Edge v2`.
- **Native Qwen4 Lazy Vision (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB`, 27L ViT)**: **`0 ms` / `0 MiB` boot & idle** until the first image is sent (`2.93 s` `256×256` encode on Pi 5).

---

## 3. Option A — Native Local Inference on Raspberry Pi 5 (`8 GB` & `16 GB`)

### Step 1 — Compile `quanta_core` Natively (`Cortex-A76 DOTPROD`)
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*(Tip: set the CPU governor to `performance` with `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` and use the official Raspberry Pi Active Cooler.)*

### Step 2 — Download Tarkh v2.0 `.tarkh` Champions from Hugging Face
- **Qwen4-35B-A3B** (`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + optional `586 MiB` `mmproj`): [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B** (`4.04 GiB` + `29 MiB` `EAGLE-3`, best for **8 GB & 16 GB** Pi 5): [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini** (`6.63 GiB` + `210 MiB` `DFLASH-2`): [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B** (`1.65 GiB` + `264 MiB` `DFLASH-2`, `16/16` Tool-Calling): [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### Step 3 — Launch `quanta_core --serve` + `tarkh-desktop v2.0`
*(`TARKH-MFlashKV-Edge v2` and the Quanta Hot-Expert RAM Pool activate **100% automatically** — no KV spill flags required! Interactive **Tarkh CLI** is **To Be Announced (TBA)** for a future release — use `quanta_core --serve` with `tarkh-desktop` or any OpenAI client in v2.0.)*
```bash
# Example 1: MiniCPM5-15B-A2.5B (fits both Pi 5 8 GB and 16 GB 100% in RAM)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Example 2: Qwen4-35B-A3B (16 GB Pi 5 full-RAM, or 8 GB Pi 5 via auto Quanta Pool + MFlashKV-Edge v2)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Launch Tarkh Desktop v2.0 (1.7 MiB pure Rust UI + 1-Click Bundles + Web Search V2 + LAN OpenAI Gateway):
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="assets/screenshots/desktop-live.png" width="90%" alt="Tarkh Desktop v2.0 running on Raspberry Pi 5" />
</p>

- **Workspace UI**: `http://raspberrypi.local:4173/` (protected by auto-generated `--server-token` on LAN binds)
- **OpenAI Gateway**: `http://raspberrypi.local:8081/v1` — compatible with **OpenCode, Claude Code, Cline / Roo, Home Assistant**, and any OpenAI SDK.

---

## 4. Option B — 1-Command Headless Client & LAN Gateway (Pi 2 / 3 / 4 / 5 / Zero 2 W)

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
./bin/build-desktop-release.sh dist/desktop-v2.0
```
Requires only `rustup` (`rustc` + bundled `rust-lld`) — produces pure-Rust static musl binaries (`~1.7 MiB`, zero crates) for `x86_64`, `aarch64` (Pi 5/4/3 64-bit), and `armv7` (Pi 2/3/Zero 2 W 32-bit).

---

## 5. Share Your Raspberry Pi Benchmark

Help calibrate Tarkh v2.0 automatic profiles across Pi 5 cooling setups, NVMe HATs, and 8 GB / 16 GB boards:
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
Submit the printed anonymized JSON via [Hardware Benchmark Report](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).
