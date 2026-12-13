# Tarkh Open & Reproducible Benchmark Protocol (`v2.0`)

> **Measured numbers, reproducible code, full disclosure.**
> Any throughput claim without workload shape, precision settings, thermal state, and reproducible procedure is a chart, not a benchmark.

This protocol defines the exact, open, single-command benchmark methodology used by **Tarkh v2.0** across **ARM64 Android smartphones (over USB-C `--adb-serial`), Raspberry Pi 5 (`8 GB` & `16 GB`), Linux x86-64 / Chromebooks, and Apple Silicon**, so anyone can independently verify our published `.tarkh` numbers and submit their own hardware telemetry back to this repository for continuous engine optimization.

For the companion 9-benchmark quality audit (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WikiText-2 KLD/PPL`, `6-Domain Fidelity`, `16-Task Tool-Calling`), see [`QUALITY-PROTOCOL.md`](QUALITY-PROTOCOL.md) and [`../docs/QUALITY-PAPER-v2.md`](../docs/QUALITY-PAPER-v2.md).

---

## 1. Core Transparency Rules (Non-Negotiable)

Every benchmark published by Tarkh or accepted into `benchmarks/results/` MUST disclose all three pillars:

### Pillar A — The Workload
1. **Prefill (`pp`) and Decode (`tg`) are NEVER folded together.**
   - `pp (tok/s) = prompt_tokens / prefill_wall_seconds`
   - `tg (tok/s) = verified_emitted_output_tokens / decode_wall_seconds`
   - Rejected speculative draft tokens are **never** counted in the numerator.
2. **No short burst arithmetic.**
   - Diverse workload suite (**Suite A**) generates **`128` output tokens** per prompt (configurable via `--decode-tokens`, minimum `96`).
   - Multi-context suite (**Suite B**) generates **`96` output tokens** at every context depth.
3. **No repetitive reward-hacking prompts.**
   - All 4 Suite A workloads are completely distinct, realistic prompts:
     - `W1_prose`: Hard distributed-systems tail-latency engineering question (worst-case predictability for speculative decoding)
     - `W2_code`: Self-contained thread-safe Python 3 token-bucket rate limiter
     - `W3_json`: Strict JSON metric extraction from an incident report
     - `W4_fr`: French technical explanation with exact full vocabulary
   - All Suite B multi-context prompts (`~128`, `~2048`, `~4096`, `~8192`, `~16384`, up to `128K` tokens) are sliced from **unique, non-repetitive C++20 source code** in `quanta_core/` — **never** by repeating a paragraph `N` times.
4. **No cherry-picking & no hidden prefix caching.**
   - Every benchmark mode runs as a fresh OS process with deterministic greedy decoding (`temp = 0.0`, `batch = 1`, exact full vocabulary).
   - Both **Run 1 (cold process)** and **Run 2 (warm RAM)** are reported separately.
   - All 4 workloads are reported individually alongside their macro mean, min, and max.

### Pillar B — The Precision & Memory Settings (Zero Hidden Approximations)
Every run explicitly logs and prints:
1. **Weights**: Exact `.tarkh` (`TARKH001`) or `.gguf` filename, byte size, `SHA256`, pruning percentage (`0%` unpruned across all four v2.0 flagships), exact active expert count (`K=8` on Qwen4/Inkling-2, `K=16` on MiniCPM5), and per-role `TVQ` quantization anatomy (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`).
2. **Memory Management**: Discloses whether the model ran 100% Full-RAM resident (`>=16 GB` devices) or via the automatic **Quanta Hot-Expert RAM Pool** (`RssAnon` hot pool + zero-pollution `::pread()` cold bypass on `8–12 GB` devices), plus `majflt` major page faults and Swap before/after.
3. **KV Cache Precision & `TARKH-MFlashKV-Edge v2`**: Explicitly separated and disclosed:
   - **`TARKH-MFlashKV-Edge v2` (Zero-Opt-In Default across all 4 models & Android/iOS/Pi5/Desktop)**: `K8V4` + **`Block-16 BinKV-Q4`** sparse prescoring + **`4 KiB`-aligned native `f2fs` / `APFS` unlinked spill** + **Lazy Geometric KV**, proven **`0-ULP` (`0.000000e+00`) bit-exact** across all 4 `.tarkh` models (fresh, `.kvcache` save/restore, truncate, and `128K`) with **`95.6×` lower read amplification** on Vault-7 (`1,559.23 → 16.30 MiB`) and **`-84.1%` to `-90.3%` KV RAM** at `128K–256K`.
   - `K8V8` (explicit override `Q8_0` K + `Q8_0` V — disclosed, not FP16) and `K8V4` (`Q8_0` K + `Q4_0` V).
4. **Decoding Mode (NEVER conflated)**:
   - **Mode 1 — Pure Plain `B=1` (`K8V8`)**: `--no-spec --lookup-max-t 0` (zero speculative decoding, zero suffix lookup, exact full vocab).
   - **Mode 2 — Plain `B=1` (`TARKH-MFlashKV-Edge v2`)**: Pure autoregressive `B=1` with disclosed KV compression & spill metrics (`kv MiB`).
   - **Mode 3 — Lossless Speculative (`DFLASH-2` / `EAGLE-3`)**: Full expert routing, exact full vocabulary. Reports `acc %`, `mean_len`, and character-level parity against Plain `B=1`.
5. **Long-Context Coherence Proof (Anti-Lobotomy Gate)**:
   - Every Suite B prompt embeds a unique 3-field audit record (`codename`, `ring_bytes`, `failover_port`) at ~40% context depth (`0.5K → 256K`) and verifies **3/3 exact factual recall**, complemented by the **Vault-7 `6,146`-token Needle-in-a-Haystack** (`67%` spilled to disk, exact **`AMBER-FALCON-9421`**, **`95.6×`** less `pread`).

### Pillar C — Hardware, Thermal & Provenance Telemetry
`benchmarks/run_transparent_bench.py` automatically records before and after every run:
- Device/board model, SoC, OS/kernel (`uname -a`), CPU topology, clocks, governor
- Total/available RAM, Swap usage, major page faults (`majflt`), and KV RAM footprint per run
- SoC / battery temperature (`°C` — fan-cooled smartphone 4-sensor cold gate `batt 27.0–31.4 °C`, hard safety ceiling `<= 39.5 °C`) and Raspberry Pi throttle register (`vcgencmd get_throttled`)
- `quanta_core` git commit SHA, binary `SHA256`, compiler version, and exact full CLI command line for every single measurement.

---

## 2. Quick Start (1-Command Reproduction)

### Step 1 — Compile `quanta_core` Natively

**Raspberry Pi 5 (`ARMv8.2-A + FP16 + DOTPROD`):**
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o ./quanta_core -lm
```

**Linux x86-64 / Chromebook (`AVX2 / FMA`):**
```bash
g++ -std=c++20 -O3 -march=native -pthread -Iquanta_core \
  quanta_core/main.cpp -o ./quanta_core -lm
```

### Step 2 — Run Transparent Benchmark Protocol v2.0

**Qwen4-35B-A3B (`.tarkh` + external `pread` PLE + `DFLASH-2`) on Raspberry Pi 5:**
```bash
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384 \
  --output-dir benchmarks/results
```

**Android Smartphone over USB-C (`--adb-serial`, e.g. Galaxy S24 Ultra):**
```bash
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384 \
  --output-dir benchmarks/results
```

**MiniCPM5-15B-A2.5B (`.tarkh` + `EAGLE-3`) / Inkling-2-Mini / Nanbeige4.3-3B:**
```bash
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch minicpm5 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096 \
  --output-dir benchmarks/results
```

Need a quick 5-minute check? Pass `--quick` (runs `W1_prose` + `W2_code` at `96` tokens and contexts `128,512,2048,4096`).

---

## 3. Submit Your Opt-In Community Hardware Benchmark

Every real device (Snapdragon, Dimensity, Exynos, Tensor, Apple Silicon, Raspberry Pi 5 `8 GB` / `16 GB`, Chromebooks, laptops) helps calibrate automatic per-device tuning profiles:

1. Run `benchmarks/run_transparent_bench.py` (or `./quanta_core --model <model.tarkh> --bench-report`, or tap **Share my benchmark (GitHub)** in Tarkh Mobile / Desktop).
2. Open a [Hardware Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) and paste the anonymized JSON/Markdown report, or submit a PR adding both files into `benchmarks/results/`.

---

## 4. Memory-Bandwidth Physics Sanity Check

Hardware physics sets strict upper bounds on `B=1` autoregressive decode:
- **Raspberry Pi 5 (`LPDDR4X-4267`)**: `~12.10 GB/s` sustained 4-core CPU DRAM ceiling; Tarkh `TARKH001` `vqtbl1q_s8` + `SDOT` kernels sustain **`12.03 GB/s` (`98.9%` of DRAM roofline)**.
  - `MiniCPM5-15B` (`2.5B` active @ `~2.3 bpw`) reads `~0.75–0.85 GB/tok` → `~12.04 t/s` plain `B=1` (`~17.84 t/s` with `EAGLE-3` batch verification).
  - `Qwen4-35B` (`~3.8B` active @ `~2.15 bpw` + dense core) reads `~1.0–1.1 GB/tok` → `~6.48 t/s` plain `B=1` (`7.19 t/s` `K=6+Eq.4`, **`7.96 t/s` JSON @ `128K` with `70.6 MiB` KV RAM & `0` swap** under `TARKH-MFlashKV-Edge v2`, `19.93 t/s` on code edits with lossless Prompt-Lookup).
- **Galaxy S24 Ultra (`LPDDR5X`, `6T i8mm + Adreno 750 Vulkan`, fan-cooled 4-sensor cold gate `batt 27.0–31.4 °C`)**: `~55.4 GB/s` CPU STREAM ceiling → `MiniCPM5-15B` hits `pp 136.8 (peak) / tg 41.5 t/s` (`0.5K`), `49.3 t/s` (`16K`), `32.8 t/s` (`64K`), `11.7 t/s` (`128K`, `-84.1%` KV), and `8.2 t/s` (`256K`, `-87.6%` KV); `Qwen4-35B` hits `pp 69.8 / tg 22.0 t/s` (`0.5K`), `pp 59.9 / tg 17.0 t/s` (`128K`, `-85.0%` KV), and `pp 49.9 / tg 11.2 t/s` (`256K`, `-88.5%` / `-2.0 GiB` KV; live JSON peak `28.4 t/s`, Code `22.7 t/s`).

If any benchmark claim ever appears to violate memory-bandwidth physics without batched speculative verification, pruning, or lower precision, **flag it as an issue immediately**.
