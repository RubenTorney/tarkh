# Tarkh v2.5 Transparent Benchmarks & Community Hardware Leaderboard

This directory hosts Tarkh's **Open & Reproducible Benchmark Protocol (`v2.0+`)**, **Two-Tier Quality Evaluation Protocol (`seed=42`)**, single-command harnesses, and verified raw hardware reports (`.md` + `.json`) used to guide continuous `quanta_core` optimization and automatic per-device tuning profiles.

- **Speed & Multi-Context Methodology**: [`PROTOCOL.md`](PROTOCOL.md) · Runner: [`run_transparent_bench.py`](run_transparent_bench.py)
- **Quality Methodology**: [`QUALITY-PROTOCOL.md`](QUALITY-PROTOCOL.md) · Runner: [`run_quality_eval_v2.py`](run_quality_eval_v2.py) · Full Paper: [`../docs/QUALITY-PAPER-v2.md`](../docs/QUALITY-PAPER-v2.md)
- **Submit Your Hardware Report (Opt-In)**: [Open a Hardware Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) or open a PR adding your generated `.md` and `.json` files into [`results/`](results/).

---

## What Every Report Must Disclose

1. **Hardware & Thermal State**: Device/SoC, OS/kernel, CPU governor, RAM/Swap, SoC/battery temperature (4-sensor smartphone gate), and throttle flags before and after the run.
2. **Binary & Model Provenance**: Git commit SHA, compiler flags, binary `SHA256`, and exact `.tarkh` / drafter filenames, byte sizes, and `SHA256` fingerprints.
3. **Strict Separation of Modes & Metrics**:
   - Prefill (`pp tok/s`) and Decode (`tg tok/s`) reported separately, never folded.
   - Pure Plain `B=1` (`--no-spec --lookup-max-t 0`) reported alongside Lossless Speculative (`DSpark-Q4` / `DFLASH-2` / `EAGLE-3`).
   - KV cache precision explicitly disclosed (`K8V8` vs `K8V4` vs `K4V4 + Adaptive BinKV-Q4` + `MFlashKV-Edge v3.2`).
   - Run 1 (cold) and Run 2 (warm) reported separately, plus `majflt` (major page faults).
4. **Anti-Reward-Hacking & Anti-Lobotomy Proof**:
   - **Suite A**: 4 distinct, non-repetitive real-world workloads (`128` output tokens each: Hard Technical Prose, Python Concurrency Code, JSON Extraction, French Multilingual) + greedy parity check.
   - **Suite B**: Non-repetitive multi-context scaling (`0.5K` to `256K` tokens sliced from unique C++20 source files) with an embedded 3-field Needle-in-a-Haystack factual recall gate (`3/3` PASS/FAIL) + verbatim outputs.

---

## Verified Tarkh v2.5 Hardware Reports (`MiniCPM-o 5.5` Live Vision, Full-Duplex & Multi-Context)

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_live_duplex_r2b.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 R2b Real-Silicon Live Vision, Full-Duplex and DSpark Benchmarks" />
</p>

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_ram_and_dflash2.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 Galaxy S24 Ultra 64K and Raspberry Pi 5 128K Multi-Context Scaling and Zipf RAM Pool" />
</p>

### Tarkh v2.5 Multi-Context Silicon Leaderboard (`K4V4 + AdapBinKV-Q4 + MFlashKV-Edge v3.2`, `temp=0.0`)

| Hardware | Champion (`0%` Pruned `.tarkh`) | `0.5K` (`pp \| tg` · KV RAM) | `4.6K` 3-Needle (`pp \| tg`) | `16K` / `32K` (`pp \| tg`) | `64K` / `128K` / `256K` (`pp \| tg`) |
|---|---|---|---|---|---|
| **Galaxy S24 Ultra** (`12 GB`, shipped `v2.5.0`) | **`MiniCPM-o 5.5 v2-S`** (`7.59 GiB`, zero PLE) | **`91.82 \| 33.59`** (`pk 59.57` · `25.3 MiB`) | **`124.50 \| 16.89`** (**`3/3`**, `pk 49.10`) | **`113.04 \| 23.32`** / **`94.14 \| 22.86`** (`60.3 MiB` hot) | `64K`: **`73.31 \| 20.56`** (`pk 34.46` · `60.6 MiB` hot · `81.8%` hit · `SHA-16` exact) |
| **Galaxy S24 Ultra** (`12 GB`, `v2.4.3+`) | **`Qwen4-35B-A3B v2.1-M`** (`7.96 GiB`) | **`92.64 \| 26.44`** (`pk 56.14` · `50.6 MiB`) | `76.86 \| 13.90` (**`3/3`**, SHA exact) | `32K`: **`73.85 \| 32.59`** (`pk 44.11`) | `64K`: **`77.61 \| 29.74`** · `128K`: **`67.17 \| 26.92`** · **`256K`: `59.59 \| 18.43`** |
| **Galaxy S24 Ultra** (`12 GB`, `v2.4.3+`) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`177.81 \| 76.56`** (`CoPrune-12`: **`81.76`**) | **`148.91 \| 23.73`** (**`3/3`**, SHA exact) | **`132.87 \| 30.91`** / **`110.02 \| 34.55`** | `64K`: `64.12 \| 9.19` (`hit 100%`) |
| **Galaxy S24 Ultra** (`12 GB`, `v2.4.3+`) | **`Inkling-2-Mini`** (`6.63 GiB`, Exact 3-pass) | **`48.17 \| 23.09`** (`pk 39.97`) | **`42.36 \| 6.79`** (**`3/3`** exact) | **`39.36 \| 19.51`** / **`41.84 \| 16.27`** | Lean `96.9 MiB` hot pool (`hit 100%`) |
| **Raspberry Pi 5** (`16 GB`, Stock OS `2.40 GHz`) | **`MiniCPM-o 5.5`** (`7.59 GiB` `v2-S` / `9.05 GiB` `v2-M`) | **`47.11 \| 28.94`** (`pk 35.18` · `50.6 MiB`) | Code-Edit + Prompt-Lookup | **`43.03 \| 27.33`** / **`38.22 \| 27.22`** (`0M` spill) | `64K`: **`42.33 \| 22.16`** · **`128K`: `35.31 \| 23.36`** (`100%` hit) |
| **Raspberry Pi 5** (`16 GB`, **TarkhOS v0.2.5**) | **`Qwen4-35B-A3B v2.1-M`** (`7.96 GiB`) | **`40.76 \| 31.92`** (`pk 34.36` · `50.6 MiB`) | **`34.12 \| 12.93`** (**`3/3`**, SHA exact) | **`34.91 \| 25.57`** / **`33.76 \| 24.90`** (`0M` SSD) | `64K`: **`30.56 \| 23.30`** (`0M` SSD) · `128K`: **`32.85 \| 22.01`** · **`256K`: `29.82 \| 18.86`** |

---

## Archive: Verified Tarkh v2.0 Hardware Reports (`2026-12-19`)

<p align="center">
  <img src="../reports/v2/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Transparent Benchmarks on Galaxy S24 Ultra and Raspberry Pi 5" />
</p>

### Tarkh v2.0 `.tarkh` (`TARKH001`, 0% Pruned, Exact Full Vocab, Zero-Opt-In `TARKH-MFlashKV-Edge v2`)

*Galaxy S24 Ultra `MFlashKV-Edge v2` numbers measured fan-cooled (2× Active Fans, 4-Sensor Cold Gate `batt 27.0–31.4 °C`, `0-ULP` bit-exact across all 4 checkpoints, Vault-7 `95.6×` lower read amp):*

| Hardware | Champion (`.tarkh`) | `0.5K–16K` (`pp \| tg`) | `64K–128K` (`pp \| tg` · KV RAM) | `256K` / Live & Raw Report |
|---|---|---|---|---|
| **Galaxy S24 Ultra** (`12 GB`, `6T+Vk`) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, `K=6+Eq.4`) | `0.5K` **`69.8 \| 22.0`** · `4K` **`67.1 \| 20.1`** · `16K` **`66.6 \| 19.5`** (`-35%`) | `32K` **`65.4 \| 19.6`** · `64K` **`60.6 \| 17.4`** (`2.0×`) · `128K` **`59.9 \| 17.0`** (`170.5 MiB`, **`-85.0%`**) | **`256K`: `49.9 \| 11.2 t/s`** (`260.9 MiB`, **`-88.5%` / `-2.0 GiB`**) · Live JSON **`28.4`** / Code **`22.7`** · [MD](results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) · [JSON](results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.json) |
| **Raspberry Pi 5** (`16 GB`, `4T DOTPROD`) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) + `DFLASH-2` | Plain `B=1` **`6.48`** (`K=6+Eq.4` **`7.19`**) · `pp 24.2` | **`128K`: `7.96 t/s` JSON (`kv 70.6 MiB`, `0` swap)** · `pp 20.9` flat | Live Desktop **`pp 21.6` / `10.58 t/s`** · [MD](results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) · [JSON](results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.json) |
| **Galaxy S24 Ultra** (`12 GB`, `6T+Vk`) | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) + `EAGLE-3` Tree-5 | `0.5K` **`136.8(pk)/79.0 \| 41.5(39.9)`** · `16K` **`87.8 \| 49.3`** (`acc 89%`) | `64K` **`63.5 \| 32.8`** (`-77%`) · `128K` **`46.8 \| 11.7`** (`253.4 MiB`, **`-84.1%`**, `+13.9×` Block-16) | **`256K`: `28.6 \| 8.2 t/s`** (`394.5 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **Raspberry Pi 5** (`16 GB`, `4T DOTPROD`) | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) + `EAGLE-3` | Plain `B=1` **`12.04`** · `pp 45.6` · `4K` **`17.84 t/s`** | Live Desktop **`9.32 t/s`** flat (fits **8 GB** & **16 GB**) | *(Suite + Live Desktop verified)* |
| **Galaxy S24 Ultra** (`12 GB`, `6T`) | **`Inkling-2-Mini-Tarkh-v2`** (`6.63 GiB`) + `DFLASH-2` 16K (`K=8`) | `0.5K` **`22.9 \| 23.1`** (`acc 68.8%`) · `16K` **`36.0 \| 13.9`** | `64K` **`22.7 \| 14.9`** (`-77%`) · `128K` **`31.9 \| 9.9`** (`384.6 MiB`, **`-84.4%` / `-2.03 GiB`**) | [MD](results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) · [JSON](results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.json) |
| **Galaxy S24 Ultra** (`12 GB`, `6T+Vk`) | **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) + `DFLASH-2` 16K | `0.5K` **`72.3 \| 16.0`** · `16K` **`43.1 \| 7.1`** | `64K` **`27.8 \| 2.8`** · `128K` **`19.1 \| 1.5`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`**) | [MD](results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) · [JSON](results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.json) |
| **Raspberry Pi 5** (`16 GB`, `4T DOTPROD`) | **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) + `DFLASH-2` | Plain `B=1` **`4.61`** · `pp 19.3` · **`6.21 t/s`** JSON | `2,468` tok @ `2.46 t/s` (`3/3` PASS) | [MD](results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) · [JSON](results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.json) |

### Legacy v1.x GGUF Reference Archive (`2026-12-10`)

- `Qwen4-35B-A3B-256E-Unpruned` (GGUF, Pi 5 16 GB): [Markdown](results/pi5-16gb-qwen4-256e-unpruned-2026-12-10.md) · [JSON](results/pi5-16gb-qwen4-256e-unpruned-2026-12-10.json)
- `Nanbeige4.3-3B Tarkh Boost` (GGUF, Pi 5 16 GB): [Markdown](results/pi5-16gb-nanbeige43-3b-boost-2026-12-10.md) · [JSON](results/pi5-16gb-nanbeige43-3b-boost-2026-12-10.json)
