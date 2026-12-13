# Tarkh Roadmap — First-Principles Edge Inference Ecosystem

> **Mission:** *"Bring frontier-class local intelligence to the phone in your pocket and the desk in front of you — no discrete GPU, no cloud, no DGX B200 required."* **Measured numbers, reproducible protocols, full transparency.**

---

## P0 — `quanta_core`: First-Principles Multi-Chip Edge Engine

Rather than wrapping generic desktop runtimes, Tarkh treats constrained edge hardware (LPDDR5X/LPDDR4X bandwidth, thermal envelopes, heterogeneous big.LITTLE cores, UMA GPUs, and NVMe/UFS streaming) as first-class constraints:

- [x] **Native C++20 Multi-Architecture Engine (`quanta_core` v2.0)** — Dual-ISA ARM64 dispatch (`i8mm` + `dotprod`), `x86_64` (`AVX2`/`FMA`), Adreno Vulkan 1.1 DP4A Hybrid Prefill, and native engines for `Qwen4-35B-A3B`, `Inkling-2-Mini`, `MiniCPM5-15B-A2.5B`, and `Nanbeige4.3-3B`.
- [x] **Unified `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`) Format & Lossless Speculative Stack** — Self-contained hardware-prepacked per-role mixed precision (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`, `INT8` embeddings, `BF16/FP32` exact norms & routers), `0%` expert pruning, `0-ULP` SIMD parity, exact full-vocabulary logits, target-aligned `DFLASH-2` / `EAGLE-3` drafters, and automatic lossless Prompt-Lookup (`+38.0%` S24 Ultra, `+87.5%` Pi 5).
- [x] **Automatic Quanta Hot-Expert RAM Pool & Qwen4 v2.0 Runtime Boost (Zero-Opt-In)** — Pinned `RssAnon` hot experts + zero-pollution `::pread()` cold bypass (`POSIX_FADV_DONTNEED` on Linux/Android, `F_NOCACHE` + `os_proc_available_memory()` Jetsam floor on iOS), **20/80 work-stealing `ThreadPool`**, **native `.tarkh` PLE RAM cache with parallel `QD=6` `::pread()`**, and **EMNLP 2026 *"Watch Your Norms"* (Eq. 4) `token_alpha` router scaling** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` validated at `K=6`); 100% inactive with zero overhead on `>=16 GB` full-RAM devices.
- [x] **`TARKH-MFlashKV-Edge v2` (`0.5K → 256K`, Zero-Opt-In Automatic) & Persistent `.kvcache` (`TKVC0001`)** — `Block-16 BinKV-Q4` + `4 KiB`-aligned native `f2fs` / `APFS` unlinked spill + **Lazy Geometric KV** enabled automatically across all 4 champions and Android/iOS/Pi5/Desktop: **`0-ULP` (`0.000000e+00`) bit-exact parity** proven across all 4 `.tarkh` checkpoints, **Vault-7 `6,146`-token Needle** (`67%` spilled, `95.6×` less `pread`), **`-84.1%` to `-90.3%` KV RAM** (`256K` Qwen4-35B on 12 GB S24 Ultra at `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` KV; `128K` Qwen4 on Pi 5 16 GB at `7.96 t/s` JSON, `70.6 MiB` KV), plus atomic `.kvcache` prefix restore (`159 ms` S24 Ultra, `34.9 ms` Pi 5).
- [x] **Hardware Efficiency Knee Auto-Calibrator (`--calibrate-json`) & Power Governor (`--power-mode eco|sweetspot|max`)** — Live bandwidth/ISA/thermal probing with true C-state worker pacing (`--cpu-duty-pct`, `--thermal-cap-c`).
- [ ] **Tarkh CLI — To Be Announced (TBA)** — Dedicated interactive terminal REPL & live HUD (deferred from v2.0 initial release; planned for a future update).
- [ ] **v2.1 Kernel, Prefill & Speculative Throughput Wave** — Zipf-contiguous expert disk layout, `SMMLA` / `SDOT` verify micro-kernels, zero-copy UMA Vulkan prefill for `.tarkh`, on-policy target-aligned English/Code/Math/JSON drafter refinement, and router-aware speculative trees.
- [ ] **v2.1 Quality-Gated Compact `Qwen4-S` Variant (`<12 GB` Phones)** — Target `>=1.5 bpw` (`TVQ1.5`) compact cold-expert compression protecting code & math experts, strictly gated on `GSM8K >= 70%` (the 1-bit `7.52 GiB` `Qwen4-S` experiment dropped `GSM8K` `73.0% → 10.0%` and was quarantined from v2.0).

---

## P1 — Effortless Model Management, Lazy Vision & Agentic Research

- [x] **1-Click Turnkey Gallery Bundles & Lazy Vision (`0 ms` / `0 MiB` Boot)** — Install complete bundles in 1 tap on both **Tarkh Mobile** (`ForegroundService` ETag-verified `If-Range` resume) and **Tarkh Desktop / USB-C Remote Bridge** (`Qwen4-35B` 1-click bundle includes Base + `pread` PLE + `DFLASH-2` ML-24K + **Lazy Vision `mmproj` `0.57 GiB`** mapped strictly on first image with `0 ms`/`0 MiB` idle overhead).
- [x] **Web Search & Deep Research Harness V2 (Zero API Key, SSRF-Hardened)** — Entity-preserving query cleaning, strict topic-gated dev/research providers (GitHub, HN, arXiv), query-focused Readability full-page excerpt reranking, and native Deep Research completion notifications on Android & Tarkh Desktop.
- [x] **Conversation Auto-Compaction (`80%` Threshold + `/compact`)** — Preserves the last 2 turns verbatim while collapsing older history into a structured memory card.
- [ ] **v2.1 Bundle Archive & Delta Sync** — Optional `.tar.zst` / sparse transfer for moving full `.tarkh` bundles directly between phone, tablet, PC, and Raspberry Pi 5 over USB-C.

---

## P2 — Multi-Device Ecosystem & Community Per-Device Profiles

- [x] **Tarkh Desktop v2.0 (`1.7 MiB` Pure Rust, Zero Crates, `< 6 MiB` RSS)** — Linux / macOS / Windows / Raspberry Pi 5 (`8 GB` & `16 GB`), **1-Click Turnkey Gallery Bundles** (local & remote USB-C phone), **`256K` remote context support**, **clean Desktop teardown** (zero orphan processes), hardened CSP preview, 1-Tap USB-C Pairing with revocable per-PC Bearer tokens, Web Search & Deep Research Harness V2 + native notifications, Auto-Compact, Live Diagnostic Cockpit, Lazy Vision, 16-language UI + opt-in STT, and isolated `~/TarkhWorkspace`.
- [x] **Tarkh Mobile App v2.0 (`quanta_app` — 16 Languages, Dark/Light/System)** — Clean `Eco / Balanced / Max` profiles, Dual-Mode In-App Benchmarks + 1-Click Privacy-Safe GitHub Reporting, 1-Tap USB-C Pairing, Bluetooth Continuity (`Host | Client`), and full 16-language parity (`EN`, `FR`, `zh-CN`, and 13 more).
- [x] **Open Benchmark & Quality Protocols (`benchmarks/PROTOCOL.md`, `benchmarks/QUALITY-PROTOCOL.md`, `docs/QUALITY-PAPER-v2.md`)** — Frozen `seed=42` 9-benchmark quality audit + 1-command reproducible hardware benchmark harness (`run_transparent_bench.py`) and opt-in community hardware telemetry (`hardware-bench.yml`).
- [ ] **v2.1 Automatic Community-Calibrated Per-Device Profiles** — Synthesize verified `hardware-bench.yml` submissions into automatic zero-config default profiles for Galaxy S24/S25/S26 Ultra, Pixels, iPhones, Raspberry Pi 5 (`8 GB` / `16 GB`), and Chromebooks.
- [ ] **v2.1 Multi-Device Distributed Compute Pool** — Seamless automatic routing between local device, USB-C phone, Bluetooth tablet, and LAN Raspberry Pi 5 based on model size and battery/thermal budget.

---

## P3 — iOS / iPhone Production Graduation & Dedicated Edge Accelerators

- [ ] **iPhone / iOS Production Release (`QuantaCore.xcframework`)** — Graduate the Jetsam-safe `.tarkh` Beta (`os_proc_available_memory()` + `F_NOCACHE`) to full TestFlight / App Store readiness with Metal unified-memory prefill/decode shaders and native iOS thermal telemetry.
- [ ] **Dedicated Edge NPU Backends** — Evaluate prefill & draft-head offload to Qualcomm Hexagon HTP and Raspberry Pi AI HAT+.
- [ ] **Generic `.tarkh` Family Coverage** — Expand native `quanta_core` `.tarkh` coverage to additional open dense & MoE model families with automatic kernel selection.
