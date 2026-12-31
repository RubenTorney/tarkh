# Tarkh Roadmap: First-Principles Edge Inference Ecosystem (`v2.5` Shipped -> `v2.6+`)

> **Mission:** *"Bring frontier-class local intelligence to the phone in your pocket and the desk in front of you: no discrete GPU, no cloud, no datacenter required."* **Measured numbers, reproducible protocols, full transparency.**

---

## Shipped through Tarkh v2.5

- [x] **Native C++20 Multi-Architecture Engine (`quanta_core` v2.5)**: Dual-ISA ARM64 dispatch (`i8mm` + `dotprod`), `x86_64` (`AVX2+FMA`), Adreno Vulkan 1.1/1.2 DP4A Hybrid Prefill, and native `.tarkh` (`TARKH001`, 0% pruned, exact full vocabulary) engines for `MiniCPM-o 5.5`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, and `Inkling-2-Mini`.
- [x] **MiniCPM-o 5.5 Live Vision, 1-Pass `<unit>` Full-Duplex & Preemptible Open-Media KV Prewarm**: Zero-loss `v2.5-S` (`7.59 GiB`, `k=6`, McNemar `p=1.000` Tier-2 parity), `Q8_0-Pad32` Vision (`568.3 MiB`) with 4Q-Tiled INT8+FP16 Flash-ViT MHA + `B=128` L2/L3 cache-tiled ViT GEMM (`2.05x` faster HD Vision on ARM64 Pi 5), Official `DSpark-Q4` (`269.6 MiB`, `25.4 t/s` S24 Ultra, `27.02 t/s` Desktop), and background Open-Media-Prefix KV Prewarm (`6.72x` faster Classic Chat photo TTFT, `< 30 ms` foreground preemption).
- [x] **Animated Live Voice Robot, Full-Screen Live Camera, Supertonic 3 Studio Voices & 16-Language Whisper STT**: Offline neural voice stack (`10` Supertonic 3 voices at `44.1 kHz` with tightened 30-char Chunk #0 synthesis and eager `VoiceTtsChunker`; 16-language speculative Whisper STT cutting `-420 to -650 ms`), full-screen Live Camera viewfinder, and speaker/earpiece toggle.
- [x] **Opt-In Uncensored Modes (`.steer` Live Toggle & Direct-BF16 `Abliterated`)**: `81-163 KiB` reversible `TSTEER01` sidecars (OFF by default) and standalone `Abliterated` checkpoints across all 4 flagship champions.
- [x] **`TARKH-MFlashKV-Edge v3.2 Elastic` (`0.5K -> 256K`, Zero Opt-In) & Quanta Hot-Expert RAM Pool**: `K4V4 + Adaptive BinKV-Q4` (`0-ULP` parity, `0.0 MiB` SSD writes up to `64K` Qwen4 on 16 GB hosts, `262K` context on 12 GB phones) plus pinned `RssAnon` hot experts and zero-pollution `::pread()` cold bypass across Android, iOS (`os_proc_available_memory()`), Raspberry Pi 5, and Desktop.
- [x] **Multi-Device Ecosystem (`Tarkh Mobile`, `Tarkh Desktop 1.7 MiB Rust`, `Tarkh Web PWA`, `TarkhOS v0.2.5 Terminal Edition`)**: 1-Click Turnkey Gallery Bundles, 1-Tap USB-C Pairing, Bluetooth SPP auto-reconnect, Web Search & Deep Research Harness V2, Studio Documents (`.docx/.xlsx/.pptx/.pdf`), 16-language UI, and `16 KiB` ELF Google Play packaging.

---

## Tarkh v2.6+: Lean High-Impact Innovations (Zero Heavy New Engines)

Our guiding rule for `v2.6+` is **maximum real-world responsiveness and daily usefulness with zero bloat**: reuse the existing C++20 `quanta_core`, Vulkan SPIR-V, and Flutter Canvas foundation rather than bolting on heavy third-party runtimes.

- [ ] **Adreno 750 & Vulkan 1.2 DP4A ViT Offload + `Qwen4VkDecode` `HC=1` Generalization**: Reuse our existing `adreno_vk.hpp` `plain8_dp4a` SPIR-V shader to offload `L0-6` SigLIP `Q8_0` FFN/QKV GEMMs (`~3x` faster mobile HD-OCR toward sub-350 ms on Snapdragon 8 Gen 3), and generalize `Qwen4VkDecode` (`HC=1 || HC=4` + `emb_override`) so `MiniCPM-o 5.5` runs full 1-submit Vulkan GPU decode and multimodal prefill on desktop/laptop/mobile GPUs.
- [ ] **Expressive Tarkh Mascot v2 (Eye-Tracking & Micro-Reactions)**: Upgrade the pure-Canvas Tarkh Robot with our refined Swiss-companion mascot silhouette, glance-to-photo eye tracking when an image is staged, and ultra-low-power idle rendering (zero heavy Lottie/Rive runtime).
- [ ] **One-Tap Offline Document & Label Scanner**: Dedicated instant Photo/Camera OCR preset in Chat & Live Voice backed by Open-Media-Prefix KV Prewarm + Auto-HD `Q8_0-Pad32` Vision (`Copy / Translate / Summarize / Export Markdown` 100% offline).
- [ ] **Speculative Typed-Prompt & Quick-Reply KV Prewarm**: Extend preemptible `/v1/kv/prewarm` to warm long conversation prefixes and suggested follow-ups while reading or typing, eliminating multi-turn prompt prefill stalls.
- [ ] **Automatic Community-Calibrated Per-Device Profiles**: Synthesize verified opt-in `hardware-bench.yml` submissions into zero-config default profiles across Snapdragon 8 Gen 2/3/Elite, Dimensity, Exynos, Tensor, Apple A17/A18/M-series, and Raspberry Pi 5 (`8 GB` / `16 GB`).
- [ ] **True Native Audio-In/Out Research (`MiniCPM-o 5.5` Audio Projector / Token2Wav)**: Evaluate Whisper-free native audio streaming directly inside `quanta_core` once audio weights fit cleanly alongside hot MoE experts inside 12 GB mobile RAM budgets.
- [ ] **iOS Production Graduation & Metal Unified-Memory Shaders**: Graduate `QuantaCore.xcframework` from unsigned `.ipa` Beta to full TestFlight / App Store readiness with Metal prefill/decode shaders and native iOS thermal telemetry.
- [ ] **Tarkh CLI & Optional Bundle Delta Sync**: Interactive terminal REPL (`TBA`) and `.tar.zst` USB-C bundle transfer between phone, PC, and Raspberry Pi 5.
