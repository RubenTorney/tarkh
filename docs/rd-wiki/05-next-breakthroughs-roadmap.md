# 05 — Prioritized R&D Breakthrough Roadmap (`v1.3` → `v1.4`)

Ordered strictly by **Expected Speed/Quality Impact ÷ Engineering Effort**, with explicit Go/No-Go metrics.

---

## Tier 1 — Immediate High-ROI Experiments (Next 24–48 Hours)

### Exp #1: **Unsloth Dec-7 Qwen4 MTP → Mobile Stripped-SymQ2 (`~240 MiB`, `spec_k = 3`)**
- **Where**: Rock Station CPU + GPU (download `MTP/mtp-Qwen4-35B-A3B-Q4_K.gguf` or `BF16` -> strip `tok_embd`/`output` -> test raw `Q4_K` first in `qwen4_mtp.hpp` with `--spec-k 3`, then quantize `blk.40` to `SymQ2` + Hot-12K head!).
- **Target Go Metric**: Mean accepted length **`>= 2.85`** on our `Qwen4-256E-Unpruned` & `Qwen4-112E`, net S24 Ultra decode **`>= 28–35 tok/s`** (`+50%–90%` over `B=1`!).
- **Effort**: Low (~2–3h — `qwen4_mtp.hpp` ALREADY exists!).

### Exp #2: **Galaxy S24 Ultra Live Benchmark Suite (`v1.3b` + RAM-Locking Physics)**
- **Where**: Ruben's plugged-in Galaxy S24 Ultra (`adb`).
- **Tests**:
  1. **`MiniCPM5-Hybrid8L` (`v1.3b` Dual-Pool LRU + Adaptive Suffix)**: compare `--ram-reserve-mib 4800` (0 swap, 3,295 slots, T-MAC ON) vs `5900` (4,138 slots, T-MAC ON). Target: recover **`18–22+ tok/s`** (up from `7.4` with ZRAM swap!).
  2. **`Qwen4-96E` & `Qwen4-256E-Unpruned` (`v1.3b` 33 MiB Dual Checkpoint)**: verify `10×–15×` Multi-Turn & Sys-Prompt TTFT live on phone, AND measure `Qwen4-256E-Unpruned` live speed/LRU hit-rate/0-swap on 12 GB S24 Ultra!
  3. **Vulkan KGSL `HOST_CACHED` Non-Swappable UMA Micro-Benchmark**: small standalone C++ test binary on S24 Ultra measuring (a) max allocatable `HOST_CACHED` GB (`4 / 5 / 6 / 6.5 GB`), (b) CPU NEON read bandwidth (`GB/s`) vs `malloc()`, (c) `VmSwap == 0` under memory pressure!

### Exp #3: **Dynamic Live `VmSwap` Watermark Self-Guard + `MADV_HUGEPAGE`**
- **Where**: `quanta_core/minicpm5.hpp` & `quanta_core/qwen4exp.hpp`.
- **What**: Monitor `/proc/self/status` `VmSwap` every 32 tokens; if `VmSwap > 64 MiB`, smoothly shrink active LRU slots & `MADV_DONTNEED` cold tail pages to eliminate ZRAM thrashing automatically; add `madvise(MADV_HUGEPAGE)` on slab arenas.
- **Target Go Metric**: `VmSwap < 32 MiB` even while switching between Chrome/Instagram/Tarkh, zero `lmkd` kills.

### Exp #4: **Harvest & Evaluate Active Rock Station Runs**
- **GPU 0**: `qwen4-eagle3-256e-unpruned-chat-s12k-v5.pack` (finishes ~18:20 CET) -> benchmark on `Qwen4-256E-Unpruned` vs Dec-7 MTP!
- **GPU 1**: `MiniCPM5-160E-Hybrid8L-1KChat-v13PV.gguf` (finishes ~19:00 CET) -> held-out PPL/KLD + 6-prompt live quality vs 256-seq `Hybrid8L` (`9.4/10`).

---

## Tier 2 — Architectural Step-Changes (40–60 tok/s Mobile Ceiling!)

### Exp #5: **Adreno 750 OpenCL Backend (`adreno_cl.hpp`) for Prefill + `B=4` Verify + Decode**
- **Why**: Breaks past the `~42 GB/s` 6-core CPU DRAM wall into Adreno 750's **`~55–65 GB/s`** LPDDR5X bandwidth + massive FP16 ALU for `pp512` (`3×–5×` faster cold prefill!) and `B=4` MTP verification!
- **Start small**: Offload `Q4_0`/`Q4_K` dense GEMM during prefill (`B >= 8`) via OpenCL zero-copy SVM/cl_qcom_ion first, verify bit-exact parity + thermal behavior on S24 Ultra, then add `SymQ2` MoE OpenCL kernel.

### Exp #6: **Zipf Mixed-Bit Unpruned `Qwen4-256E` (`~6.2 GiB` Active RAM) OR `Qwen4-160E-PerBlockPV`**
- **Where**: Colab A100/L4/H100 (or Rock Station after cleaning old `/mnt/ssd` staging archives — ask Ruben before deleting anything!).
- **Why**: Gives **~9.5–10.0 EN PPL (near-lossless desktop quality)** fitting **100% RAM-resident with ZERO flash misses** inside a 12 GB S24 Ultra's `~6.5 GiB` zero-swap window!

### Exp #7: **Qualcomm Hexagon HTP NPU (`ggml-hexagon`) Feasibility Spike**
- **Why**: Sustained `~45–60 GB/s` at **4W** instead of 12W -> eliminates Snapdragon 8 Gen 3 thermal throttling (`3.40 → 2.03 GHz`) during 1-hour USB-C OpenCode sessions!
- **First step**: Check if `libQnnHtp.so` / `ADSP_LIBRARY_PATH` works unrooted inside a standard Android APK sandbox on S24 Ultra (`SM_S928B` OneUI).

### Exp #8: **Optional High-Precision On-Disk PLE (`Q4_0` / `IQ4_NL`, `0 MiB` Extra RAM)**
- Offer downloadable `IQ4_NL` (`11.5 GB` disk) or `Q4_0` PLE sidecar matching Unsloth's `--ple` design -> **0 bytes extra RAM**, sharper factual/code recall for phones with 256–512 GB storage!
