# 01 — Hardware Roofline, RAM Locking & ZRAM Physics (Galaxy S24 Ultra)

## 1. First-Principles Bandwidth Roofline (Why We Hit 18–26 tok/s Today)

Snapdragon 8 Gen 3 (Galaxy S24 Ultra, 12 GB LPDDR5X-9600):
- **Theoretical DRAM Peak**: `76.8 GB/s` (4× 16-bit LPDDR5X channels @ 4800 MHz DDR).
- **Real Sustained Bandwidth (Measured / Literature)**:
  - **6 Fast CPU Cores (NEON + i8mm + SDOT)**: `~38–46 GB/s` sustained (drops to `~25–30 GB/s` when thermally throttled from `3.40 GHz → 2.03 GHz` at `>75°C`!).
  - **Adreno 750 GPU (OpenCL / Vulkan)**: `~55–65 GB/s` sustained (`+40–50%` more DRAM bandwidth than CPU + massive FP16/INT8 ALU for `pp` and `B=4` verify!).
  - **Hexagon HTP NPU (`ggml-hexagon` / QNN)**: `~45–60 GB/s` sustained at **`~3–5 W` instead of `~10–14 W`** (dramatically less thermal throttling during long coding sessions!).
  - **UFS 4.0 Flash**: `~3.5 GB/s` sequential, `~0.6–1.2 GB/s` random 512 KB–2 MB `pread` (~40× slower than DRAM!).
  - **ZRAM Swap (LZ4/ZSTD compressed RAM)**: `~2–4 GB/s` + page-fault trap + decompression overhead (**10×–20× slower than resident RAM** — silent killer!).

### Active Bytes per Token (`B=1` Decode) vs Roofline

| Model | Active Dense/Token | Active MoE/Token | Total Bytes/Token | Ceiling @ `42 GB/s` CPU | Ceiling @ `62 GB/s` GPU | Tarkh `v1.3` Live (`B=1`) | Ceiling with `3.07×` Dec-7 MTP |
|---|---|---|---|---|---|---|---|
| **Qwen4-35B-A3B (`Q4Core + SymQ2`)** | `~0.62 GB` (40L dense + `lm_head`) | `~0.43 GB` (`40 × 8 × 1.35 MB`? No: `40 × 8 × 0.85 MB = 0.27 GB`!) -> **`~0.89–1.05 GB`** | **`~1.05 GB`** | `~40 tok/s` | `~59 tok/s` | **`18.5 tok/s`** | **`32–45+ tok/s` (CPU)** / **`55+ tok/s` (GPU)** |
| **MiniCPM5-15B (`Hybrid8L`, `K=16`)** | `~0.35 GB` | `~0.58 GB` (`19×16×0.94 + 8×16×1.95 MB`) | **`~0.93–1.10 GB`** | `~38 tok/s` | `~56 tok/s` | **`20.8 tok/s` (`H4L`)** | **`27–40+ tok/s` (Suffix/Draft)** |
| **Inkling-2-Mini (`REAP-80E`)** | `~0.25 GB` | `~0.30 GB` | **`~0.55 GB`** | `~76 tok/s` | `~112 tok/s` | **`~24–38 tok/s`** | **`~50–70+ tok/s`** |

> **Core Insight #1**: We are currently at **~45–55% of CPU DRAM bandwidth** on `B=1` decode (and **~30% of Adreno 750 bandwidth**). The remaining gap comes from: (a) `output.weight` (248K vocab on Qwen4), (b) thread barrier + cache-line misses across 40 layers, (c) thermal clock drop (`3.40 → 2.03 GHz`), and (d) leaving Adreno 750 GPU & Hexagon NPU idle!

---

## 2. Can We Lock 10 GB of RAM on a 12 GB Samsung Galaxy S24 Ultra?

### Honest Kernel Reality (Verified Live on Ruben's S24 Ultra `SM_S928B`)
`/proc/meminfo` on Ruben's S24 Ultra:
- `MemTotal = 11,350,576 kB` (**`10.82 GiB`**, because ~1.18 GiB is permanently carved out by bootloader/modem/camera/TEE/display before Linux even boots!).
- **Android OS + OneUI + SystemUI + SurfaceFlinger + Kernel Slabs + ZRAM metadata**: permanently occupy **`~3.0–3.8 GiB`** of physical DRAM even with ALL user apps closed.
- **Conclusion**: Physically locking `10 GiB` on a 12 GB S24 Ultra is **impossible** (only `~7.0–7.8 GiB` of physical DRAM exists above the OS baseline; requesting >7.5 GiB triggers Android `lmkd` PSI SIGKILL or kernel OOM!).
  - On a **16 GB** phone (e.g. S25 Ultra 16 GB / OnePlus 13 16 GB / RedMagic 16–24 GB), `~10.5–11.5 GiB` is genuinely lockable -> fits **Qwen4-256E-Unpruned 100% RAM-resident with zero misses**!
  - On a **12 GB** S24 Ultra, the **true maximum safe zero-swap working set** is **`~5.5–6.8 GiB`** (clean phone with Foreground Service) or **`~4.5–5.2 GiB`** (busy phone with Instagram/Telegram/Chrome open).

### Why ZRAM Silently Destroys Speed (Empirical Proof from Today!)
- Live S24 Ultra test of `MiniCPM5-Hybrid8L` (`5.74 GiB`) with `--ram-reserve-mib 5900` on Ruben's everyday phone (Instagram + Telegram + GMS open):
  - `VmRSS = 4.69 GB`, **`VmSwap = 1.30 GB`** (Android `kswapd` swapped 1.30 GB of our `RssAnon` slab into ZRAM!).
  - Result: speed collapsed from **`20.8 tok/s` → `7.4–10.2 tok/s`** (**2.3× slowdown**!).
- Unrooted Android sets `RLIMIT_MEMLOCK = 64 KiB`, so standard POSIX `mlock()` returns `EPERM`.

---

## 3. Four Real, Sanctioned Ways to Maximize Locked Zero-Swap RAM & Bandwidth on Android

### Mechanism A — Foreground Service (`oom_score_adj` Priority) + User "Close Background Apps" Boost
- Running `quanta_core` from `adb shell` puts it at default priority; inside **Tarkh Android App** with an active **Foreground Service** (`foregroundServiceType="dataSync"` / `"specialUse"`), Android lowers `oom_score_adj` to `~200` (vs `700–900` for Instagram/Telegram/Chrome).
- When Tarkh allocates RAM, `lmkd` reclaims cached background apps FIRST before touching Tarkh -> unlocks **`~6.0–7.0 GiB`** of true physical DRAM on 12 GB S24 Ultra instead of `~4.8 GiB`!

### Mechanism B — **Vulkan KGSL `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED` Non-Swappable UMA Slab** (HIGH-PRIORITY EXPERIMENT!)
- We **already have** `quanta_core/adreno_vk.hpp` allocating `VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT`!
- On Snapdragon / Qualcomm KGSL (`/dev/kgsl-3d0`), GPU device-local pages are **pinned physical kernel pages** (DMA-BUF / KGSL pool) — **`kswapd` CANNOT swap them to ZRAM!**
- Because they carry `HOST_CACHED_BIT`, CPU NEON reads them through L1/L2/L3 caches at **full LPDDR5X bandwidth** (unlike `HOST_COHERENT` uncached write-combining, which is 5× slower on CPU reads!).
- **Experiment to run next on S24 Ultra**:
  1. Benchmark CPU NEON `Q4_0`/`Q2_0` dot-product bandwidth (`GB/s`) on `malloc()` vs `Vulkan HOST_CACHED UMA`!
  2. Measure max safe allocatable size (`4 GB` / `5 GB` / `6 GB` / `6.5 GB`) before `vkAllocateMemory` fails or `lmkd` warns.
  3. Verify `VmSwap == 0 kB` under memory pressure!
  - *Caution*: Because KGSL pages are un-swappable, over-allocating beyond `~6.2–6.8 GB` will trigger `lmkd` SIGKILL faster than `malloc()` — MUST pair with conservative budget + graceful fallback!

### Mechanism C — **Dynamic Live `VmSwap` Self-Guard** (Zero-Config Anti-Thrash!)
- Currently `quanta_core` sizes its LRU slab once at startup (`init_expert_cache`) and never checks `/proc/self/status` `VmSwap` again!
- **Idea**: Add a lightweight check every 32 tokens (or at end of prompt): read `VmSwap:` from `/proc/self/status`.
  - If `VmSwap > 64 MiB`, shrink logical LRU active slot count by `15%` and call `madvise(..., MADV_DONTNEED)` on the freed tail of `slab_` -> **immediately frees swapped ZRAM pages and snaps back to 0 MiB swap!**
  - Guarantees Tarkh **NEVER** silently degrades to `7 tok/s` when the user opens Chrome/Instagram while Tarkh runs over USB-C!

### Mechanism D — **`MADV_HUGEPAGE` (2 MiB THP) + Zero-Padding Multi-Pool LRU**
- On a `4.5–6.0 GiB` expert slab with 4 KB pages, there are **1.5 million page table entries** -> heavy dTLB misses when jumping across random MoE experts!
- `madvise(slab_, total_bytes, MADV_HUGEPAGE)` (where supported by Android kernel THP / mTHP 64 KB–2 MB) cuts TLB misses dramatically with 0 extra RAM.
- Combined with our newly shipped **Zero-Padding Multi-Pool Exact-Stride LRU (`17c0f1f`)**, Hybrid4L/8L packs **+62.5% more experts per GiB**!

---

## 4. Breaking Past CPU Bandwidth: Adreno 750 OpenCL & Qualcomm Hexagon NPU

| Compute Engine | Real Bandwidth | Best Workload | Status in Tarkh | Key Challenge |
|---|---|---|---|---|
| **CPU 6-Core NEON + i8mm + SDOT** | `~38–46 GB/s` | `B=1` MoE decode, T-MAC LUT, low-latency small GEMV | **Production (`quanta_core`)** | Hits `~42 GB/s` ceiling + thermal throttle at 12W |
| **Adreno 750 GPU (OpenCL)** | **`~55–65 GB/s`** | **Prefill (`pp512` 3×–5× faster!)**, `B=4` verify, dense/shared-expert layers, full GPU decode | Prototype `adreno_cl.hpp` exists (Nov 30) | Need Q2_0_SYM & Q4_K Adreno OpenCL kernels + zero-copy SVM/UMA |
| **Adreno 750 GPU (Vulkan)** | `~50–60 GB/s` | Prefill + UMA pinned memory | Prototype `adreno_vk.hpp` exists | Qualcomm Vulkan compute shader compiler bugs on complex kernels (OpenCL is more reliable on Adreno!) |
| **Qualcomm Hexagon HTP (NPU)** | `~45–60 GB/s` @ **4W** | Sustained prefill & dense/Q4_0 compute with **zero thermal throttling** | Not yet integrated (`ggml-hexagon` reference exists in llama.cpp) | Quant constraints (`Q4_0`/`Q8_0`/`MXFP4`), DSP memory cap per context (`HTP0,HTP1`) |
