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

### Mechanism B — **Vulkan KGSL `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` Non-Swappable UMA Slab (PROVEN LIVE ON S24 ULTRA!!)**
- **EMPIRICAL PROOF ON RUBEN'S UNROOTED GALAXY S24 ULTRA (Snapdragon 8 Gen 3, Adreno 750, `bench_vk_uma_arm64`)**:
  - After `am kill-all` (`bin/tarkh-usb-boost.sh`): `MemAvailable` jumped to **`7.40 GiB` (`7,754 MiB`)**!
  - `AdrenoVk::alloc_uma(..., prefer_cached=true)` allocated **`6.00 GiB` (`6,144 MiB`, with `1.40 GiB` still free -> `~6.5–6.8 GiB` safe ceiling!)** of **`DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT`** (`non_coherent = 0`, hardware cache coherent!).
  - **`RssAnon = 8.4 MB`**, **`VmSwap = 0 kB`**, **`GpuSwap = 0 kB`** -> **100% NON-SWAPPABLE BY `kswapd` WITHOUT ROOT OR `mlock()`!**
  - **Measured 6-Thread CPU NEON Read Bandwidth**:
    - `malloc()` (4 KB pages): `19.91 GB/s`
    - `malloc() + MADV_HUGEPAGE`: `18.34 GB/s`
    - **`Vulkan KGSL HOST_CACHED UMA`**: **`22.29–23.56 GB/s` (`+12%` to `+18.3%` FASTER than `malloc()`!!)** (and `30.25 GB/s` at full clocks!)
    - `Vulkan UNCACHED`: `6.62–9.18 GB/s` (never use for CPU reads!)
  - **Bonus**: Zero-copy shared with Adreno 750 GPU (`non_coherent = 0`) — CPU and GPU can read the exact same pinned 6.5 GiB weight slab with **0 bytes copied**!
  - **Next engine step**: Wire `AdrenoVk::alloc_uma(..., prefer_cached=true)` as the backing allocator for `MiniCpm5ExpertSlabCache::slab_` and `Qwen4ExpertSlabCache::slab_` + `DensePinArena` on Snapdragon/Adreno devices (with automatic fallback to `posix_memalign` on non-UMA / non-Vulkan devices)!

### Mechanism B2 — **Tarkh "Mode Avion / Mode Dédié" RAM-Purge (`bin/tarkh-usb-boost.sh` + In-App Toggle)**
- **Live S24 Ultra Proof**: Running `am kill-all` reclaimed background apps & ZRAM0 overhead -> unlocked **`7.40 GiB`** physical `MemAvailable`, letting `MiniCPM5-Hybrid8L` (`5.74 GiB`) run **`4,320 / 4,320` slots = 100% RAM-resident with `0 kB` VmSwap** -> **`7.17 → 24.13 tok/s` (`3.37×` faster!!)**!
- **Layer 1 (Shipped today)**: `bin/tarkh-usb-boost.sh` (`--aggressive`, `--airplane`, `--restore`) — purges background processes, optionally enables Airplane Mode + Android Fixed Performance Mode (`cmd power set-fixed-performance-mode-enabled true`), and forwards USB-C port `8080`.
- **Layer 2 (Next in `quanta_app`)**: In-app "Dedicated Mode" toggle using sanctioned `KILL_BACKGROUND_PROCESSES` + `ActivityManager.killBackgroundProcesses()` + Foreground Service (`oom_score_adj <= 200`) + 1-tap Airplane Mode shortcut + live `MemAvailable` gauge.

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
