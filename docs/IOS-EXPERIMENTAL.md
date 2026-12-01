# Experimental iOS / iPhone Portability Guide

> **Status: Experimental (untested on physical iOS hardware).**
> `quanta_core` is written in zero-dependency C++17 + ARM64 NEON (`vdotq_s32`) and has been made source-portable to Apple Silicon / iOS (`#if defined(__APPLE__)`), with the caveats below.

## What Already Works Out of the Box on ARM64 iOS

1. **Zero-Spill ARM64 NEON Kernels (`kernels.hpp`, `batch_kernels.hpp`)**:
   - All hot kernels (`PackedQ4_0`, `Q2_0`, `IQ1_XS`, `IQ1_XXS`, `matvec_q8_0_k64`, `step_batch` 4×4 GEMM) use standard ARMv8.2-A `arm_neon.h` intrinsics (`vdotq_s32`, `vcvt_f32_f16`, `vfmaq_f32`) which execute natively on Apple A15 / A16 / A17 Pro / A18 Pro CPUs (often at **50–68 GB/s** LPDDR5X bandwidth).
2. **Apple Performance-Core Threading (`pool.hpp`)**:
   - Under `#if defined(__APPLE__)`, `detect_fast_cpus()` queries `sysctlbyname("hw.perflevel0.physicalcpu")` to target Apple's Performance cores (P-cores), and `pin_current_thread()` requests `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`.
3. **POSIX Memory & Paged KV Spill (`gguf.hpp`, `kv_store.hpp`, `calibrate.hpp`)**:
   - `mmap(MAP_PRIVATE)` for GGUF weights and unlinked `mmap(MAP_SHARED)` for NAND KV spill work natively on Darwin/APFS. Linux-only `posix_fadvise` and `/proc/meminfo` are cleanly guarded with `#if defined(__APPLE__)` (`hw.memsize`).
4. **Device Auto-Calibration (`calibrate.hpp`)**:
   - Automatically sweeps P-core thread counts on a 64 MiB DRAM read benchmark and computes optimal `threads`, `ctx`, and `kv_ram_hot` on any iPhone model.

## Key iOS Platform Constraints to Know

1. **No Subprocess Spawning (`fork`/`exec`)**:
   - Unlike Android (where `quanta_app` spawns `libquanta_core.so` as an isolated child process), iOS forbids launching child executables.
   - On iOS, compile `quanta_core` as a static library (`bin/build-ios-experimental.sh` → `libquanta_core.a`) and invoke `QuantaHttpServer` on a background `std::thread` inside the iOS app process (listening on `127.0.0.1:<port>`), or expose a C-ABI entrypoint via Dart FFI.
2. **iOS Jetsam RAM Limits**:
   - `Inkling-2-Mini-Tarkh-Apex-Speed-K6.gguf` is **6.39 GiB** (`Inkling-2-Mini-Tarkh-REAP-80E-K4.gguf` is **4.27 GiB**).
   - Requires an **iPhone 15 Pro / 16 Pro / 16 Pro Max (8 GB RAM)** with the `com.apple.developer.kernel.increased-memory-limit` entitlement enabled in Xcode, relying on `mmap` demand paging + `PagedKvStore` APFS NAND spill (`--kv-ram-hot 4096`).
   - 6 GB iPhones may hit Jetsam on 6.4 GiB models unless an even smaller quant is used.
3. **GPU Prefill Backend (Metal Roadmap)**:
   - On Android, `quanta_core` uses runtime Vulkan 1.3 (`adreno_vk.hpp`) for zero-copy UMA GPU prefill.
   - On iOS, `QC_HAS_VULKAN` automatically compiles out to a clean no-op stub (`CPU-only` mode). Adding a Metal compute kernel matching `shaders/gemm_packed_q4_0.comp` is straightforward (~120 LOC `.metal` + Objective-C++ wrapper) since Apple Silicon is true Unified Memory Architecture.

## Building on macOS (Experimental)

```bash
chmod +x bin/build-ios-experimental.sh
./bin/build-ios-experimental.sh
```
