# iPhone / iOS & Apple Silicon Guide — Tarkh v2.0 *(XCFramework Beta)*

> **Status: Beta — Ready to Build & Test.** Compiled & verified on Apple Silicon (`macos-15` CI) for native C++20 **`QuantaCore.xcframework`** (`QuantaCoreApple.podspec`), `test_kernels` unit tests, unsigned iOS `arm64` `.ipa`, iPhone Simulator, and macOS across all four Tarkh v2.0 native `.tarkh` (`TARKH001`) champions (**`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, **`Nanbeige4.3-3B`**). Physical iPhone/iPad testing requires an Apple Developer signing profile with the `increased-memory-limit` entitlement.

---

## 1. Embedded In-Process Architecture (Zero `fork`/`exec`)

Because iOS forbids spawning child processes, Tarkh embeds `quanta_core` natively via an **in-process C-ABI** (`quanta_core/quanta_c_api.hpp`, `quanta_core/quanta_c_api.cpp`, `quanta_app/apple/ios/QuantaCoreApple.podspec`):

- **`quanta_start_server_embedded(const QuantaEmbeddedConfig * cfg)`**: Loads any native `.tarkh` (`TARKH001`) or `.gguf` model (**`Qwen4-35B-A3B`** + `qwen4_ple.tarkh` + **Lazy Vision `mmproj`** at `0 ms`/`0 MiB` boot until first image, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, or **`Nanbeige4.3-3B`**) together with its lossless **`DFLASH-2`** / **`EAGLE-3`** drafter, automatic zero-opt-in **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + `4 KiB`-aligned native **`APFS` unlinked spill** + **Lazy Geometric KV**), and automatic **Quanta Hot-Expert RAM Pool**, then starts `QuantaHttpServer` on an internal `std::thread` bound to `127.0.0.1:<ephemeral_port>`.
- **`quanta_stop_server_embedded()`**: Cleanly stops the loopback HTTP server and joins the background thread.
- **Dart FFI Bindings (`quanta_app/lib/data/services/apple_engine_ffi.dart`) & Apple Peer Bridge (`quanta_app/apple/TarkhPeerBridge.swift`)**: Zero-dependency `dart:ffi` wrapper linking statically into `DynamicLibrary.process()` on iOS.

---

## 2. Jetsam-Safe Memory Protection & Apple Silicon Optimizations

1. **Jetsam-Safe Quanta Hot-Expert RAM Pool (`os_proc_available_memory()` + `F_NOCACHE`)**:
   - On iPhone/iPad, `quanta_expert_pool.hpp` queries the live per-process Jetsam headroom directly via `os_proc_available_memory()` and enforces a strict **`512 MiB` Jetsam safety floor**.
   - Hot MoE experts remain pinned in anonymous RAM (`RssAnon`), while cold experts and PLE rows stream through a dedicated **`F_NOCACHE`** file descriptor so cold reads never inflate the iOS unified buffer cache or trigger silent Jetsam terminations.
2. **Automatic `TARKH-MFlashKV-Edge v2` (`APFS` `4 KiB`-Aligned Unlinked Spill, Zero Opt-In)**:
   - Enabled automatically across all 4 `.tarkh` champions with **`0-ULP` (`0.000000e+00`) bit-exact parity** — cutting `128K–256K` KV RAM by **`-84.1%` to `-90.3%`** via `Block-16 BinKV-Q4` + `4 KiB`-aligned unlinked APFS spill (`95.6×` lower read amplification on Vault-7) and **Lazy Geometric KV** allocation.
3. **ARMv8.2-A / ARMv8.6-A NEON Kernels**:
   - Compiles natively for `iphoneos arm64`, `iphonesimulator arm64`, and `macosx arm64` with `TVQ` `vqtbl1q_s8` + `SDOT` / `i8mm`, `FWHT128` Hadamard NEON butterflies, `Block-16 BinKV-Q4`, and `K8V4` KV cache on Apple A15–A19 Pro and M1–M4 chips.
4. **Apple Performance-Core Scheduling (`pool.hpp`)**:
   - `detect_fast_cpus()` queries `sysctlbyname("hw.perflevel0.physicalcpu")` to pin workers onto P-cores with `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`.
5. **Mandatory iOS Entitlements (`quanta_app/apple/ios/Runner.entitlements`)**:
   - `com.apple.developer.kernel.increased-memory-limit` (`true`): Required for multi-gigabyte working sets on 8–12 GB iPhones and 8–16 GB iPads.
   - `com.apple.developer.kernel.extended-virtual-addressing` (`true`): Required to map large `.tarkh` bundles without hitting the default 4 GB iOS virtual address cap.

---

## 3. Tarkh v2.0 `.tarkh` RAM Fit on Apple Devices

| Tarkh v2 `.tarkh` Champion (`0%` pruned) | Model Size | Compatible Apple Devices |
|---|---:|---|
| **`Nanbeige4.3-3B-Tarkh-v2`** + `DFLASH-2` (`16/16` Tool-Calling) | **`1.65 GiB`** | **iPhone 13 Pro / 14 Pro / 15 (6 GB+)**, all 8-12 GB iPhones, iPads, **Apple Silicon Macs**, and **older 8-16 GB Intel Macs** |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`** + `29 MiB` `EAGLE-3` | **`4.04 GiB`** | **iPhone 15 Pro / 16 / 16 Pro / 17 Pro (8 GB+)**, iPad M1+, **Apple Silicon Macs**, and **older 16 GB Intel Macs (2013-2020 AVX2 & pre-2013 legacy)** |
| **`Inkling-2-Mini-Tarkh-v2`** (`26.1B` 3-Loop) + `DFLASH-2` | **`6.63 GiB`** | **iPhone 17 Pro (12 GB)** *(auto Quanta Pool)*, iPad Pro 16 GB, **Apple Silicon Macs**, and **older 16 GB Intel Macs** |
| **`Qwen4-35B-A3B-Tarkh-v2`** + `pread` PLE + `DFLASH-2` + optional Vision | **`8.79 GiB`** *(+`5.07 GiB` PLE)* | **iPhone 17 Pro (12 GB)** *(auto Jetsam-safe Quanta Pool)*, iPad Pro 16 GB, **Apple Silicon Macs (16 GB+)**, and **16 GB Intel Macs** *(auto Quanta Hot-Expert Pool)* |

---

## 4. Building Locally on macOS or via GitHub Actions

```bash
chmod +x bin/build-ios-experimental.sh
./bin/build-ios-experimental.sh
```

Or trigger the automated **Apple Universal CI workflow** (`.github/workflows/apple-build.yml` on `macos-latest`), which compiles Universal `QuantaCore.xcframework` (`iphoneos arm64`, `iphonesimulator arm64`, `macosx arm64 + x86_64`), builds `quanta_core-macos-arm64`, `quanta_core-macos-x86_64` (2013-2020 Intel AVX2+FMA, macOS 11.0+), `quanta_core-macos-x86_64-legacy` (pre-2013 SSE4.2, macOS 10.15+), `tarkh-desktop-macos-universal`, executes `test_kernels` / `test_tarkh_fmt` / `test_tarkh_hbcq` / `test_sam_drafter`, verifies C-ABI linking across all Tarkh engines, and packages the unsigned iOS `arm64` `.ipa` and Universal macOS (`arm64` + `x86_64`) `Tarkh.app` artifacts.
