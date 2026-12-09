# Apple Silicon (iOS / iPadOS / macOS) Support Guide — `v1.3.0` *(Experimental · Ready to Test)*

> **Status: Experimental build — ready to test. Compiled & verified on real Apple Silicon (`macos-15` CI) for C++20 `QuantaCore.xcframework`, `35/35` `test_kernels` unit tests, macOS `.app`, unsigned iOS arm64 `.ipa`, and iPhone Simulator across all four engines (`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`). Physical iPhone/iPad testing requires an Apple Developer signing profile (`increased-memory-limit`).**

## Embedded Apple Architecture (Zero `fork`/`exec`)

Unlike Android (where `quanta_app` launches `libquanta_core.so` / `libquanta_core_i8mm.so` as a child executable), iOS forbids spawning child processes. Tarkh solves this cleanly with an **in-process C-ABI** (`quanta_core/quanta_c_api.hpp`, `quanta_core/quanta_c_api.cpp`):

- **`quanta_start_server_embedded(const QuantaEmbeddedConfig * cfg)`**: Loads the GGUF model (**`Nanbeige4.3-3B`**, **`Qwen4-35B-A3B`** + optional `mmproj` Vision, **`MiniCPM5-15B-A2.5B`**, or **`Inkling-2-Mini`**), optional EAGLE-3 (`QE3Q4001`) / DFlash2 (`DF2P`) / MTP drafter, T-MAC `Q2_0_SYM` kernels, and multi-script `--codec` output slicing, then starts `QuantaHttpServer` on an internal `std::thread` bound to `127.0.0.1:<ephemeral_port>`.
- **`quanta_stop_server_embedded()`**: Cleanly stops the loopback HTTP server and joins the background thread.
- **Dart FFI Bindings (`quanta_app/lib/data/services/apple_engine_ffi.dart`) & Apple Peer Bridge (`quanta_app/apple/TarkhPeerBridge.swift`)**: Zero-dependency `dart:ffi` wrapper calling `DynamicLibrary.process()` (iOS static link) or `libquanta_core.dylib` (macOS).
- **Universal Multi-Script `--codec` Slicing**: One single GGUF file supports `full`, `latin`, `cyrillic`, `chinese`, `japanese`, `korean`, `arabic`, `indic`, `code`, or comma-separated combinations (`latin,cyrillic`) to cut active RAM on 8 GB iPhones while preserving 100% bit-exact output.

## Native Apple Silicon Optimizations

1. **ARMv8.2-A NEON + DotProd + FP16 Kernels (`kernels.hpp`, `batch_kernels.hpp`)**:
   - Compiles natively for `iphoneos arm64`, `iphonesimulator arm64`, and `macosx arm64` with `-march=armv8.2-a+dotprod+fp16`.
   - Zero-LUT `Q2_0`, T-MAC `Q2_0_SYM`, `TileQ4_0_4r`, `TileQ4_K_4r`, `Q4_K`/`Q5_K`/`Q6_K`, `FWHT128` Hadamard NEON butterflies, and hybrid `K8V4` KV cache run natively on Apple A15–A19 Pro and M1–M4 CPUs.
2. **Apple Performance-Core Threading (`pool.hpp`)**:
   - `detect_fast_cpus()` queries `sysctlbyname("hw.perflevel0.physicalcpu")` to pin inference workers onto P-cores with `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`.
3. **Mandatory iOS Entitlements (`quanta_app/apple/ios/Runner.entitlements`)**:
   - `com.apple.developer.kernel.increased-memory-limit` (`true`): Required for 2.5–6 GiB active working sets on **8–12 GB iPhones** and **8–16 GB iPads**.
   - `com.apple.developer.kernel.extended-virtual-addressing` (`true`): Required to `mmap` 9–15 GiB Qwen4-35B GGUF files without hitting the default 4 GB iOS VA cap.

## RAM Fit on Apple Devices (`v1.3.0`)

| Model | Active RAM (`VmRSS`) | Compatible Apple Devices |
|---|---:|---|
| **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, **0% pruned**) + `DFlash2` | **~2.5–3.0 GiB** | **iPhone 15 Pro / 16 Pro / 17 Pro (8 GB)**, iPad M1+, all Apple Silicon Macs |
| **`Inkling-2-Mini Tarkh-v3-Turbo / v3-Mobile`** (`3.17–3.27 GiB`) | **~3.3 GiB** | **iPhone 15 Pro / 16 Pro / 17 Pro (8 GB)**, iPad M1+, all Apple Silicon Macs |
| **`Qwen4-35B 96E-Turbo / 96E-BF16-Q4Core`** + `--codec <lang>` | **~4.3–4.7 GiB** | **iPhone 16 Pro Max / 17 Pro (8–12 GB)**, iPad M1/M2/M4, all Apple Silicon Macs |
| **`MiniCPM5-15B-A2.5B 160E-Hybrid8L`** (**0% pruned**) | **~5.7 GiB** | **iPhone 17 Pro (12 GB)**, iPad M1/M2/M4 (8–16 GB), all Apple Silicon Macs |
| **`Qwen4-35B 256E-Unpruned`** / **`Inkling-2-Mini Prism-Max-K6`** | **7.3–10.5 GiB** | **iPad Pro 16 GB** & **all Apple Silicon Macs (16 GB+)** |

## Building Locally on macOS or via GitHub Actions

```bash
chmod +x bin/build-ios-experimental.sh
./bin/build-ios-experimental.sh
```

Or run the automated **Apple Silicon CI workflow** (`.github/workflows/apple-build.yml` on `macos-15`), which compiles `QuantaCore.xcframework`, executes all **`35/35` `test_kernels` unit tests** on real Apple Silicon, verifies C-ABI linking across all four engines, and builds both the unsigned iOS arm64 `.ipa` and macOS `.app` bundles.
