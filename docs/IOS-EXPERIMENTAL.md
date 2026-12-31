# iPhone / iOS & Apple Silicon Guide (Tarkh v2.5, `XCFramework Beta`)

> **Status: Beta (Ready to Build & Test).** Compiled & verified on Apple Silicon (`macos-15` CI) for native C++20 **`QuantaCore.xcframework`** (`QuantaCoreApple.podspec` `2.5.0`), `test_kernels` unit tests (`44/44` PASS, `0.00e+00` parity), unsigned iOS `arm64` `.ipa`, iPhone Simulator, and macOS across all Tarkh v2.5 native `.tarkh` (`TARKH001`) champions (**`MiniCPM-o 5.5`**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, **`Nanbeige4.3-3B`**). Physical iPhone/iPad testing requires an Apple Developer signing profile with the `increased-memory-limit` entitlement.

---

## 1. Embedded In-Process Architecture (Zero `fork`/`exec`)

Because iOS forbids spawning child processes, Tarkh embeds `quanta_core` natively via an **in-process C-ABI** (`quanta_core/quanta_c_api.hpp`, `quanta_core/quanta_c_api.cpp`, `quanta_app/apple/ios/QuantaCoreApple.podspec`):

- **`quanta_start_server_embedded(const QuantaEmbeddedConfig * cfg)`**: Loads any native `.tarkh` (`TARKH001`) or `.gguf` model (**`MiniCPM-o 5.5`** + Official **`DSpark-Q4` (`k=3, pmin=0.55`)** + lossless **`Q8_0-Pad32` Lazy Vision** + `k=6` + 1-Pass `<unit>` Full-Duplex, **`Qwen4-35B-A3B`** + `qwen4_ple.tarkh` + Lazy Vision, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, or **`Nanbeige4.3-3B`**) together with its lossless **`DSpark-Q4` / `DFLASH-2` / `EAGLE-3`** drafter, optional live `.steer` sidecar, automatic zero-opt-in **`TARKH-MFlashKV-Edge v3.2`** (`Block-16 BinKV-Q4` + `4 KiB`-aligned native **`APFS` unlinked spill**), and automatic **Quanta Hot-Expert RAM Pool**, then starts `QuantaHttpServer` on an internal `std::thread` bound to `127.0.0.1:<ephemeral_port>`.
- **`quanta_stop_server_embedded()`**: Cleanly stops the loopback HTTP server and joins the background thread.
- **Native Apple Live Voice & Camera Bridges**: `quanta_app/apple/ios/TarkhLiveCamera.swift`, `TarkhVoiceInput.swift`, and `TarkhVoiceOutput.swift` wire live camera frames, voice capture, and playback directly into `quanta_app`, paired with `apple_engine_ffi_io.dart` (`DynamicLibrary.process()`) and `TarkhPeerBridge.swift`.

---

## 2. Jetsam-Safe Memory Protection & Apple Silicon Optimizations

1. **Jetsam-Safe Quanta Hot-Expert RAM Pool (`os_proc_available_memory()` + `F_NOCACHE`)**:
   - On iPhone/iPad, `quanta_expert_pool.hpp` queries the live per-process Jetsam headroom directly via `os_proc_available_memory()` and enforces a strict **`512 MiB` Jetsam safety floor**.
   - Hot MoE experts remain pinned in anonymous RAM (`RssAnon`), while cold experts and PLE rows stream through a dedicated **`F_NOCACHE`** file descriptor so cold reads never inflate the iOS unified buffer cache or trigger silent Jetsam terminations.
2. **Automatic `TARKH-MFlashKV-Edge v3.2` (`APFS` `4 KiB`-Aligned Unlinked Spill, Zero Opt-In)**:
   - Enabled automatically across all `.tarkh` champions with **`0-ULP` (`0.000000e+00`) bit-exact parity**, cutting `128K-256K` KV RAM by **`-84.1%` to `-90.3%`** via `Block-16 BinKV-Q4` + `4 KiB`-aligned unlinked APFS spill (`95.6x` lower read amplification on Vault-7) and **Lazy Geometric KV** allocation.
3. **ARMv8.2-A / ARMv8.6-A NEON Kernels & Open-Media Prewarm**:
   - Compiles natively for `iphoneos arm64`, `iphonesimulator arm64`, and `macosx arm64` with `TVQ` `vqtbl1q_s8` + `SDOT` / `i8mm` (including v2.5 4Q-Tiled INT8+FP16 Flash-ViT MHA, `B=128` L2/L3 cache-tiled Vision GEMMs, hoisted `i8mm` Vision/DSpark pairs & NEON softmax, plus preemptible `/v1/kv/prewarm` `open_media_prefix`), `FWHT128` Hadamard NEON butterflies, `Block-16 BinKV-Q4`, and `K4V4` / `K8V4` KV cache on Apple A15-A19 Pro and M1-M4 chips.
4. **Apple Performance-Core Scheduling (`pool.hpp`)**:
   - `detect_fast_cpus()` queries `sysctlbyname("hw.perflevel0.physicalcpu")` to pin workers onto P-cores with `pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0)`.
5. **Mandatory iOS Entitlements (`quanta_app/apple/ios/Runner.entitlements`)**:
   - `com.apple.developer.kernel.increased-memory-limit` (`true`): Required for multi-gigabyte working sets on 8-12 GB iPhones and 8-16 GB iPads.
   - `com.apple.developer.kernel.extended-virtual-addressing` (`true`): Required to map large `.tarkh` bundles without hitting the default 4 GB iOS virtual address cap.

---

## 3. Tarkh v2.5 `.tarkh` RAM Fit on Apple Devices

| Tarkh v2.5 `.tarkh` Champion (`0%` pruned) | Model Size | Compatible Apple Devices |
|---|---:|---|
| **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** + `DSpark-Q4` / `EAGLE-3` | **`3.66-4.04 GiB`** | **iPhone 15 Pro / 16 / 16 Pro / 17 Pro (8 GB+)**, iPad M1+, all Apple Silicon Macs |
| **`Inkling-2-Mini-Tarkh-v2.1-S`** (`26.1B` 3-Loop) + `DFLASH-2` | **`5.79-6.63 GiB`** | **iPhone 17 Pro (12 GB)** *(auto Quanta Pool)*, iPad Pro 16 GB, all Apple Silicon Macs |
| **`MiniCPM-o 5.5 · Tarkh v2.5-S`** (Zero PLE) + `DSpark-Q4` + `Q8_0-Pad32` Vision | **`7.59 GiB`** | **iPhone 17 Pro (12 GB)** *(auto Jetsam-safe Quanta Pool)*, iPad Pro 16 GB, **Apple Silicon Macs (16 GB+)** |
| **`Qwen4-35B-A3B-Tarkh-v2.1-M`** + `pread` PLE + `DFLASH-2` + optional Vision | **`7.96 GiB`** *(+`5.07 GiB` PLE)* | **iPhone 17 Pro (12 GB)** *(auto Jetsam-safe Quanta Pool)*, iPad Pro 16 GB, **Apple Silicon Macs (16 GB+)** |

---

## 4. Building Locally on macOS or via GitHub Actions

```bash
chmod +x bin/build-ios-experimental.sh
./bin/build-ios-experimental.sh
```

Or trigger the automated **Apple Silicon CI workflow** (`.github/workflows/apple-build.yml` on `macos-15`), which compiles `QuantaCore.xcframework`, executes `test_kernels` (`44/44`) on real Apple Silicon, verifies C-ABI linking across all Tarkh v2.5 engines, and packages the unsigned iOS `arm64` `.ipa` and macOS `.app` artifacts.
