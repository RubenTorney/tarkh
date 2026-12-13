# Tarkh v2.0 Native Container Format (`TARKH001`) & Runtime Memory Architecture

> **Author:** [Ruben Torney](https://rubentorney.com) · **Format Magic:** `TARKH001` · **License:** Apache-2.0 (Specification)

**`.tarkh` (`TARKH001`)** is Tarkh's open, self-contained, zero-code-execution binary weight container engineered specifically for memory-bandwidth-limited **ARM64 (`NEON / SDOT / i8mm`)**, **Adreno Vulkan UMA**, and **x86-64 (`AVX2 / FMA`)** edge devices. It combines hardware-prepacked **Tarkh Vector Quantization (`TVQ`) + `PV-Tuning`**, an automatic **Quanta Hot-Expert RAM Pool**, and a **`256K` long-context KV stack** so 15B–35B sparse MoE models run offline on consumer smartphones and Raspberry Pi 5 without expert pruning or vocabulary truncation.

---

## 1. File Layout & Zero-Code Security

```text
[ 8 bytes ] Magic: "TARKH001"
[ 8 bytes ] Little-endian uint64 JSON header length (H)
[ H bytes ] UTF-8 JSON manifest (model config, embedded tokenizer, tensor names, shapes, TVQ codes, byte offsets)
[ padding ] 64-byte aligned raw tensor payloads (direct zero-copy mmap or Quanta Pool pread)
```

- **Zero executable code**: Pure JSON metadata + 64-byte aligned numeric payloads (no pickle, no Python runtime).
- **Self-contained single bundle**: Embeds weights, per-tensor quantization manifests, model hyperparameters, and tokenizer directly inside one `.tarkh` file.
- **0% Expert Pruning & Exact Full Vocabulary**: All four Tarkh v2.0 flagships keep **100% of original MoE experts** (`256/256` on Qwen4-35B, `160/160` on MiniCPM5-15B, `128/128` on Inkling-2-Mini) and compute **exact full-vocabulary logits**.

---

## 2. Per-Role Mixed-Precision Quantization (`TVQ + PV-Tuning`)

Unlike uniform scalar quantization, `TARKH001` allocates precision explicitly by tensor role and refines codebooks/scales end-to-end with **`PV-Tuning`**. On ARM64 NEON, every `TVQ` codebook decodes 16 centered `INT8` weights directly inside registers via a single `vqtbl1q_s8` lookup feeding `vdotq_s32` (`SDOT`) or `vmmlaq_s32` (`i8mm SMMLA`), verified to **`0-ULP` parity** across ARM64 and x86-64 `AVX2`:

| Code | Bits / Weight | Primary Role in Tarkh v2.0 |
|---|---:|---|
| **`TVQ2`** | `2.0 bpw` | High-capacity routed MoE experts (vector-quantized codebooks + fused ARM64/AVX2 dequant-GEMV) |
| **`TVQ2p5`** | `2.5 bpw` | Sensitive MoE experts, Qwen4 Attention / DeltaNet SSM / Shared Experts |
| **`TVQ3`** | `3.0 bpw` | MiniCPM5 Attention & Shared Experts, Qwen4 LM Head (`248K` vocab), Nanbeige Attention & Protected MLPs |
| **`TVQ4`** | `4.0 bpw` | MiniCPM5 / Inkling-2 / Nanbeige LM Heads |
| **`INT8`** (`int8row`) | `8.0 bpw` | Token Embeddings (per-row affine scaled `INT8`) |
| **`BF16` / `F32`** | `16–32 bpw` | MoE Routers, RMSNorm / LayerNorm weights, Conv1D, biases, and looped transition gates |

### Frozen v2.0 Flagship Artifacts & Exact SHA-256 Fingerprints

| Champion Artifact | Exact Byte Size | Effective bpw | SHA-256 |
|---|---:|---:|---|
| `Qwen4-35B-A3B-Tarkh-v2.tarkh` *(+`5.07 GiB` `qwen4_ple.tarkh`)* | `9,438,519,104 B` (`8.79 GiB`) | `2.15` | `f235e31f2547ca7f4f4991e2ecd104a295dafc96bd765d2cd09986b68214af39` |
| `Inkling-2-Mini-Tarkh-v2.tarkh` | `7,120,386,240 B` (`6.63 GiB`) | `2.18` | `177db60e03358885160a2f5f04f7837bf3dfc8ac81028df42c99ae1a40ee242c` |
| `MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh` | `4,342,055,296 B` (`4.04 GiB`) | `2.31` | `eeeb70d4d12413637a71045dc6b68e746b61774499aebf286cd5c520874770c9` |
| `Nanbeige4.3-3B-Tarkh-v2.tarkh` | `1,770,403,840 B` (`1.65 GiB`) | `3.40` | `48b77df364a4b51d96610a90f710fe0046c1fc4342dcbfd6c7db5ab44e60ee51` |

### Why Tarkh v2.0 Ships Uncompromised Full-TVQ `Qwen4-35B` (and Holds `S` Compression for v2.1)

During Tarkh v2.0 development, we evaluated a compact `7.52 GiB` `Qwen4-S` variant that compressed cold non-code MoE experts down to 1-bit weights to shrink the file further for `<12 GB` phones. Empirical quality evaluation showed a severe multi-step arithmetic regression (**`GSM8K` dropped from `73.0%` to `10.0%`**), so the 1-bit `Qwen4-S` experiment was quarantined and withheld from v2.0.

Following Tarkh's **Zero Quality Regression** commitment:
- **Tarkh v2.0 ships only the uncompromised `8.79 GiB` full-TVQ `Qwen4-35B-A3B-Tarkh-v2.tarkh`** (`73.0%` GSM8K-200, **`94.0%` GSM8K-50 & `26/26 (100% TC16 + Math10)`** at `K=6 + EMNLP 2026 Eq. 4`, `76.3%` MMLU, `15/16` Tool-Calling, `96.7%` BF16 4-bench retention), relying on the automatic **Quanta Hot-Expert RAM Pool** (`0%` quality loss), **`TARKH-MFlashKV-Edge v2`**, **20/80 work-stealing `ThreadPool`**, and **native `.tarkh` PLE RAM cache with parallel `QD=6` `::pread()`** to run smoothly up to `256K` on 12 GB phones and `128K` on Raspberry Pi 5.
- On **8 GB smartphones**, **`MiniCPM5-15B-A2.5B-Tarkh-v2` (`4.04 GiB`)** is the recommended 0%-pruned MoE champion, fitting 100% resident in RAM.
- 1-bit binary FWHT in Tarkh v2.0 is reserved strictly for lossless **`TARKH-BinKV Q4×K1`** sparse KV prescoring inside `TARKH-MFlashKV-Edge v2` (which never alters model weights). Any future compact `Qwen4-S` variant in v2.1 targets `>=1.5 bpw` (`TVQ1.5`), protecting code & math experts and clearing a strict `GSM8K >= 70%` gate.

---

## 3. Quanta Hot-Expert RAM Pool (`RssAnon` + Zero-Pollution `::pread()` Bypass)

Standard OS `mmap()` thrashes Linux/Android `kswapd` and triggers OOM / LMKD / iOS Jetsam kills whenever a large MoE model exceeds ~75–80% of available RAM. Tarkh v2.0 solves this automatically inside `quanta_core/quanta_expert_pool.hpp` with **zero CLI opt-in flags**:

- **Automatic Activation Policy**:
  - **>=16 GB devices** (when the `.tarkh` file fits comfortably below `78%` of safe usable RAM): remains **100% inactive** — full-RAM instant resident `mmap` with zero overhead.
  - **Memory-constrained devices** (`8–12 GB` Android smartphones, `8–12 GB` iPhones, `8 GB` Raspberry Pi 5): automatically activates the explicit **Quanta Hot-Expert RAM Pool**.
- **How It Works (0-ULP Bit-Exact)**:
  1. **Pinned `RssAnon` Hot Pool**: Keeps dense core weights + the hottest Zipf-ranked MoE experts pinned in explicit anonymous RAM (`RssAnon`) protected from page-cache eviction, with post-compute LFU-Aging promotion (zero extra disk I/O).
  2. **Zero-Pollution `::pread()` Cold Bypass**: Cold expert misses and Qwen4's `5.07 GiB` `qwen4_ple.tarkh` Per-Layer Embedding rows are read directly via `::pread()` followed by interior-clamped `POSIX_FADV_DONTNEED` on Linux/Android (or dedicated `F_NOCACHE` file descriptors on Apple iOS/macOS) so cold reads never bloat the OS page cache or trigger swap cliffs.
  3. **Cross-Platform Safety Floors**: Reads real `MemAvailable` on Linux/Android (`1,350 MiB` safety floor) and real `os_proc_available_memory()` on iPhone/iOS (strict `512 MiB` Jetsam safety floor).

---

## 4. Long-Context Architecture: `TARKH-MFlashKV-Edge v2` (`0.5K → 256K`, Zero Opt-In)

Tarkh v2.0 replaces upfront monolithic KV allocation with **`TARKH-MFlashKV-Edge v2`** — enabled **100% automatically (zero CLI flags required)** across **all 4 `.tarkh` models** and **Android (`f2fs`), iOS (`APFS`), Raspberry Pi 5, and Tarkh Desktop**:

1. **Lazy Geometric KV Allocation**: KV caches start at a compact initial footprint (`6.1–72.5 MiB` at `0.5K`) and grow geometrically on demand up to **`262,144` (`256K`)** tokens, eliminating multi-gigabyte upfront RAM reservations.
2. **`Block-16 BinKV-Q4` + `K8V4` Sparse Prescoring & Shared-Parallel Verification**: Stores Keys in symmetric `INT8` and Values in `INT4`, indexes each 16-token block with an orthonormal rotated 1-bit FWHT signature (`Block-16 BinKV-Q4`), prescores across all cores in parallel, and verifies top-`K` blocks against exact KV entries (`+13.9×` speedup at `128K` on `MiniCPM5-15B` via Shared-Parallel Block-16!).
3. **`4 KiB`-Aligned Native `f2fs` / `APFS` Unlinked Spill**: Cold KV blocks spill automatically to unlinked, `4 KiB`-aligned temporary flash slabs (`f2fs` on Android, `APFS` on iOS/macOS, NVMe/ext4 on Linux/Pi 5) — leaving zero stray temp files even on unexpected power loss, and avoiding OS page-cache bloat.
4. **Verified `0-ULP` Parity & Vault-7 Recall Proof**:
   - **`0-ULP` (`0.000000e+00`) bit-exact parity** verified across all 4 frozen `.tarkh` checkpoints covering fresh `MFlashKV`, `.kvcache` save/restore interop, truncate/partial restore, and `128K`.
   - **Vault-7 `6,146`-token Needle-in-a-Haystack (`67%` spilled to disk)**: Recalls exact **`AMBER-FALCON-9421`** (`100%`) while slashing read amplification by **`95.6×`** (**`1,559.23 → 16.30 MiB`**).
5. **Persistent `.kvcache` Prefix Caching (`TKVC0001`)**: Saves verified conversation KV checkpoints atomically to storage (2-file / 4 GiB LRU) and restores multi-turn sessions in **`159 ms` on Galaxy S24 Ultra (`46.7×` faster TTFT)** and **`34.9 ms` on Raspberry Pi 5 (`49.2×` faster TTFT)**.
6. **Lazy Vision (`0 ms` / `0 MiB` Boot)**: Qwen4's bundled `0.57 GiB` (`586 MiB`) 27-layer ViT `mmproj` ships inside the 1-Click Turnkey Bundle but stays completely unmapped (`0 ms` startup, `0 MiB` RAM) until the first image is sent.

### Measured `TARKH-MFlashKV-Edge v2` KV RAM Reduction (`Galaxy S24 Ultra 12 GB`, Zero Opt-In)

| Champion (`.tarkh`) | `128K` KV RAM (`MFlashKV` vs Dense) | `128K` Speed (`pp \| tg`) | `256K` KV RAM (`MFlashKV` vs Dense) | `256K` Speed (`pp \| tg`) |
|---|---|---|---|---|
| **`Qwen4-35B-A3B`** | **`170.5 MiB`** vs `1,130 MiB` (**`-85.0%` / `-960 MiB`**) | **`59.9 \| 17.0 t/s`** *(Pi 5: `7.96 t/s` JSON, `70.6 MiB`, `0` swap)* | **`260.9 MiB`** vs `2,260 MiB` (**`-88.5%` / `-2.0 GiB`**) | **`49.9 \| 11.2 t/s`** *(1st 256K 35B MoE on 12 GB phone)* |
| **`MiniCPM5-15B-A2.5B`** | **`253.4 MiB`** vs `1,597 MiB` (**`-84.1%` / `-1.31 GiB`**) | **`46.8 \| 11.7 t/s`** *(`+13.9×` Block-16)* | **`394.5 MiB`** vs `3,194 MiB` (**`-87.6%` / `-2.73 GiB`**) | **`28.6 \| 8.2 t/s`** |
| **`Inkling-2-Mini`** | **`384.6 MiB`** vs `2,464 MiB` (**`-84.4%` / `-2.03 GiB`**) | **`31.9 \| 9.9 t/s`** | — | — |
| **`Nanbeige4.3-3B`** | **`978.1 MiB`** vs `10,032 MiB` (**`-90.3%` / `-8.84 GiB`**) | **`19.1 \| 1.5 t/s`** *(previously impossible on 12 GB)* | — | — |
