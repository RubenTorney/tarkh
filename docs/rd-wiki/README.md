# Tarkh Mobile R&D Semantic Wiki (`exp/v1.3-rd`)

> **Living knowledge base** on private branch `exp/v1.3-rd` (do **not** merge blindly to public `main`).
> Goal: make local 15B–35B MoE coding & reasoning on smartphones (**USB-C OpenCode / Claude Code / Cline + daily chat**) feel instantaneous, zero-swap, zero-hallucination, and progressively faster every release.

---

## Navigation

| Doc | Focus | Key Takeaways |
|---|---|---|
| [01 — Hardware Roofline, RAM Locking & ZRAM](./01-hardware-roofline-and-ram.md) | SD 8 Gen 3 roofline (`76.8 GB/s`), Android `lmkd`/`kswapd`, Vulkan KGSL `HOST_CACHED` UMA, OpenCL & Hexagon NPU | Why hard-locking 10 GB on 12 GB OneUI triggers `lmkd`; how to lock **~6.5–7.2 GB zero-swap** + reach **40–60 tok/s** via GPU/NPU + MTP |
| [02 — Engine & Kernels Log (Waves 7–13b)](./02-engine-and-kernels-log.md) | Every kernel, prefill, cache, sampling & speculative experiment | Verified wins (`12.8×`–`15.7×` LCP TTFT, `11.5×`–`12.5×` Qwen4 33 MiB Recurrent Checkpoint, `+62%` Dual-Pool LRU slots) + dead ends |
| [03 — Models, Pruning & Quantization Pareto](./03-models-and-quantization.md) | `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini` | Today's **`Qwen4-256E-Unpruned`** (`EN PPL 9.53`, 0% pruned, 6/6 live) & **`MiniCPM5-Hybrid8L`** (`Val PPL 8.53`, 9.4/10 live) + **Zipf Mixed-Bit MoE** |
| [04 — Speculative Decoding & Dec-7 Unsloth MTP](./04-speculative-decoding-and-mtp.md) | MTP (Dec 4 vs **Dec 7**), EAGLE-3 S12K Tree-4, DFlash2, DSpark, Adaptive Suffix Burst | **Dec-7 Unsloth Qwen4 MTP** hits `0.85/0.68/0.55 = 3.07 tok/step` (+57% over EAGLE-3!) — stripping duplicate `embd/output` + `SymQ2` shrinks it to **~250 MiB**! |
| [05 — Next Breakthroughs & Experiment Roadmap](./05-next-breakthroughs-roadmap.md) | Prioritized R&D queue (S24 Ultra, Rock Station 2×3090, Colab) | Exact hypotheses, Go/No-Go metrics, and test protocols |
| [06 — Research Papers Knowledge Base (`papers/`)](./papers/README.md) | Queryable SQLite FTS5 + BM25 paper DB (`bin/tarkh-papers.py`) | **MiniMax MSA2 (`2612.07395`)**, MFlashKV, SparDA, HiSparse, FlashAttention-4, NSA, EAGLE-3, T-MAC, InfiniGen/KIVI/QuaRot mapped to `quanta_core` |

---

## Snapshot — `exp/v1.3-rd` Status (2026-12-07)

### Shipped on `exp/v1.3-rd` (Verified & Committed / Ready)
1. **Commit `e6d9eb1` (`v1.3a`)**:
   - `MiniCPM5` Partial-Prefix LCP KV Reuse (`12.8×`–`15.7×` faster multi-turn TTFT, `0.00e+00` diff on x86-64).
   - Parallel batched F32 router (`dot_f32_f32_4r_bn`), parallel prefill norms/quant/RoPE, 2-pass fused GQA-4x, zero-spill ARM64 `T-MAC Q2_0` & `i8mm Q4_K`, AVX2-256 `Q2_0` -> **`+35.3%` Rock Station `pp256`, `+8.3%`–`+10.5%` S24 Ultra cold `pp529/553`**.
   - Full OpenAI/llama.cpp sampling parity (`repeat_penalty`, `frequency_penalty`, `presence_penalty`, `logit_bias`, 64-bit `seed`).
2. **Commit `17c0f1f` (`v1.3b`)**:
   - **`Qwen4` 33 MiB Dual In-RAM Recurrent Prefix Checkpoints** (`q4_prompt_ckpt_` before `<think>` + `q4_sys_ckpt_` after system prompt + 8 KB EAGLE-3 sync): **`11.5×–12.9×` faster multi-turn & new-chat TTFT**, **100% character-for-character exact**!
   - **`MiniCPM5` Zero-Padding Multi-Pool Exact-Stride LRU** (`minicpm5.hpp`): fixes `2.0 GiB` Q4_K padding waste -> **`+62.5%` more hot experts per GiB**, keeps `T-MAC` active, mathematically deadlock-free.
   - **`MiniCPM5` Adaptive Suffix Burst** (`8 → 16 → 24`, `mlen>=8` probe): cuts wasted math drafts by **93%** while keeping code-edit bursts at `0 MiB` RAM.
3. **`v1.3f`–`v1.3h` (Vulkan KGSL Lock + Stripped Dec-7 MTP + Native OpenAI Tools + App v1.3.0)**:
   - **`VkLockedSlabPool` (`--vk-lock`, default ON on Android)**: locks up to **`6.06 GiB`** in non-swappable Vulkan KGSL `HOST_CACHED` UMA (`-95%` swappable `RssAnon`, `0 kB` swap!), verified live on `MiniCPM5-Hybrid4L` (`5,233M`), `MiniCPM5-Hybrid8L` (`5,876M`), `Qwen4-96E` (`4,540M`), and **`Qwen4-256E-Unpruned` (`15.42 GiB`, `6,064M` locked, `10.60 tok/s` Python + Dec-7 MTP on 12 GB S24 Ultra!)**.
   - **Native OpenAI `tools` + `tool_calls` (`http_server.hpp`)**: parses Hermes JSON, Qwen4 XML, MiniCPM5 `<function name=...><![CDATA[...]]>`, and bare JSON tool calls for **OpenCode, Claude Code, Cline, and Roo Code**!
4. **`v1.3j`–`v1.3k` (MiniMax MSA2 + Qwen4 Native 40-Tensor QSA + Apple AAA App UI & Vision Photo Compression)**:
   - **MiniMax MSA2 (`arXiv:2612.07395`) + K8V4 (`minicpm5.hpp`)**: Live S24 Ultra `MiniCPM5-Hybrid8L` hits **`14.12 t/s` @ 8K (`2.91×` vs FP16)**, **`15.69 t/s` @ 16K (`pp=30.1 t/s`, `8%` KV)**, and **`12.84 t/s` @ 32K (`pp=28.8 t/s`, `5%` KV)** with **100% Needle PASS** (`8K/16K/32K`) and **`8.8/10`** live 5-prompt quality!
   - **Qwen4 Native 40-Tensor QSA + 2D Parallel Attn (`qwen4exp.hpp`)**: Live S24 Ultra `Qwen4-256E-Unpruned + Dec-7 MTP` (`15.4 GiB` on 12 GB phone) jumps **`+20.6%` @ 8K (`5.82 → 7.02 t/s`)**, hits **`pp=28.0 / tg=6.56 t/s` @ 16K** (100% Needle PASS), **`14.13 t/s` (`65.3%` MTP acc)** on 4K code edit, and **`8.9/10`** live 5-prompt quality (`10/10` Python, `9.5/10` C++ Debug)!
   - **Apple AAA `quanta_app` UI, 120Hz Motion & On-Device Vision Photo Compression (`tarkh-v1.3.0-android-arm64.apk`, 22.6 MB)**: `QuantaMotion` spring curves + staggered entrances + Hero lightbox + streaming paragraph bloom + 1-tap Camera + native Android `ImageCompressor.kt` (`Eco 768px / Optimal 1024px / HD 1536px`) + auto `--kv-k8v4 --kv-sparse-k 64` in `EngineProcess.kt` (`flutter analyze` 0 issues, **35/35 tests PASS**)!
   - **16-Paper FTS5 Research Knowledge Base (`bin/tarkh-papers.py`)**: Indexed MSA2, MFlashKV, SparDA, HiSparse, FlashAttention-4, DeepSeek NSA, EAGLE-3, T-MAC, InfiniGen/KIVI/QuaRot, PyramidKV, DuoAttention, ShadowKV, MobileMoE, S²-MoE/MoE-SpAc, and Lever.

### Completed Champion Models (Rock Station `2× RTX 3090`, Staged in `/mnt/ssd/tarkh-release-staging/`)
- **`Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`** (`15.42 GiB`, **0% pruned**, `EN PPL = 9.5319`, `ML PPL = 11.6206`, **6/6 live quality**, verified on 12 GB S24 Ultra!).
- **`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf`** (`464.2 MiB`, lossless strip of Unsloth Dec-7 MTP, **`1.92×` CPU speedup**, `67.4%` acc, `+42%–51%` faster than EAGLE-3 on S24 Ultra Python!).
- **`MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf`** (`5.743 GiB`, **0% pruned**, **`KLD = 0.2332` (`-31.0%` vs `v1.2.0`!)**, strict BST + exact math!).

### Hardware Constraints Ledger (Post-Purge `+545 GiB` Reclaimed!)
- **Galaxy S24 Ultra (`SM_S928B`)**: 12 GB LPDDR5X (`10.82 GiB` kernel `MemTotal`, **`7.40 GiB` physical `MemAvailable` after `am kill-all`**), Snapdragon 8 Gen 3, Adreno 750 GPU (**`6.00+ GiB` non-swappable Vulkan KGSL `HOST_CACHED` UMA proven at `23.56–30.25 GB/s`!**), Hexagon HTP NPU, UFS 4.0.
- **Rock Station (`ssh gpu`)**: 2× RTX 3090 24 GiB, `/` **`101 GiB` free**, `/mnt/ssd` **`370 GiB` free**.
- **Local Laptop**: `/` **`107 GiB` free** (always stream Rock Station -> S24 Ultra directly with `ssh gpu cat | adb exec-in cat`).
