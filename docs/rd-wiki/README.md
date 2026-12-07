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

---

## Snapshot — `exp/v1.3-rd` Status (2026-12-07)

### Shipped on `exp/v1.3-rd` (Verified & Committed)
1. **Commit `e6d9eb1` (`v1.3a`)**:
   - `MiniCPM5` Partial-Prefix LCP KV Reuse (`12.8×`–`15.7×` faster multi-turn TTFT, `0.00e+00` diff on x86-64).
   - Parallel batched F32 router (`dot_f32_f32_4r_bn`), parallel prefill norms/quant/RoPE, 2-pass fused GQA-4x, zero-spill ARM64 `T-MAC Q2_0` & `i8mm Q4_K`, AVX2-256 `Q2_0` -> **`+35.3%` Rock Station `pp256`, `+8.3%`–`+10.5%` S24 Ultra cold `pp529/553`**.
   - Full OpenAI/llama.cpp sampling parity (`repeat_penalty`, `frequency_penalty`, `presence_penalty`, `logit_bias`, 64-bit `seed`).
2. **Commit `17c0f1f` (`v1.3b`)**:
   - **`Qwen4` 33 MiB Dual In-RAM Recurrent Prefix Checkpoints** (`q4_prompt_ckpt_` before `<think>` + `q4_sys_ckpt_` after system prompt + 8 KB EAGLE-3 sync): **`11.46×` faster multi-turn TTFT** & **`12.46×` faster brand-new-chat system-prompt TTFT**, **100% character-for-character bit-exact**!
   - **`MiniCPM5` Zero-Padding Multi-Pool Exact-Stride LRU** (`minicpm5.hpp`): fixes `2.0 GiB` Q4_K padding waste on Hybrid4L/8L -> **`+62.5%` more hot experts per GiB**, keeps `T-MAC` active at `>=75%` per-pool residency, mathematically deadlock-free (`<=25%` prefetch + `<=50%` batch pin). Verified `math_exact=True | code_exact=True` at `0 / 1800 / 2800 / 4800 MiB`.
   - **`MiniCPM5` Adaptive Suffix Burst** (`8 → 16 → 24` with `mlen>=8` probe + 12-step cooldown): cut wasted math drafts by **93%** (`107 → 8`) while accelerating code edits (`+18%`–`+45%`, `0 MiB` extra RAM).

### Active Compute Jobs (Rock Station — `2× RTX 3090 24 GiB`)
- **Completed (GPU 0)**: `Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf` (`15.42 GiB`, **0% pruned**, `EN PPL = 9.5319`, `ML PPL = 11.6206`, **6/6 live quality**).
- **Completed (GPU 0)**: `qwen4-eagle3-256e-unpruned-chat-s12k-v5.pack` (`50.15 MiB` S12K EAGLE-3 drafter, `s1=50.60%`, `top3=65.12%`, `E_lin=1.93`).
- **Running (GPU 1)**: `MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf` (384 steps over 1,024 diverse ML8+Chat seqs, at step `288/384`, `kl = 0.1117`, finishes ~19:00 CET).

### Hardware Constraints Ledger (Post-Purge `+545 GiB` Reclaimed!)
- **Galaxy S24 Ultra (`SM_S928B`)**: 12 GB LPDDR5X (`10.82 GiB` kernel `MemTotal`, **`7.40 GiB` physical `MemAvailable` after `am kill-all`**), Snapdragon 8 Gen 3, Adreno 750 GPU (**`6.00+ GiB` non-swappable Vulkan KGSL `HOST_CACHED` UMA proven at `23.56–30.25 GB/s`!**), Hexagon HTP NPU, UFS 4.0.
- **Rock Station (`ssh gpu`)**: 2× RTX 3090 24 GiB, `/` **`101 GiB` free**, `/mnt/ssd` **`370 GiB` free**.
- **Local Laptop**: `/` **`107 GiB` free** (always stream Rock Station -> S24 Ultra directly with `ssh gpu cat | adb exec-in cat`).
