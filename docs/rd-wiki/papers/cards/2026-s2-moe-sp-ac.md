---
id: 2026-s2-moe-sp-ac
title: "S²-MoE & MoE-SpAc: Routing-Aware Self-Speculative Decoding and Expert Prefetching for Edge MoE"
authors: "Huang et al. (Peking University, S²-MoE); S. Li, J. Lin, D. Ge, Y. Ye et al. (MoE-SpAc)"
date: 2026-08-18
venue: arXiv
arxiv_id: "2608.15018"
url: "https://arxiv.org/abs/2608.15018"
tags: [moe, speculative-decoding, expert-prefetch, expert-budgeting, edge, llama-cpp]
quanta_targets: [qwen4exp.hpp, minicpm5.hpp, speculative-decoding, ufs-prefetch]
impact_score: 5
feasibility_mobile: training-free
status: backlog
---

# S²-MoE (`arXiv:2608.15018`) + MoE-SpAc (`arXiv:2603.09983`) + MoE-Spec (`arXiv:2602.16052`)

## TL;DR & Core Mechanism
Naively combining Speculative Decoding with offloaded MoE models on edge devices often *slows down* verification because `T` draft tokens activate a much wider union of experts, exploding DRAM/Flash expert traffic. This cluster of 2026 papers solves the exact MoE-speculation bottleneck:
1. **Routing-Aware Adaptive Speculative Expansion (S²-MoE)**: Dynamically stops expanding the draft tree / caps `--spec-k` when marginal expert-loading cost exceeds expected accepted-token gain.
2. **Reuse-Aware Expert Gating / Expert Budgeting (S²-MoE & MoE-Spec `2602.16052`)**: During verification of `T` tokens, constrains or prioritizes experts already warm in DRAM/LRU cache (or limits total unique experts per verification step), raising compute density per loaded byte dramatically.
3. **Speculative Lookahead as Expert Prefetch Sensor (MoE-SpAc `2603.09983` & SP-MoE `2510.10302`)**: Uses draft tokens from the cheap drafter (e.g., MTP / EAGLE-3 / Suffix) as an advance sensor to predict upcoming expert activations and asynchronously prefetch them from Flash/CPU into DRAM before verification reaches that layer!

## Key Measured Numbers
- **S²-MoE** (implemented on `llama.cpp`, `github.com/angerybob/S2-MoE`): up to **`5.3×` peak speedup** (**`~2.0×` avg**) over autoregressive edge MoE decoding.
- **MoE-SpAc**: hides offload stalls via training-free speculative utility estimation + async prefetch/eviction unification.

## Direct Translation to Tarkh (`quanta_core/qwen4exp.hpp` & Strata SM_86)
- **Immediate S24 Ultra Win for `Qwen4-35B-A3B-256E-Unpruned` (`15.4 GiB` UFS-streamed) + Unsloth Dec-7 MTP**:
  - When verifying `T = 1 + k` tokens (`k = 2 → T = 3`), naive `top_k = 8` routing across `3` tokens can pull `18–22` distinct experts from UFS 4.0 per layer (`2.5×` the I/O of `T = 1`!).
  - **Idea A (Batch Union + Async Pre-Submit in `qwen4exp.hpp`)**: Deduplicate all unique experts across the `T` draft tokens at layer `l` (and lookahead layer `l+1` using pre-MoE residual!) before submitting a single coalesced async `pread` batch — maximizing UFS 4.0 queue depth (`QD=8–16`)!
  - **Idea B (Adaptive `--spec-k` Throttle)**: When `Qwen4` runs from UFS 4.0 (cache hit rate `< 60%`), dynamically throttle draft length `k` based on trailing acceptance rate (`accept_ema < 1.2 → k=1`, `>= 1.8 → k=2`, `>= 2.6 → k=3`) so low-entropy code/JSON gets max speedup while high-entropy prose avoids paying `2.5×` UFS expert blowup!
  - **Idea C (Strata SM_86 RTX 3090)**: In VRAM-resident Qwen4 (`10,240` experts in `24 GB`), expert deduplication + grouped MoE GEMM (`T = 3..8` tokens sharing the same expert weight load!) turns memory-bound GEMV into Tensor-Core GEMM — directly boosting decode throughput!
