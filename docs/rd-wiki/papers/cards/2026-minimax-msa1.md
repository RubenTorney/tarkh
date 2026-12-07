---
id: 2026-minimax-msa1
title: "MiniMax Sparse Attention (MSA)"
authors: "Xunhao Lai, Weiqi Xu, Yufeng Yang et al. (MiniMax)"
date: 2026-06-11
venue: arXiv
arxiv_id: "2606.13392"
url: "https://arxiv.org/abs/2606.13392"
tags: [minimax, sparse-attention, gqa, block-sparse, long-context]
quanta_targets: [sparse-attn, prefill-kernel, minicpm5.hpp]
impact_score: 4
feasibility_mobile: architecture-next
status: analyzed
---

# MiniMax Sparse Attention (MSA v1)

## TL;DR & Core Mechanism
Powers **MiniMax-M3 (1M context)**. Introduces the foundational two-branch GQA block-sparse attention paradigm:
- Sequence partitioned into contiguous blocks of `B = 128` tokens.
- Per GQA group, a lightweight single-head **Index Branch** (`q_i^I, k_j^I` in `d_I`) scores each block by `s_{i,b} = max_{j in B_b} <q_i^I, k_j^I>/sqrt(d_I)` and selects `TopK(s_{i,b}, k)`.
- **Main Branch** executes exact softmax attention only over the union of selected blocks + local block.
- Trained via detached KL distillation from Main Branch attention probabilities on selected tokens (avoiding dense O(N²) teacher!).

## Key Equations & Measured Numbers
- **Speedup on H800 @ 1M context**: **`~14.2×` prefill** and **`~7.6×` decoding** over dense FlashAttention while preserving full-attention quality across 1M tokens.
- **Bottlenecks revealed at frontier scale** (solved by MSA2): small GQA group (`G=16`) forced large `B=128` KV-outer blocks, separate K/V inflated KV cache, token-level index keys bottlenecked prefill at >256K, and synchronous indexing + KV load sat on the critical path.

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- **Single-Head Max-Logit Ranking Identity**: For a single index head per GQA group (`H_I = 1`), the `LSE` normalizer is a constant offset across all blocks for a given query, so **raw-logit `max` ranking is mathematically 100% identical to softmax probability ranking** — zero `expf()` needed!
- **Mobile GQA Block Size Lesson**: On ARM64 CPU (unlike GPU MMA tiles that require `G=128`), `B = 16` or `B = 32` tokens fits directly inside L1/L2 cache (`32–64 KB`) with zero tile-padding penalty, making fine-grained block selection *easier* on mobile CPUs than on GPUs!

## Concrete Experiment Proposal
- Use the single-head GQA raw-logit max-ranking identity directly when implementing training-free per-KV-head block selection on `MiniCPM5` (`H_kv=4`, `G=8`) and `Qwen4` (`H_kv=2`, `G=8`).
