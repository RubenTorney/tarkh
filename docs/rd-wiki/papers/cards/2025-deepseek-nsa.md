---
id: 2025-deepseek-nsa
title: "Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention"
authors: "Jingyang Yuan, Huazuo Gao, Damai Dai et al. (DeepSeek-AI)"
date: 2025-02-16
venue: ACL 2025
arxiv_id: "2502.11089"
url: "https://arxiv.org/abs/2502.11089"
tags: [deepseek, sparse-attention, nsa, sliding-window, compression, block-selection, hardware-aligned]
quanta_targets: [sparse-attn, kv-offload, minicpm5.hpp, qwen4exp.hpp, inkling2.hpp]
impact_score: 4
feasibility_mobile: training-free
status: analyzed
---

# DeepSeek Native Sparse Attention (NSA)

## TL;DR & Core Mechanism
Splits long-context attention into **3 parallel hardware-aligned branches** combined by learned gates:
1. **Compressed Coarse-Grained Tokens**: Block-level summary tokens capturing global context (`l = 32`, stride `d = 16`).
2. **Selected Fine-Grained Blocks**: Exact attention over the Top-`n` highest-scoring KV blocks (`l' = 64`, `n = 16` = 1024 tokens), scored directly from the compressed branch's attention weights (zero separate indexer overhead!).
3. **Local Sliding Window**: Exact dense attention over the most recent `w = 512` tokens so local syntax/code/tool-call formatting never loses precision.

## Key Equations & Measured Numbers
- Matches or beats full dense attention on general + long-context + reasoning benchmarks while delivering **`9×` forward**, **`6×` backward**, and **`11.6×` decoding** speedups at `64K` context.
- Proves the critical engineering rule for **any** mobile sparse attention: **always pin `[Attention Sinks (16–64 tok)] + [Local Sliding Window (256–512 tok)] + [Top-k Retrieved Blocks (1024–2048 tok)]`**.

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- **Exact Mobile Token Budget Formula for Training-Free Sparse Attention on Existing Models**:
  - Pin **Sink (32 tokens)** + **Local Window (512 tokens)** permanently in RAM + select **Top-k = 64–96 blocks of `B = 16` tokens (`1024–1536` tokens)** from history (`total active KV = 1,568–2,080` tokens regardless of whether context is `16K`, `32K`, or `128K`!).
  - Notice why this is *especially* lethal on `Qwen4-35B-A3B`: **75% of Qwen4's layers are ALREADY linear-time Gated DeltaNet (`O(1)` state)** — only **10 out of 40 layers** are Full Attention! Making just those **10 full-attention layers** block-sparse gives **near-constant `O(1)` decode speed up to `128K` context** on a 12 GB phone!

## Concrete Experiment Proposal
- Prototype training-free `Sink(32) + Window(512) + Top-k(64×16)` sparse attention specifically on **Qwen4's 10 full-attention layers** (zero impact on the 30 DeltaNet layers!) and test needle-in-a-haystack + OpenCode multi-file context @ `32K` on S24 Ultra.
