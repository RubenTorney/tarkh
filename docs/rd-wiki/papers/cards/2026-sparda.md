---
id: 2026-sparda
title: "SparDA: Sparse Decoupled Attention for Efficient Long-Context LLM Inference"
authors: "Yaosheng Fu, Guangxuan Xiao, Xin Dong, Song Han, Oreste Villa"
date: 2026-06-03
venue: arXiv
arxiv_id: "2606.04511"
url: "https://arxiv.org/abs/2606.04511"
tags: [sparse-attention, lookahead, forecast-projection, kv-offload, prefill, song-han]
quanta_targets: [kv-offload, sparse-attn, lookahead, minicpm5.hpp, qwen4exp.hpp]
impact_score: 4
feasibility_mobile: post-train
status: analyzed
---

# SparDA: Sparse Decoupled Attention

## TL;DR & Core Mechanism
Addresses two bottlenecks of sparse long-context inference: (1) KV cache offloading latency over PCIe/storage, and (2) `O(T^2)` sparse-selection overhead during long prefill.
- Introduces a lightweight **Forecast Projection** learned on layer `n-1` to predict the next layer's Top-k KV block selection *before* layer `n` starts, overlapping host/storage KV transfer with layer `n-1` FFN/MoE compute.
- Decouples sparse block selection from dense attention execution to keep prefill selection sub-quadratic.

## Key Equations & Measured Numbers
- Cited directly by MiniMax MSA2 (Section 5) alongside InfiniGen & HiSparse as the leading lookahead-projection approach for KV offloading.
- Demonstrates that a tiny linear forecast adapter (`W_forecast`, `<0.1%` params) bridges cross-layer representation drift much better than raw index reuse (`overlap_layer`), enabling near-lossless prefetched sparse decoding.

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- **Synergy with our Rock Station `2× RTX 3090` Distillation Pipeline**:
  - We ALREADY train ultra-tiny cross-layer adapters (`<10 MiB`) on our 2×3090 in <20 minutes (like our `MiniCPM5` `h=2` MoE expert predictor and EAGLE-3 draft heads!).
  - If training-free `x'_{n-2}` lookahead loses ~10% on RULER-MK needle retrieval (as MSA2 Table 5 showed: `81.8% -> 70.2%`), a tiny per-layer **SparDA Forecast linear adapter** (`d_embd -> r -> d_embd`, rank `r=64`, total **<8 MiB** across all layers!) trained on 2K long-context calibration samples on 1× RTX 3090 can recover `~98%+` Top-k KV block recall for **both** `MiniCPM5` and `Qwen4`!

## Concrete Experiment Proposal
- After testing training-free `x'_{n-2}` KV lookahead on `MiniCPM5-Hybrid8L`, measure Top-k block recall vs oracle. If recall `< 88%` at 32K, train a low-rank (`r=64`, ~6 MiB Q4) SparDA forecast projection on GPU 0 in 15 min via KL alignment and store it as an optional companion `.pack`!
