---
id: 2024-shadowkv
title: "ShadowKV: KV Cache in Shadows for High-Throughput Long-Context LLM Inference"
authors: "Hanshi Sun, Li-Wen Chang, Wenlei Bao, Size Zheng, Ningxin Zheng, Xin Liu, Harry Dong, Yuejie Chi, Beidi Chen (ByteDance Seed & CMU)"
date: 2024-10-28
venue: ICML 2025
arxiv_id: "2410.21465"
url: "https://arxiv.org/abs/2410.21465"
tags: [kv-offload, low-rank, sparse-attention, value-offload, long-context]
quanta_targets: [kv-offload, strata-sm86, minicpm5.hpp, qwen4exp.hpp]
impact_score: 4
feasibility_mobile: training-free
status: backlog
---

# ShadowKV: Low-Rank Keys in Fast Memory + Sparse Offloaded Values

## TL;DR & Core Mechanism
Pre-RoPE keys are surprisingly low-rank, whereas values are full-rank and dominate KV-cache bandwidth during long-context decode. ShadowKV splits K and V across the memory hierarchy:
1. **Low-Rank Key Cache + Landmarks in Fast Memory (VRAM / DRAM)**: Projects pre-RoPE keys via SVD into compact low-rank factors plus small chunk landmark keys to accurately score all chunks without touching slow storage.
2. **Offloaded Value Cache (CPU RAM on GPU servers / UFS 4.0 on mobile)**: Keeps full Value chunks in slow backing storage.
3. **Sparse On-the-Fly Value Gathering**: During decoding, computes exact attention over top-`k` selected chunks, fetching *only* the minimal sparse Value blocks (and reconstructing only selected Keys) — completely hiding offload latency.

## Key Measured Numbers
- Enables up to **`6×` larger batch sizes** on A100 GPUs.
- Delivers up to **`3.04×` higher end-to-end throughput** with lossless quality across **RULER**, **LongBench**, and **Needle-in-a-Haystack**.

## Direct Translation to Tarkh (`quanta_core` Mobile & Strata RTX 3090)
- **Strata RTX 3090 (24 GB VRAM)**: On `Qwen4-35B-A3B` with all 10,240 experts resident in `~21.3 GiB` VRAM, only `~2.5 GiB` remains for KV cache at 64K–256K! Offloading Value blocks of the 10 full-attention layers to pinned host DRAM while keeping Qwen4's native 40-tensor QSA compressed keys in VRAM unlocks **256K–1M contexts on a single 24 GB RTX 3090** with zero expert eviction!
- **Mobile (`quanta_core` S24 Ultra 12 GB)**: Directly reinforces our MiniMax MSA2 architecture — keep `Q8_0` compressed index keys in RAM (`~5–30 MiB`) and spill cold `Q4_0` Value blocks to a 4 KB-aligned UFS 4.0 file for `64K–128K` zero-ZRAM-swap mobile context!
