---
id: 2024-pyramidkv
title: "PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling"
authors: "Zefan Cai, Yichi Zhang, Bofei Gao, Yuliang Liu, Tianyu Liu, Keming Lu, Wayne Xiong, Yue Dong, Baobao Chang, Junjie Hu, Wen Xiao"
date: 2024-06-04
venue: arXiv
arxiv_id: "2406.02069"
url: "https://arxiv.org/abs/2406.02069"
tags: [kv-compression, sparse-attention, pyramidal-budget, long-context, training-free]
quanta_targets: [minicpm5.hpp, qwen4exp.hpp, inkling2.hpp, sparse-attn]
impact_score: 4
feasibility_mobile: training-free
status: evaluated
---

# PyramidKV: Dynamic KV Cache Compression based on Pyramidal Information Funneling

## TL;DR & Core Mechanism
Uniform KV-cache budgets across layers waste memory and bandwidth in upper layers while starving lower layers. PyramidKV identifies **Pyramidal Information Funneling**:
1. **Lower layers** exhibit broad, dispersed attention over syntax and local structure — requiring a larger KV budget.
2. **Upper layers** funnel information sharply onto massive activations, sinks, and a handful of critical retrieval tokens — needing far fewer KV entries.
3. **Linear / Pyramidal Budget Allocation**: Given an average budget `k_avg`, allocate `k_l` linearly decreasing from `k_0 > k_avg` down to `k_{L-1} < k_avg`.

## Key Measured Numbers
- Matches full-KV accuracy on **LongBench** and **Needle-in-a-Haystack** while keeping only **`12%`** of the KV cache.
- Under extreme `0.7%` KV budgets, beats uniform baselines (H2O / SnapKV) by up to **`+20.5` pts** on TREC.
- **Direct Tarkh Confirmation**: Our own Phase-1 MiniCPM5-Hybrid8L GPU probe (`dec 7, 2026`) independently reproduced this exact funneling: intra-block attention entropy `H_block` dropped monotonically from **`0.896` at Layer 00** to **`0.619` at Layer 27**!

## Direct Translation to Tarkh (`quanta_core`)
- In `minicpm5.hpp` (`28` full-attention layers) and `inkling2.hpp`, `--kv-sparse-k K` currently uses a uniform `K` across layers.
- Layer-adaptive tapering (e.g., `1.25×K` on bottom third, `1.0×K` on middle, `0.75×K` on top third — or tighter `0.5×K` on top layers) is a zero-training drop-in that preserves early-layer syntax dispersion while cutting upper-layer attention bandwidth another ~15–25% at 32K–64K contexts.
- Caution for needle retrieval: verify on multi-depth 16K–32K NIAH because some upper retrieval heads in MiniCPM5 / Qwen4 still fire sharply on exact needle blocks (pair with DuoAttention head-importance awareness before aggressively starving top layers).
