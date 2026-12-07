---
id: 2026-hisparse-indexcache
title: "HiSparse & IndexCache: Hierarchical KV Cache Management and Cross-Layer Index Reuse"
authors: "Zhiqiang Xie, Christos Kozyrakis et al. (HiSparse); Yushi Bai et al. (IndexCache)"
date: 2026-06-01
venue: arXiv / SGLang & vLLM Systems (2026)
arxiv_id: ""
url: "https://github.com/sgl-project/sglang"
tags: [sparse-attention, kv-offload, hierarchical-cache, index-reuse, lru, critical-path]
quanta_targets: [kv-offload, sparse-attn, lookahead, minicpm5.hpp, qwen4exp.hpp]
impact_score: 4
feasibility_mobile: training-free
status: analyzed
---

# HiSparse & IndexCache

## TL;DR & Core Mechanism
Two complementary 2026 serving-system designs for sparse attention:
1. **HiSparse (SGLang / Kozyrakis Lab)**: Keeps the full authoritative KV history in cheaper slower memory (host DRAM / SSD) while retaining only a small **fixed-size hot working-set buffer** in fast memory. On every decode step, dynamically detects cache hits/misses on Top-k KV blocks and fetches only the **missing** blocks (avoiding re-transferring hot blocks like system prompt / attention sinks / recent turns!).
2. **IndexCache (vLLM)**: Exploits cross-layer similarity of sparse attention indices (`index_topk_freq`) to skip computing Top-k index scoring on alternating layers, cutting indexer FLOPs and index-key memory by `2×–4×`.

## Key Equations & Measured Numbers
- **Important Caveat Proven by MSA2 (Section 3.3.2 & Appendix D)**: Blindly reusing `I_{n-1}` across *all* layers (`overlap_layer ~60%`) collapses hard multi-key retrieval (RULER-MK). **Hybrid rule**: only reuse indices on layers with empirically high `overlap_layer` (or use `x'_{n-2}` through layer `n`'s own query projection as MSA2 does, achieving `>80%` training-free!).
- **HiSparse Hit-Rate Caching**: Combining Top-k block selection with an **in-RAM LRU KV-block cache** (just like Tarkh's MoE Expert LRU Slab!) eliminates 70–90% of UFS/host block transfers because adjacent decode tokens attend to largely overlapping KV blocks!

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- **Unified Vulkan-Locked LRU Cache for BOTH MoE Experts AND Hot KV Blocks!**
  - In `quanta_core`, we already perfected zero-padding exact-stride LRU slab caches backed by non-swappable Vulkan KGSL `HOST_CACHED` UMA (`VkLockedSlabPool`).
  - Applying HiSparse's **fixed-size hot KV block LRU buffer** (e.g., `256` hot 16-tok blocks/layer = `~32–64 MiB` total in Vulkan-locked RAM!) means:
    1. Attention sinks + system prompt + recent tokens + frequently-reused code symbols stay **100% RAM-resident (`0` UFS reads!)**.
    2. Only the ~5–15% *newly activated* cold KV blocks on a topic shift get prefetched asynchronously from UFS 4.0 2 layers ahead!
    3. Peak KV RAM stays strictly bounded (`O(1)` vs context length!) from `4K` all the way to `128K`!

## Concrete Experiment Proposal
- Measure consecutive-token Top-k KV block overlap on `MiniCPM5-Hybrid8L` across a 16K coding session (OpenCode trace). If consecutive-step overlap `> 85%`, a tiny `64 MiB` Vulkan-locked KV-block LRU + UFS backing file eliminates `> 85%` of UFS reads during 128K decoding!
