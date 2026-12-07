---
id: 2026-minimax-mflashkv
title: "MFlashKV: Direct 4 KiB NVMe/SSD KV-Cache Offloading for MiniMax-M4"
authors: "MiniMax Systems Team"
date: 2026-12-04
venue: Technical Release (MiniMax-M4 / MSA2 Ecosystem)
arxiv_id: ""
url: "https://github.com/MiniMax-AI/MiniMax-M4"
tags: [minimax, kv-offload, ssd, nvme, ufs, 4kb-page, io-uring, zero-copy]
quanta_targets: [kv-offload, ram-lock, minicpm5.hpp, qwen4exp.hpp, inkling2.hpp]
impact_score: 5
feasibility_mobile: training-free
status: analyzed
---

# MFlashKV (MiniMax-M4 SSD KV Offloading)

## TL;DR & Core Mechanism
Pairs directly with **MSA2** in MiniMax-M4 to decouple KV-cache residency from device memory by offloading cold KV blocks directly to NVMe SSDs (~$1.25/GB) while keeping only hot working-set blocks + compressed index keys in fast memory:
- Aligns every sparse KV block to an exact **4 KiB storage page** (`16 tokens × 256 dims × FP8 = 4,096 B`), eliminating read amplification on flash NAND!
- Bypasses OS page-cache duplication/thrashing via direct block-aligned I/O queues (`mflashkv_target.ko` on datacenter GPUs; equivalent to `O_DIRECT` / aligned `pread` / `io_uring` on Android UFS 4.0).
- Overlaps async flash reads with the 2-layer lookahead compute window so storage latency stays off the critical path.

## Key Equations & Measured Numbers
- **Datacenter replay (768 concurrent sessions)**: matched the **all-HBM median latency (`14.2 ms/token`)** while offloading the majority of historical KV cache to standard NVMe SSDs.
- **Zero read amplification**: 4 KiB block alignment ensures every sparse block fetch reads exactly 1 physical flash page.

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- **UFS 4.0 on Galaxy S24 Ultra is a 4 KiB-page NVMe-class Flash SSD!** (`~2.0–3.5 GB/s` random/multi-queue read via `pread` with `io_threads=2`).
- Currently, our `quanta_core` KV cache lives in swappable `RssAnon` (or disk-backed `/slots/` snapshots only between sessions). At `16K–128K` context, KV `RssAnon` steals `300–900 MiB` from our Vulkan-locked MoE expert slab and triggers Android ZRAM swap (`298 MiB` observed at 16K on `MiniCPM5-Hybrid8L`!).
- **Tarkh UFS-FlashKV Design**:
  - Store cold KV blocks in a **4 KiB-aligned sparse backing file** (in app cache dir, opened with `posix_fadvise(..., POSIX_FADV_DONTNEED)` after writes so Linux page cache never bloats `File` RSS and never fights `lmkd`!).
  - Fetch Top-k selected 4 KiB / 8 KiB KV blocks via our existing `io_threads=2` async `pread` worker pool triggered **2 layers ahead (`h=2`)**.
  - Math check on S24 Ultra: `k = 64` blocks × `8 KB` = `512 KB/layer` -> at `1.5 GB/s` UFS 4.0 multi-queue read, that takes **`0.34 ms/layer`** vs `~1.8 ms/layer` compute = **100% hidden behind MoE compute!!**

## Concrete Experiment Proposal
- Build a standalone micro-benchmark in `quanta_core/test_kernels.cpp` measuring 2-thread `pread` latency on `64 × 4 KB` and `64 × 8 KB` aligned KV blocks on S24 Ultra UFS 4.0 (with `POSIX_FADV_DONTNEED` vs `O_DIRECT`).
- **Go/No-Go Metric**: `64 × 4–8 KB` aligned async fetch completes in **`< 0.8 ms`** (fully hidden under 1–2 MoE layers' `1.5–3.0 ms` compute time) with **`0 MiB` page-cache bloat**.
