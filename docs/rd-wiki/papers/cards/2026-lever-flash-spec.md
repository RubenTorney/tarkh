---
id: 2026-lever-flash-spec
title: "Lever: Speculative LLM Inference on Smartphones (Flash-Backed)"
authors: "Lever Authors"
date: 2026-05-20
venue: arXiv
arxiv_id: "2605.16786"
url: "https://arxiv.org/abs/2605.16786"
tags: [speculative-decoding, flash-offload, smartphone, tree-pruning, arm64, mobile]
quanta_targets: [qwen4exp.hpp, minicpm5.hpp, speculative-decoding]
impact_score: 5
feasibility_mobile: training-free
status: reference
---

# Lever (`arXiv:2605.16786`): Flash-Backed Speculative Decoding on Smartphones

## TL;DR & Core Mechanism
Addresses the exact physical regime Tarkh operates in on 12 GB smartphones running 15–20 GB models from UFS 4.0 flash:
1. **DRAM-Resident Draft Model + Flash-Resident Target Model**: Keeps the tiny drafter (`~50–464 MiB`, e.g., Tarkh's `EAGLE-3 v5` or `Unsloth Dec-7 MTP`) pinned in fast RAM while the target model streams from Flash, amortizing every Flash weight read across multiple verified tokens.
2. **I/O- and Compute-Aware Tree Objective**: Optimizes draft tree width/depth specifically for the Flash-I/O-to-compute ratio rather than GPU FLOPs.
3. **Early-Exit Verification Pruning**: Prunes low-confidence speculative branches early so rejected paths don't trigger unnecessary Flash reads in deeper layers.

## Key Measured Numbers
- Reduces end-to-end smartphone latency by **`2.93×`** vs baseline Flash-offloaded autoregressive decoding and **`1.50×`** vs naive speculative decoding.

## Direct Translation to Tarkh (`quanta_core`)
- **Validates Tarkh's exact v1.3 architecture**: `Unsloth Dec-7 MTP (464 MiB)` / `EAGLE-3 v5 (50 MiB)` + `SuffixDrafterV5` resident in RAM (`vk_lock` / `mlock`) verifying `Qwen4-35B-A3B-256E-Unpruned (15.4 GiB)` streamed from UFS 4.0!
- **Concrete Future Optimization (Confidence-Gated Draft Length)**: When MTP/EAGLE-3 top-1 draft probability drops below a calibrated threshold `p_min` (e.g., `< 0.35`), **stop drafting early** at token `j < k` instead of blindly emitting low-probability tokens that trigger extra UFS expert loads during MoE verification! (Zero retraining, ~15 lines in `spec_draft_mtp`!)
