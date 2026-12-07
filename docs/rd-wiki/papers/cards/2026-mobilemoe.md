---
id: 2026-mobilemoe
title: "MobileMoE: Scaling On-Device Mixture of Experts"
authors: "Chen et al. (Meta AI)"
date: 2026-05-28
venue: NeurIPS 2026
arxiv_id: "2605.27358"
url: "https://arxiv.org/abs/2605.27358"
tags: [moe, mobile, scaling-laws, quantization-aware, arm64]
quanta_targets: [model-selection, quantization, minicpm5.hpp, qwen4exp.hpp]
impact_score: 4
feasibility_mobile: architecture-guidance
status: reference
---

# MobileMoE: Scaling On-Device Mixture of Experts

## TL;DR & Core Mechanism
Establishes dedicated on-device MoE scaling laws for smartphone DRAM and bandwidth constraints (`0.3–0.9B` active params, `1.3–5.3B` total params):
1. **Moderate Sparsity Sweet Spot**: Extremely high expert counts with tiny per-expert dims hurt smartphone cache locality and flash streaming; moderate sparsity paired with **fine-grained + shared always-resident experts** maximizes quality per byte read from DRAM/Flash.
2. **4-Stage QAT Recipe**: Combines MoE upcycling/training with quantization-aware training (INT4 weights, low-bit experts) so experts remain robust at 2–4 bits without catastrophic routing drift.

## Key Measured Numbers
- **`1.8–3.8×` faster prefill** and **`2.2–3.4×` faster decode** than iso-footprint dense models (e.g., MobileLLM-Pro) on commodity smartphones at INT4.

## Direct Translation to Tarkh
- Validates Tarkh's flagship hybrid design choices:
  - Keep **dense attention + shared experts** permanently Vulkan-locked (`vk_lock`) at higher precision (`Q4_K` / `Q6_K`), while compressing cold routed experts aggressively (`Q2SymExp` / `IQ2_XXS` / `Q3_K`)!
  - Explains why `MiniCPM5-Hybrid8L` (`2.5B` active, `5.7 GiB` fully resident in `vk_lock`, `0` UFS reads!) crushes larger flash-streamed models on S24 Ultra (`~30+ tok/s` vs `~8–14 tok/s`).
  - Guides future custom Tarkh-distilled sub-6 GB mobile MoEs (e.g., ~1.5B–2.5B active, ~8–12B total with 100% RAM-resident `Q2SymExp` experts + native MSA2 indexer).
