---
id: 2024-infinigen-kivi-quarot
title: "InfiniGen (OSDI'24), KIVI (2-bit KV) & QuaRot (Hadamard Outlier Rotation)"
authors: "Wonbeom Lee et al. (InfiniGen); Zirui Liu et al. (KIVI); Saleh Ashkboos et al. (QuaRot)"
date: 2024-06-28
venue: OSDI 2024 / ICML 2024 / NeurIPS 2024
arxiv_id: "2406.19707"
url: "https://arxiv.org/abs/2406.19707"
tags: [kv-offload, kv-quantization, hadamard, rotation, outlier-free, prefetch, kivi, quarot, infinigen]
quanta_targets: [kv-offload, quant-lut, lookahead, minicpm5.hpp, qwen4exp.hpp, inkling2.hpp]
impact_score: 5
feasibility_mobile: training-free
status: prototyped
---

# InfiniGen + KIVI + QuaRot (Foundational KV & Rotation Triad)

## TL;DR & Core Mechanism
Three foundational 2024 papers whose ideas compose directly with 2026 MiniMax MSA2 on mobile:
1. **InfiniGen (`arXiv:2406.19707`, OSDI'24)**: Speculatively prefetches offloaded KV entries for layer `n` during layer `n-1` by projecting layer `n-1`'s hidden state with partial SVD/skewed query-key matrices (`W_Q, W_K`) — the direct ancestor of MiniMax MSA2's 2-layer lookahead!
2. **KIVI (`arXiv:2402.02750`)**: Proves **Keys have channel-wise outliers** while **Values have token-wise outliers**. Quantizing **Key per-channel** and **Value per-token** to **2 bits** (keeping a tiny residual window of `R = 32–128` recent tokens in FP16) shrinks KV cache **4×–8×** with near-zero quality loss and **zero training**!
3. **QuaRot (`arXiv:2404.00456`)**: Applies fast `O(d log d)` Walsh-Hadamard orthogonal rotations (`H`) to activations, weights, and KV vectors to smear outliers uniformly across all channels — enabling lossless 4-bit (and cleaner 2-bit!) quantization.

## Key Equations & Measured Numbers
- **Already Shipped in `quanta_core`**:
  - Hadamard rotation (`had=3`) active in `Qwen4ExpEngine` + `K8V4` (`--kv-k8v4`) asymmetric KV quantization!
  - `Q4` RAM-resident KV in `Inkling-2-Mini` (`128K` context with `0` spill at `19.3 tok/s`!).
- **Unlocked Opportunity (Hadamard-Rotated `K4V2` / `K4V4` on `MiniCPM5` & `Qwen4`!)**:
  - `MiniCPM5-Hybrid8L` currently stores KV in higher precision (`~298 MiB` at 16K!), which triggered ZRAM swap during our 16K OpenCode benchmark!
  - Applying **online Walsh-Hadamard rotation + KIVI-style `K4V4` (or `K4V2` on cold blocks + `K8V4` on last 512 tokens)** cuts `MiniCPM5` 16K KV cache from `~298 MiB` to **`~75–110 MiB` (`0.0 MiB` swap!)** — completely training-free!

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
- **Immediate Quick Win (`< 1 day` in `minicpm5.hpp`)**:
  - Port `Qwen4ExpEngine`'s battle-tested `--kv-k8v4` (and add `--kv-k4v4` / `--kv-k4v2` with online FWHT rotation on `K` & `V`!) into `MiniCpm5Engine`!
  - On `MiniCPM5-Hybrid8L` (`5.74 GiB` Vulkan-locked) running OpenCode at `16K–32K` context: cutting KV `RssAnon` by `2×–4×` keeps `VmSwap = 0.0 MiB` EVEN at `32K` context without even needing UFS offloading yet!
- **Combined Stack with MiniMax MSA2**: `Hadamard K4V4` + `MSA2 2-Layer Lookahead 4 KB UFS Offload` -> **`128K` context on `MiniCPM5-15B` AND `Qwen4-35B-256E` in `< 32 MiB` KV RAM**!

## Concrete Experiment Proposal
- Port `--kv-k8v4` and Hadamard `--kv-k4v4` into `quanta_core/minicpm5.hpp`, verify PPL drift `< 0.05` on `MiniCPM5-Hybrid8L-1KChat` on Workstation, and benchmark `16K` OpenCode session on S24 Ultra (`VmSwap: 298 MiB -> 0.0 MiB`, decode speed `+15%–30%`!).
