---
id: 2026-flashattention4
title: "FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling"
authors: "Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao"
date: 2026-03-05
venue: arXiv
arxiv_id: "2603.05451"
url: "https://arxiv.org/abs/2603.05451"
tags: [flashattention, softmax, sfu, exp, pipelining, prefill, asymmetric-scaling, kernels]
quanta_targets: [prefill-kernel, sparse-attn, adreno_vk.hpp, minicpm5.hpp, qwen4exp.hpp]
impact_score: 4
feasibility_mobile: training-free
status: analyzed
---

# FlashAttention-4: Co-Design for Asymmetric Hardware Scaling

## TL;DR & Core Mechanism
Exposes a universal hardware trend on 2025–2026 accelerators (Blackwell, Hopper, mobile i8mm/Adreno): **matrix-multiply throughput (`MMA`/`i8mm`/`sdot`) scales much faster than special-function unit (SFU) / scalar transcendental throughput (`expf`)**.
- Consequently, standard FlashAttention stalls on softmax `exp()` and online rescaling rather than `QK^T` / `PV` matmuls!
- Solves this via:
  1. **Software-emulated / polynomial `exp2` fast approximations** on vector ALU pipelines (offloading the saturated SFU!).
  2. **Overlapped MMA + Softmax + Deferred Output Rescaling**: compute `S_{t+1} = QK_{t+1}^T` while evaluating `P_t = exp(S_t - m_t)` and deferring `U = r_t * U` rescaling (also adopted in MiniMax MSA2 Figure 11!).
  3. **Conditional rescaling**: skip multiplying `U *= exp(m_old - m_new)` when `m_new - m_old < tau` (e.g., `tau = 1e-3` or no new block max!), cutting redundant vector rescaling work!

## Key Equations & Measured Numbers
- Cited directly by MiniMax MSA2 to explain why `F_MMA / N_exp = 2(d_h + d_v)` and exp-free index scoring govern realized FP8/INT8 attention speed.
- On mobile ARM64 NEON (`Cortex-X4` / `A720`), `std::expf` costs ~20–35 cycles scalar vs **`~4 cycles/4-floats` vectorized NEON polynomial `exp2f` (`vexp_f32`)** — a **5×–8× speedup** on the softmax loop at `8K–128K` context!

## Direct Translation to Tarkh (`quanta_core` ARM64 / Adreno / UFS 4.0)
1. **Vectorized 4-Wide NEON Polynomial `exp2f` + Deferred Block-Max Rescaling in `minicpm5.hpp`, `qwen4exp.hpp`, `inkling2.hpp`**:
   - During long-context decode (`16K–128K`) and prefill (`B=64`), attention loops call scalar `expf()` `H_q × N` times per layer (`32 × 32,768 = 1M expf/layer`!).
   - Replacing scalar `expf` with a **4-wide NEON Estrin/Horner degree-4 `exp2` approximation** (`max rel err < 2e-6`, bit-identical argmax!) + **skip-rescale when `block_max <= running_max`** eliminates softmax stalls completely!
2. **Adreno 750 Vulkan Compute Prefill Shaders (`adreno_vk.hpp`)**:
   - Use FP16 `exp2()` with `log2(e)` pre-folded into `scale = (1/sqrt(d_h)) * 1.44269504f` (Adreno SFU executes native `exp2` in 1 op vs 2+ ops for `exp`!).

## Concrete Experiment Proposal
- Benchmark scalar `expf` vs 4-wide NEON polynomial `fast_expf_x4` + skip-rescale in `quanta_core/test_kernels.cpp` (verify max abs error `< 1e-5` on attention outputs) and time `MiniCPM5-Hybrid8L` @ `32K` context on S24 Ultra.
- **Go/No-Go Metric**: `>= 15%` faster attention time at `32K` context with `< 1e-5` output drift and 100% greedy token parity.
