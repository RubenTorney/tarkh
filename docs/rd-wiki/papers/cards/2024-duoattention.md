---
id: 2024-duoattention
title: "DuoAttention: Efficient Long-Context LLM Inference with Retrieval and Streaming Heads"
authors: "Guangxuan Xiao, Jiaming Tang, Jingwei Zuo, Junxian Guo, Shang Yang, Haotian Tang, Yao Fu, Song Han (MIT HAN Lab)"
date: 2024-10-14
venue: ICLR 2025
arxiv_id: "2410.10819"
url: "https://arxiv.org/abs/2410.10819"
tags: [kv-cache, retrieval-heads, streaming-heads, long-context, sparse-attention]
quanta_targets: [minicpm5.hpp, qwen4exp.hpp, inkling2.hpp, kv-offload]
impact_score: 5
feasibility_mobile: lightweight-calibration
status: backlog
---

# DuoAttention: Retrieval Heads vs. Streaming Heads

## TL;DR & Core Mechanism
Not all attention heads need long-range KV memory. DuoAttention splits every layer's KV heads into two classes via a lightweight synthetic-needle calibration pass:
1. **Retrieval Heads** (typically `25–50%` of heads): Track long-range dependencies and exact factual recall; keep full (or MSA2-sparse) historical KV cache.
2. **Streaming Heads** (remaining `50–75%` of heads): Attend almost exclusively to **attention sinks** (first `~32` tokens) + **local sliding window** (`~256` recent tokens); store ONLY a tiny constant-size ring buffer KV cache (`O(1)` memory!).

## Key Measured Numbers
- Cuts long-context KV memory **`2.55×` (MHA)** and **`1.67×` (GQA)** with near-zero accuracy loss on RULER / LongBench / NIAH.
- Speeds up decoding up to **`2.18×`** and prefill up to **`1.73×`**.
- Combined with INT4/INT8 KV quantization, enables **3.3M tokens** on a single A100 GPU.

## Direct Translation to Tarkh (`quanta_core` + Strata SM_86)
- **MiniCPM5-Hybrid8L (`H_kv = 2` per layer × 28 layers = 56 KV heads)** and **Inkling-2-Mini**: Even a small offline mask (`56` booleans!) classifying which `(layer, kv_head)` pairs are pure Streaming Heads immediately slashes 32K–64K `RssAnon` KV memory **on top of K8V4 (`2.46×`)**, giving a combined **`~4–5×` KV RAM reduction** (`32K` MiniCPM5 KV drops from `896 MiB FP16` → `364 MiB K8V4` → **`~190 MiB`**!).
- Complements MiniMax MSA2 (`--kv-sparse-k`): Streaming heads skip the MSA2 Top-k scan completely (zero index scoring, zero non-local memory reads!), while Retrieval heads use MSA2 `Top-k`!
- **Next R&D Experiment**: Run a 2-minute synthetic multi-needle head-retrieval sensitivity scan on `MiniCPM5-Hybrid8L` (workstation 3090) to map the exact 56-head binary mask and test 16K–32K NIAH + PPL.
