---
id: 2026-inkling-selfspec
title: "inkling-selfspec: Elastic-Loop 1-Pass LoRA Self-Speculative Decoding for Inkling-2-Mini"
authors: "Tarun Tomar (@tarat_211 / TarunTomar122)"
date: 2026-12-07
venue: GitHub / Hugging Face
arxiv_id: ""
url: "https://github.com/TarunTomar122/inkling-selfspec"
tags: [inkling2, looped-transformer, self-speculative, lora, prompt-lookup, lossless, speculative-decoding]
quanta_targets: [inkling2.hpp, speculative-decoding, suffix-drafter, gpu-inference]
impact_score: 5
feasibility_mobile: hybrid-gpu-and-mobile-k4-draft
status: implemented-and-benchmarked
---

# inkling-selfspec: 1-Pass LoRA Self-Speculative Decoding for Inkling-2-Mini

- **Writeup**: https://huggingface.co/spaces/tarat122/inkling-selfspec
- **Pretrained Draft LoRA**: https://huggingface.co/tarat122/inkling-selfspec-p1-draft (`61.8 MB` BF16 = `~17 MB Q4_0` / `~31 MB Q8_0`)
- **Code & Paper**: https://github.com/TarunTomar122/inkling-selfspec

## TL;DR & Core Mechanism
**Inkling-2-Mini** is a Looped Transformer (`24` physical layers, core layers `6..17` looped **3 times** = `48` effective layers per token). `inkling-selfspec` turns Inkling-2-Mini into its own lossless speculative drafter with **ZERO extra base model weights**:
1. **1-Pass LoRA Drafter (`p1`, `r=64`, `alpha=128`, scale `2.0`, `30.9M` params)**:
   - Applied **ONLY** to the `120` attention linear projections (`q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj` across all `24` physical layers — ZERO MoE weights touched!).
   - Distilled from 3-loop Inkling so a single pass (`24` effective layers = `2×` fewer layers) achieves **`89.31%` greedy agreement** with 3-loop Inkling!
2. **Router (Lookup-First → 1-Pass LoRA Draft → 3-Pass Exact Verify)**:
   - **Step 1 (Prompt Lookup — Free Copy)**: If the last `n ∈ {4, 3, 2}` tokens appeared earlier in prompt + output, propose up to `L = 15` following tokens at **zero draft cost** (`27%` of all accepted reasoning tokens!).
   - **Step 2 (1-Pass LoRA Draft + Logit-Margin Stop)**: Otherwise run `1` loop with the `p1` LoRA up to `K = 12` tokens, stopping early at the first token whose `top1 - top2` logit margin `< tau = 3.0` (`42%` of all accepted reasoning tokens!).
   - **Step 3 (Stock 3-Loop Exact Verify)**: Stock pristine 3-loop Inkling verifies `[last_tok, d_1..d_k]` in **one batched forward pass** (maintaining separate draft & verifier KV/ShortConv caches with rollback crop after every round). Keeps longest matching prefix + bonus token -> **`3.2` committed tokens/round**!

## Measured Results (Pre-Registered, H200 GPU)
- **75 Fresh Reasoning, Math & Code Questions**: `126 s → 65 s` (**`1.93×` faster**, `-48.2%` time), accuracy **`84.0% → 85.3%`** (+1.3 pts, lossless up to BF16 near-ties).
- **30 Everyday Chat Prompts**: `172 s → 112 s` (**`1.54×` faster**, `-35.0%` time).
- **Token Attribution**: `27%` free prompt-lookup copies + `42%` accepted 1-loop LoRA drafts + `31%` 3-loop target picks.

## Direct Translation to Tarkh (`quanta_core/inkling2.hpp` & Desktop GPU)
1. **Immediate Zero-RAM Mobile Win — Enable Adaptive Prompt-Lookup / Suffix Burst on `Inkling-2-Mini` (`inkling2.hpp` + `EngineProcess.kt`)**:
   - Currently `EngineProcess.kt:400` forces `--no-spec` on `Inkling-2-Mini`!
   - Adding `inkling-selfspec`'s exact **Lookup-First (`n = 4..2`, `L = 6..10`)** on `v3-Mobile / v3-Turbo` (`48E`, high expert sharing across `B = 6`) gives an instant **0 MiB RAM** speedup on reasoning/code repetition (`27%` of reasoning tokens!).
2. **Desktop GPU / 16 GB+ (`Prism-Max-K6 128E`, RTX 3090)**:
   - On GPU, batched `B = 8..13` verify costs `~1.03×` of `B = 1`! Applying `p1` LoRA (`~31 MB` FP16/Q8_0) on-the-fly (`y += 2.0 * (x @ A^T) @ B^T` — zero weight-bank copy/switch!) can push `Prism-Max-K6` from `61.7 t/s` → **`~100–115 tok/s`** losslessly!
3. **Mobile CPU (`Galaxy S24 Ultra`, Snapdragon 8 Gen 3) — Critical Hardware Caveat & Mobile Twist**:
   - Unlike H200 (`B=13` verify = `1.03×`), on mobile ARM64 CPU verifying `B=13` on MoE expands unique experts `~4–5×`, and naive `K=8` 1-pass draft costs `0.50×` of a 3-pass token (so naive `K=12` GPU settings would be slower on CPU!).
   - **Tarkh Mobile Adaptation (`--selfspec-lora` + Sparse-Draft `K_draft=4`)**:
     - Quantize `p1` LoRA to **`Q8_0` (`~31 MB`) or `Q4_0` (`~17 MB`)**, apply on-the-fly in `inkling2.hpp` (no weight swapping!).
     - Run **1-pass draft with `K_draft = 4` (top-4 experts instead of 8!)** → cuts 1-pass draft cost from `0.50×` → **`~0.25×`** (100% lossless because 3-pass `K=8` verifier still checks every token!).
     - Cap mobile draft depth at **`K = 2..3` (`tau = 3.0`)** + **`Lookup (L = 6..8)`** on `48E` Turbo/Mobile (high expert reuse in `i8mm` `SMMLA` batch verify!) + lightweight separate 24-layer `Q4` draft KV cache (`~16 MiB` @ 4K)!
     - Note: Check `p1` LoRA agreement on pruned `48E` vs unpruned `128E` (`Prism-Max-K6`) first before shipping mobile default — because `p1` only touches `self_attn` (identical dims across `48E` & `128E`), it loads directly on both!


## Tarkh `v1.3n` Live Implementation & Benchmark Results (2026-12-08)
- **Files**: `quanta_core/inkling2_selfspec.hpp`, `quanta_core/inkling2.hpp` (zero-duplication 1-pass LoRA + bit-exact SWA KV ring rollback), `quanta_core/http_server.hpp` (Lookup-First → SelfSpec → 3-Pass Verify), `quanta_core/main.cpp` (`--selfspec-lora`, `--selfspec-tau`, `--selfspec-draft-k`), `quanta_core/test_kernels.cpp` (Test #28, 28/28 PASS).
- **Binary IKSS Packs** (converted from `tarat122/inkling-selfspec-p1-draft`): `Q8_0` = **`31.28 MiB`**, `Q4_0` = **`16.56 MiB`**.
- **Workstation 16T CPU (`Inkling-2-Mini-Quanta-Apex-Quality-K6`, `128E`, no Hot-Head)**:
  - `selfspec_q8_k6_fullk_nolook`: **`89.5%` (`136/152`)** math accept & **`92.6%` (`125/135`)** code accept (`exact=True` on `code_edit`!) — matches paper's `89.31%`!
  - CPU wall-clock: `8.33 → 7.23 t/s` (`0.87×` math), `8.38 → 5.65 t/s` (`0.67×` code; `lookup_only_L15` won `8.83 t/s`, `1.05×`, `exact=True`).
- **Galaxy S24 Ultra LIVE (`Inkling-2-Mini-Mobile-K7-Chat`, `128E`, `Q4_0 16.6 MiB`, no Hot-Head)**:
  - `selfspec_q4_k4_dk4_nolook`: **`83.5%` (`66/79`)** accept, `4.84 → 3.57 t/s`; `k3_dk3`: **`74.6%` (`53/71`)**, `3.80 t/s`.
- **Conclusion**: Implementation is 100% validated algorithmically (`89.5–92.6%` accept). On bandwidth-bound CPU without Hot-Head, full `247 MiB lm_head` per draft step + `4–5×` `128E` verify MoE fanout prevents net wall-clock speedup -> keep **disabled by default on mobile `128E`**; huge win reserved for **GPU (`1.8–2.0×`)** and future **`48E` + Hot-16k `lm_head`** testing!
