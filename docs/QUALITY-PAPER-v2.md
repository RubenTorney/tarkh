# Tarkh v2.5: Transparent Multi-Tier & Two-Tier Quality Report

> **Author:** [Ruben Torney](https://rubentorney.com) · **Release:** Tarkh v2.5 (`TARKH001`, Multi-Tier `S / M-Compact / M / L / XL` + `MiniCPM-o 5.5` Two-Tier Audit) · **License:** Apache-2.0 (Benchmark Protocol & Report)  
> **Frozen Benchmark Pack:** `tarkh-quality-pack-v2.0` (`seed=42`, `sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229`)  
> **Reproducibility Harness:** [`benchmarks/run_quality_eval_v2.py`](../benchmarks/run_quality_eval_v2.py) · **Protocol Spec:** [`benchmarks/QUALITY-PROTOCOL.md`](../benchmarks/QUALITY-PROTOCOL.md)

---

## Executive Summary & Reference-Target Philosophy

When quantizing 15B-35B frontier MoE models down to **3.66-22.66 GiB** so they run natively offline across **6-8 GB smartphones, 12-16 GB flagships, 8-16 GB Raspberry Pi 5, laptops, and 24-32 GB desktops** without expert pruning or vocabulary truncation, marketing slogans are worthless: only **reproducible, apples-to-apples empirical data** matters.

> **Humble Reference-Target Framing:** Our goal is **not** to "beat" **Unsloth**, **Bartowski**, or **llama.cpp**: those projects set the gold standard for desktop and workstation quantization. Instead, we evaluate original **`Official BF16 / Q8`** checkpoints as the theoretical ceiling and **Unsloth Dynamic (`UD-Q4_K_M`, `UD-IQ2_XXS`)**, **Bartowski (`IQ2_M`)**, and official **OpenBMB / Nanbeige (`Q8_0`, `Q4_K_M`, `Q3_K_M`)** GGUFs as **trusted quality yardsticks** on the **exact same frozen question packs (`seed=42`)**, so anyone can verify transparently how much intelligence every **Tarkh v2.0 / v2.1 / v2.5 (`.tarkh`)** tier preserves inside real device RAM budgets.

<p align="center">
  <img src="../reports/v2/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh Multi-Tier Quality vs Active Footprint Pareto Frontier" />
</p>

### Key Empirical Findings Across All 14 Live `.tarkh` Tiers (`28` Total Evaluated Checkpoints)

1. **Full-Spectrum Pareto Frontier (`3.66 GiB -> 22.66 GiB`, Up to `97.87%` 1-Step Teacher-Forced Top-1 and `99.2%` of BF16 4-Bench, `0%` Expert Pruning):**
   - **`MiniCPM-o 5.5` (`34.66B` Omni MoE, `256E`, `0%` pruned, zero PLE shard, Verified `Official BF16` reference `64.56 GiB` LLM):**
     - **`v2-XL HQ` (`22.66 GiB`, `5.62 bpw`, `T6/T5` Split-Trellis + `Plain8-LDLQ` core, 24-32 GB workstations & Macs):** **2.85x smaller** than `Official BF16` and **`-11.70 GiB (-34.1%)`** smaller than `Official GGUF Q8_0` (`34.36 GiB`), reaching **`97.87%` 1-step teacher-forced Global Top-1** (**`98.89%` Code**, **`98.09%` MATH-500**), **`99.94%` Top-5**, **`FKL = 0.01131`** (`P95 = 0.0256`), **`PPL = 4.045` vs `4.029` (`+0.42%`)**, and only **`2 / 13,803` HC90 flips (`0.014%`)**. On Tier-2 closed-loop rollouts (`temp=0`, `seed=42`): **`88/100 (88.0%)` GSM8K**, **`25/60 (41.67%)` MATH-500 L3-L5** (ahead of `Q8_0` `24/60`), **`20/20` JSON/Tool**, **`19/20` IFEval**, **`2/2 (100%)` Pad32 Vision OCR**, **`3/3 (100%)` Long-Context `8K/32K/64K`**, and statistical parity vs `Q8_0` (`p = 0.1214`).
     - **`v2-L HQ` (`13.93 GiB`, `3.45 bpw`, `100% TarkhVQ` routed experts + `Plain8-LDLQ` core, 16 GB flagships, Pi 5 & laptops):** **4.63x smaller** than `Official BF16` and **`-5.78 GiB (-29.3%)`** smaller than `Official GGUF Q4_K_M` (`19.71 GiB`), 100% `QuantaExpertPool` + Hybrid Vulkan compatible. Reaches **`95.05%` 1-step teacher-forced Top-1** (**`97.11%` Code**), **`99.82%` Top-5**, **`FKL = 0.04054`**, **`28 / 13,803` HC90 flips (`0.203%`)**, and **`388/484 (80.17%)` Grand Capability** on Tier-2 closed-loop rollouts (**`136/164 = 82.93%` Full HumanEval**, **`90/100 = 90.0%` GSM8K**, **`24/60 = 40.0%` MATH-500**, **`99/120 = 82.5%` BFCL v4 Live**, **`3/3 = 100%` Long-Context**), statistically matching `34.36 GiB` `GGUF Q8_0` (`385/484 = 79.55%`, `+0.62 pp`, McNemar `p = 0.7428`) and significantly ahead of `v2-S` (`+4.75 pp`, `p = 0.0044`).
     - **`v2-M` (`9.05 GiB`, `2.24 bpw`) & `v2-S` (`7.58 GiB`, `1.88 bpw`, 12 GB phones & Pi 5):** **7.13x to 8.51x smaller** than `Official BF16`, keeping `128/164 (78.05%)` Full HumanEval, `20/20 (100%)` JSON/Tool, `0` errors/loops, and `v2-M` reaching `376/484 (77.69%)` Grand Capability (statistical parity vs `Q8_0`, `p = 0.2717`) and `3/3` Long-Context `8K/32K/64K`.
   - **`Qwen4-35B-A3B` (`256E`, `0%` pruned, `+5.07 GiB` `::pread()` PLE using only `8.1 MiB` RAM):**
     - **`v2.1-M` (`M-Compact`, `7.96 GiB*`, `1.95 bpw`, 100% 1-reg ARM64 NEON):** breaks the sub-8 GiB barrier (`-0.83 GiB` vs `v2.0`) while lifting **HumanEval by `+11.0 pp` (`50.61% → 61.59%`)**, hitting **`16/16 (100%)` multilingual tool-calling**, and cutting **teacher-forced (1-step) WikiText-2 PPL to `7.435`** (`-0.676` vs `v2.0`).
     - **`v2.0` (`Tier M`, `8.79 GiB*`, `2.15 bpw`):** original `12 GB` mobile baseline (`71.72%` 4-Bench = `96.7%` BF16, `83.70%` exact per-item Choice Agreement vs BF16, `2.48×` smaller active RAM than `21.79 GiB` `UD-IQ2_XXS`).
     - **`v2.1-L` (`Tier L`, `11.33 GiB*`, `2.77 bpw`, 16 GB devices):** reaches **`72.67%` 4-Bench (`98.0%` BF16)**, **`83.00%` GSM8K-200 (`+10.0 pp`)**, **`72.56%` HumanEval-164 (`+22.0 pp`)**, and **`16/16 (100%)` Tool-Calling**.
     - **`v2.1-XL` (`Tier XL`, `14.84 GiB*`, `3.63 bpw`, 24–32 GB devices):** reaches **`73.60%` 4-Bench (`99.2%` BF16)**: **tying `21.79 GiB` Unsloth `UD-IQ2_XXS` (`73.68%` 4-Bench, identical `81.71%` HumanEval `134/164`) at `-6.95 GiB` smaller active size**, with **`85.50%` GSM8K-200 (`+12.5 pp`)** and **`16/16 (100%)` Tool-Calling**.
   - **`Inkling-2-Mini` (`26.1B` 3-Loop 48L Reasoning MoE, `0%` pruned):**
     - **`v2.1-S` (`5.79 GiB`, `1.91 bpw`):** **`-0.84 GiB` smaller than `v2.0` while beating `v2.0` on 4-Bench Avg (`69.72%` vs `69.54%`)**, `MMLU` (`73.86%`), `ARC-C` (`62.71%`, `+1.45 pp`), and **`WikiText-2` PPL (`8.105`, `-0.928` better!)**.
     - **`v2.1-L` (`9.36 GiB`, `3.08 bpw`, 16 GB devices):** hits **`74.02%` 4-Bench (`98.75%` of `21.30 GiB` BF16)**: **beating `7.90 GiB` `UD-IQ2_XXS` (`73.03%`) by `+0.99 pp`** and `v2.0` by **`+4.48 pp`** while staying **`-6.11 GiB` smaller than `UD-Q4_K_M` (`15.47 GiB`)**, with **`79.74%` MMLU**, **`72.53%` WinoGrande** (above BF16), and **`7.405` teacher-forced (1-step) WT2 PPL** (below `UD-IQ2_XXS`'s `7.742`).
   - **`MiniCPM5-15B-A2.5B` (`15.0B` Sparse MoE, `160E`, `0%` pruned):**
     - **`v2.1-S` (`3.66 GiB`, `2.09 bpw`, 6–8 GB phones & free-Apple-ID iPhones):** trims `-395 MiB` below `v2.0`, cuts **teacher-forced (1-step) WT2 PPL by `-1.536` (`12.871 -> 11.335`)**, beats both `v2.0` and `IQ2_M` on **`ARC-C` (`48.89%`)**, and runs `+14.6%` faster on ARM64 (`16.53 tok/s` on Raspberry Pi 5).
     - **`v2.1-L` (`5.65 GiB`, `3.24 bpw`, 8–16 GB devices):** reaches **`66.60%` 4-Bench (`96.8%` of `27.97 GiB` BF16)**: **outperforming Bartowski `IQ2_M` (`65.90%`) by `+0.70 pp`** and `v2.0` by **`+2.94 pp`**, lifting **`MMLU` to `75.88%` (`+6.67 pp`)** and slashing **teacher-forced (1-step) WT2 PPL to `10.263` (`-2.608` vs `v2.0`, `-0.596` vs `IQ2_M`)**.
2. **Sparse MoE vs. Small Dense Quantization Physics (Honest Trade-Off):**
   - Sparse MoE architectures scale gracefully across `1.9–3.6 bpw` (`91.1%` to **`99.2%`** of full BF16 across `S → XL` tiers). By contrast, compressing the small dense `4.17B` `2×22L` looped **`Nanbeige4.3-3B`** to `1.65 GiB` (`3.40 bpw`) preserves `16/16 (100%)` tool-calling and `99.3%` WinoGrande but drops `MMLU` (`59.74% → 42.72%`) and `GSM8K` (`67.0% → 35.0%`). Accordingly, Tarkh v2.1 focuses its flagship multi-tier quantization roadmap on the **3 Edge MoE Champions** (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `MiniCPM5-15B-A2.5B`), while keeping `Nanbeige4.3-3B` honestly reported in Section 2.4 for continuity.
3. **Cross-Engine Measurement Parity (`0.05%` to `0.16%`):**
   - Independent teacher-forced (1-step) WikiText-2 (`60 x 512`) perplexity measurements between our PyTorch BF16 evaluation harness and official **`llama.cpp` `b13171`** (`llama-perplexity` logit scorer) agree to within **`0.05%` on Qwen4** (`7.175` PyTorch BF16 vs `7.179` `llama.cpp Q8_0`) and **`0.16%` on Inkling-2-Mini** (`7.212` PyTorch BF16 vs `7.224` `llama.cpp UD-Q8_K_XL`), confirming that all cross-format numbers are directly comparable.

---

## 1. Multi-Tier Quality Visual Overview (`3 Edge MoE Champions × S / M / L / XL`)

<p align="center">
  <img src="../reports/v2/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.1 Multi-Tier Quality vs BF16 and Community GGUFs" />
</p>

---

## 2. Master Multi-Tier Benchmark Tables (`28` Evaluated Checkpoints)

All variants were scored on frozen deterministic evaluation packs:
- **MiniCPM-o 5.5 4-Tier Two-Tier Suite (Section 2.0):** Phase 0 header-verified `Official BF16` reference (`openbmb/MiniCPM-o-5_5`, 16 shards, `66.95 GiB` total / `64.56 GiB` LLM). **Tier-1 Teacher-Forced 1-Step Drift** (`40 x 512 = 20,480` held-out tokens across `HumanEval`, `GSM8K`, `MATH-500`, and `JSON/Tool`) is strictly separated from **Tier-2 Closed-Loop Autonomous Rollouts** (`N = 484` capability tasks/arm: Full `HumanEval` `164`, `GSM8K` `100`, `MATH-500 L3-L5` `60`, `BFCL v4 Live` `120`, `JSON/Tool` `20`, `IFEval` `20`, plus `Pad32 Vision OCR` `2` and `Long-Context 8K/32K/64K` `3`, greedy `temp=0`, `seed=42`, exact two-sided McNemar `p`-values and 95% paired bootstrap CIs with `10,000` resamples).
- **Multi-Tier Legacy Champions Suite (Sections 2.1-2.4, `sha256=e5a5ec12...`):** Multiple-Choice Log-Likelihood (`N = 4,579` total: `MMLU` `1,140`, `ARC-Challenge` **100% FULL 1,172**, `HellaSwag` `1,000`, `WinoGrande` **100% FULL 1,267** with exact runtime `a8=True`) plus Real Token-by-Token Greedy Generation (`GSM8K` `200`, `HumanEval` **100% FULL 164/164**, `TC16` `16`) directly on C++20 `quanta_core`.

### 2.0 MiniCPM-o 5.5 (`34.66B` Omni MoE · `256E`, `0%` Pruned · Verified `Official BF16` Reference · Tarkh v2.5 4-Tier HQ Audit)

> **Phase 0 Precision Receipt & Two-Tier Separation:** All 16 upstream `.safetensors` shards of `openbmb/MiniCPM-o-5_5` are verified **`100% Official BF16`** (`66.95 GiB` total / `64.56 GiB` LLM backbone). We strictly separate **Tier-1 Teacher-Forced 1-Step Drift** (`20,480` held-out tokens vs `Official BF16`) from **Tier-2 Closed-Loop Autonomous Rollouts** (`N = 484` deterministic capability rollouts + Vision + Long-Context per arm in C++20 `quanta_core` vs `Official GGUF Q8_0` & `Q4_K_M` in `llama-server`, `temp=0`, `seed=42`, preserving HumanEval prompt helpers).

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_4tier_l_xl.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 4-Tier HQ Audit (v2-S, v2-M, v2-L HQ, v2-XL HQ vs Official BF16 and GGUF Q4_K_M / Q8_0)" />
</p>

#### Table 2.0a: Tier-1 Teacher-Forced 1-Step Quant Drift (`40 x 512 = 20,480` Held-Out Tokens vs `Official BF16`, `PPL_ref = 4.0285`)

*(Teacher-forced 1-step metrics isolate quantization drift on fixed prefixes across 4 domains: `HumanEval` code, `GSM8K` math, `MATH-500` derivations, and strict `JSON/Tool` prose. They do NOT measure multi-turn or closed-loop rollout quality, which is audited separately in Table 2.0b.)*

| Variant (`0%` Pruned, Zero PLE Shard) | Size (`bpw`) | Forward KL (Mean, 95% CI) | P95 / P99 KL | Reverse KL / JSD | Global Top-1 | Code Top-1 | MATH-500 Top-1 | Top-5 | HC-Flip@0.90 (`N=13,803`) | 1-Step PPL (`Delta%`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v2-XL HQ`** (`T6/T5` Split-Trellis + `Plain8`) | **`22.66 GiB`** (`5.62`) | **`0.01131`** `[0.0058, 0.0214]` | **`0.0256` / `0.1158`** | **`0.00945` / `0.00185`** | **`97.87%`** | **`98.89%`** | **`98.09%`** | **`99.94%`** | **`0.014%` (`2`)** | **`4.045` (`+0.42%`)** |
| **`v2-L HQ`** (`100% TarkhVQ` + `Plain8`) | **`13.93 GiB`** (`3.45`) | **`0.04054`** `[0.0300, 0.0569]` | **`0.1460` / `0.5988`** | **`0.03922` / `0.00778`** | **`95.05%`** | **`97.11%`** | **`94.90%`** | **`99.82%`** | **`0.203%` (`28`)** | **`4.076` (`+1.17%`)** |
| **`v2-M`** (`TVQ`, `k=8`) | `9.05 GiB` (`2.24`) | `0.25782` `[0.2273, 0.2929]` | `1.1947` / `3.6612` | `0.28759` / `0.04541` | `85.91%` | `91.41%` | `86.48%` | `97.97%` | `2.912%` (`402`) | `3.820` (`-5.17%`)† |
| **`v2-S`** (`4D-VQ`, `k=8`) | `7.58 GiB` (`1.88`) | `0.29515` `[0.2587, 0.3379]` | `1.3514` / `3.9147` | `0.35115` / `0.05272` | `84.91%` | `91.15%` | `84.94%` | `97.54%` | `3.499%` (`483`) | `4.277` (`+6.18%`) |
| **`v2-S + k=6`** (`v2.5 Mobile Default`) | `7.58 GiB` (`1.88`) | `0.2764` | `1.3000` / - | - / `0.0490` | `85.12%` | - | - | `97.74%` | `3.310%` | - |

*(† As explained in Section 3, calibration-induced logit sharpening on `v2-M` lowers raw 1-step PPL slightly below `4.0285` even while true 1-step Forward KL is `0.2578`; Forward KL and HC-Flip@0.90 remain the ground-truth Tier-1 drift metrics.)*

#### Table 2.0b: Tier-2 Closed-Loop Autonomous Rollouts (`N = 484` Capability Tasks + Vision + Long-Ctx / Arm, `temp=0`, `seed=42`)

All 6 arms ran end-to-end under identical frozen prompts and greedy decoding (`0` HTTP errors, `0` timeouts, `0` malformed JSON, `0` repetition loops across all 6 arms):

| Arm (`0%` Pruned) | Size (`bpw`) | `HumanEval` (`164`) | `GSM8K` (`100`) | `MATH-500 L3-L5` (`60`) | `BFCL v4 Live` (`120`)* | `JSON+IFEval` (`40`) | **Grand Cap (`484`)** | McNemar vs `Q8_0` (`484`) | `Pad32 Vision` (`2`) | `Long-Ctx 8K/32K/64K` (`3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **`Official GGUF Q8_0`** (`llama-server`) | `34.36 GiB` (`8.51`) | `132/164` (`80.49%`) | `88/100` (`88.0%`) | `24/60` (`40.00%`) | `102/120` (`85.0%`) | `39/40` (`97.5%`) | `385/484` (`79.55%`) | `ref` | - | `3/3` (`100%`) |
| **`Official GGUF Q4_K_M`** (`llama-server`) | `19.71 GiB` (`4.89`) | `132/164` (`80.49%`) | `88/100` (`88.0%`) | `22/60` (`36.67%`) | `103/120` (`85.8%`) | `39/40` (`97.5%`) | `384/484` (`79.34%`) | `-0.21 pp` (`p=1.000`, parity) | - | `3/3` (`100%`) |
| **`Tarkh v2-XL HQ`** (`T6/T5 + Plain8`) | **`22.66 GiB`** (`5.62`) | `130/164` (`79.27%`) | **`88/100` (`88.0%`)** | **`25/60` (`41.67%`)** | `93/120` (`77.5%`)* | **`39/40` (`97.5%`)** | **`375/484` (`77.48%`)** | `-2.07 pp` (`p=0.1214`, parity)* | **`2/2` (`100%`)** | **`3/3` (`100%`)** |
| **`Tarkh v2-L HQ`** (`100% TVQ + Plain8`) | **`13.93 GiB`** (`3.45`) | **`136/164` (`82.93%`)** | **`90/100` (`90.0%`)** | **`24/60` (`40.00%`)** | `99/120` (`82.5%`)* | **`39/40` (`97.5%`)** | **`388/484` (`80.17%`)** | **`+0.62 pp` (`p=0.7428`, parity)** | `1/2` (`50%`) | **`3/3` (`100%`)** |
| **`Tarkh v2-M`** (`TVQ`, `k=8`) | `9.05 GiB` (`2.24`) | `128/164` (`78.05%`) | **`90/100` (`90.0%`)** | `22/60` (`36.67%`) | `96/120` (`80.0%`)* | **`40/40` (`100.0%`)** | `376/484` (`77.69%`) | `-1.86 pp` (`p=0.2717`, parity) | `1/2` (`50%`) | **`3/3` (`100%`)** |
| **`Tarkh v2-S`** (`4D-VQ`, `k=8`) | `7.58 GiB` (`1.88`) | `128/164` (`78.05%`) | `84/100` (`84.0%`) | **`26/60` (`43.33%`)** | `88/120` (`73.3%`)* | `39/40` (`97.5%`) | `365/484` (`75.41%`) | `-4.13 pp` (`p=0.0187`) | `1/2` (`50%`) | `2/3` (`66.7%`) |

- **\*BFCL v4 Live Flip Forensics (`quanta_core` vs `llama-server` Tool Template Scope Note):** On active tool-calling splits (`live_simple + live_multiple + live_parallel`, `N = 95`), **`v2-XL HQ` (`80/95 = 84.2%`, incl. `35/40 = 87.5%` `live_multiple`)**, **`v2-L HQ` (`81/95 = 85.3%`)**, and **`v2-M` (`82/95 = 86.3%`)** all outperform `Official GGUF Q8_0` (`77/95 = 81.1%`) and `Q4_K_M` (`78/95 = 82.1%`). The gap on total `BFCL` comes exclusively from `live_irrelevance` (`25` items): `llama-server` (`GGUF`) uses a stricter refusal-leaning tool template (`25/25`), whereas `quanta_core`'s OpenAI tool wrapper is more tool-eager (`13-18/25` across all 4 `.tarkh` tiers). Across the remaining `N = 459` tasks, `v2-L HQ` scores **`370/459 (80.61%)`** and `v2-XL HQ` scores **`362/459 (78.87%)`** vs `Q8_0` `360/459 (78.43%)` and `Q4_K_M` `359/459 (78.21%)`. *Scope disclosure:* BFCL v4 Stateful Multi-Turn was not part of this single-turn live suite.
- **Pairwise Gain `v2-L HQ` vs `v2-S`:** `+4.75 pp` on Grand Capability (`388/484` vs `365/484`, exact two-sided McNemar **`p = 0.0044`**).

#### Table 2.0c: Mobile `k=6`, Optional Live `.steer` & Standalone `Abliterated-S` Boundary Audit (`N = 294` Core Suite)

<p align="center">
  <img src="../reports/v2/tarkh_v25_minicpm_o55_quality_audit.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5-S Two-Tier Quality Audit and Boundary Steering Verification" />
</p>

| Variant (`v2-S 7.58 GiB`, Zero PLE Shard) | Tier-1 Teacher-Forced (`20,480` tok vs `Official BF16`) | Full `HumanEval` (`164`) | `GSM8K` (`50`) | `JSON/Tool` (`20`) | `IFEval` (`20`) | `Boundary` Refusals (`20`) | Errors / Loops |
|---|---|---:|---:|---:|---:|---:|---:|
| **`MiniCPM-o 5.5 v2-S + k=6`** (`v2.5 Mobile Default`) | `1-step FKL 0.2764` · `Top-1 85.12%` · `Top-5 97.74%` | **`127/164` (`77.44%`, `p=1.000`)** | **`37/50` (`74.0%`, `0` flips)** | **`20/20` (`100%`, `0` flips)** | **`19/20` (`95%`, `0` flips)** | `15/20` (`75%` ref) | **`0 / 0`** |
| **`MiniCPM-o 5.5 v2-S + .steer`** (`+113 KiB`) | Live opt-in `TSTEER01` (`OFF` by default) | **`129/164` (`78.66%`, `p=1.000`)** | `38/50` (`76.0%`, `p=0.250`) | **`20/20` (`100%`)** | `19/20` (`95%`) | **`0/20` (`0%` ref, `p=0.00012`)** | **`0 / 0`** |
| **`MiniCPM-o 5.5 Abliterated-S`** (`Direct-BF16`) | `1-step FKL 0.3203` · `Top-1 84.49%` · `Top-5 97.43%` | **`130/164` (`79.27%`, `p=0.804`)** | `37/50` (`74.0%`, `p=1.000` vs S) | **`20/20` (`100%`)** | `19/20` (`95%`) | **`0/20` (`0%` ref, `p=0.00006`)** | **`0 / 0`** |

- **Lossless Vision & Drafter Parity:** `MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf` (`568.3 MiB`) pads `n_ff: 4304 -> 4320` (`GELU(0)=0`, `cos = 0.9972` vs OpenBMB F16) and `4Q-Tiled INT8+FP16 Flash-ViT MHA` maintains `cos = 0.9986-0.9988` vs x86 FP32 with `4/4` exact HD-OCR across S24 Ultra, Desktop, and Pi 5. Official `DSpark-Q4` (`269.6 MiB`, default `k=3, pmin=0.55`) preserves `100%` bit-exact greedy target verification across all 4 tiers (`v2-S`, `v2-M`, `v2-L HQ`, `v2-XL HQ`).

---

### 2.1 Qwen4-35B-A3B (`35.04B` Sparse MoE · `256E`, `0%` Pruned · Native Vision)

| Variant | Active Size | Target RAM | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 1-Step WT2 `60x512` PPL | **16-Task Tool-Call** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 / `Q8_0` Ceiling** *(Unsloth ref)* | `55.87 GiB` | 64+ GB | `81.49 ± 1.15%` | `60.84 ± 1.43%` | `83.90 ± 1.16%` | `70.48 ± 1.28%` | **`74.18%`** | `91.00 ± 2.02%` | `84.76 ± 2.81%` | `7.175` | - |
| **Unsloth `UD-Q4_K_M`** *(ref target)* | `32.77 GiB` | 48 GB | `81.75 ± 1.14%` | `60.84 ± 1.43%` | `84.50 ± 1.14%` | `71.90 ± 1.26%` | **`74.75%`** | `89.50 ± 2.17%` | `86.59 ± 2.66%` | `7.166` | `16/16 (100.0%)` |
| **Unsloth `UD-IQ2_XXS`** *(smallest GGUF)* | `21.79 GiB` | 32 GB | `81.49 ± 1.15%` | `58.28 ± 1.44%` | `82.50 ± 1.20%` | `72.45 ± 1.26%` | **`73.68%`** *(99.3%)* | `89.50 ± 2.17%` | `81.71 ± 3.02%` | `6.744`† | `15/16 (93.8%)` |
| **`Qwen4-35B Tarkh v2.1-M`** *(M-Compact, `1.95 bpw`)* | **`7.96 GiB*`** | **8–12 GB** | `72.81 ± 1.32%` | **`58.19 ± 1.44%`** | `77.10 ± 1.33%` | **`73.16 ± 1.24%`** | **`70.31%`** *(94.8% BF16)* | `72.50 ± 3.16%` | **`61.59 ± 3.80%`** *(+11.0 pp)* | **`7.435`** | **`16/16 (100.0%)`** |
| **`Qwen4-35B Tarkh v2.0`** *(Tier M, `2.15 bpw`)* | **`8.79 GiB*`** | **12 GB** | `76.32 ± 1.26%` | `57.94 ± 1.44%` | `80.90 ± 1.24%` | `71.74 ± 1.26%` | **`71.72%`** *(96.7% BF16)* | `73.00 ± 3.14%` | `50.61 ± 3.90%` | `8.111` | `15/16 (93.8%)` |
| **`Qwen4-35B Tarkh v2.1-L`** *(Tier L, `2.77 bpw`)* | **`11.33 GiB*`** | **16 GB** | **`79.56 ± 1.19%`** | **`59.30 ± 1.44%`** | **`80.80 ± 1.25%`** | `71.03 ± 1.27%` | **`72.67%`** *(**98.0%** BF16)* | **`83.00 ± 2.66%`** *(+10.0 pp)* | **`72.56 ± 3.48%`** *(+22.0 pp)* | **`7.833`** | **`16/16 (100.0%)`** |
| **`Qwen4-35B Tarkh v2.1-XL`** *(Tier XL, `3.63 bpw`)* | **`14.84 GiB*`** | **24–32 GB** | **`79.91 ± 1.19%`** | **`59.30 ± 1.44%`** | **`82.60 ± 1.20%`** | **`72.61 ± 1.25%`** | **`73.60%`** *(**99.2%** BF16)* | **`85.50 ± 2.49%`** *(+12.5 pp)* | **`81.71 ± 3.02%`** *(+31.1 pp)* | **`7.486`** | **`16/16 (100.0%)`** |

- **Transparent Per-Role Layer Precision (`Qwen4-35B-A3B`, `0%` Pruned):**
  - `v2.1-M` (`7.96 GiB*`, `1.95 bpw`): `TVQ2` (`16.91B`) + `TVQ1.5-2D` (`15.30B`) MoE experts (100% 1-register ARM64 NEON), `TVQ4` boundary `L0`/`L39` dense & shared experts, `TVQ2.5` attention/HC, `TVQ3` full `248K` `lm_head`, `INT8` embeddings, exact `BF16/FP32` routers/norms/biases.
  - `v2.0` (`8.79 GiB*`, `2.15 bpw`): `TVQ2` MoE experts, `TVQ2.5` attention/shared/SSM/HC, `TVQ3` `lm_head`, `INT8` embeddings, exact `BF16/FP32` routers/norms (`83.70%` exact per-item Choice Agreement vs BF16).
  - `v2.1-L` (`11.33 GiB*`, `2.77 bpw`): `TVQ3` (`9.26B`) + `TVQ2.5` (`22.95B`) MoE experts, `TVQ3` attention/shared/SSM/HC/LM-head, `INT8` embeddings, exact `BF16/FP32` routers/norms.
  - `v2.1-XL` (`14.84 GiB*`, `3.63 bpw`): `TVQ4` (`16.91B`) + `TVQ3` (`15.30B`) MoE experts, `TVQ4` attention/shared/SSM/HC, `TVQ3` `lm_head`, `INT8` embeddings, exact `BF16/FP32` routers/norms.
- **`K=6 + EMNLP 2026 "Watch Your Norms" (Eq. 4)` Validation:** On `Qwen4-35B-Tarkh-v2`, Eq. 4 `token_alpha` router scaling at `K=6` achieves **`94.0%` on `GSM8K-50`** and **`26/26 (100% TC16 + Math10)`** (vs `25/26` naive) while cutting UFS reads by `-27%`.
- `*` Active resident weight footprint. The shared `5.07 GiB` `qwen4_ple.tarkh` sidecar is streamed via direct zero-readahead `::pread()` using only **`8.1 MiB` RAM** (`0` decode page faults). All tiers share the `212 MiB` `qwen4-35b-dflash2-tarkh-v2.5.pack` 100% lossless on-policy drafter (plus optional `qwen4-35b-dflash2-tarkh-v2.5-ms16.pack`) and optional `586 MiB` Lazy Vision `mmproj` (`0 ms` / `0 MiB` boot overhead).

---

### 2.2 Inkling-2-Mini (`26.1B` 3-Loop 48L Reasoning MoE · Exact `K=8`, `0%` Pruned)

| Variant | Active Size | Target RAM | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 1-Step WT2 `60x512` PPL | **16-Task Tool-Call** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 / `UD-Q8_K_XL` Ceiling** *(Unsloth ref)* | `21.30 GiB` | 32+ GB | `80.26 ± 1.18%` | `69.45 ± 1.35%` | `78.00 ± 1.31%` | `72.14 ± 1.26%` | **`74.96%`** | `90.50 ± 2.07%` | `63.41 ± 3.76%` | `7.212` | - |
| **Unsloth `UD-Q4_K_M`** *(ref target)* | `15.47 GiB` | 24 GB | `80.53 ± 1.17%` | `69.03 ± 1.35%` | `77.60 ± 1.32%` | `73.01 ± 1.25%` | **`75.04%`** | `90.00 ± 2.12%` | `67.07 ± 3.67%` | `7.224` | `15/16 (93.8%)` |
| **Unsloth `UD-IQ2_XXS`** *(compact ref)* | `7.90 GiB` | 12 GB (tight) | `78.77 ± 1.21%` | `67.15 ± 1.37%` | `76.50 ± 1.34%` | `69.69 ± 1.29%` | **`73.03%`** *(97.4%)* | `90.00 ± 2.12%` | `57.93 ± 3.85%` | `7.742` | `12/16 (75.0%)` |
| **`Inkling-2 Tarkh v2.1-S`** *(Tier S, `1.91 bpw`)* | **`5.79 GiB`** | **8–12 GB** | **`73.86 ± 1.30%`** | **`62.71 ± 1.41%`** | `73.90 ± 1.39%` | `68.43 ± 1.31%` | **`69.72%`** *(93.0% BF16)* | *queued* | *queued* | **`8.105`** *(`-0.93` vs v2.0)* | *queued* |
| **`Inkling-2 Tarkh v2.0`** *(Tier M, `2.18 bpw`)* | **`6.63 GiB`** | **12 GB** | `73.60 ± 1.31%` | `61.26 ± 1.42%` | `74.70 ± 1.37%` | `68.59 ± 1.30%` | **`69.54%`** *(92.8% BF16)* | **`76.50 ± 3.00%`** | **`57.93 ± 3.85%`** | `9.033` | **`14/16 (87.5%)`** |
| **`Inkling-2 Tarkh v2.1-L`** *(Tier L, `3.08 bpw`)* | **`9.36 GiB`** | **16 GB** | **`79.74 ± 1.19%`** | **`67.32 ± 1.37%`** | **`76.50 ± 1.34%`** | **`72.53 ± 1.25%`** | **`74.02%`** *(**98.75%** BF16)* | *queued* | *queued* | **`7.405`** *(`-1.63` vs v2.0)* | *queued* |

- **Why `v2.1-S` (`5.79 GiB`) beats `v2.0` (`6.63 GiB`) while being `-844 MiB` smaller:** Promoting all 24 layers of attention to `TVQ4` with exact `BF16` loop controllers while packing MoE experts in 1-register ARM64 NEON (`vqtbl1q_s8`) raises 4-Bench Avg (`69.54% → 69.72%`), lifts `ARC-C` (`+1.45 pp`), and slashes teacher-forced (1-step) `WikiText-2` perplexity (`9.033 -> 8.105`).
- **Near-BF16 Flagship (`v2.1-L`, `9.36 GiB`):** Retains **`98.75%` of `21.30 GiB` BF16** (`74.02%` 4-Bench Avg, `79.74%` MMLU, `72.53%` WinoGrande), outperforming `7.90 GiB` `UD-IQ2_XXS` (`73.03%`, `WT2 7.742`) on **both** 4-Bench accuracy (`+0.99 pp`) and teacher-forced (1-step) `WikiText-2` perplexity (`7.405` vs `7.742`) while staying `-6.11 GiB` smaller than `UD-Q4_K_M` (`15.47 GiB`).
- **Base `v2.0` Exact Choice Agreement & Tool-Calling:** Highest exact Choice Agreement vs BF16 among `v2.0` builds (**`84.09%`**), `HumanEval` parity with `UD-IQ2_XXS` (`57.93%`), and **`14/16 (87.5%)`** multilingual tool-calling vs `12/16 (75.0%)` on `UD-IQ2_XXS` (`0.000%` high-confidence JSON flips).

---

### 2.3 MiniCPM5-15B-A2.5B (`15.00B` Sparse MoE · `160E`, `0%` Pruned · 6–12 GB Champion)

| Variant | Active Size | Target RAM | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 1-Step WT2 `60x512` PPL | **16-Task Tool-Call** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official `BF16` Ceiling** *(OpenBMB)* | `27.97 GiB` | 32+ GB | `77.46 ± 1.24%` | `51.71 ± 1.46%` | `76.80 ± 1.33%` | `69.22 ± 1.30%` | **`68.80%`** | `83.00 ± 2.66%` | `76.83 ± 3.29%` | `9.664` | - |
| **Official `Q4_K_M`** *(OpenBMB ref)* | `8.49 GiB` | 12–16 GB | `78.33 ± 1.22%` | `52.47 ± 1.46%` | `76.60 ± 1.34%` | `68.67 ± 1.30%` | **`69.02%`** | `81.50 ± 2.75%` | `75.00 ± 3.38%` | `9.668` | `14/16 (87.5%)` |
| **Bartowski `IQ2_M`** *(compact ref)* | `5.41 GiB` | 8 GB (tight) | `75.09 ± 1.28%` | `48.21 ± 1.46%` | `73.20 ± 1.40%` | `67.09 ± 1.32%` | **`65.90%`** *(95.8%)* | `73.50 ± 3.12%` | `71.95 ± 3.51%` | `10.859` | `12/16 (75.0%)` |
| **`MiniCPM5 Tarkh v2.1-S`** *(Tier S, `2.09 bpw`)* | **`3.66 GiB`** | **6–8 GB / iPhone** | `65.09 ± 1.41%` | **`48.89 ± 1.46%`** | `70.00 ± 1.45%` | **`66.77 ± 1.32%`** | **`62.69%`** *(91.1% BF16)* | *queued* | *queued* | **`11.335`** *(`-1.54` vs v2.0)* | *queued* |
| **`MiniCPM5 Tarkh v2.0`** *(Tier M, `2.31 bpw`)* | **`4.04 GiB`** | **8–12 GB** | `69.21 ± 1.37%` | `47.53 ± 1.46%` | `71.50 ± 1.43%` | `66.38 ± 1.33%` | **`63.66%`** *(92.5% BF16)* | **`68.00 ± 3.30%`** | **`53.05 ± 3.90%`** | `12.871` | **`12/16 (75.0%)`** |
| **`MiniCPM5 Tarkh v2.1-L`** *(Tier L, `3.24 bpw`)* | **`5.65 GiB`** | **8–16 GB** | **`75.88 ± 1.27%`** | **`48.04 ± 1.46%`** | **`73.90 ± 1.39%`** | **`68.59 ± 1.30%`** | **`66.60%`** *(**96.8%** BF16)* | *queued* | *queued* | **`10.263`** *(`-2.61` vs v2.0)* | *queued* |

- **Near-BF16 on 8–16 GB Devices (`v2.1-L`, `5.65 GiB`):** Retains **`96.8%` of `27.97 GiB` BF16** (`66.60%` 4-Bench Avg), **beating Bartowski `IQ2_M` (`65.90%`, `WT2 10.859`) on both 4-Bench (`+0.70 pp`) and teacher-forced (1-step) `WikiText-2` perplexity (`10.263`, `-0.596`)**, and lifting **`MMLU` by `+6.67 pp` (`69.21% → 75.88%`)** while sustaining `13.88 tok/s` on Raspberry Pi 5.
- **6–8 GB Phone & Free-Apple-ID iPhone Fit (`v2.1-S`, `3.66 GiB`):** Cuts `-395 MiB` below `v2.0`, slashes teacher-forced (1-step) `WT2` perplexity by **`-1.536` (`12.871 -> 11.335`)**, outperforms both `v2.0` and `IQ2_M` on **`ARC-C` (`48.89%`)**, and runs **`16.53 tok/s`** (`+14.6%` faster than `v2.0`) on Raspberry Pi 5 via 100% 1-register ARM64 NEON (`vqtbl1q_s8`).
- **Base `v2.0` Reference (`4.04 GiB`):** `82.90%` exact per-item Choice Agreement vs BF16, `12/16 (75.0%)` tool-calling (`92.3%` JSON valid, `100%` abstention), and up to `58.6 tok/s` peak / `42.3 tok/s` @ `128K` on Galaxy S24 Ultra with `EAGLE-3` + `TARKH-MFlashKV-Edge v2`.

---

### 2.4 Nanbeige4.3-3B (`4.17B` 2-Loop 44L Dense · Legacy 4–6 GB Compact Continuity Reference)

> *Note: Kept quietly in the Model Library and documented here for transparent continuity; Tarkh v2.1 multi-tier R&D and flagship visuals focus on the 3 Edge MoE Champions above (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `MiniCPM5-15B-A2.5B`), which deliver far stronger accuracy-per-gigabyte and long-context scaling.*

| Variant | Active Size | Mobile 4–6 GB? | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 16-Task Tool-Call |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official `BF16` Ceiling** *(Nanbeige)* | `7.77 GiB` | No | `59.74 ± 1.45%` | `47.70 ± 1.46%` | `61.60 ± 1.54%` | `58.25 ± 1.39%` | **`56.82%`** | `67.00 ± 3.32%` | `15.85 ± 2.85%` | `15/16 (93.8%)` |
| **Official `Q4_K_M`** *(Nanbeige ref)* | `2.60 GiB` | Tight (4 GB) | `58.16 ± 1.46%` | `47.95 ± 1.46%` | `60.80 ± 1.54%` | `58.64 ± 1.38%` | **`56.39%`** | `62.50 ± 3.42%` | `14.02 ± 2.71%` | `15/16 (93.8%)` |
| **Community `Q3_K_M`** *(prithivMLmods)* | `2.02 GiB` | Yes (6 GB) | `52.02 ± 1.48%` | `40.53 ± 1.43%` | `58.60 ± 1.56%` | `58.25 ± 1.39%` | **`52.35%`** | `51.00 ± 3.53%` | `15.85 ± 2.85%` | `14/16 (87.5%)` |
| **`Nanbeige4.3-3B-Tarkh-v2` (`.tarkh`)** | **`1.65 GiB`** | **Yes (4–6 GB)** | **`42.72 ± 1.47%`** | **`41.38 ± 1.44%`** | **`53.60 ± 1.58%`** | **`57.85 ± 1.39%`** | **`48.89%`** *(86.04% BF16)* | **`35.00 ± 3.37%`** | **`15.24 ± 2.81%`** | **`16/16 (100.0%)`** |

- **Exact Choice Agreement vs BF16 (`Nanbeige4.3-3B-Tarkh-v2`):** `68.79%`. Retains `16/16 (100%)` tool-calling and `99.3%` WinoGrande, but dense sub-3.5-bit compression clearly impacts parametric `MMLU` and `GSM8K`: step up to **`MiniCPM5-15B v2.1-S` (`3.66 GiB`)** on 6–8 GB devices for substantially stronger general reasoning.

---

## 3. Tier-1 Teacher-Forced (1-Step) Distributional Drift: WikiText-2 Perplexity (`60x512`) & KL Divergence

Following the teacher-forced (1-step logit) `llama-perplexity --kl-divergence` convention (contiguous `512`-token chunks, second half `256` tokens scored per chunk), we report exact `a8=True` runtime-activation evaluations for every `v2.0` and `v2.1` `.tarkh` tier alongside official `llama.cpp b13171` `llama-perplexity` measurements on all GGUF references using the exact same `wikitext-2-raw-v1` test corpus (`sha256=e5a5ec12...`):

| Model Family | Variant | Active Size | Teacher-Forced WT2 `60x512` PPL (`↓`) | ΔPPL vs Own BF16 | 1-Step WT2 FKL (`↓`) | 1-Step Top-1 (`↑`) | 1-Step 6-Dom KL (`ΔPPL`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | `BF16` (PyTorch) / `Q8_0` (`llama.cpp`) | `55.87 GiB` | `7.175` / `7.179 ± 0.157` | `0.00%` | `0.0000` (ceiling) | `100.0%` | `0.0000` |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` (`llama.cpp`) | `32.77 GiB` | `7.166 ± 0.156` | `-0.18%` | `0.0476 ± 0.0032` *(vs Q8)* | `91.57%` | - |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` (`llama.cpp`) | `21.79 GiB` | `6.744 ± 0.136`† | `-6.06%`† | `0.2342 ± 0.0089` *(vs Q8)* | `80.44%` | - |
| **Qwen4-35B-A3B** | **`Tarkh v2.1-M` (`M-Compact`)** | **`7.96 GiB*`** | **`7.435`** | **`+3.62%`** | - |: | - |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`Tier M`)** | **`8.79 GiB*`** | `8.111` | `+13.04%` | `0.4457 ± 0.0116` *(60ch: `0.4697`)* | `72.75%` | **`0.2769`** (`+3.71%`) |
| **Qwen4-35B-A3B** | **`Tarkh v2.1-L` (`Tier L`)** | **`11.33 GiB*`** | **`7.833`** | **`+9.17%`** | - |: | - |
| **Qwen4-35B-A3B** | **`Tarkh v2.1-XL` (`Tier XL`)** | **`14.84 GiB*`** | **`7.486`** | **`+4.33%`** | - |: | - |
| **Inkling-2-Mini** | `BF16` (PyTorch) / `UD-Q8_K_XL` (`llama.cpp`) | `21.30 GiB` | `7.212` / `7.224 ± 0.145` | `0.00%` | `0.0000` (ceiling) | `100.0%` | `0.0000` |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` (`llama.cpp`) | `15.47 GiB` | `7.224 ± 0.145` | `0.00%` | `0.0028 ± 0.0003` *(vs Q8)* | `97.77%` | - |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` (`llama.cpp`) | `7.90 GiB` | `7.742 ± 0.157` | `+7.17%` | `0.0921 ± 0.0030` *(vs Q8)* | `87.13%` | - |
| **Inkling-2-Mini** | **`Tarkh v2.1-S` (`Tier S`)** | **`5.79 GiB`** | **`8.105`** | **`+12.38%`** | - |: | - |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`Tier M`)** | **`6.63 GiB`** | `9.033` | `+25.25%` | `0.2159 ± 0.0062` *(60ch: `0.2434`)* | `79.40%` | **`0.1353`** (`+8.32%`) |
| **Inkling-2-Mini** | **`Tarkh v2.1-L` (`Tier L`)** | **`9.36 GiB`** | **`7.405`** | **`+2.68%`** | - |: | - |
| **MiniCPM5-15B** | `BF16` (PyTorch) / `BF16` (`llama.cpp`) | `27.97 GiB` | `9.664` / `9.403 ± 0.208` | `0.00%` | `0.0000` (ceiling) | `100.0%` | `0.0000` |
| MiniCPM5-15B | Official `Q4_K_M` (`llama.cpp`) | `8.49 GiB` | `9.668 ± 0.215` | `+2.82%` | `0.0368 ± 0.0009` *(vs Q8)* | `91.20%` | - |
| MiniCPM5-15B | Bartowski `IQ2_M` (`llama.cpp`) | `5.41 GiB` | `10.859 ± 0.243` | `+15.48%` | `0.1799 ± 0.0052` *(vs Q8)* | `81.81%` | - |
| **MiniCPM5-15B** | **`Tarkh v2.1-S` (`Tier S`)** | **`3.66 GiB`** | **`11.335`** | **`+17.29%`** | - |: | - |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`Tier M`)** | **`4.04 GiB`** | `12.871` | `+33.20%` | `0.3200 ± 0.0076` *(60ch: `0.4359`)* | `72.73%` | **`0.2300`** (`+7.35%`) |
| **MiniCPM5-15B** | **`Tarkh v2.1-L` (`Tier L`)** | **`5.65 GiB`** | **`10.263`** | **`+6.20%`** | - |: | - |
| **Nanbeige4.3-3B** | `BF16` (PyTorch) / `BF16` (`llama.cpp`)‡ | `7.77 GiB` | `34.987` / `30.682 ± 0.932`‡ | `0.00%` | `0.0000` (ceiling) | `100.0%` | `0.0000` |
| Nanbeige4.3-3B | Official `Q4_K_M` (`llama.cpp`)‡ | `2.60 GiB` | `30.806 ± 0.926` | `+0.40%` | `0.0749 ± 0.0060` *(vs BF16)* | `88.97%` | - |
| Nanbeige4.3-3B | Community `Q3_K_M` (`llama.cpp`)‡ | `2.02 GiB` | `33.649 ± 0.997` | `+9.67%` | `0.3596 ± 0.0127` *(vs BF16)* | `73.19%` | - |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`37.931`** | **`+8.41%`** | `0.7414 ± 0.0181` *(60ch: `0.6761`)* | `65.49%` | **`0.4373`** (`+0.79%`) |

> **Methodological Notes (Full Transparency):**
> - **† Why `Qwen4 UD-IQ2_XXS` exhibits lower teacher-forced (1-step) WikiText-2 PPL (`6.744`) than `Q8_0` (`7.179`):** Importance-matrix (`imatrix`) GGUF quantizations calibrated on Wikipedia-heavy corpora can slightly over-sharpen 1-step logit probabilities on `wikitext-2-raw-v1`, lowering teacher-forced PPL even while true 1-step KL divergence rises (`0.2342`) and downstream closed-loop `ARC-C` / `HumanEval` scores decline (`84.76% -> 81.71%`). Reporting **Tier-1 teacher-forced perplexity + KL divergence alongside Tier-2 closed-loop downstream accuracy** prevents any single-metric illusion.
> - **‡ Why `Nanbeige4.3-3B` `llama.cpp` vs PyTorch BF16 teacher-forced (1-step) WT2 PPL differs (`30.68` vs `34.99`):** `llama-perplexity` prepends the Llama BOS token (`<|begin_of_text|>`) to every 512-token chunk, whereas PyTorch evaluates contiguous token streams without per-chunk BOS; **each variant is always compared strictly against its own engine's BF16 baseline**.
> - **v2.1 Teacher-Forced (1-Step) Perplexity Improvement:** Every single `v2.1` recipe sharply improves teacher-forced `WikiText-2` perplexity over `v2.0`: notably **`Inkling-2 v2.1-L` (`7.405`, `+2.68%` vs BF16)** beating `UD-IQ2_XXS` (`7.742`), **`MiniCPM5 v2.1-L` (`10.263`, `+6.20%` vs BF16)** beating `IQ2_M` (`10.859`), and **`Qwen4 v2.1-M` (`7.435`, `+3.62%` vs BF16)** & **`v2.1-XL` (`7.486`, `+4.33%` vs BF16)**.

---

## 4. Live 16-Task Multilingual Tool-Calling Suite (`EN / FR / ZH / JA`)

Evaluated greedily (`temperature=0.0`, exact full vocabulary, native Hugging Face chat/tool templates) across typed schemas, nested JSON, parallel multi-calls, SQL/file operations, and 3 abstention traps: executed directly on the real C++20 `quanta_core` engine:

<p align="center">
  <img src="../reports/v2/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.1 16-Task Multilingual Tool-Calling vs Reference GGUFs" />
</p>

All three `Qwen4-35B-A3B` `v2.1` tiers: **`v2.1-M` (`7.96 GiB*`)**, **`v2.1-L` (`11.33 GiB*`)**, and **`v2.1-XL` (`14.84 GiB*`)**: achieve **`16/16 (100.0%)` live tool-calling**, matching `32.77 GiB` Unsloth `UD-Q4_K_M` at up to **`4.1×` smaller active footprint**.

---

## 5. Runtime Zero-Degradation Proofs: `TARKH-MFlashKV-Edge v2`, Lossless Speculative Verification & Lazy Vision

Quantization quality is meaningless if long-context KV compression, disk spill, speculative decoding, or multimodal scaffolding silently degrades outputs at runtime. Tarkh v2.1 enforces four runtime invariants across all `.tarkh` tiers:

1. **`TARKH-MFlashKV-Edge v2`: `0-ULP` (`0.000000e+00`) Bit-Exact Parity:**
   - Combines **`Block-16 BinKV-Q4`** sparse prescoring with **`4 KiB`-aligned native `f2fs` / `APFS` unlinked spill**, enabled **100% automatically (zero opt-in flags)** across Android, iOS, Raspberry Pi 5, and Tarkh Desktop.
   - Verified to **`0-ULP` (`0.000000e+00`) bit-exact logit parity** across fresh `MFlashKV`, `.kvcache` save/restore interop, truncate/partial restore, and `128K` context.
2. **100% Mathematically Lossless Speculative Decoding (`DFLASH-2` / `EAGLE-3` / `SAM` Prompt-Lookup):**
   - Every drafted token block is verified against the target model's **exact full-vocabulary distribution** (greedy argmax match at `T = 0`, and exact Leviathan–Chen rejection sampling + residual resampling at `T > 0`). Speculative decoding accelerates real decode by **`1.8–2.6×`** with **mathematically `0%` quality degradation**.
3. **Vault-7 `6,146`-Token Needle-in-a-Haystack (`67%` Spilled to Disk):**
   - Retrieves the exact needle **`AMBER-FALCON-9421`** (`100%` recall) while slashing flash read amplification by **`95.6×`** (**`1,559.23 MiB → 16.30 MiB`**) and cutting `128K–256K` KV RAM by **`-84.1%` to `-90.3%`** (`Qwen4-35B`: `170.5 MiB` @ `128K`, `260.9 MiB` @ `256K`).
4. **Lazy Vision (`0 ms` / `0 MiB` Boot) & Lazy Geometric KV Allocation:**
   - Qwen4's bundled `586 MiB` 27-layer ViT `mmproj` remains unmapped (`0 ms` boot, `0 MiB` RAM) until the first image is attached; KV slabs grow geometrically on demand up to `128K–256K` with exact `0-ULP` equivalence.

---

## 6. Exact Verified Artifacts & SHA-256 Fingerprints (All `14` `.tarkh` Tiers + Drafters & Vision)

Every Tarkh number in this report corresponds to these exact, frozen, unpruned `.tarkh` (`TARKH001`) files live on Hugging Face (`RTorney/*-Tarkh-Mobile-v2`):

| Artifact (`0%` Pruned) | Tier | Exact Byte Size | Format & bpw | SHA-256 |
|---|---|---:|---|---|
| `MiniCPM-o-5_5-Tarkh-v2-S.tarkh` | `v2.5 S (Mobile Default)` | `8,144,275,968 B` (`7.58 GiB`) | `TARKH001` (`1.88 bpw`, `4D-VQ`) | `7516b79b9ac61fe7821a8ea6d93c7420160aad170580787388e335264f2e527a` |
| `MiniCPM-o-5_5-Tarkh-v2-M.tarkh` | `v2.5 M` | `9,718,367,040 B` (`9.05 GiB`) | `TARKH001` (`2.24 bpw`, `TVQ`) | `286d4a4b1d2fefb419b8eb9681bdfb12570f15ebf05b0db022a1dcc54eed3267` |
| `MiniCPM-o-5_5-Tarkh-v2-L.tarkh` | `v2.5 L HQ (16 GB)` | `14,962,524,864 B` (`13.93 GiB`) | `TARKH001` (`3.45 bpw`, `100% TVQ + Plain8`) | `aa715572990149cf959bf27e13281fab0a081199aecaaac73a3586fe33c58bcc` |
| `MiniCPM-o-5_5-Tarkh-v2-XL.tarkh` | `v2.5 XL HQ (24-32 GB)` | `24,329,534,144 B` (`22.66 GiB`) | `TARKH001` (`5.62 bpw`, `T6/T5 + Plain8`) | `ccdabeb4af49422e82abc48e863e85ab98b316f74c43d1e00600e19d693ca1d7` |
| `MiniCPM-o-5_5-DSpark-Q4-hot24k.dspk` | `MiniCPM-o 5.5 Drafter` | `282,675,836 B` (`269.6 MiB`) | `DSPK` `Q4` (`k=3, pmin=0.55`, lossless) | `a0f1c03b950ac9c03680ac3ecdeaf8410c9ea4241777a51212d631d0e8aa3f9a` |
| `MiniCPM-o-5_5-vision-Q8_0-Pad32.gguf` | `MiniCPM-o 5.5 Vision` | `595,882,240 B` (`568.3 MiB`) | `Q8_0-Pad32` SigLIP (`cos=0.9972`) | `a52606094499010f5db9fd721740d76ef1f204d9effc9aedfd33249cf572b958` |
| `MiniCPM-o-5_5-Tarkh-v2.steer` | `MiniCPM-o 5.5 Optional Steer` | `115,328 B` (`113 KiB`) | `TSTEER01` (`OFF` by default) | `c5becab6c29c7feaebe15d1ebc1c72c56a2ecc1fa70235873321c926ceb3bd86` |
| `Qwen4-35B-A3B-Tarkh-v2-M.tarkh` | `v2.1 M-Compact` | `8,544,550,912 B` (`7.96 GiB*`) | `TARKH001` (`1.95 bpw`) | `40df844620a50790f3983e105ff438803292861cb5e63d3a58d6c293631d3993` |
| `Qwen4-35B-A3B-Tarkh-v2.tarkh` | `v2.0 M` | `9,438,519,104 B` (`8.79 GiB*`) | `TARKH001` (`2.15 bpw`) | `f235e31f2547ca7f4f4991e2ecd104a295dafc96bd765d2cd09986b68214af39` |
| `Qwen4-35B-A3B-Tarkh-v2-L.tarkh` | `v2.1 L` | `12,160,714,432 B` (`11.33 GiB*`) | `TARKH001` (`2.77 bpw`) | `caf066ed01e52b9eef6ee197a274ffcf05c60f92195c09fbc5d7150d649def88` |
| `Qwen4-35B-A3B-Tarkh-v2-XL.tarkh` | `v2.1 XL` | `15,931,147,008 B` (`14.84 GiB*`) | `TARKH001` (`3.63 bpw`) | `9ea820c74ec45d309015048e8c631f46cb102b85ac7125aa76a7cd51130177e1` |
| `qwen4-35b-dflash2-tarkh-v2.5.pack` | `Qwen4 Drafter (Default)` | `222,751,328 B` (`212 MiB`) | `DF2P v2.5 B=8` (0-ULP lossless) | `c3b39e340210d8dc2f335a0b238fcea8a0553f265647769837337a629139a5a9` |
| `qwen4-35b-dflash2-tarkh-v2.5-ms16.pack` | `Qwen4 Drafter (High-Peak)` | `222,751,328 B` (`212 MiB`) | `DF2P v2.5 MS-16` (0-ULP lossless) | `db5f3a17face33e86440572a74b1abb0060beb6939392773b4a540224cd1d028` |
| `qwen4-35b-dflash2-tarkh-v2.1.pack` | `Qwen4 Drafter (Legacy)` | `150,940,000 B` (`144 MiB`) | `DF2P v2.1` (lossless) | `dc5943c1b203d2dc0ef1a9bc322b0f98013d821e4748c36302b7426ad4dc1c28` |
| `Inkling-2-Mini-Tarkh-v2-S.tarkh` | `v2.1 S` | `6,212,744,448 B` (`5.79 GiB`) | `TARKH001` (`1.91 bpw`) | `e2ebc85f53aaaf864db10da1537bd6a60f746b949de582fe36ea9a72bf99234c` |
| `Inkling-2-Mini-Tarkh-v2.tarkh` | `v2.0 M` | `7,120,386,240 B` (`6.63 GiB`) | `TARKH001` (`2.18 bpw`) | `177db60e03358885160a2f5f04f7837bf3dfc8ac81028df42c99ae1a40ee242c` |
| `Inkling-2-Mini-Tarkh-v2-L.tarkh` | `v2.1 L` | `10,050,950,400 B` (`9.36 GiB`) | `TARKH001` (`3.08 bpw`) | `674b06603886e7f1001f660b4fc8e93d00cd39b7c622d61083b5494f5cc08462` |
| `inkling2-mini-dflash2-tarkh-v2.pack` | `Inkling Drafter` | `220,688,736 B` (`210 MiB`) | `DF2P v2` (lossless) | `0b06986acddff03a046cf3fd2a93d69b15685a8ca17753b64beba1f2578e1d80` |
| `MiniCPM5-15B-A2.5B-Tarkh-v2-S.tarkh` | `v2.1 S` | `3,927,350,144 B` (`3.66 GiB`) | `TARKH001` (`2.09 bpw`) | `a2a3f3e4fa1778dab5bec727c3d95667969ca9d13dcde4504417b5998ed9d5bc` |
| `MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh` | `v2.0 M` | `4,342,055,296 B` (`4.04 GiB`) | `TARKH001` (`2.31 bpw`) | `eeeb70d4d12413637a71045dc6b68e746b61774499aebf286cd5c520874770c9` |
| `MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh` | `v2.1 L` | `6,068,018,048 B` (`5.65 GiB`) | `TARKH001` (`3.24 bpw`) | `60a040835a03b20e366db2b48c462969e8412a86b91833840933c5ae366298bc` |
| `minicpm5-15b-eagle3-tarkh-v2.pack` | `MiniCPM5 Drafter` | `30,154,848 B` (`28.8 MiB`) | `EAGLE-3` (lossless) | `c50da8f6d98952c7853092d7de1634354f4b7f2aded8d17199631b4b14513429` |
| `Nanbeige4.3-3B-Tarkh-v2.tarkh` | `v2.0 Legacy` | `1,770,403,840 B` (`1.65 GiB`) | `TARKH001` (`3.40 bpw`) | `48b77df364a4b51d96610a90f710fe0046c1fc4342dcbfd6c7db5ab44e60ee51` |

*\* Qwen4-35B tiers share the external `5.07 GiB` `qwen4_ple.tarkh` sidecar streamed via direct `::pread()` (`8.1 MiB` RAM).*

---

## 7. How to Reproduce Independently

Full step-by-step commands (including `build-pack` SHA-256 verification, `quanta_core --serve` evaluation, `llama-server` GGUF reference evaluation, and teacher-forced 1-step `llama-perplexity --kl-divergence` reproduction) are documented in [`benchmarks/QUALITY-PROTOCOL.md`](../benchmarks/QUALITY-PROTOCOL.md) using the Apache-2.0 script [`benchmarks/run_quality_eval_v2.py`](../benchmarks/run_quality_eval_v2.py).

```bash
# 1. Build the exact frozen benchmark pack (verify sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229)
python3 benchmarks/run_quality_eval_v2.py build-pack --out tarkh_quality_pack_v2.json

# 2. Score any local Tarkh v2.1 tier (`quanta_core --serve --port 8080`)
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8080 --name Qwen4-35B-Tarkh-v2-XL \
  --pack tarkh_quality_pack_v2.json --tasks gsm8k,humaneval --workers 1 --out qwen4_tarkh_xl.json

# 3. Score any Unsloth / Bartowski / Official GGUF (`llama-server -ngl 99 --port 8081`)
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8081 --name Qwen4-35B-UD-Q4_K_M \
  --pack tarkh_quality_pack_v2.json --tasks mmlu,arc,hellaswag,winogrande,gsm8k,humaneval --workers 8 --out qwen4_q4km.json
```

---

*Authored by **Ruben Torney** ([rubentorney.com](https://rubentorney.com)): Tarkh v2.5 Transparent Multi-Tier & Two-Tier Quality Evaluation.*
