# Tarkh v2.0 — Transparent Multi-Benchmark Quality & Mobile Pareto Report

> **Author:** [Ruben Torney](https://rubentorney.com) · **Release:** Tarkh v2.0 (`TARKH001`) · **License:** Apache-2.0 (Benchmark Protocol & Report)  
> **Frozen Benchmark Pack:** `tarkh-quality-pack-v2.0` (`seed=42`, `sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229`)  
> **Reproducibility Harness:** [`benchmarks/run_quality_eval_v2.py`](../benchmarks/run_quality_eval_v2.py) · **Protocol Spec:** [`benchmarks/QUALITY-PROTOCOL.md`](../benchmarks/QUALITY-PROTOCOL.md)

---

## Executive Summary & Reference-Target Philosophy

When quantizing 15B–35B frontier models down to **4–9 GiB** so they run natively offline inside **8–12 GB smartphones and 16 GB Raspberry Pi 5** without expert pruning or vocabulary truncation, marketing slogans are worthless — only **reproducible, apples-to-apples empirical data** matters.

> **Humble Reference-Target Framing:** Our goal is **not** to "beat" **Unsloth**, **Bartowski**, or **llama.cpp** — those projects set the gold standard for desktop and workstation quantization. Instead, we evaluate original **`BF16 / Q8`** checkpoints as the theoretical ceiling and **Unsloth Dynamic (`UD-Q4_K_M`, `UD-IQ2_XXS`)**, **Bartowski (`IQ2_M`)**, and official **OpenBMB / Nanbeige (`Q4_K_M`, `Q3_K_M`)** GGUFs as **trusted quality yardsticks** on the **exact same frozen question pack (`seed=42`)**, so anyone can verify transparently how much intelligence **Tarkh v2.0 (`.tarkh`)** preserves inside real mobile RAM budgets.

<p align="center">
  <img src="../reports/v2/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 Quality Retention vs Active Footprint Mobile Pareto Frontier" />
</p>

### Key Empirical Findings

1. **Mobile-Feasible Frontier Unlocked (`16%` to `60%` smaller active RAM than the smallest community GGUFs):**
   - On **`Qwen4-35B-A3B`** (`0%` pruned, all 256 experts intact), Unsloth's smallest GGUF (`UD-IQ2_XXS`) requires **`21.79 GiB`** on disk because the per-layer embedding tables stay embedded in high precision — impossible to load on 12 GB or 16 GB mobile devices. **`Qwen4-35B-A3B-Tarkh-v2`** compresses active resident weights to **`8.79 GiB`** (`+5.07 GiB` zero-readahead `::pread()` PLE sidecar — **`2.48×` smaller active RAM** than `UD-IQ2_XXS` and **`3.73×` smaller** than `UD-Q4_K_M`), while retaining **`96.69%` of BF16 4-benchmark accuracy** (`71.72%` vs `74.18%`, only `-2.46 pp`), **`15/16 (93.8%)` multilingual tool-calling**, and **native Vision (`mmproj`)** on a 12 GB Galaxy S24 Ultra.
   - Across all three sparse MoE / looped flagships (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `MiniCPM5-15B-A2.5B`), Tarkh v2.0 retains **`92.5%` to `96.7%` of full BF16 accuracy** across **4,579 standard log-likelihood benchmark items** (`MMLU`, `ARC-Challenge`, `HellaSwag`, `WinoGrande`) with **`82.9%` to `84.1%` exact per-item Choice Agreement** against BF16.
2. **Sparse MoE vs. Small Dense Quantization Physics (Honest Trade-Off):**
   - Larger sparse MoE models exhibit dramatically higher sub-2.5-bit compression resilience than small dense models: **`Qwen4-35B-A3B`** (`2.15 bpw`) loses only **`-2.46 pp`** (`96.69%` retained) vs BF16, **`MiniCPM5-15B-A2.5B`** (`2.31 bpw`) loses **`-5.14 pp`** (`92.53%` retained), and **`Inkling-2-Mini`** (`2.18 bpw`) loses **`-5.43 pp`** (`92.76%` retained, lowest WikiText-2 KL `0.2159`).
   - By contrast, the small dense **`Nanbeige4.3-3B`** (`1.65 GiB`, `3.40 bpw`, `2 × 22L` looped dense) retains **`16/16 (100%)` tool-calling**, **`96.2%` of BF16 HumanEval** (`15.24%` vs `15.85%`), **`99.3%` of BF16 WinoGrande** (`57.85%` vs `58.25%`), and outperforms `2.02 GiB` Community `Q3_K_M` on `ARC-Challenge` (`41.38%` vs `40.53%`), **but** suffers steeper degradation on dense factual recall (`MMLU 42.72%` vs `59.74%` BF16) and multi-step arithmetic (`GSM8K 35.0%` vs `67.0%` BF16 / `51.0%` `Q3_K_M`). Users needing high math/MMLU accuracy on 8+ GB phones should choose **`MiniCPM5-15B` (`4.04 GiB`)** or **`Qwen4-35B` (`8.79 GiB`)**.
3. **Cross-Engine Measurement Parity (`0.05%` to `0.16%`):**
   - Independent WikiText-2 (`60 × 512`) perplexity measurements between our PyTorch BF16 evaluation harness and official **`llama.cpp` `b13171`** (`llama-perplexity`) agree to within **`0.05%` on Qwen4** (`7.175` PyTorch BF16 vs `7.179` `llama.cpp Q8_0`) and **`0.16%` on Inkling-2-Mini** (`7.212` PyTorch BF16 vs `7.224` `llama.cpp UD-Q8_K_XL`), confirming that all cross-format numbers are directly comparable.

---

## 1. Multi-Benchmark Visual Overview

<p align="center">
  <img src="../reports/v2/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 Multi-Benchmark Quality vs BF16 and Community GGUFs" />
</p>

---

## 2. Master Multi-Benchmark Tables (All 4 Champions × 16 Evaluated Variants)

All variants were scored on the **exact same frozen pack (`sha256=e5a5ec12...`)**:
- **Multiple-Choice Log-Likelihood (`N = 4,579` total):** `MMLU` (`5-shot`, `1,140` = 57 subjects × 20 stratified), `ARC-Challenge` (`0-shot`, **100% FULL 1,172** `acc_norm`), `HellaSwag` (`0-shot`, `1,000` `acc_norm`), `WinoGrande` (`0-shot`, **100% FULL 1,267**).
- **Real Token-by-Token Generation (Greedy `temp=0.0, top_k=1`):** `GSM8K` (`4-shot CoT`, `200` exact numeric match) and `HumanEval` (**100% FULL 164/164** `pass@1` with real isolated `python3 -I` unit-test execution). Tarkh v2.0 generative scores are executed directly on the **real C++20 `quanta_core` runtime** reading the frozen `.tarkh` binaries (zero simulator gap).

### 2.1 Qwen4-35B-A3B (`35.04B` Sparse MoE · `256E`, `0%` Pruned · Native Vision)

| Variant | Active Size | Mobile 12 GB? | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 16-Task Tool-Call |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 / `Q8_0` Ceiling** *(Unsloth ref)* | `55.87 GiB` | No | `81.49 ± 1.15%` | `60.84 ± 1.43%` | `83.90 ± 1.16%` | `70.48 ± 1.28%` | **`74.18%`** | `91.00 ± 2.02%` | `84.76 ± 2.81%` | — |
| **Unsloth `UD-Q4_K_M`** *(ref target)* | `32.77 GiB` | No | `81.75 ± 1.14%` | `60.84 ± 1.43%` | `84.50 ± 1.14%` | `71.90 ± 1.26%` | **`74.75%`** | `89.50 ± 2.17%` | `86.59 ± 2.66%` | `16/16 (100.0%)` |
| **Unsloth `UD-IQ2_XXS`** *(smallest GGUF)* | `21.79 GiB` | No | `81.49 ± 1.15%` | `58.28 ± 1.44%` | `82.50 ± 1.20%` | `72.45 ± 1.26%` | **`73.68%`** | `89.50 ± 2.17%` | `81.71 ± 3.02%` | `15/16 (93.8%)` |
| **`Qwen4-35B-Tarkh-v2` (`.tarkh`)** | **`8.79 GiB*`** | **Yes** | **`76.32 ± 1.26%`** | **`57.94 ± 1.44%`** | **`80.90 ± 1.24%`** | **`71.74 ± 1.26%`** | **`71.72%`** *(96.69% BF16)* | **`73.00 ± 3.14%`** | **`50.61 ± 3.90%`** | **`15/16 (93.8%)`** |

- **Exact Choice Agreement vs BF16 (`Qwen4-35B-Tarkh-v2`):** MMLU `81.93%` · ARC-C `80.12%` · HellaSwag `92.30%` · WinoGrande `80.43%` → **Average `83.70%`**.
- **MMLU 4-Category Retention (`BF16 → Tarkh v2.0`):** Humanities `83.46% → 77.69%` · Social Sciences `86.67% → 82.50%` · Other `79.62% → 78.85%` (`99.0%` retained!) · STEM `78.16% → 69.74%`.
- **`K=6 + EMNLP 2026 "Watch Your Norms" (Eq. 4)` Validation:** On `Qwen4-35B-Tarkh-v2`, Eq. 4 `token_alpha` router scaling at `K=6` achieves **`94.0%` on `GSM8K-50`** and **`26/26 (100% TC16 + Math10)`** (vs `25/26` naive) while cutting UFS reads by `-27%` and sustaining `17.0 t/s` @ `128K` and `11.2 t/s` @ `256K` on Galaxy S24 Ultra.
- `*` Resident active weights: `8.79 GiB` (`2.15 bpw`) + `5.07 GiB` external TVQ2 PLE table read directly via zero-readahead `::pread()` (`13.86 GiB` total storage, **`2.48×` smaller active RAM** than `UD-IQ2_XXS`; turnkey 1-click bundle also ships `0.14 GiB` `DFLASH-2` ML-24K + `0.57 GiB` Lazy Vision `mmproj` at `0 ms` / `0 MiB` boot overhead).

### 2.1b Tarkh v2.1 Preview — Qwen4-35B `L` (16 GB) & `XL` (24 GB) Verified Tiers + `~2×` Mobile Engine Speedup

Tarkh v2.1 introduces higher-precision **`L` (`11.33 GiB`, 16 GB devices)** and **`XL` (`14.84 GiB`, 24–32 GB devices)** `TARKH001` tiers alongside a unified `quanta_core v2.1` runtime delivering up to **`~2×` faster multi-context decode** on the exact same `Qwen4-35B-A3B` weights — all verified on the exact same frozen deterministic pack (`sha256=e5a5ec12...`, exact full vocabulary, `0%` expert pruning):

| Variant | Active Size | Target RAM | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16-Task Tool-Call** |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 / `Q8_0` Ceiling** *(ref)* | `55.87 GiB` | 64+ GB | `81.49%` | `60.84%` | `83.90%` | `70.48%` | **`74.18%`** | `91.00%` | `84.76%` | `7.175` | — |
| Unsloth `UD-IQ2_XXS` *(compact ref)* | `21.79 GiB` | 32 GB | `81.49%` | `58.28%` | `82.50%` | `72.45%` | **`73.68%`** | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| `Qwen4-35B-Tarkh-v2.0` *(12 GB)* | `8.79 GiB*` | 12 GB | `76.32%` | `57.94%` | `80.90%` | `71.74%` | **`71.72%`** *(96.7% BF16)* | `73.00%` | `50.61%` | `8.111` | `15/16 (93.8%)` |
| **`Qwen4-35B-Tarkh-v2.1-L`** *(TVQ3 + TVQ2.5)* | **`11.33 GiB*`** | **16 GB** | **`79.56 ± 1.19%`** | **`59.30 ± 1.44%`** | **`80.80 ± 1.25%`** | **`71.03 ± 1.27%`** | **`72.67%`** *(98.0% BF16)* | **`83.00 ± 2.66%`** (`+10.0 pp`) | **`72.56 ± 3.48%`** (`+22.0 pp`) | **`7.833`** | **`16/16 (100.0%)`** |
| **`Qwen4-35B-Tarkh-v2.1-XL`** *(TVQ4 + TVQ3)* | **`14.84 GiB*`** | **24–32 GB** | **`79.91%`** | **`59.30%`** | **`82.60%`** | **`72.61%`** | **`73.60%`** *(**99.2% BF16**)* | **`85.50 ± 2.49%`** (`+12.5 pp`) | **`81.71 ± 3.02%`** (`+31.1 pp`) | **`7.486`** | **`16/16 (100.0%)`** |

- **`v2.1-XL` (`14.84 GiB`)** retains **`99.2%` of full BF16 4-Bench accuracy (`73.60%` vs `74.18%`)**, matches **`21.79 GiB` Unsloth `UD-IQ2_XXS`** identically on full **HumanEval-164 (`81.71%`, `134/164`)** at **`-6.95 GiB` smaller active size**, and hits **`16/16 (100%)` Tool-Calling** and **`85.50%` GSM8K-200**.
- **`v2.1` Mobile Runtime Speedup (`Qwen4-35B-A3B` on Galaxy S24 Ultra, `0%` throttle, `MFlashKV-Edge v2` auto, `0.5K → 256K`)**: **`39.6–50.2 t/s` @ `0.5K` → `34.1 t/s` @ `16K` → `29.3 t/s` @ `32K` → `34.5 t/s` @ `64K` (`1.98×`) → `30.0 t/s` @ `128K` (`170.5 MiB` KV) → `20.8 t/s` @ `256K` (`260.9 MiB` KV, `+85%`)**.
- *`MiniCPM5-15B` and `Inkling-2-Mini` v2.1 tier benchmarks are coming next.*

---

### 2.2 Inkling-2-Mini (`26.1B` 3-Loop 48L Reasoning MoE · Exact `K=8`, `0%` Pruned)

| Variant | Active Size | Mobile 12 GB? | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 16-Task Tool-Call |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BF16 / `UD-Q8_K_XL` Ceiling** *(Unsloth ref)* | `21.30 GiB` | No | `80.26 ± 1.18%` | `69.45 ± 1.35%` | `78.00 ± 1.31%` | `72.14 ± 1.26%` | **`74.96%`** | `90.50 ± 2.07%` | `63.41 ± 3.76%` | — |
| **Unsloth `UD-Q4_K_M`** *(ref target)* | `15.47 GiB` | No | `80.53 ± 1.17%` | `69.03 ± 1.35%` | `77.60 ± 1.32%` | `73.01 ± 1.25%` | **`75.04%`** | `90.00 ± 2.12%` | `67.07 ± 3.67%` | `15/16 (93.8%)` |
| **Unsloth `UD-IQ2_XXS`** *(smallest GGUF)* | `7.90 GiB` | Tight | `78.77 ± 1.21%` | `67.15 ± 1.37%` | `76.50 ± 1.34%` | `69.69 ± 1.29%` | **`73.03%`** | `90.00 ± 2.12%` | `57.93 ± 3.85%` | `12/16 (75.0%)` |
| **`Inkling-2-Mini-Tarkh-v2` (`.tarkh`)** | **`6.63 GiB`** | **Yes** | **`73.60 ± 1.31%`** | **`61.26 ± 1.42%`** | **`74.70 ± 1.37%`** | **`68.59 ± 1.30%`** | **`69.54%`** *(92.76% BF16)* | **`76.50 ± 3.00%`** | **`57.93 ± 3.85%`** | **`14/16 (87.5%)`** |

- **Exact Choice Agreement vs BF16 (`Inkling-2-Mini-Tarkh-v2`):** MMLU `81.84%` · ARC-C `82.08%` · HellaSwag `92.70%` · WinoGrande `79.72%` → **Average `84.09%`** (highest across all 4 models!).
- **MMLU 4-Category Retention (`BF16 → Tarkh v2.0`):** Social Sciences `88.75% → 86.25%` (`97.2%` retained!) · Humanities `80.38% → 73.46%` · Other `80.77% → 71.54%` · STEM `74.47% → 67.11%`.
- **Coding & Tool-Calling Edge at Mobile Size:** At `6.63 GiB` (`-16%` smaller than `UD-IQ2_XXS` `7.90 GiB` and `-57%` smaller than `UD-Q4_K_M`), Tarkh v2.0 **matches `UD-IQ2_XXS` identically on full `HumanEval` (`57.93% ± 3.85%`, `95/164`, `91.4%` of BF16)**, leads all four Tarkh champions on `GSM8K` (`76.50% ± 3.00%`), and achieves **`14/16 (87.5%)`** live multilingual tool-calling vs **`12/16 (75.0%)`** on `UD-IQ2_XXS` (with `0.000%` high-confidence flips on structured JSON!).

---

### 2.3 MiniCPM5-15B-A2.5B (`15.00B` Sparse MoE · `160E`, `0%` Pruned · 8 GB Phone Champion)

| Variant | Active Size | Mobile 8–12 GB? | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 16-Task Tool-Call |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official `BF16` Ceiling** *(OpenBMB)* | `27.97 GiB` | No | `77.46 ± 1.24%` | `51.71 ± 1.46%` | `76.80 ± 1.33%` | `69.22 ± 1.30%` | **`68.80%`** | `83.00 ± 2.66%` | `76.83 ± 3.29%` | — |
| **Official `Q4_K_M`** *(OpenBMB ref)* | `8.49 GiB` | No (8 GB) | `78.33 ± 1.22%` | `52.47 ± 1.46%` | `76.60 ± 1.34%` | `68.67 ± 1.30%` | **`69.02%`** | `81.50 ± 2.75%` | `75.00 ± 3.38%` | `14/16 (87.5%)` |
| **Bartowski `IQ2_M`** *(compact GGUF)* | `5.41 GiB` | Tight (8 GB) | `75.09 ± 1.28%` | `48.21 ± 1.46%` | `73.20 ± 1.40%` | `67.09 ± 1.32%` | **`65.90%`** | `73.50 ± 3.12%` | `71.95 ± 3.51%` | `12/16 (75.0%)` |
| **`MiniCPM5-15B-Tarkh-v2` (`.tarkh`)** | **`4.04 GiB`** | **Yes (8 GB)** | **`69.21 ± 1.37%`** | **`47.53 ± 1.46%`** | **`71.50 ± 1.43%`** | **`66.38 ± 1.33%`** | **`63.66%`** *(92.53% BF16)* | **`68.00 ± 3.30%`** | **`53.05 ± 3.90%`** | **`12/16 (75.0%)`** |

- **Exact Choice Agreement vs BF16 (`MiniCPM5-15B-Tarkh-v2`):** MMLU `79.30%` · ARC-C `80.03%` · HellaSwag `91.20%` · WinoGrande `81.06%` → **Average `82.90%`**.
- **MMLU 4-Category Retention (`BF16 → Tarkh v2.0`):** Other `76.92% → 73.46%` (`95.5%` retained!) · Social Sciences `85.83% → 76.25%` · Humanities `81.54% → 71.92%` · STEM `69.74% → 60.00%`.
- **Footprint & Speed Context:** At **`4.04 GiB`** (`-25.3%` smaller than Bartowski `IQ2_M` `5.41 GiB`, `-52.4%` smaller than `Q4_K_M`), `MiniCPM5-15B-Tarkh-v2` fits **100% resident in RAM** on 8–12 GB phones and — with automatic zero-opt-in **`TARKH-MFlashKV-Edge v2`** + `EAGLE-3` Tree-5 — achieves **`pp 136.8 t/s` (peak) / `tg 41.5 t/s`** at `0.5K`, **`tg 49.3 t/s`** at `16K`, **`tg 32.8 t/s`** at `64K` (`-77%` KV RAM), **`11.7 t/s` at `128K`** (`253.4 MiB` vs `1,597 MiB`, `-84.1%` KV RAM), and **`8.2 t/s` at `256K`** (`394.5 MiB` vs `3,194 MiB`, `-87.6%` KV RAM) on fan-cooled Galaxy S24 Ultra!

---

### 2.4 Nanbeige4.3-3B (`4.17B` 2-Loop 44L Dense · 4–6 GB Phone & iOS Champion)

| Variant | Active Size | Mobile 4–6 GB? | MMLU (`1,140`) | ARC-C (`1,172`) | HellaSwag (`1,000`) | WinoGrande (`1,267`) | **4-Bench Avg** | GSM8K (`200`) | HumanEval (`164`) | 16-Task Tool-Call |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Official `BF16` Ceiling** *(Nanbeige)* | `7.77 GiB` | No | `59.74 ± 1.45%` | `47.70 ± 1.46%` | `61.60 ± 1.54%` | `58.25 ± 1.39%` | **`56.82%`** | `67.00 ± 3.32%` | `15.85 ± 2.85%` | `15/16 (93.8%)` |
| **Official `Q4_K_M`** *(Nanbeige ref)* | `2.60 GiB` | Tight (4 GB) | `58.16 ± 1.46%` | `47.95 ± 1.46%` | `60.80 ± 1.54%` | `58.64 ± 1.38%` | **`56.39%`** | `62.50 ± 3.42%` | `14.02 ± 2.71%` | `15/16 (93.8%)` |
| **Community `Q3_K_M`** *(prithivMLmods)* | `2.02 GiB` | Yes (6 GB) | `52.02 ± 1.48%` | `40.53 ± 1.43%` | `58.60 ± 1.56%` | `58.25 ± 1.39%` | **`52.35%`** | `51.00 ± 3.53%` | `15.85 ± 2.85%` | `14/16 (87.5%)` |
| **`Nanbeige4.3-3B-Tarkh-v2` (`.tarkh`)** | **`1.65 GiB`** | **Yes (4–6 GB)** | **`42.72 ± 1.47%`** | **`41.38 ± 1.44%`** | **`53.60 ± 1.58%`** | **`57.85 ± 1.39%`** | **`48.89%`** *(86.04% BF16)* | **`35.00 ± 3.37%`** | **`15.24 ± 2.81%`** | **`16/16 (100.0%)`** |

- **Exact Choice Agreement vs BF16 (`Nanbeige4.3-3B-Tarkh-v2`):** MMLU `57.98%` · ARC-C `69.37%` · HellaSwag `76.30%` · WinoGrande `71.51%` → **Average `68.79%`**.
- **Honest Note on HumanEval & Dense Sub-3.5-bit Scaling:** `Nanbeige4.3-3B` is a reasoning-tuned small dense model evaluated here under raw non-thinking completion (`pass@1 = 15.85%` even in full `BF16`), where Tarkh v2.0 preserves **`96.2%` of BF16 (`15.24%`)** and outperforms `Q4_K_M` (`14.02%`). On `ARC-Challenge` (`41.38%`) and `16-Task Tool-Calling` (`16/16 = 100%`), Tarkh v2.0 also beats `2.02 GiB` Community `Q3_K_M` (`40.53%`, `14/16`) at **`-18%` smaller size**. However, compressing a 4.17B looped dense model down to `1.65 GiB` clearly impacts parametric factual recall (`MMLU -17.0 pp`) and unassisted multi-step CoT arithmetic (`GSM8K 35.0%` vs `67.0%` BF16). We report this candidly so developers pick `Nanbeige4.3-3B` for ultra-compact `4–6 GB` agentic/tool-calling/chat workloads, and step up to `MiniCPM5-15B` (`4.04 GiB`) or `Qwen4-35B` (`8.79 GiB`) for STEM/math/coding rigor.

---

## 3. Distributional Fidelity: WikiText-2 KL Divergence & Perplexity (`16×512` & `60×512`) + 6-Domain Held-Out

Following the `llama-perplexity --kl-divergence` convention (contiguous `512`-token chunks, second half `256` tokens scored per chunk), we report **both** exact paired `BF16` vs `Tarkh-v2` full-vocabulary divergence (`a8=True`, exact runtime INT8 activation simulation) **and** official `llama.cpp b13171` `llama-perplexity` measurements on all GGUF references using the exact same `wikitext-2-raw-v1` test corpus (`sha256=e5a5ec12...`):

| Model Family | Variant | Active Size | WT2 `16×512` PPL | WT2 `60×512` PPL (`± SE`) | WT2 Forward KLD (`↓`) | WT2 Top-1 (`↑`) | WT2 Top-5 / HC-Flip | 6-Dom Held-Out KL (`ΔPPL`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | `BF16` (PyTorch) / `Q8_0` (`llama.cpp`) | `55.87 GiB` | `7.981` / `7.994` | `7.175` / `7.179 ± 0.157` | `0.0000` (ceiling) | `100.0%` | — | `0.0000` |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` (`llama.cpp`) | `32.77 GiB` | `7.966` | `7.166 ± 0.156` | `0.0476 ± 0.0032` *(vs Q8)* | `91.57%` | — | — |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` (`llama.cpp`) | `21.79 GiB` | `7.633`† | `6.744 ± 0.136`† | `0.2342 ± 0.0089` *(vs Q8)* | `80.44%` | — | — |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`, `a8=True`)** | **`8.79 GiB*`** | **`9.110`** (`+14.1%`) | **`8.111`** (`+13.04%`) | **`0.4457 ± 0.0116`** *(60ch: `0.4697`)* | **`72.34%`** *(60ch: `72.75%`)* | `94.56%` / `4.88%` | **`0.2769`** (`+3.71%`) |
| **Inkling-2-Mini** | `BF16` (PyTorch) / `UD-Q8_K_XL` (`llama.cpp`) | `21.30 GiB` | `8.146` / `8.144` | `7.212` / `7.224 ± 0.145` | `0.0000` (ceiling) | `100.0%` | — | `0.0000` |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` (`llama.cpp`) | `15.47 GiB` | `8.156` | `7.224 ± 0.145` | `0.0028 ± 0.0003` *(vs Q8)* | `97.77%` | — | — |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` (`llama.cpp`) | `7.90 GiB` | `8.815` | `7.742 ± 0.157` | `0.0921 ± 0.0030` *(vs Q8)* | `87.13%` | — | — |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`, `a8=True`)** | **`6.63 GiB`** | **`9.921`** (`+21.8%`) | **`9.033`** (`+25.25%`) | **`0.2159 ± 0.0062`** *(60ch: `0.2434`)* | **`80.71%`** *(60ch: `79.40%`)* | `97.48%` / `2.18%` | **`0.1353`** (`+8.32%`) |
| **MiniCPM5-15B** | `BF16` (PyTorch) / `BF16` (`llama.cpp`) | `27.97 GiB` | `9.829` / `9.631` | `9.664` / `9.403 ± 0.208` | `0.0000` (ceiling) | `100.0%` | — | `0.0000` |
| MiniCPM5-15B | Official `Q4_K_M` (`llama.cpp`) | `8.49 GiB` | `9.904` | `9.668 ± 0.215` | `0.0368 ± 0.0009` *(vs Q8)* | `91.20%` | — | — |
| MiniCPM5-15B | Bartowski `IQ2_M` (`llama.cpp`) | `5.41 GiB` | `10.986` | `10.859 ± 0.243` | `0.1799 ± 0.0052` *(vs Q8)* | `81.81%` | — | — |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`, `a8=True`)** | **`4.04 GiB`** | **`12.281`** (`+25.0%`) | **`12.871`** (`+33.20%`) | **`0.3200 ± 0.0076`** *(60ch: `0.4359`)* | **`75.34%`** *(60ch: `72.73%`)* | `95.97%` / `3.29%` | **`0.2300`** (`+7.35%`) |
| **Nanbeige4.3-3B** | `BF16` (PyTorch) / `BF16` (`llama.cpp`)‡ | `7.77 GiB` | `52.940` / `41.898`‡ | `34.987` / `30.682 ± 0.932`‡ | `0.0000` (ceiling) | `100.0%` | — | `0.0000` |
| Nanbeige4.3-3B | Official `Q4_K_M` (`llama.cpp`)‡ | `2.60 GiB` | `42.358` | `30.806 ± 0.926` | `0.0749 ± 0.0060` *(vs BF16)* | `88.97%` | — | — |
| Nanbeige4.3-3B | Community `Q3_K_M` (`llama.cpp`)‡ | `2.02 GiB` | `45.161` | `33.649 ± 0.997` | `0.3596 ± 0.0127` *(vs BF16)* | `73.19%` | — | — |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`, `a8=True`)** | **`1.65 GiB`** | **`53.964`** (`+1.9%`) | **`37.931`** (`+8.41%`) | **`0.7414 ± 0.0181`** *(60ch: `0.6761`)* | **`63.60%`** *(60ch: `65.49%`)* | `89.21%` / `4.64%` | **`0.4373`** (`+0.79%`) |

> **Methodological Notes (Full Transparency):**
> - **† Why `Qwen4 UD-IQ2_XXS` exhibits lower WikiText-2 PPL (`6.744`) than `Q8_0` (`7.179`):** Importance-matrix (`imatrix`) GGUF quantizations calibrated on Wikipedia-heavy corpora can slightly over-sharpen probabilities on `wikitext-2-raw-v1`, lowering raw PPL even while true KL divergence rises (`0.2342`) and downstream `ARC-C` / `HumanEval` scores decline (`84.76% → 81.71%`). This is why reporting **KL divergence + multi-benchmark downstream accuracy** together is essential.
> - **‡ Why `Nanbeige4.3-3B` `llama.cpp` vs PyTorch BF16 WT2 PPL differs (`30.68` vs `34.99`):** `llama-perplexity` prepends the Llama BOS token (`<|begin_of_text|>`) to every 512-token chunk, whereas PyTorch evaluates contiguous token streams without per-chunk BOS; **each variant is always compared strictly against its own engine's BF16 baseline** (`+8.41%` Tarkh vs PyTorch BF16; `+9.67%` `Q3_K_M` vs `llama.cpp` BF16).
> - **6-Domain Held-Out vs WikiText-2:** All four Tarkh v2.0 champions achieve substantially lower KLD on realistic multi-domain chat/code/math/JSON/tool/multilingual corpora (`KL 0.135–0.277` across MoE champions, `+0.79%` to `+8.32%` `ΔPPL`) than on raw 2016 Wikipedia text.

---

## 4. Live 16-Task Multilingual Tool-Calling Suite (`EN / FR / ZH / JA`)

Evaluated greedily (`temperature=0.0`, exact full vocabulary, native Hugging Face chat/tool templates) across typed schemas, nested JSON, parallel multi-calls, SQL/file operations, and 3 abstention traps:

<p align="center">
  <img src="../reports/v2/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 16-Task Multilingual Tool-Calling vs Reference GGUFs" />
</p>

---

## 5. Runtime Zero-Degradation Proofs: `TARKH-MFlashKV-Edge v2`, Lazy Vision & Lazy Geometric KV

Quantization quality is meaningless if long-context KV compression, disk spill, or multimodal scaffolding silently degrades outputs at runtime. Tarkh v2.0 verifies three runtime invariants across all four frozen `.tarkh` checkpoints:

1. **`TARKH-MFlashKV-Edge v2` — `0-ULP` (`0.000000e+00`) Bit-Exact Parity Across All 4 Models:**
   - Combines **`Block-16 BinKV-Q4`** sparse prescoring with **`4 KiB`-aligned native `f2fs` / `APFS` unlinked spill**, enabled **100% automatically (zero opt-in flags)** across Android, iOS, Raspberry Pi 5, and Tarkh Desktop.
   - Verified to **`0-ULP` (`0.000000e+00`) bit-exact logit parity** across all 4 frozen `.tarkh` checkpoints (`Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`, `Nanbeige4.3-3B`) covering four operational paths: **fresh `MFlashKV`**, **`.kvcache` save/restore interop**, **truncate / partial restore**, and **`128K` context**.
2. **Vault-7 `6,146`-Token Needle-in-a-Haystack (67% Spilled to Disk):**
   - With `67%` of KV history spilled to unlinked `4 KiB`-aligned flash storage, `TARKH-MFlashKV-Edge v2` retrieves the exact needle **`AMBER-FALCON-9421`** (`100%` recall) while slashing disk read amplification by **`95.6×`** (**`1,559.23 MiB → 16.30 MiB`**).
   - Across `128K–256K` contexts on a 12 GB Galaxy S24 Ultra, KV RAM drops by **`-84.1%` to `-90.3%`**: `Qwen4-35B` `170.5 MiB` vs `1,130 MiB` (`-85.0%` @ `128K`) and `260.9 MiB` vs `2,260 MiB` (`-88.5%` / `-2.0 GiB` @ `256K`); `MiniCPM5-15B` `253.4 MiB` vs `1,597 MiB` (`-84.1%` @ `128K`) and `394.5 MiB` vs `3,194 MiB` (`-87.6%` / `-2.73 GiB` @ `256K`); `Inkling-2-Mini` `384.6 MiB` vs `2,464 MiB` (`-84.4%` @ `128K`); and `Nanbeige4.3-3B` `978.1 MiB` vs `10,032 MiB` (**`-90.3%` / `-8.84 GiB`** @ `128K`).
3. **Lazy Vision (`0 ms` / `0 MiB` Boot) & Lazy Geometric KV Allocation:**
   - **Lazy Vision**: Qwen4's bundled `0.57 GiB` (`586 MiB`) 27-layer ViT `mmproj` ships directly in the 1-Click Turnkey Bundle but remains completely unmapped at engine startup and during text/code/math chat (**`0 ms` boot penalty, `0 MiB` RAM overhead**) until the first image is attached.
   - **Lazy Geometric KV**: KV slabs grow geometrically on demand from a compact initial allocation up to `128K–256K`, avoiding upfront multi-gigabyte memory reservations while maintaining exact `0-ULP` mathematical equivalence.

---

## 6. Exact Verified Artifacts & SHA-256 Fingerprints

Every Tarkh v2.0 number in this report corresponds to these exact, frozen, unpruned `.tarkh` (`TARKH001`) binaries:

| Champion Artifact | Exact Byte Size | Format & bpw | SHA-256 |
|---|---:|---|---|
| `Qwen4-35B-A3B-Tarkh-v2.tarkh` | `9,438,519,104 B` (`8.79 GiB`) | `TARKH001` (`2.15 bpw` + `5.07 GiB` `pread` PLE) | `f235e31f2547ca7f4f4991e2ecd104a295dafc96bd765d2cd09986b68214af39` |
| `Inkling-2-Mini-Tarkh-v2.tarkh` | `7,120,386,240 B` (`6.63 GiB`) | `TARKH001` (`2.18 bpw`) | `177db60e03358885160a2f5f04f7837bf3dfc8ac81028df42c99ae1a40ee242c` |
| `MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh` | `4,342,055,296 B` (`4.04 GiB`) | `TARKH001` (`2.31 bpw`) | `eeeb70d4d12413637a71045dc6b68e746b61774499aebf286cd5c520874770c9` |
| `Nanbeige4.3-3B-Tarkh-v2.tarkh` | `1,770,403,840 B` (`1.65 GiB`) | `TARKH001` (`3.40 bpw`) | `48b77df364a4b51d96610a90f710fe0046c1fc4342dcbfd6c7db5ab44e60ee51` |

---

## 7. How to Reproduce Independently

Full step-by-step commands (including `build-pack` SHA-256 verification, `quanta_core --serve` evaluation, `llama-server` GGUF reference evaluation, and `llama-perplexity --kl-divergence` reproduction) are documented in [`benchmarks/QUALITY-PROTOCOL.md`](../benchmarks/QUALITY-PROTOCOL.md) using the Apache-2.0 script [`benchmarks/run_quality_eval_v2.py`](../benchmarks/run_quality_eval_v2.py).

```bash
# 1. Build the exact frozen benchmark pack (verify sha256=e5a5ec12c1106fbe663d23e673c0ce022c766ae86944d0a04ed6555f2781a229)
python3 benchmarks/run_quality_eval_v2.py build-pack --out tarkh_quality_pack_v2.json

# 2. Score any local Tarkh v2.0 server (`quanta_core --serve --port 8080`)
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8080 --name Qwen4-35B-Tarkh-v2 \
  --pack tarkh_quality_pack_v2.json --tasks gsm8k,humaneval --workers 1 --out qwen4_tarkh.json

# 3. Score any Unsloth / Bartowski / Official GGUF (`llama-server -ngl 99 --port 8081`)
python3 benchmarks/run_quality_eval_v2.py eval \
  --url http://127.0.0.1:8081 --name Qwen4-35B-UD-Q4_K_M \
  --pack tarkh_quality_pack_v2.json --tasks mmlu,arc,hellaswag,winogrande,gsm8k,humaneval --workers 8 --out qwen4_q4km.json
```

---

*Authored by **Ruben Torney** ([rubentorney.com](https://rubentorney.com)) — Tarkh v2.0 Transparent Quality Evaluation.*
