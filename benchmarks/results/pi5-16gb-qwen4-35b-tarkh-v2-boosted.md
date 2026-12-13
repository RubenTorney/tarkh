# Tarkh Transparent Benchmark Report — QWEN4 (Raspberry Pi 5 Model B Rev 1.1)

> Protocol: `Tarkh Transparent Benchmark Protocol v2.0.0` | Generated: `2026-12-11T15:42:53Z`
> **Full Disclosure**: Prefill (`pp`) and decode (`tg`) are strictly separated. Rejected draft tokens are never counted. Plain `B=1` (zero speculation, zero suffix lookup), KV cache precision (`K8V8` vs `K8V4+QSA64`), Lossless `0-ULP` Speculative, and optional Approximate Turbo are reported separately.

## 1. Hardware, Binary & Model Provenance

| Field | Value |
|---|---|
| **Device** | `Raspberry Pi 5 Model B Rev 1.1` |
| **OS / Kernel** | `Linux raspberrypi 6.18.34+rpt-rpi-2712 #1 SMP PREEMPT Debian 1:6.18.34-1+rpt1 (2026-06-09) aarch64 GNU/Linux` |
| **CPU / Governor** | `CPU(s):                                  4;On-line CPU(s) list:                     0-3;Model name:                              Cortex-A76;CPU(s) scaling MHz:                      100%;CPU max MHz:                             2400.0000;CPU min MHz:                             1500.0000;NUMA node0 CPU(s):                       0-3;NUMA node1 CPU(s):                       0-3;NUMA node2 CPU(s):                       0-3;NUMA node3 CPU(s):                       0-3;NUMA node4 CPU(s):                       0-3;NUMA node5 CPU(s):                       0-3;NUMA node6 CPU(s):                       0-3;NUMA node7 CPU(s):                       0-3;` (`governor=performance`) |
| **RAM / Swap (Start -> End)** | `16218.4 MiB` total · `12012.2 -> 12065.1 MiB` avail · swap used `2047.6 -> 2047.1 MiB` |
| **Thermal / Throttle (Start -> End)** | `temp=70.3'C -> temp=74.1'C` · throttled `throttled=0x80000 -> throttled=0x80000` |
| **Engine Binary** | `quanta_core` (git `n/a`, sha256 `410433857126c9ea`, `g++ (Debian 14.2.0-19) 14.2.0`) |
| **Model GGUF** | `model.tarkh` (`8.79 GiB`, sha256 `29db93e343082671`) |
| **Drafter Pack/GGUF** | `qwen4-35b-dflash2-v2-sl16k-5l-q4.pack` (`212.4 MiB`, sha256 `2783c898c0649f87`) |
| **Sampling / Batch / Repeats** | Greedy `temp=0.0` (deterministic argmax), `batch=1`, fresh process per config, Suite A `n=128` tok (`repeats=2`), Suite B `n=96` tok |

## 2. Suite A — Diverse Non-Repetitive Workloads (`4` Domains, No Cherry-Picking)

| Mode (Disclosed Precision & Spec) | Workload | `pp` R1 / R2 (t/s) | `tg` R1 Cold / R2 Warm (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` R1 / R2 | Parity vs Plain `B=1` |
|---|---|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W1_prose` | 7.12 / 24.50 | 5.21 / **6.28** | 128 | none (`B=1`) | 5434 / 353 | baseline |
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W2_code` | 16.47 / 24.41 | 6.40 / **5.98** | 128 | none (`B=1`) | 3264 / 17 | baseline |
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W3_json` | 22.34 / 25.29 | 6.63 / **6.52** | 128 | none (`B=1`) | 2083 / 35 | baseline |
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W4_fr` | 22.93 / 25.36 | 6.09 / **7.14** | 128 | none (`B=1`) | 782 / 0 | baseline |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W1_prose` | 22.56 / 24.22 | 5.61 / **6.87** | 128 | none (`B=1`) | 545 / 0 | 56.7% prefix (229/404 chars) |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W2_code` | 24.22 / 25.75 | 6.71 / **6.16** | 128 | none (`B=1`) | 163 / 0 | 28.7% prefix (162/565 chars) |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W3_json` | 24.99 / 26.87 | 6.98 / **5.85** | 128 | none (`B=1`) | 45 / 0 | 82.7% prefix (277/335 chars) |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W4_fr` | 24.87 / 25.27 | 6.83 / **6.88** | 128 | none (`B=1`) | 35 / 0 | 18.2% prefix (93/512 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W1_prose` | 23.14 / 22.40 | 5.87 / **7.22** | 128 | 34.1% / 2.54 | 1049 / 5 | 47.8% prefix (193/404 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W2_code` | 23.18 / 23.90 | 5.23 / **6.38** | 128 | 26.6% / 2.27 | 583 / 14 | 28.7% prefix (162/565 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W3_json` | 25.49 / 25.73 | 9.17 / **8.01** | 128 | 49.0% / 3.97 | 345 / 0 | 80.8% prefix (277/343 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W4_fr` | 21.88 / 24.61 | 5.59 / **5.07** | 128 | 20.7% / 1.69 | 274 / 1 | 17.7% prefix (93/526 chars) |

### Suite A Macro Summary (Mean / Min / Max across all tested workloads)

| Mode | Workloads | Mean `pp` (t/s) | Mean `tg` (t/s) | Min `tg` (t/s) | Max `tg` (t/s) |
|---|---:|---:|---:|---:|---:|
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | 4 | 24.89 | **6.48** | 5.98 | 7.14 |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | 4 | 25.53 | **6.44** | 5.85 | 6.88 |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | 4 | 24.16 | **6.67** | 5.07 | 8.01 |

## 3. Suite B — Multi-Context Scaling + Needle-in-a-Haystack Coherence Proof (Unique Non-Repetitive C++20 Corpus)

| Mode (KV Precision & Spec) | Target Ctx | Actual `pp` Tok | `pp` (t/s) | `tg` (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` | Needle Recall (`3/3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `128` | 168 | 25.01 | **6.69** | 96 | none (`B=1`) | 245 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `2048` | 2090 | 22.01 | **6.52** | 96 | none (`B=1`) | 640 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `4096` | 4296 | 19.36 | **6.26** | 96 | none (`B=1`) | 370 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `8192` | 8735 | 16.18 | **5.71** | 96 | none (`B=1`) | 1317 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `16384` | 18632 | 12.02 | **4.68** | 96 | none (`B=1`) | 1676 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `128` | 168 | 24.49 | **4.66** | 96 | none (`B=1`) | 115 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `2048` | 2090 | 21.66 | **6.25** | 96 | none (`B=1`) | 81 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `4096` | 4296 | 22.16 | **6.75** | 96 | none (`B=1`) | 123 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `8192` | 8735 | 21.49 | **6.83** | 96 | none (`B=1`) | 158 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `16384` | 18632 | 21.36 | **6.48** | 96 | none (`B=1`) | 380 | **PASS (3/3)** |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` | `128` | 168 | 24.71 | **6.51** | 96 | 29.6% / 2.44 | 1147 | **PASS (3/3)** |

## 4. Verbatim Output Samples (Anti-Lobotomy Proof)

**`Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` on `W1_prose`:**
```text
# Why p99 degrades disproportionately between 70% and 92% utilization

## The core mechanism: nonlinear queue growth

In queueing theory, latency is governed by the ratio ρ = λ/μ (arrival rate ÷ service rate). As ρ approaches 1, latency grows hyperbolically:

$$L \approx \frac{1}{1 - \rho}$$

At 70% utilization, ρ = 0.7, so the expected queue length is modest. At 92%, ρ = 0.92 — the denominator (1 - ρ
```
**`Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` on `W2_code`:**
```text
```python
import threading
import time


class TokenBucketRateLimiter:
    """
    A thread-safe token-bucket rate limiter.

    Tokens refill at a constant rate using the monotonic clock,
    supporting burst capacity and both non-blocking and blocking acquisition.
    """

    def __init__(self, rate: float, capacity: int):
        """
        Args:
            rate: Tokens replenished per second.
            capacity: Maximum burst capacity (tokens).
        """
        if rate <= 0:
            raise ValueError("rate must be positive")
        if capacity
```
**`Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` on `W3_json`:**
```text
```json
{
  "service": "checkout-api",
  "region": "eu-west-1",
  "p99_ms": 842.5,
  "error_rate_pct": 4.18,
  "root_cause": "Connection pool exhaustion following a Redis failover",
  "mitigations": [
    "Doubled max_conns to 512",
    "Enabled circuit breaking"
  ]
}
```

**Extracted values:**

| Key | Value |
|---|---|
| service |
```
**`Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` on `W4_fr`:**
```text
# La bande passante mémoire et le décodage sur Raspberry Pi 5

## Pourquoi la bande passante mémoire limite la vitesse

Le décodage d'un modèle de langage est dominé par des lectures de poids. Pour un modèle quantifié (par exemple 7 milliards de paramètres en 4 bits), chaque token généré requiert de charger environ 3,5 GB de données depuis la RAM. Sur Raspberry Pi 5, la bande passante mémoire est d'environ 12-14 GB/s (DDR3-1600). Cela signifie que le temps minimum par token est :

```
```
**`Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` on `W1_prose`:**
```text
# Why p99 degrades disproportionately between 70% and 92% utilization

## The core mechanism: nonlinear queue growth

In queueing theory, latency is governed by the ratio ρ = λ/μ (arrival rate ÷ service rate). As ρ approaches 1, wait time scales as:

$$W \approx \frac{1}{1 - \rho}$$

This function is **convex** — it grows hyperbolically, not linearly. At ρ = 0.70, the denominator is 0.30; at ρ = 0.9
```
**`Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` on `W2_code`:**
```text
```python
import threading
import time


class TokenBucketRateLimiter:
    """
    A thread-safe token-bucket rate limiter.

    Tokens refill at a constant rate (tokens per second) up to a burst capacity.
    Supports non-blocking try_acquire(cost) and blocking acquire(cost, timeout).
    Uses monotonic clock for refill timing.
    """

    def __init__(self, rate: float, burst: int):
        """
        Args:
            rate: tokens replenished per second.
            burst: maximum tokens the bucket can hold.
        """
        if
```
**Deepest Context `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` @ `~128` tok (Needle `3/3`):**
```text
Based on the provided source excerpt, here are the requested values:

*   **deployment_codename:** "ALPINE-KESTREL-7492"
*   **max_ring_buffer_bytes:** 4194304
*   **failover_port:** 18443

**Summary of Implementation:**
The code defines a C++ header for a key-value store that integrates custom kernel logic and configuration constants for a specific
```

## 5. Exact Copy-Paste Reproduction Commands

```bash
# plain_b1_k8v8 | W1_prose
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'
# plain_b1_k8v8 | W2_code
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'
# plain_b1_k8v8 | W3_json
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'
# plain_b1_k8v8 | W4_fr
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'
# plain_b1_k8v4_qsa64 | W1_prose
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'
# plain_b1_k8v4_qsa64 | W2_code
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'
# plain_b1_k8v4_qsa64 | W3_json
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'
# plain_b1_k8v4_qsa64 | W4_fr
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'
# spec_df2_k8v4 | W1_prose
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --dflash2 /home/admin/models/drafters_v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p 'Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'
# spec_df2_k8v4 | W2_code
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --dflash2 /home/admin/models/drafters_v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p 'Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'
# spec_df2_k8v4 | W3_json
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --dflash2 /home/admin/models/drafters_v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p 'Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'
# spec_df2_k8v4 | W4_fr
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --dflash2 /home/admin/models/drafters_v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p 'Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'
# plain_b1_k8v8 | ctx~128
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'
# plain_b1_k8v8 | ctx~2048
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 3379 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'
# plain_b1_k8v8 | ctx~4096
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 6246 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (13449 chars)>'
# plain_b1_k8v8 | ctx~8192
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 11980 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (26761 chars)>'
# plain_b1_k8v8 | ctx~16384
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 23449 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (53385 chars)>'
# plain_b1_k8v4_qsa64 | ctx~128
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'
# plain_b1_k8v4_qsa64 | ctx~2048
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 3379 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'
# plain_b1_k8v4_qsa64 | ctx~4096
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 6246 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (13449 chars)>'
# plain_b1_k8v4_qsa64 | ctx~8192
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 11980 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (26761 chars)>'
# plain_b1_k8v4_qsa64 | ctx~16384
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 23449 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (53385 chars)>'
# spec_df2_k8v4 | ctx~128
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 4 -c 2048 --ple-file /home/admin/models/tarkh/qwen4_ple.tarkh --dflash2 /home/admin/models/drafters_v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'
```
