# Tarkh Transparent Benchmark Report — QWEN4 (SM-S928B (SM8650))

> Protocol: `Tarkh Transparent Benchmark Protocol v2.0.0` | Generated: `2026-12-11T15:26:45Z`
> **Full Disclosure**: Prefill (`pp`) and decode (`tg`) are strictly separated. Rejected draft tokens are never counted. Plain `B=1` (zero speculation, zero suffix lookup), KV cache precision (`K8V8` vs `K8V4+QSA64`), Lossless `0-ULP` Speculative, and optional Approximate Turbo are reported separately.

## 1. Hardware, Binary & Model Provenance

| Field | Value |
|---|---|
| **Device** | `SM-S928B (SM8650)` |
| **OS / Kernel** | `Linux localhost 6.1.162-android14-11-34343818-abS928BXXU6EZIF #1 SMP PREEMPT Sat Sep 19 08:12:04 UTC 2026 aarch64 Toybox` |
| **CPU / Governor** | `SM8650 · cores=0-7 · max_khz=3398400` (`governor=walt`) |
| **RAM / Swap (Start -> End)** | `11084.5 MiB` total · `6416.6 -> 7774.1 MiB` avail · swap used `1511.6 -> 3043.1 MiB` |
| **Thermal / Throttle (Start -> End)** | `48.1'C (cpuss-0) -> 52.4'C (cpuss-0)` · throttled `android-thermal -> android-thermal` |
| **Engine Binary** | `quanta_core` (git `e39c436`, sha256 `4f7583ac6aed4ffe`, `Android NDK clang++ (armv8.2-a+dotprod+fp16+i8mm)`) |
| **Model GGUF** | `model.tarkh` (`8.79 GiB`, sha256 `29db93e343082671`) |
| **Drafter Pack/GGUF** | `qwen4-35b-dflash2-v2-sl16k-5l-q4.pack` (`212.4 MiB`, sha256 `e6cf06d606675a62`) |
| **Sampling / Batch / Repeats** | Greedy `temp=0.0` (deterministic argmax), `batch=1`, fresh process per config, Suite A `n=128` tok (`repeats=2`), Suite B `n=96` tok |

## 2. Suite A — Diverse Non-Repetitive Workloads (`4` Domains, No Cherry-Picking)

| Mode (Disclosed Precision & Spec) | Workload | `pp` R1 / R2 (t/s) | `tg` R1 Cold / R2 Warm (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` R1 / R2 | Parity vs Plain `B=1` |
|---|---|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W1_prose` | 23.56 / 49.06 | 10.65 / **14.52** | 128 | none (`B=1`) | 6561 / 2896 | baseline |
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W2_code` | 36.67 / 63.18 | 11.69 / **18.18** | 128 | none (`B=1`) | 4079 / 50 | baseline |
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W3_json` | 40.45 / 48.67 | 10.77 / **12.72** | 128 | none (`B=1`) | 6689 / 3414 | baseline |
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | `W4_fr` | 39.16 / 60.06 | 12.22 / **16.58** | 128 | none (`B=1`) | 2494 / 78 | baseline |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W1_prose` | 40.10 / 61.85 | 11.50 / **16.76** | 128 | none (`B=1`) | 3703 / 74 | 36.8% prefix (165/448 chars) |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W2_code` | 38.81 / 63.20 | 11.71 / **16.32** | 128 | none (`B=1`) | 2267 / 57 | 29.0% prefix (162/558 chars) |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W3_json` | 34.61 / 50.01 | 9.24 / **13.50** | 128 | none (`B=1`) | 4723 / 4292 | 82.2% prefix (282/343 chars) |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | `W4_fr` | 41.65 / 64.21 | 12.27 / **17.02** | 128 | none (`B=1`) | 2417 / 69 | 0.4% prefix (2/548 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W1_prose` | 39.96 / 63.34 | 11.79 / **15.88** | 128 | 31.4% / 2.40 | 4002 / 504 | 41.0% prefix (165/402 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W2_code` | 39.09 / 45.08 | 10.08 / **13.15** | 128 | 24.5% / 2.27 | 4681 / 2224 | 32.8% prefix (188/573 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W3_json` | 41.84 / 56.39 | 12.15 / **14.04** | 128 | 35.8% / 2.82 | 8900 / 3583 | 82.2% prefix (282/343 chars) |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | `W4_fr` | 41.24 / 64.53 | 9.64 / **12.81** | 128 | 20.1% / 1.79 | 3441 / 65 | 12.3% prefix (66/538 chars) |

### Suite A Macro Summary (Mean / Min / Max across all tested workloads)

| Mode | Workloads | Mean `pp` (t/s) | Mean `tg` (t/s) | Min `tg` (t/s) | Max `tg` (t/s) |
|---|---:|---:|---:|---:|---:|
| `Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` | 4 | 55.24 | **15.50** | 12.72 | 18.18 |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` | 4 | 59.82 | **15.90** | 13.50 | 17.02 |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35, bud=EXACT)` | 4 | 57.34 | **13.97** | 12.81 | 15.88 |

## 3. Suite B — Multi-Context Scaling + Needle-in-a-Haystack Coherence Proof (Unique Non-Repetitive C++20 Corpus)

| Mode (KV Precision & Spec) | Target Ctx | Actual `pp` Tok | `pp` (t/s) | `tg` (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` | Needle Recall (`3/3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `128` | 171 | 43.25 | **10.77** | 96 | none (`B=1`) | 3079 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `2048` | 2092 | 47.99 | **9.67** | 96 | none (`B=1`) | 32301 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `4096` | 4286 | 44.81 | **8.40** | 96 | none (`B=1`) | 67579 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | `8192` | 8730 | 36.96 | **7.64** | 96 | none (`B=1`) | 153454 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V8 KV)` | 16384 | - | ERROR | ERROR | 0 | - | - | FAIL |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `128` | 171 | 43.26 | **12.55** | 96 | none (`B=1`) | 3920 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `2048` | 2092 | 49.67 | **9.61** | 96 | none (`B=1`) | 30997 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `4096` | 4286 | 47.59 | **9.80** | 96 | none (`B=1`) | 53176 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | `8192` | 8730 | 46.94 | **8.58** | 96 | none (`B=1`) | 123738 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K=8, K8V4+QSA64)` | 16384 | - | ERROR | ERROR | 0 | - | - | FAIL |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` | `128` | 171 | 36.83 | **9.13** | 96 | 25.7% / 2.26 | 10276 | **PASS (3/3)** |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` | `2048` | 2092 | 47.44 | **7.66** | 96 | 26.8% / 2.44 | 83213 | **PASS (3/3)** |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` | `4096` | 4286 | 41.41 | **5.82** | 96 | 21.5% / 1.86 | 170595 | **PASS (3/3)** |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` | `8192` | 8730 | 34.55 | **4.63** | 96 | 21.5% / 1.90 | 329248 | **PASS (3/3)** |
| `Tarkh v2 DFlash2 (K=8, K8V4 KV, conf=0.35)` | 16384 | - | ERROR | ERROR | 0 | - | - | FAIL |

## 4. Verbatim Output Samples (Anti-Lobotomy Proof)

**`Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` on `W1_prose`:**
```text
# Why p99 degrades disproportionately between 70% and 92% utilization

## The core mechanism: nonlinear queue growth

In queueing theory, latency is governed by the **utilization ratio ρ = λ/μ** (arrival rate / service rate). As ρ approaches 1, latency grows hyperbolically:

$$L \approx \frac{1}{1 - \rho}$$

At ρ = 0.70, the denominator is 0.30. At ρ = 0.92, the denominator is 0.08 — a **3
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
            capacity: Maximum number of tokens the bucket can hold.
        """
        if rate <= 0:
            raise ValueError("rate must be positive")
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

**Notes:**
- `p99_ms` and `error_rate_pct` are numeric (not
```
**`Plain B=1 (NO spec, K=8, K8V8 KV, full vocab)` on `W4_fr`:**
```text
# La bande passante mémoire et le décodage sur Raspberry Pi 5

## Pourquoi la bande passante limite la vitesse

Le décodage d'un modèle de langage est dominé par des lectures de poids. Pour chaque token généré, il faut charger les matrices de poids depuis la RAM vers le processeur. Sur un Raspberry Pi 5, la bande passante mémoire est limitée (environ 12 GB/s pour la LPDDR4), ce qui crée un goulot d'étranglement : le processeur attend les données, et c'est cette attente qui dicte la vitesse.

Contra
```
**`Plain B=1 (NO spec, K=8, K8V4+QSA64 KV, full vocab)` on `W1_prose`:**
```text
# Why p99 degrades disproportionately between 70% and 92% utilization

## The core mechanism: nonlinear queue growth

In queueing theory, latency is governed by the ratio ρ = λ/μ (arrival rate ÷ service rate). As ρ approaches 1, wait time scales as:

$$W \approx \frac{1}{1 - \rho}$$

This function is **convex** — it grows slowly at low ρ but accelerates sharply as ρ approaches 1. Concretely:

| ρ | Relative wait time |
|----|-------------------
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

    def __init__(self, rate: float, capacity: int):
        """
        Args:
            rate: Tokens replenished per second.
            capacity: Maximum tokens the bucket can hold.
        """
        if
```

## 5. Exact Copy-Paste Reproduction Commands

```bash
# plain_b1_k8v8 | W1_prose
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'\'''
# plain_b1_k8v8 | W2_code
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'\'''
# plain_b1_k8v8 | W3_json
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'\'''
# plain_b1_k8v8 | W4_fr
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''\'\'''\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'\'''
# plain_b1_k8v4_qsa64 | W1_prose
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'\'''
# plain_b1_k8v4_qsa64 | W2_code
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'\'''
# plain_b1_k8v4_qsa64 | W3_json
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'\'''
# plain_b1_k8v4_qsa64 | W4_fr
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''\'\'''\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'\'''
# spec_df2_k8v4 | W1_prose
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p '\''Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'\'''
# spec_df2_k8v4 | W2_code
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p '\''Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'\'''
# spec_df2_k8v4 | W3_json
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p '\''Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'\'''
# spec_df2_k8v4 | W4_fr
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 128 --repeats 2 -p '\''Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''\'\'''\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'\'''
# plain_b1_k8v8 | ctx~128
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'\'''
# plain_b1_k8v8 | ctx~2048
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 3379 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'\'''
# plain_b1_k8v8 | ctx~4096
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 6246 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (13449 chars)>'\'''
# plain_b1_k8v8 | ctx~8192
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 11980 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (26761 chars)>'\'''
# plain_b1_k8v8 | ctx~16384
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 23449 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (53385 chars)>'\'''
# plain_b1_k8v4_qsa64 | ctx~128
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'\'''
# plain_b1_k8v4_qsa64 | ctx~2048
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 3379 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'\'''
# plain_b1_k8v4_qsa64 | ctx~4096
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 6246 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (13449 chars)>'\'''
# plain_b1_k8v4_qsa64 | ctx~8192
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 11980 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (26761 chars)>'\'''
# plain_b1_k8v4_qsa64 | ctx~16384
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 23449 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --no-spec --lookup-max-t 0 --kv-k8v4 --kv-sparse-k 64 --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (53385 chars)>'\'''
# spec_df2_k8v4 | ctx~128
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 2048 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'\'''
# spec_df2_k8v4 | ctx~2048
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 3379 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'\'''
# spec_df2_k8v4 | ctx~4096
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 6246 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (13449 chars)>'\'''
# spec_df2_k8v4 | ctx~8192
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 11980 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (26761 chars)>'\'''
# spec_df2_k8v4 | ctx~16384
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v1-Turbo20-HQ/model.tarkh -t 6 -c 23449 --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/qwen4-35b-dflash2-v2-sl16k-5l-q4.pack --spec-k 7 --draft-conf 0.35 --df2-vocab 8192 --lookup-max-t 0 --kv-k8v4 --codec full -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (53385 chars)>'\'''
```
