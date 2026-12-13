# Tarkh Transparent Benchmark Report — NANBEIGE (SM-S928B (SM8650))

> Protocol: `Tarkh Transparent Benchmark Protocol v2.0.0` | Generated: `2026-12-11T15:07:33Z`
> **Full Disclosure**: Prefill (`pp`) and decode (`tg`) are strictly separated. Rejected draft tokens are never counted. Plain `B=1` (zero speculation, zero suffix lookup), KV cache precision (`K8V8` vs `K8V4+QSA64`), Lossless `0-ULP` Speculative, and optional Approximate Turbo are reported separately.

## 1. Hardware, Binary & Model Provenance

| Field | Value |
|---|---|
| **Device** | `SM-S928B (SM8650)` |
| **OS / Kernel** | `Linux localhost 6.1.162-android14-11-34343818-abS928BXXU6EZIF #1 SMP PREEMPT Sat Sep 19 08:12:04 UTC 2026 aarch64 Toybox` |
| **CPU / Governor** | `SM8650 · cores=0-7 · max_khz=3398400` (`governor=walt`) |
| **RAM / Swap (Start -> End)** | `11084.5 MiB` total · `7019.1 -> 0 MiB` avail · swap used `1937.4 -> 0 MiB` |
| **Thermal / Throttle (Start -> End)** | `44.6'C (cpuss-0) -> adb: device 'R3CX809HD3T' not found` · throttled `android-thermal -> android-thermal` |
| **Engine Binary** | `quanta_core` (git `e39c436`, sha256 `4f7583ac6aed4ffe`, `Android NDK clang++ (armv8.2-a+dotprod+fp16+i8mm)`) |
| **Model GGUF** | `model.tarkh` (`1.65 GiB`, sha256 `48b77df364a4b51d`) |
| **Drafter Pack/GGUF** | `nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack` (`309.7 MiB`, sha256 `05cee2d0f71aa191`) |
| **Sampling / Batch / Repeats** | Greedy `temp=0.0` (deterministic argmax), `batch=1`, fresh process per config, Suite A `n=128` tok (`repeats=2`), Suite B `n=96` tok |

## 2. Suite A — Diverse Non-Repetitive Workloads (`4` Domains, No Cherry-Picking)

| Mode (Disclosed Precision & Spec) | Workload | `pp` R1 / R2 (t/s) | `tg` R1 Cold / R2 Warm (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` R1 / R2 | Parity vs Plain `B=1` |
|---|---|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W1_prose` | 64.81 / 55.85 | 13.20 / **10.52** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W2_code` | 57.74 / 48.67 | 11.17 / **9.30** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W3_json` | 49.78 / 42.64 | 9.85 / **10.01** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W4_fr` | 41.66 / 42.68 | 9.57 / **9.95** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W1_prose` | 40.19 / 42.23 | 10.53 / **10.49** | 128 | 34.2% / 1.67 | 842 / 23 | 14.3% prefix (80/559 chars) |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W2_code` | 38.57 / 41.18 | 10.81 / **10.23** | 128 | 37.1% / 1.69 | 756 / 0 | 70.7% prefix (425/601 chars) |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W3_json` | 42.79 / 40.47 | 13.65 / **12.72** | 128 | 49.3% / 2.44 | 193 / 0 | 80.9% prefix (275/340 chars) |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W4_fr` | 40.36 / 36.92 | 9.20 / **8.33** | 128 | 30.1% / 1.44 | 134 / 0 | 35.7% prefix (146/409 chars) |

### Suite A Macro Summary (Mean / Min / Max across all tested workloads)

| Mode | Workloads | Mean `pp` (t/s) | Mean `tg` (t/s) | Min `tg` (t/s) | Max `tg` (t/s) |
|---|---:|---:|---:|---:|---:|
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | 4 | 47.46 | **9.95** | 9.30 | 10.52 |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | 4 | 40.20 | **10.44** | 8.33 | 12.72 |

## 3. Suite B — Multi-Context Scaling + Needle-in-a-Haystack Coherence Proof (Unique Non-Repetitive C++20 Corpus)

| Mode (KV Precision & Spec) | Target Ctx | Actual `pp` Tok | `pp` (t/s) | `tg` (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` | Needle Recall (`3/3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, K8V8 KV)` | `128` | 204 | 34.79 | **8.85** | 96 | none (`B=1`) | 0 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K8V8 KV)` | `2048` | 2476 | 21.19 | **6.08** | 96 | none (`B=1`) | 0 | PARTIAL/FAIL (2/3) |
| `Plain B=1 (NO spec, K8V8 KV)` | 4096 | - | ERROR | ERROR | 0 | - | - | FAIL |

## 4. Verbatim Output Samples (Anti-Lobotomy Proof)

**`Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` on `W1_prose`:**
```text
### Why Tail Latency at p99 Degrades Disproportionately at 70% → 92% Utilization

When a distributed storage cluster transitions from **70% to 92% utilization**, tail latency at p99 degrades disproportionately due to the fundamental physics and constraints of distributed storage architectures. The degradation is not merely a simple increase in average latency; it manifests as an **asymmetric, severe tail-latency blowout**. Here is the technical breakdown:

---

#### 1. **Resource Contention and Resource Saturation**
* **At 70% utilization:** The cluster
```
**`Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` on `W2_code`:**
```text
Here is a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking `try_acquire(cost)`, and blocking `acquire(cost, timeout)`.

### Implementation Details:
- **Thread-Safety**: Uses a `threading.Lock` to synchronize access to bucket states and refill calculations.
- **Monotonic Clock Refill**: Uses `time.monotonic()` to track elapsed time and refill tokens based on a fixed rate.
- **Burst Capacity**: Allows an initial burst of tokens beyond the standard steady-rate limit before refilling
```
**`Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` on `W3_json`:**
```text
```json
{
  "service": "checkout-api",
  "region": "eu-west-1",
  "p99_ms": 842.5,
  "error_rate_pct": 4.18,
  "root_cause": "Connection pool exhaustion after a Redis failover",
  "mitigations": [
    "Doubled max_conns to 512",
    "Enabled circuit breaking"
  ]
}
```

### Summary & Extraction Notes

| Field | Value | Context / Source |
```
**`Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` on `W4_fr`:**
```text
# 🔍 **Pourquoi la bande passante limite la vitesse de décodage d'un modèle de langage local sur Raspberry Pi 5, et comment le décodage spécifique amortit cette limite**

Voici une explication détaillée en français, structurée autour de deux axes : **la limite technique** (bande passante + compute) et **la stratégie de décodage spécifique**.

---

## 📌 **1. Pourquoi la bande passante limite la vitesse de dé
```
**`Tarkh v2 DFlash2 (K8V4 KV, full vocab)` on `W1_prose`:**
```text
### Why Tail Latency at p99 Degrades Disproportionately at 70% → 92% Utilization in a Distributed Storage Cluster

When a distributed storage cluster transitions from **70% to 92% utilization**, tail latency at p99 degrades disproportionately due to the fundamental shift in resource contention, network topology, and failure propagation mechanisms inherent in high-load regimes.

---

#### 1. Resource Saturation & Node-Level Contention
* **Resource Exhaustion:** At 70% utilization, resources (disk I/O, network bandwidth, CPU, cache) are
```
**`Tarkh v2 DFlash2 (K8V4 KV, full vocab)` on `W2_code`:**
```text
Here is a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking `try_acquire(cost)`, and blocking `acquire(cost, timeout)`.

### Implementation Details:
- **Thread-Safety**: Uses a `threading.Lock` to synchronize access to bucket states and refill calculations.
- **Monotonic Clock Refill**: Uses `time.monotonic()` to track elapsed time since initialization, ensuring refill calculations are strictly monotonic and immune to wall-clock adjustments.
- **Burst Capacity**: Allows an initial burst of tokens within 
```

## 5. Exact Copy-Paste Reproduction Commands

```bash
# plain_b1_k8v8 | W1_prose
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'\'''
# plain_b1_k8v8 | W2_code
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'\'''
# plain_b1_k8v8 | W3_json
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'\'''
# plain_b1_k8v8 | W4_fr
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p '\''Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''\'\'''\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'\'''
# spec_df2_lossless_k8v4 | W1_prose
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p '\''Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'\'''
# spec_df2_lossless_k8v4 | W2_code
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p '\''Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'\'''
# spec_df2_lossless_k8v4 | W3_json
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p '\''Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'\'''
# spec_df2_lossless_k8v4 | W4_fr
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/drafters/v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p '\''Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''\'\'''\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'\'''
# plain_b1_k8v8 | ctx~128
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'\'''
# plain_b1_k8v8 | ctx~2048
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 3379 --no-spec --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'\'''
# plain_b1_k8v8 | ctx~4096
adb -s R3CX809HD3T shell '/data/local/tmp/libquanta_core_v20_i8mm.so --model /sdcard/Android/media/dev.quanta.quanta_app/models/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 6 -c 6246 --no-spec --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '\''<NON_REPETITIVE_CORPUS_PROMPT (13449 chars)>'\'''
```
