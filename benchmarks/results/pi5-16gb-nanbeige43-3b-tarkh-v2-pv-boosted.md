# Tarkh Transparent Benchmark Report — NANBEIGE (Raspberry Pi 5 Model B Rev 1.1)

> Protocol: `Tarkh Transparent Benchmark Protocol v2.0.0` | Generated: `2026-12-11T15:23:09Z`
> **Full Disclosure**: Prefill (`pp`) and decode (`tg`) are strictly separated. Rejected draft tokens are never counted. Plain `B=1` (zero speculation, zero suffix lookup), KV cache precision (`K8V8` vs `K8V4+QSA64`), Lossless `0-ULP` Speculative, and optional Approximate Turbo are reported separately.

## 1. Hardware, Binary & Model Provenance

| Field | Value |
|---|---|
| **Device** | `Raspberry Pi 5 Model B Rev 1.1` |
| **OS / Kernel** | `Linux raspberrypi 6.18.34+rpt-rpi-2712 #1 SMP PREEMPT Debian 1:6.18.34-1+rpt1 (2026-06-09) aarch64 GNU/Linux` |
| **CPU / Governor** | `CPU(s):                                  4;On-line CPU(s) list:                     0-3;Model name:                              Cortex-A76;CPU(s) scaling MHz:                      100%;CPU max MHz:                             2400.0000;CPU min MHz:                             1500.0000;NUMA node0 CPU(s):                       0-3;NUMA node1 CPU(s):                       0-3;NUMA node2 CPU(s):                       0-3;NUMA node3 CPU(s):                       0-3;NUMA node4 CPU(s):                       0-3;NUMA node5 CPU(s):                       0-3;NUMA node6 CPU(s):                       0-3;NUMA node7 CPU(s):                       0-3;` (`governor=performance`) |
| **RAM / Swap (Start -> End)** | `16218.4 MiB` total · `11958.1 -> 11986.1 MiB` avail · swap used `2047.8 -> 2036.5 MiB` |
| **Thermal / Throttle (Start -> End)** | `temp=64.8'C -> temp=71.4'C` · throttled `throttled=0x80000 -> throttled=0x80000` |
| **Engine Binary** | `quanta_core` (git `n/a`, sha256 `410433857126c9ea`, `g++ (Debian 14.2.0-19) 14.2.0`) |
| **Model GGUF** | `model.tarkh` (`1.65 GiB`, sha256 `48b77df364a4b51d`) |
| **Drafter Pack/GGUF** | `nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack` (`309.7 MiB`, sha256 `05cee2d0f71aa191`) |
| **Sampling / Batch / Repeats** | Greedy `temp=0.0` (deterministic argmax), `batch=1`, fresh process per config, Suite A `n=128` tok (`repeats=2`), Suite B `n=96` tok |

## 2. Suite A — Diverse Non-Repetitive Workloads (`4` Domains, No Cherry-Picking)

| Mode (Disclosed Precision & Spec) | Workload | `pp` R1 / R2 (t/s) | `tg` R1 Cold / R2 Warm (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` R1 / R2 | Parity vs Plain `B=1` |
|---|---|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W1_prose` | 20.10 / 20.40 | 4.03 / **3.68** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W2_code` | 20.74 / 16.70 | 4.02 / **3.70** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W3_json` | 19.88 / 19.76 | 3.74 / **3.74** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | `W4_fr` | 20.09 / 20.22 | 3.98 / **3.75** | 128 | none (`B=1`) | 0 / 0 | baseline |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W1_prose` | 20.38 / 19.87 | 4.90 / **4.31** | 128 | 33.3% / 1.67 | 6 / 3 | 14.6% prefix (80/549 chars) |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W2_code` | 20.83 / 20.83 | 4.79 / **4.37** | 128 | 33.1% / 1.61 | 0 / 0 | 100% exact |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W3_json` | 18.92 / 15.12 | 6.21 / **5.55** | 128 | 49.0% / 2.49 | 0 / 7 | 81.1% prefix (275/339 chars) |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | `W4_fr` | 19.47 / 15.85 | 4.31 / **3.68** | 128 | 30.5% / 1.46 | 0 / 122 | 1.4% prefix (6/417 chars) |

### Suite A Macro Summary (Mean / Min / Max across all tested workloads)

| Mode | Workloads | Mean `pp` (t/s) | Mean `tg` (t/s) | Min `tg` (t/s) | Max `tg` (t/s) |
|---|---:|---:|---:|---:|---:|
| `Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` | 4 | 19.27 | **3.72** | 3.68 | 3.75 |
| `Tarkh v2 DFlash2 (K8V4 KV, full vocab)` | 4 | 17.92 | **4.48** | 3.68 | 5.55 |

## 3. Suite B — Multi-Context Scaling + Needle-in-a-Haystack Coherence Proof (Unique Non-Repetitive C++20 Corpus)

| Mode (KV Precision & Spec) | Target Ctx | Actual `pp` Tok | `pp` (t/s) | `tg` (t/s) | Out Tok | Spec `acc` / `mean_len` | `majflt` | Needle Recall (`3/3`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Plain B=1 (NO spec, K8V8 KV)` | `128` | 201 | 19.64 | **3.44** | 96 | none (`B=1`) | 39 | **PASS (3/3)** |
| `Plain B=1 (NO spec, K8V8 KV)` | `2048` | 2468 | 11.81 | **2.46** | 96 | none (`B=1`) | 90 | **PASS (3/3)** |

## 4. Verbatim Output Samples (Anti-Lobotomy Proof)

**`Plain B=1 (NO spec, Dense K8V8 KV, full vocab)` on `W1_prose`:**
```text
### Why Tail Latency at p99 Degrades Disproportionately at 70% → 92% Utilization

When a distributed storage cluster transitions from **70% to 92% utilization**, tail latency at p99 degrades disproportionately due to the fundamental physics and constraints of distributed storage architectures. The degradation is not merely a linear increase in average latency; it manifests as an **asymmetric, nonlinear blow-up** in the tail. Here is the technical breakdown:

---

#### 1. **Resource Contention and Resource Saturation**
* **At 70% utilization:**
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

Voici une explication détaillée en français, structurée en deux parties : d'abord, **le problème** lié à la bande passante ; ensuite, **comment le décodage spécifique (speculatif) amortit cette limite** sans modifier les tokens générés.

---

## 📌
```
**`Tarkh v2 DFlash2 (K8V4 KV, full vocab)` on `W1_prose`:**
```text
### Why Tail Latency at p99 Degrades Disproportionately at 70% → 92% Utilization in a Distributed Storage Cluster

When a distributed storage cluster transitions from **70% to 92% utilization**, tail latency at p99 degrades disproportionately due to the fundamental shift in resource contention, network topology, and failure propagation mechanisms inherent in high-load regimes.

---

#### 1. Resource Saturation & Node-Level Contention
* **Resource Exhaustion:** At 70% utilization, nodes have headroom for low-volume, predictable I/O. At
```
**`Tarkh v2 DFlash2 (K8V4 KV, full vocab)` on `W2_code`:**
```text
Here is a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking `try_acquire(cost)`, and blocking `acquire(cost, timeout)`.

### Implementation Details:
- **Thread-Safety**: Uses a `threading.Lock` to synchronize access to bucket states and refill calculations.
- **Monotonic Clock Refill**: Uses `time.monotonic()` to track elapsed time and refill tokens based on a fixed rate.
- **Burst Capacity**: Allows an initial burst of tokens beyond the standard steady-rate limit before refilling
```
**Deepest Context `Plain B=1 (NO spec, K8V8 KV)` @ `~2048` tok (Needle `3/3`):**
```text
## Exact Deployment Audit Values

Based strictly on the `TARKH_BENCHMARK_AUDIT_RECORD` comment in the source excerpt:

- **`deployment_codename`**: `ALPINE-KESTREL-7492`
- **`max_ring_buffer_bytes`**: `4194304`
- **`failover_port`**: `18443`
```

## 5. Exact Copy-Paste Reproduction Commands

```bash
# plain_b1_k8v8 | W1_prose
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'
# plain_b1_k8v8 | W2_code
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'
# plain_b1_k8v8 | W3_json
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'
# plain_b1_k8v8 | W4_fr
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 128 --repeats 2 -p 'Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'
# spec_df2_lossless_k8v4 | W1_prose
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --dflash2 /home/admin/models/drafters_v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p 'Explain why tail latency at p99 degrades disproportionately when a distributed storage cluster transitions from 70% to 92% utilization, and describe two queueing-theory mitigations with concrete trade-offs.'
# spec_df2_lossless_k8v4 | W2_code
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --dflash2 /home/admin/models/drafters_v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p 'Write a self-contained Python 3 class implementing a thread-safe token-bucket rate limiter with monotonic clock refill, burst capacity, non-blocking try_acquire(cost), and blocking acquire(cost, timeout) methods.'
# spec_df2_lossless_k8v4 | W3_json
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --dflash2 /home/admin/models/drafters_v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p 'Extract all metrics from this incident report into a single valid JSON object with keys service, region, p99_ms, error_rate_pct, root_cause, and mitigations (array of strings): At 14:22 UTC the eu-west-1 checkout-api service spiked to 842.5 ms p99 latency with a 4.18% HTTP 503 error rate caused by connection pool exhaustion after a Redis failover; operators doubled max_conns to 512 and enabled circuit breaking.'
# spec_df2_lossless_k8v4 | W4_fr
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --dflash2 /home/admin/models/drafters_v2/nanbeige43-3b-dflash2-v2-sl16k-3l-q4.pack --spec-k 7 --draft-conf 0.55 --df2-vocab 8192 --kv-k8v4 --codec full --draft-tap output -n 128 --repeats 2 -p 'Explique en francais pourquoi la bande passante memoire limite la vitesse de decodage d'\''un modele de langage local sur Raspberry Pi 5, et comment le decodage speculatif amortit cette limite sans changer les tokens generes.'
# plain_b1_k8v8 | ctx~128
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 2048 --no-spec --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (586 chars)>'
# plain_b1_k8v8 | ctx~2048
/home/admin/quanta_core_v20_pi5 --model /home/admin/models/tarkh/Nanbeige4.3-3B-Tarkh-v2-PV/model.tarkh -t 4 -c 3379 --no-spec --codec full --hot-head-tau 0 -n 96 --repeats 1 -p '<NON_REPETITIVE_CORPUS_PROMPT (6793 chars)>'
```
