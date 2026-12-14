## Summary

<!-- Explain what this PR changes, the root cause (for bug fixes / perf PRs), and why it matters for Tarkh users. -->

## Quantifiable Before / After Evidence (Required for Engine, Perf, Memory & Bug Fixes)

> **Every performance, memory, quantization, or bug-fix PR must include reproducible, verifiable measurements on real hardware (or deterministic test output).**

| Metric | Before | After | Hardware / Model / Flags |
| :--- | :---: | :---: | :--- |
| Decode (`tg tok/s`) | | | |
| Prefill (`pp tok/s`) / TTFT | | | |
| RAM / `VmSwap` / `majflt` | | | |
| Quality / Parity (0-ULP, exact greedy, GSM8K/MMLU/etc.) | | | |

<details>
<summary>Reproducible commands & raw verification output</summary>

```bash
# Exact commands used to reproduce and verify this PR:

```

</details>

## Verification Checklist

- [ ] **Zero Quality Regression**: Lossless parity verified (exact greedy / 0-ULP / Monte Carlo / benchmark check where applicable).
- [ ] **Zero Decode Regression**: Real-world interactive decode (`tg`) and TTFT/prefill (`pp`) verified on target hardware.
- [ ] **C++20 Unit Tests**: `test_kernels`, `test_pi_agent_streaming`, `test_spec_sampling_t`, `test_http_continue`, `test_sampling_minp` (and model-specific tests if touched) pass.
- [ ] **Flutter / Android Tests** (if `quanta_app/` touched): `flutter analyze` (0 issues), `flutter test`, and `./gradlew :app:testDebugUnitTest` pass.
- [ ] **Zero-Opt-In UX**: Improvements work automatically by default without adding mandatory CLI flags.
