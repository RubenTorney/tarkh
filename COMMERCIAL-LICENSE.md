# Tarkh Commercial & OEM License

**Copyright (c) 2026 Ruben Torney — [rubentorney.com](https://rubentorney.com)**

Tarkh (`quanta_core`, `quanta_app`, `tarkh_desktop`, and associated runtime libraries) is dual-licensed:

1. **Open Source — GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**
   Free and open source for individuals, researchers, students, non-commercial use, and open-source projects that comply with the terms of the [GNU AGPL v3.0](LICENSE).
2. **Commercial & OEM License (`LicenseRef-Tarkh-Commercial`)**
   For organizations that wish to embed or distribute Tarkh without the copyleft obligations of the AGPL-3.0.

---

## When Do You Need a Commercial License?

You need a Tarkh Commercial License if you want to:
- **Embed `quanta_core` or `QuantaCore.xcframework`** inside a closed-source mobile app (iOS App Store, Google Play, enterprise apps) or desktop product without releasing your full application source code under AGPL-3.0.
- **Ship Tarkh pre-installed on hardware (OEM / ODM / SoC vendors)** — smartphones, tablets, single-board computers, edge appliances, automotive, or IoT devices.
- **Offer a commercial hosted, SDK, or white-label product** built on `quanta_core`, `quanta_app`, or `tarkh_desktop` without disclosing your modified or combined source code.
- **Obtain custom hardware kernels, NPU/GPU backends, or tailored model quantization** (custom `.tarkh` mixed-precision models and target-aligned speculative drafters).

## What Remains Permissively Licensed (`Apache-2.0`)?

To keep transparency, reproducibility, and interoperability 100% open to everyone:
- **`benchmarks/`** (Tarkh Transparent Benchmark Protocol v2.0 harness, corpus, and reports) — [`Apache-2.0`](benchmarks/LICENSE)
- **`docs/` & `TARKH001` binary container specification** — `Apache-2.0`
- **Quantized model weights published on Hugging Face (`RTorney/*`)** — governed by the respective upstream license of each base model (e.g. `Apache-2.0`).

---

## Trademark Notice

The **Tarkh** name and geometric **T** monolith logo are trademarks of Ruben Torney. Use of the open-source license does not grant permission to redistribute modified versions under the "Tarkh" brand or publish unofficial apps as "Tarkh" on app stores without written consent.

## Licensing Inquiries

For commercial, OEM, SDK, or enterprise licensing and custom quantization partnerships:
- **Website**: [https://rubentorney.com](https://rubentorney.com)
- **GitHub**: [@RubenTorney](https://github.com/RubenTorney)
