# Desk Phone Cooling Guide — Turning Any Smartphone Into a Sustained AI Engine

> **Why cooling is the real #1 bottleneck:** Modern smartphone SoCs (Snapdragon 8 Gen 3 / 8 Elite, Apple A17–A19 Pro, Dimensity 9300/9400, Tensor G4/G5) easily burst to **10–12 W** and deliver desktop-class LPDDR5X bandwidth (`75–90 GB/s`), but a sealed glass chassis can only dissipate **3.5–4.5 W** passively. Without basic airflow, any phone throttles after 60–90 seconds of heavy prefill or continuous decode. With 30 seconds of setup, you can run **15B–35B Tarkh v2 models on your desk for hours without thermal slowdown**.

---

## Tier 0 — Free Setup (30 Seconds, Huge Impact)

1. **Take off the case.** Silicone, TPU, and leather cases act as thermal blankets over the back glass (which is the phone's primary heatsink). Simply removing the case drops steady-state battery/skin temperature by **4–6 °C**.
2. **Enable USB-C Bypass Charging (skip battery heating).** Charging a lithium battery at the same time as running LLM inference adds **2–3 W of extra heat** directly behind the SoC vapor chamber and degrades battery health:
   - **Samsung Galaxy (S23 / S24 / S25 / Tab S8–S10):** *Settings → Battery → Battery protection → Maximum (80%)* (once at 80%, power bypasses the cell) or *Game Booster → Pause USB PD charging*.
   - **Pixel / Android 15+:** *Settings → Battery → Charging optimization → Limit to 80%*.
   - **ASUS ROG / Sony Xperia / RedMagic:** Enable *Bypass Charging* / *HS Power Control* / *Charge Separation*.
   - **iPhone 15 / 16 / 17:** *Settings → Battery → Charging → Charge Limit 80%*.
3. **Dim the OLED screen to minimum (with Dark Mode + `Keep screen awake` ON).** In Tarkh's Dark OLED theme (`#0A0A0A`), minimum brightness draws almost zero power (`~0.15 W`), while keeping the screen awake prevents Android OEM schedulers (such as Samsung One UI `cpuset:/moderate`) from moving `quanta_core` onto little CPU cores when the screen sleeps (which otherwise cuts decode speed by 2–3×). Tarkh enables **Keep screen awake (full speed)** automatically in **Connect PC (USB-C)**.
4. **Do not lay the phone flat on a wooden desk or mousepad.** Even propping it upright at a 45° angle lets warm air rise off both faces by natural convection.

---

## Tier 1 — Desk Airflow (\$0–\$15, Best Everyday Setup)

- **Open aluminum phone stand** (anodized aluminum with a cutout behind the SoC) conducts heat away from the back glass into the stand body.
- **Quiet 5 V USB desk fan** (80 mm or 120 mm low-RPM fan powered from your PC/hub) blowing gently across the back of the phone:
  - Cuts steady-state skin temperature by **8–12 °C** (keeping most phones in the `30–36 °C` comfort zone instead of hitting the `42–45 °C` OS thermal throttle wall).
  - Completely silent, zero condensation risk, zero wear on the phone.

---

## Tier 2 — Active Semiconductor (Peltier) Cooler (\$15–\$30, Sustained Heavy Sessions)

For multi-hour coding sessions with **long contexts (16K–128K)** or back-to-back tool-calling loops:

- Use a **MagSafe or clip-on thermoelectric (Peltier) phone cooler** rated at **10–15 W** placed over the upper-middle back of the phone (right over the SoC, not the bottom charging coil).
- Holds the SoC at **26–32 °C indefinitely**, preserving 100% peak `Cortex-X4` / `P-core` clocks and full LPDDR5X bandwidth.
- **Safety tip (condensation):** In humid rooms, avoid running a 25 W+ cooler at maximum "ice/sub-ambient" mode when the phone is idle — use the cooler's **balanced / smart temperature mode** (`22–28 °C`) so moisture never condenses inside the chassis.

---

## Software Controls Built Into Tarkh v2

Combine physical airflow with Tarkh's native thermal controls:

| Setting | CLI Flag / App Control | What It Does |
|---|---|---|
| **Power Profile** | App/Desktop **`Eco / Balanced / Max`** (or `--power-mode eco \| sweetspot \| max`) | `Balanced` (`sweetspot`) caps threads to efficiency-optimal P-cores (~60% less heat for ~85% of peak speed). |
| **Soft Thermal Cap** | `--thermal-cap-c 42` | Smoothly paces inter-token duty cycle before Android/iOS triggers harsh OS frequency drops. |
| **Phase-Split Hybrid** | `--compute-mode hybrid` (or `auto`) | Runs long-context prefill bursts (`B ≥ 16`) on the Vulkan mobile GPU — **5×–10× faster** AND keeps CPU big cores cool so decode starts unthrottled! |
| **KV Cache Compression** | `--kv-k8v4` | Cuts KV DRAM traffic by `~2.4×`, lowering LPDDR5X power draw during long conversations. |

---

## Quick Checklist Before Long Coding Sessions

- [ ] Case removed, phone propped on a ventilated or aluminum stand
- [ ] Connected over USB-C with **80% Charge Limit / Bypass Power** enabled
- [ ] Tarkh Dark Mode at minimum brightness + **Keep screen awake (full speed)** enabled (prevents OEM little-core throttling)
- [ ] `--power-mode sweetspot` (passive) or `--power-mode max` (with desk fan / Peltier cooler)
- [ ] Optional: run `quanta_core --calibrate` to inspect your device's safe RAM ceiling and recommended context size
