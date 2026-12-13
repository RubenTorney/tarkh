<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Private On-Device-KI-Engine, Mobile-App, Desktop &amp; Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <b>Deutsch</b> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** ist ein eigenständiges, privates KI-Ökosystem, angetrieben von unserer abhängigkeitsfreien C++20-ARM64-Inferenz-Engine (`quanta_core/`, `2.2 MiB`), der Swiss-Monochrome-Android-App (`quanta_app/`, `19.68 MB` schlankes ARM64-APK), der integrierten **USB-C-Web-UI** ohne Installation, **`tarkh-desktop` in reinem Rust (statisches Binary, `700–747 KB`)** sowie **nativer Beschleunigung für Raspberry Pi 5 (16 GB)** — mit **vier nativen C++20-Architekturen**, einer kuratierten **Mobile Model Gallery, die Unsloth Dynamic 2.0 übertrifft**, **nicht auslagerbarer Vulkan-KGSL-UMA-RAM-Sperre (`0.0 MiB` Swap)**, **USB-C-/Bluetooth-Kontinuität**, **null Cloud-Aufrufen und null API-Schlüsseln**:

1. **`Nanbeige4.3-3B` (NEUE native Looped-44L-Engine + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): `2.46 GiB` `Mobile-GSQ-Q4_0` ohne Pruning + vorverpackter `469 MiB` DFlash2-Block-8-Drafter (`0.01 s` Startzeit, verlustfrei `0-ULP`), erreicht **`80.42%` Makro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** auf dem Galaxy S24 Ultra und **`6.61 tok/s`** auf dem Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`0%`-Pruned `256E-Unpruned-v2` + native Vision + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): **`8.9 / 10`** Live-Qualität auf einem serienmäßigen **12 GB Galaxy S24 Ultra** (`6.06 GiB` Vulkan-KGSL-Sperre + `246 MiB` Dec-7 `SymQ2` MTP → **`10.91 tok/s`** Python / **`15.08 tok/s`** Code-Bearbeitung `2.21×`), **`15.20 tok/s` CLI / `14.41 tok/s` Live-SSE nativ auf dem Raspberry Pi 5 (16 GB)** (`+95%` gegenüber `v4`, `0` Swap) sowie nativem `quanta_core --mmproj` **Qwen4-Vision**-Schalter (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`0%`-Pruned `160E-Hybrid8L-1KChat-v13PV`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` zu 100 % im Vulkan-KGSL-RAM gesperrt (`-31.0%` KLD, **`8.8 / 10`**), erreicht **`24.13 tok/s`** kurz · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** über MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (`128K` RAM-residentes `Q4_0`-KV)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): Kompaktes `3.17–3.27 GiB` Looped-MoE (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** bei `0 MiB` Datenträger-Auslagerung) + optionale 1-Pass-LoRA-Self-Speculative-Packs (`89.5%–92.6%` exakte Akzeptanzrate).
5. **Tarkh Mobile Agent Gallery (10+ trainierte Modelle unter 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): Destillierte & QAT-trainierte mobile GGUFs (`0.40–5.03 GB`) über Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 und `Tarkh-Slides-0.8B` (Offline-PPTX), die das offizielle Unsloth Dynamic 2.0 bei gleicher oder geringerer Größe um **`+11.6` bis `+35.6` TPAI-Punkte** übertreffen.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## Was ist neu in `v1.3.0`

- **Native `Nanbeige4.3-3B` Looped-44L-Engine (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Vollständiger 22×2-Looped-Transformer (`44` logische Layer) mit `148× TileQ4_0_4r` NEON-SDOT-/i8mm-Kerneln + vorverpacktem `DF2P` DFlash2-Block-8-Spekulativ-Dekoder (`0.01 s` Start, verlustfrei `0-ULP`) — **`19.9 tok/s`** auf dem Galaxy S24 Ultra (`3.67×` gegenüber `B=1`) und **`6.61 tok/s`** auf dem Raspberry Pi 5 (`3.46×`).
- **Native Raspberry-Pi-5-(16-GB)-Unterstützung & `v6.3` Turbo-Engine**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` Pruning) erreicht **`15.20 tok/s`** CLI-Spitze und **`14.41 tok/s`** Live-HTTP-SSE (`0.32 s` TTFT, `77.5%–87.5%` MTP-Akzeptanz, `0` Swap) auf dem serienmäßigen Pi 5 ARM Cortex-A76 (`2.4 GHz`) dank block-interleaved DOTPROD-Kerneln, Flat-6-MoE-Routing, 3-stufigem Lazy-`lm_head` und vollständigem serverseitigem MTP-Prompt-KV-Sync. Enthält den 1-Befehl-Installer [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) sowie vorgefertigte statische musl-Binaries für `aarch64` (`684 KB`) und `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` in reinem Rust (`700 KB` statisches Linux-Binary, null Crates)**: 3-Spalten-Swiss-Monochrome-Desktop-Workspace & OpenAI-Gateway mit **Live-`⚡ KV Cache %`-Telemetrie**, standardmäßig deaktiviertem Think-Modus, `@file`-Kontext-Pinning, sauberer Temp-Ordner-Workspace-Isolation und 1-Klick-Verbindung zu Smartphone (USB-C / Bluetooth), Raspberry Pi 5 oder lokalem `quanta_core`.
- **Verbesserte integrierte USB-C-Web-UI + eingebaute Modell-Galerie**: Smartphone per USB-C an einen beliebigen PC anschließen und `http://127.0.0.1:8080/` öffnen — keine Installation, schwebende abgerundete Swiss-Monochrome-Banner, vollständiger Hell/Dunkel-Umschalter und eine integrierte **11-Modelle-Galerie**, um Modelle direkt im Browser zu prüfen und zu wechseln.
- **Vereinfachte 2-Modus-Tarkh-Kontinuität (`[ Host | Client ]`)**: Zwei Android-Geräte (z. B. Galaxy S24 Ultra → Galaxy Tab) über **Bluetooth Classic SPP / BLE** koppeln — geringer Akkuverbrauch, kein WLAN-Hotspot-Verbrauch, funktioniert sogar im Flugmodus.
- **Qwen4-35B Native Vision (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Eingebaute 27L-ViT-Unterstützung für `mmproj-Qwen4-35B-A3B-Q8_0.gguf` direkt in `quanta_core` (`2.93 s` Bildkodierung auf dem Pi 5) mit 1-Tipp-Vision-Augensymbol im Eingabefeld.
- **Nicht auslagerbare Vulkan-KGSL-UMA-RAM-Sperre (`--vk-lock`)**: Sperrt `4.5–6.06 GiB` im `HOST_CACHED`-UMA-Speicher des GPU-Treibers auf ungerootetem Android (`VmSwap = 0.0 MiB`, `+31.5%` bis `+53.4%` Durchsatz, `2.8×–4.5×` schnelleres TTFT).
- **Erhalt von Multi-Turn-Kontext & Websuche-Ergebnissen**: Behält Websuche-Fakten, KV-Präfix-Checkpoints und gestoppte Züge über Folge-Prompts hinweg bei, ohne redundante Neusuchen auszulösen.
- **Apple Silicon (macOS / iOS — *Experimenteller Build · bereit zum Testen*)**: In-Process-C-ABI (`QuantaCore.xcframework`) kompiliert und auf `macos-15`-CI für alle vier Engines (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`) verifiziert. Siehe [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Neue Oberflächen & Live-`1.0×`-Echtzeitaufnahmen

### 1. Nativer Raspberry Pi 5 (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` Pruned) mit `15.20 tok/s` CLI / `14.41 tok/s` Live-SSE

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · 1.0× Echtzeit-Live-SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> streamt live mit <code>14.41 tok/s</code> Server-Speed (<code>0.32 s</code> TTFT, <code>77.5%</code> MTP-Akzeptanz, <code>15.20 tok/s</code> CLI-Spitze, <code>0</code> Swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">1.0×-Telemetrie-MP4 ansehen</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Vollständigen v1.3.0-Launch-Film ansehen</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

### 2. Installationsfreie USB-C-Web-UI & integrierte Modell-Galerie (direkt vom Smartphone bereitgestellt)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>USB-C-Web-UI (Heller Modus)</b> — Installationsfreier Browser-Workspace über USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">1.0×-Live-MP4 ansehen</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Integrierte Web-Modell-Galerie</b> — Mobile Tarkh-Modelle direkt im PC-Browser durchsuchen &amp; wechseln (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Dunkler Modus</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` in reinem Rust (`700 KB` statisches Binary, `⚡ KV Cache %`-Telemetrie)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Heller Modus)</b> — 3-Spalten-Workspace + Live-<code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">1.0×-Live-MP4 ansehen</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Reines Rust std, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Desktop-Dokumentation</a>)</sub>
    </td>
  </tr>
</table>

### 4. Neue Tarkh-Android-App-Oberfläche (`19.68 MB` schlankes ARM64-APK)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>RAM-bewusster Models Hub</b> — Passt sich automatisch an 6–24-GB-Geräte mit Live-Fähigkeits-Badges an</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Compute teilen (USB-C &amp; BT)</b> — OpenCode, Cline, Claude Code &amp; Web-UI mit 1 Tipp</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark Chat UI" /><br/>
      <sub><b>Obsidian Dark Workspace</b> — Offline-Chat, Vision-Schalter, PDF/PPTX-Export &amp; Kontinuität</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Qualitäts- &amp; Geschwindigkeits-Benchmarks

Nativ integriert in `quanta_core/nanbeige.hpp` (`22×2 = 44` Looped-Layer, `TileQ4_0_4r` + `DF2P` DFlash2-Block-8-Drafter, `0%` Pruned, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost vs Official Base on 5 Benchmarks" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh Mobile Agent Gallery vs. offizielles Unsloth Dynamic 2.0

Jeder kompakte Agent in [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) wird mit Tarkhs Quantization-Aware-Distillation- &amp; Model-Soup-Pipeline trainiert und direkt gegen offizielle Unsloth-Dynamic-2.0-GGUFs getestet (siehe auch [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh Mobile Agent Gallery Pareto Frontier vs Official Unsloth Dynamic 2.0" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Direct Head-to-Head Benchmark Scores vs Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="Cross-Architecture Proof Across 10 Model Families" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides Offline Enterprise PPTX Model Benchmark" />
</p>

---

## Modell-Lineup (100 % abgeglichen mit Hugging Face)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Neu in `v1.3.0`)*

| Artefakt (Live auf HF) | Größe | Pruning | 5-Bench-Qualität (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` verlustfrei** | `0.01 s` Boot · `acc 66–77%` | `0.01 s` Boot · `520 ms` Verify |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid-MoE + Gated DeltaNet + Flash-gestreamtes PLE (`0 MiB` RAM für die 160M-Zeilen-n-Gramm-Tabelle) + natives Dec-7 MTP / DFlash2 / Native Vision (`quanta_core/qwen4_vision.hpp`):

| Modell / Begleitdatei (Live auf HF) | Speicher / Aktives RAM | Pruning | Qualität (`Live` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% Pruned)* | **`10.91`** Python · **`15.08`** Edit (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** Live-SSE (`0` Swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Passend für 8–16 GB ARM64 |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16-GB-Smartphones / GPUs / Apple Silicon | `132.6–168.0 tok/s` auf RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% bit-exakt** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | Empfohlener mobiler MTP-Drafter |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% bit-exakt** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` Draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Native Vision / DF2 | 1-Tipp-Vision (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** 256×256-ViT-Kodierung auf Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Modell / Begleitdatei (Live auf HF) | Größe / Aktives RAM | Pruning / `K` | Blind KLD | S24 Ultra Kurz / `16K` / `32K` (`0` Swap) | Live-Qualität | Zielgerät |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12-GB-Flaggschiffe — Coding- &amp; `32K`-Champion** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12-GB-Smartphones — Maximale Rohgeschwindigkeit** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | 2-Layer-Experten-Prefetcher | Verlustfrei | Optionaler Streaming-Prefetcher |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Modell / Begleitdatei (Live auf HF) | Größe | Pruning / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` Spill) | Zielgerät |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` frei)* | **6–12-GB-Smartphones (`128K`-Speed)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` frei)* | **8–12-GB-Smartphones (Kompakt-Qualität)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` auf RTX 3090 | *Nur 16 GB+* | **16-GB+-Smartphones, Pi 5, Desktop-GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% verlustfrei** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Bit-exaktes SWA-KV-Rollback | Optionales `--self-spec-lora` |

---

### 5. Kuratierte Sub-5B Mobile Agent Gallery — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Neu in `v1.3.0`)*

| Modell (1-Tipp im Tarkh Models Hub &amp; in der USB-C-Web-Galerie) | Größe | Highlight-Score vs. Unsloth Dynamic 2.0 | RAM-Stufe |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — schlägt Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · kompakter Hybrid-Agent | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` bis `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Kontinuitäts- &amp; Compute-Architektur (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Vollständiges App-Benutzerhandbuch**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **Compute-Server (USB-C-Web-UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Natives `15.20 tok/s` Qwen4 + `6.61 tok/s` Nanbeige + Gateway)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **Heavy-Client in reinem Rust (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Experimenteller Build · bereit zum Testen*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Installation &amp; Start in 60 Sekunden

1. **Android-App (`19.68 MB` schlankes ARM64-APK)**: Laden Sie `Tarkh-v1.3.1-arm64.apk` von [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) herunter (automatische Dual-ISA-Auswahl `i8mm` + portables ARM64).
2. **Modelle hinzufügen (Galerie oder Zero-Copy-Ablageordner)**: Öffnen Sie **Tarkh → Models**, um Modelle aus der RAM-bewussten Galerie herunterzuladen (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), oder legen Sie `.gguf`-Dateien direkt in `/Android/media/dev.quanta.quanta_app/models/` ab und tippen Sie auf **Rescan**.
3. **PC, Tablet oder Raspberry Pi 5 verbinden**:
   - **USB-C-Web-UI (keine Installation)**: Smartphone per USB-C anschließen, `adb forward tcp:8080 tcp:8080` ausführen und `http://127.0.0.1:8080/` in einem beliebigen Desktop-Browser öffnen.
   - **Tarkh Desktop (`700 KB` statisches Linux-Binary)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth-Kontinuität (Smartphone ↔ Tablet / PC)**: Öffnen Sie **Tarkh Continuity (`Host | Client`)** oder führen Sie `python3 bin/tarkh-bridge.py --bt auto --port 8080` aus.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` oder `quanta_core` nativ starten (`15.20 tok/s` CLI / `14.41 tok/s` Live-SSE Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Aus den Quellen bauen &amp; Verifizierungs-Gates

```bash
# 1. Dual-ISA-ARM64-Android-Engines bauen (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Host-C++20-Unit-Tests ausführen (35/35 Kernel + Nanbeige Looped 44L + BPE + Qwen4 Vision + Inkling Self-Spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Apple-Silicon-C-ABI-Syntax, Bluetooth-TKBT-Bridge & Pure-Rust-Tarkh-Desktop-Selbsttest verifizieren
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Statische Flutter-Analyse (0 Probleme), Testsuite (75/75 PASS) & schlanken <20 MB ARM64-APK-Build ausführen
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
