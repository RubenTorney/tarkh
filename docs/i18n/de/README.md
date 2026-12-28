<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Tarkh Monochromes App-Icon" />
</p>

<h1 align="center">Tarkh v2.4.3: Native On-Device-KI-Engine für Smartphone, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <a href="../es/README.md">Español</a> ·
  <a href="../pt/README.md">Português</a> ·
  <a href="../ru/README.md">Русский</a> ·
  <strong>Deutsch</strong> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh v2.0 Android APK herunterladen"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-Angek%C3%BCndigt%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — Angekündigt (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparenzprotokoll%20v2.0-2D6A4F?style=for-the-badge" alt="Transparentes Benchmark-Protokoll v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Downloads"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Bringen Sie lokale KI auf Frontier-Niveau in das Smartphone in Ihrer Tasche und auf den Schreibtisch vor Ihnen — ganz ohne dedizierte GPU, ohne Cloud und ohne DGX B200."***

**Tarkh v2.0** ist eine quelloffene C++20-Inferenz-Engine ohne externe Abhängigkeiten (`quanta_core`) samt plattformübergreifendem Ökosystem rund um das eigenständige, hardware-vorgepackte Gewichtsformat **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — für **35B MoE-, 26.1B Looped-Reasoning-, 15B MoE- und 4.17B Dense-Modelle mit 0% Experten-Pruning**, 100% nativ und offline auf **Android**, **iPhone (iOS Beta)**, **Raspberry Pi 5 (8 GB & 16 GB)** und **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(Interaktives **Tarkh CLI** — **Angekündigt (TBA)** für ein kommendes Release.)*

<p align="center">
  <img src="../../../reports/v2/i18n/de/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 — Einheitliches lokales KI-Ökosystem (Tarkh CLI — TBA)" /><br/>
  <sub><i>Hinweis: Das in der Übersicht gezeigte interaktive <b>Tarkh CLI</b> hat den Status <b>To Be Announced (TBA)</b> und erscheint in einem späteren Update nach v2.0.</i></sub>
</p>

---

## Neu in Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 & Markdown-UI-Fixes)

- **Automatisches `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: Senkt KV-RAM um **`-28.1%` bis `-28.3%`** (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) bei **`3/3` exakten Needles und 100% SHA-256-Parität** auf Galaxy S24 Ultra und Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** bis **`256K` mit `pp 56.64 / tg 21.39 t/s`** (`31.32 t/s` bei `32K`, `25.12 t/s` bei `128K`, `hot 61.0 MiB`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `34.36` bei `32K`) · **`Inkling-2-Mini`** **`+11.5%` Prefill** (`53.04 / 23.05 t/s`, Exact 3-Pass Standard).
- **Raspberry Pi 5 (`16 GB`, Stock OS & [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: Auf TarkhOS v0.2 erreicht **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) bis **`19.46 t/s` CE / `10.53 t/s` JSON bei `256K` (`+32.3%` vs v0.1, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`12.94 t/s` bei `32K`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Markdown-UI & 16 Sprachen**: Nummerierte Listen (`1, 2, 3, 4`), `LTR`-Codeblöcke in arabischem `RTL` und neue Screenshots in allen 16 Sprachen.

---

## Neuheiten in Tarkh v2.0

- **Eigenständiges natives `.tarkh`-Format (`TARKH001`, `TVQ + PV-Tuning`)**: Einzeldatei-Pakete mit hardware-vorgepackten vektorquantisierten Gewichten (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), `INT8`-Embeddings, exakten `BF16/FP32`-Normen & Routern, Tokenizer und Modellkonfiguration. Native `NEON / SDOT / i8mm`-Kernels (ARM64), **Adreno 750 Vulkan 1.1 DP4A Hybrid-Prefill** (RAM-bewusster Auto-Wechsel CPU/GPU) und `AVX2` (x86-64) sind bis auf `0-ULP`-Parität verifiziert. Alle vier Champions kommen mit **0% Experten-Pruning** und **100% exakten Vollvokabular-Logits**. Siehe [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **Automatisches `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-ausgerichteter nativer `f2fs` / `APFS` Unlinked-Spill) — Zero Opt-In bis `256K`**: **100% automatisch** aktiv über alle 4 Champions hinweg auf Android, iOS, Raspberry Pi 5 und Tarkh Desktop — nachweislich **`0-ULP` (`0.000000e+00`) bit-exakt** für frisches `MFlashKV`, `.kvcache`-Speichern/Wiederherstellen, Kürzen/Teilwiederherstellung und `128K`; der **Vault-7 `6,146`-Token Needle-in-a-Haystack-Test** (`67%` auf Flash ausgelagert) findet exakt `AMBER-FALCON-9421` bei **`95.6×` geringerer Leseverstärkung** (`1,559.23 → 16.30 MiB`). Reduziert den KV-RAM bei `128K–256K` um **`-84.1%` bis `-90.3%`** — und ermöglicht das **weltweit erste `256K`-35B-MoE auf einem 12 GB-Smartphone** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs. `2,260 MiB`, **`-2.0 GiB` RAM**), `Qwen4-35B` bei `128K` mit **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) sowie **`7.96 t/s` JSON** (`70.6 MiB`, `0` Swap) auf dem **Raspberry Pi 5 16 GB** und `Nanbeige4.3-3B` bei `128K` mit **`-8.84 GiB` RAM** (`978.1 vs 10,032 MiB`)! Kombiniert mit **Lazy Geometric KV**, persistentem `.kvcache` (`159 ms` S24 Ultra, `34.9 ms` Pi 5) und **Auto-Compact (`80%` + `/compact`)**.
- **Automatischer Quanta Hot-Expert RAM Pool & Qwen4 v2.0 Runtime-Boost (Zero Opt-In, ohne Qualitätsverlust)**: Auf speicherbegrenzten Geräten (`8–12 GB` Android/iPhone, `8 GB` Raspberry Pi 5) fixiert `quanta_core` heiße MoE-Experten automatisch im anonymen RAM (`RssAnon`), während kalte Experten über einen cache-freien `::pread()`-Bypass gestreamt werden (`POSIX_FADV_DONTNEED` unter Linux/Android; `F_NOCACHE` + strikte Jetsam-Sicherheitsgrenze `os_proc_available_memory()` unter iOS). Kombiniert mit unserem **20/80 Work-Stealing-`ThreadPool`**, **nativem `.tarkh` PLE-RAM-Cache mit parallelem `QD=6` `::pread()`** und **EMNLP 2026 *"Watch Your Norms"* (Eq. 4) `token_alpha`-Router-Skalierung** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` bei `K=6`). Auf Geräten mit `>=16 GB` bleiben Modelle zu 100% voll im RAM ohne Overhead. **Keine CLI-Flags erforderlich.**
- **1-Klick-Komplettpakete aus der Galerie + Lazy Vision (`0 ms` / `0 MiB` beim Start)**: Installieren Sie einsatzbereite Komplettpakete mit einem Tipp in **Tarkh Mobile** oder **Tarkh Desktop / USB-C Remote Bridge** — das **1-Klick-Paket von `Qwen4-35B-A3B`** umfasst Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, 27-Layer-ViT)** mit **`0 ms` Startverzögerung und `0 MiB` RAM im Leerlauf**, bis das erste Bild angehängt wird! Alle 4 Pakete enthalten abgestimmte verlustfreie Drafter (`DFLASH-2` / `EAGLE-3`) plus automatisches **Lossless Prompt-Lookup** (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` bit-exakt).
- **Websuche & Deep Research Harness V2 (ohne API-Key, SSRF-gehärtet)**: Föderierte Suche über mehrere Quellen (`8` Quellen Schnellsuche / `12–16` Quellen Deep Research) mit **entitätserhaltender Anfragebereinigung**, **strikter themenbasierter Zuschaltung von Entwickler-/Forschungsquellen** (GitHub, Hacker News, arXiv nur bei Relevanz), **fragebezogenem Readability-Volltext-Reranking** und **nativen Benachrichtigungen nach Abschluss von Deep Research** auf Android und Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` reines Rust) & Mobile-Upgrade (16 Sprachen)**: Abhängigkeitsfreier Pure-Rust-Desktop-Client für **Linux, macOS, Windows & Raspberry Pi 5 (8 GB & 16 GB)** mit **1-Tap USB-C-Kopplung**, **sauberem Desktop-Beenden** (null verwaiste Prozesse), **`256K` Remote-Kontext**, Live-Diagnose-Cockpit, fortsetzbarem Android-**`ForegroundService`**-Downloader, nativer iOS `QuantaCore.xcframework` Beta, klaren Leistungsprofilen **`Eco / Ausgewogen / Max`** und **Opt-in-Community-Hardware-Benchmarks (`hardware-bench.yml`)**. *(Interaktives **Tarkh CLI** — **To Be Announced (TBA)**.)*

---

## Live-Screenshot-Galerie (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-de-live.png" width="100%" alt="Tarkh v2.0 Android Live-Arbeitsbereich (Deutsch)" /><br/>
      <sub><b>Mobile Live (Deutsch)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android Live-Arbeitsbereich (Français)" /><br/>
      <sub><b>Mobile Live (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android Live-Arbeitsbereich (简体中文)" /><br/>
      <sub><b>Mobile Live (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-de-live.png" width="92%" alt="Tarkh Desktop v2.4.3 Live-Arbeitsbereich auf Deutsch mit Diagnose-Cockpit" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Reines Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: To Be Announced (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Vier eingefrorene Tarkh v2.0 Champion-Modelle

Alle vier Champions nutzen **0% Experten-Pruning**, **100% exakte Vollvokabular-Logits** (keine verlustbehaftete Vokabularkürzung) und einheitliche **`TARKH001` (`TVQ + PV-Tuning`)**-Gewichte:

| Flaggschiff-Modell | Architektur | 1-Klick-Komplettpaket | Eff. bpw | Begleit-Drafter | 6-Domänen-Treue vs. BF16 | **Live Tool-Calling (16 Tasks)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% Pruning) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(entspricht `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (Exakt `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(vs. `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% Pruning) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(entspricht `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` Enth.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Dense | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs. `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Warum Tarkh v2.0 den vollen `TVQ`-Build mit `8.79 GiB` für `Qwen4-35B-A3B` ausliefert (und keine verlustbehaftete 1-Bit-`S`-Variante):** In unserem Qualitätsaudit fiel ein 1-Bit-Kaltexperten-Experiment `Qwen4-S` (`7.52 GiB`) bei `GSM8K` von `73.0%` auf `10.0%` ab und wurde aus v2.0 ausgeschlossen. Statt Qualität zu opfern, liefert Tarkh v2.0 den kompromisslosen **`8.79 GiB` `TVQ2 + PV-Tuning`**-Build von Qwen4 zusammen mit unserem automatischen **Quanta Hot-Expert RAM Pool** (`0%` Qualitätsverlust) für 12 GB-Smartphones und 8–16 GB Pi 5 aus, während für 8 GB-Smartphones **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** empfohlen wird. Eine qualitätsgeprüfte kompakte `S`-Variante (`>=1.5 bpw` `TVQ1.5`, mit Schutz für Code- & Mathe-Experten) ist für v2.1 geplant; siehe [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Exakte rollenbasierte Mixed-Precision-Quantisierungsanatomie

Da jede Tensor-Rolle eine unterschiedliche Empfindlichkeit besitzt, weist Tarkh v2.0 die Präzision explizit nach Rolle zu — vollständig offengelegt direkt aus dem jeweiligen `TARKH001`-Header:

<p align="center">
  <img src="../../../reports/v2/i18n/de/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 — Exakte rollenbasierte Mixed-Precision-Quantisierungsanatomie" />
</p>

---

## 2. Multi-Benchmark-Qualität, Pareto-Front & Tool-Calling vs. Referenzziele

> **Evaluationsphilosophie:** Unser Ziel ist es **nicht**, Unsloth, Bartowski oder llama.cpp zu „schlagen“. Wir nutzen **BF16 / Q8_0**-Checkpoints in voller Präzision sowie etablierte Community-GGUFs (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, offizielle **`Q4_K_M` / `Q3_K_M`**) als **vertrauenswürdige Qualitäts-Referenzziele** auf exakt demselben fixierten deterministischen Testpaket (`seed=42`, `sha256=e5a5ec12...`) — als ehrlichen, überprüfbaren Maßstab dafür, wie viel Modelltreue Tarkh v2.0 im RAM von Smartphones und Raspberry Pi bewahrt. Vollständiger Bericht & `± SE`-Tabellen: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Offener Reproduktions-Harness: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/de/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 — Mobile Pareto-Front: 4-Benchmark-Qualität vs. aktiver Speicherbedarf" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/de/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 — Multi-Benchmark-Qualität vs. BF16 und Community-GGUFs" />
</p>

### Gesamtübersicht Qualität (`Fixiertes Paket seed=42`, `temp=0.0`, Exaktes Vollvokabular)

Generative Aufgaben (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`) wurden für Tarkh v2.0 direkt auf der echten C++20-Runtime **`quanta_core`** mit den eingefrorenen `.tarkh`-Dateien ausgeführt:

| Modellfamilie | Variante | Aktive Größe | MMLU (`1,140`) | 4-Bench-Ø | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16-Task Tool-Call** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(Limit)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(Ref)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(komp. Ref)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(Limit)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(Ref)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(komp. Ref)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Offiziell `BF16` *(Limit)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Offiziell `Q4_K_M` *(Ref)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(komp. Ref)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Offiziell `BF16` *(Limit)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Offiziell `Q4_K_M` *(Ref)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(komp. Ref)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Vollständige Ergebnisse für `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, `± SE`-Intervalle, Wahl-Übereinstimmung und methodische Hinweise (`†` imatrix-WikiText-2-Schärfung, `‡` blockweise BOS-Ausrichtung) finden sich in [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) und [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/de/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 — Mehrsprachiges Live Tool-Calling & Größe vs. Referenz-Baselines" />
</p>

### Verteilungstreue (`KL-Divergenz` vs. `BF16` / `Q8_0` Referenzziele)

Um die Treue der Gewichtskompression transparent und ohne Cherry-Picking zu messen, berichten wir **KL-Divergenz** (`KL(P_ref || P_quant)`) und **Top-1-Übereinstimmung** auf zurückgehaltenen Texten neben etablierten Community-GGUF-Baselines (`llama-perplexity --kl-divergence` auf `wikitext-2-raw-v1` Test):

| Modellfamilie | Variante | Größe | Referenzbasis | KL-Divergenz (`↓` kleiner = näher) | Top-1-Treffer | 16-Task Tool-Calling |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-Dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(Referenz)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(komp. Ref)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-Dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(Referenz)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(komp. Ref)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-Dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Offiziell `Q4_K_M` *(Referenz)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(komp. Ref)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-Dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Offiziell `Q4_K_M` *(Referenz)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(komp. Ref)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Hinweis: `6-Dom`-KL wird gegen volles `BF16` über 6 zurückgehaltene Domänen (Prosa, Code, Mathe, JSON, Tools, Mehrsprachigkeit) mit `INT8`-Aktivierungssimulation (`a8=True`) gemessen. `WT2`-KL wird auf `wikitext-2-raw-v1` Test (`512`-Token-Chunks, zweite Hälfte bewertet, analog zu `llama-perplexity --kl-divergence`) gemessen. `*` Residente Gewichte von Qwen4-35B betragen `8.79 GiB` + `5.07 GiB` Zero-Readahead `::pread()`-PLE-Tabelle.*

---

## 3. Reproduzierbare Hardware-Benchmarks (`Transparenzprotokoll v2.0` & Live-Sitzungen)

Jeder Benchmark unten trennt Prefill (`pp`) strikt von Decode (`tg`), zählt niemals abgelehnte Draft-Tokens, legt exakte Binary-/Modell-SHA256-Hashes, RAM/Swap, Temperaturwerte, Plain `B=1` vs. verlustfreie Spekulation sowie **nicht-repetitive Multi-Kontext-Skalierung mit einem 3-Felder-Needle-in-a-Haystack-Faktentest** offen.

<p align="center">
  <img src="../../../reports/v2/i18n/de/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 — Transparente Multi-Kontext-Benchmarks auf Galaxy S24 Ultra und Raspberry Pi 5" />
</p>

### A. Konsolidierte 4-Modell-Skalierung auf Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (Zero Opt-In Auto)

Gemessen auf einem **aktiv gekühlten Galaxy S24 Ultra (`12 GB`, 2× aktive Lüfter, 4-Sensor-Kaltstart-Gate `batt 27.0–31.4 °C`)** mit **null Opt-in-Flags**: automatisches `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-ausgerichteter nativer `f2fs`/`APFS`-Unlinked-Spill), **`0-ULP` (`0.000000e+00`) bit-exakte Parität** über alle 4 `.tarkh`-Modelle hinweg sowie **Vault-7 `6,146`-Token Needle-in-a-Haystack (`67%` ausgelagert)** mit exaktem Treffer `AMBER-FALCON-9421` bei **`95.6×` geringerer Leseverstärkung** (`1,559.23 → 16.30 MiB`):

| Champion (`0%` Pruning, 1-Klick-Paket) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV-RAM) | `256K` (`pp \| tg` · KV-RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` Spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — 1. 256K-35B-MoE auf 12 GB-Handy!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (Peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` Spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, Exakt `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` Spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` Spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — bisher unmöglich auf 12 GB!) | — |

- **Galaxy S24 Ultra Live-Domänen-Spitzenwerte (`Qwen4-35B`)**: **`28.4 t/s`** strukturiertes JSON / **`22.7 t/s`** Code; **`GSM8K-50 = 94.0%`** & **`26/26 (100% TC16 + Math10)`** mit `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Auto)**: **`Qwen4-35B-A3B`** hält **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` Swap); **`MiniCPM5-15B`** erreicht **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** hält **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), Plain-`B=1`-Baselines & Live-Multi-Turn-Sitzungen

| Champion (`0%` Pruning, exaktes Vollvokabular) | Gerät | Plain `B=1` Decode / Prefill (t/s) | Lossless Spec / Live-Highlights | Verifizierter Multi-Kontext + Nadel `3/3` | Bericht |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** Live-JSON / **`22.7`** Code (`41.76` Protokoll-Peak) | **`256K` Tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Code / **`10.58`** Live-Desktop-Zusammenfassung | **`256K` Tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` konstant, `0` Swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Turn 1 Live-App | **`256K` Tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** stabil (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` Tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(Peak `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` JSON-Peak, `acc 69%`) | **`128K` Tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` Tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(Peak `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Code (`16.0` @ `0.5K`) | **`128K` Tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` Tok** @ `2.46 t/s` (`3/3` Nadel) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6`-Validierung (`Qwen4-35B-A3B`):** Validiert mit **`94.0%` auf `GSM8K-50`** und **`26/26 (100% TC16 + Math10)`** gegenüber `25/26` naiv — reduziert UFS-Lesezugriffe um `-27%` bei anhaltenden **`pp 59.9 / tg 17.0 t/s` bei `128K`** und **`pp 49.9 / tg 11.2 t/s` bei `256K`** auf dem **Galaxy S24 Ultra**, sowie **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` reinem `B=1` / `7.96 t/s` `128K`-JSON** auf dem **Raspberry Pi 5 (`16 GB`)**.

### Auf dem eigenen Gerät reproduzieren (1 Befehl)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Android-Smartphone über USB-C (z. B. Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Opt-in Community-Hardware-Benchmarks & Automatische Geräteprofile

Führen Sie `./quanta_core --model <model.tarkh> --bench-report` aus (oder tippen Sie auf **Meinen Benchmark teilen (GitHub)** in Tarkh Mobile / Desktop), um einen anonymisierten JSON-Bericht (`tarkh-bench-report-v2` — exaktes Gerät/SoC, Temperatursensoren, CPU-Frequenzlimits, Akkustand, KV-/MFlashKV-Profil & Laufzeiten; null Prompts, null persönliche Daten) über [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) einzureichen. Community-Messdaten fließen in automatische Standardprofile für Android-Flaggschiffe, iPhones, Pixels, Raspberry Pi 5 und Chromebooks ein — bei sauberer Bedienung (**`Eco / Ausgewogen / Max`**) ohne CLI-Flag-Ballast.

---

## 4. Oberflächen & Schnellstart

### A. Tarkh Desktop v2.4.3 (Reines Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Abhängigkeitsfreies **`1.7 MiB`** Pure-Rust-Binary mit 1-Tap-USB-C-Kopplung an Ihr Smartphone, LAN-Anbindung an Raspberry Pi 5 (`8 GB` & `16 GB`) oder direktem lokalem `quanta_core` — mit isoliertem `~/TarkhWorkspace`, **1-Klick-Galeriepaketen** (inklusive Remote-Downloads aufs Handy über USB-C), **`256K` Remote-Kontext**, **sauberem Desktop-Beenden** (null verwaiste Kindprozesse), **Websuche & Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, 1-Klick-GitHub-Benchmark- & Bug-Meldungen, Live-Diagnose-Cockpit (Decode-Sparkline, MHz pro Kern, KV-RAM, Watt/°C), **Lazy Vision (`mmproj`, `0 ms`/`0 MiB` beim Start)** sowie 16-sprachiger Oberfläche + optionalem STT:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Vollständiger Desktop-Leitfaden (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. Android-App, iPhone / iOS Beta & Raspberry Pi 5

- **Android (`quanta_app/`)**: Laden Sie **`Tarkh-v2.0-arm64.apk`** von [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) herunter, öffnen Sie **Modelle → Tarkh v2 Champions** und tippen Sie auf **Paket laden** für ein **1-Klick-Komplettpaket** (fortsetzbare Downloads via `ForegroundService` — das Qwen4-Komplettpaket umfasst automatisch Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** mit `0 ms`/`0 MiB` im Leerlauf). Siehe [docs/APP-GUIDE.md](../../APP-GUIDE.md) und [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Beta)**: Kompilieren Sie `QuantaCore.xcframework` nativ über `bin/build-ios-experimental.sh` — volle `.tarkh`-Engine-Unterstützung mit automatischem Quanta Hot-Expert RAM Pool (`os_proc_available_memory()` Jetsam-Schutz) und automatischem **`TARKH-MFlashKV-Edge v2`** (`APFS` `4 KiB`-ausgerichteter Unlinked-Spill). Siehe [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: 1-Befehl-Installer `bash bin/install-raspberry-pi.sh` oder lokales `quanta_core --serve` + `tarkh-desktop` (inklusive automatischem `TARKH-MFlashKV-Edge v2` — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` Swap auf Pi 5 16 GB). Siehe [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md).

### C. Tarkh CLI — To Be Announced (TBA)

Der interaktive Terminal-Chat (**Tarkh CLI**) wurde aus Tarkh v2.0 ausgeklammert und kehrt in einem späteren Release zurück (**To Be Announced / TBA**). Nutzen Sie in v2.0 **Tarkh Mobile**, **Tarkh Desktop** oder den lokalen OpenAI-kompatiblen Engine-Server (`quanta_core --serve`). Siehe [docs/ROADMAP.md](../../ROADMAP.md).

---

## Dokumentationsverzeichnis

| Leitfaden | Beschreibung |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Multi-Benchmark-Qualitäts- & Mobile-Pareto-Bericht** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Offenes deterministisches Qualitäts-Evaluationsprotokoll (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | `TARKH001` (`TVQ + PV-Tuning`)-Format, Quanta Hot-Expert RAM Pool & 256K-KV-Architektur |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Vollständiges Qualitäts-, KL-Divergenz-, 16-Task-Tool-Calling- & Geschwindigkeitsprotokoll |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Tarkh Desktop v2.4.3 Leitfaden (Linux, macOS, Windows & Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | Android-App-Leitfaden (16 Sprachen, Deep Research V2, Auto-Compact, Lazy Vision, Profile) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | Smartphone als USB-C / LAN / Bluetooth KI-Server mit 1-Tap-Kopplung nutzen |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | Natives Raspberry Pi 5 (8 GB & 16 GB) Setup, Live-Werte & Cortex-A76-Tuning |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` nativer `.tarkh`-Build & Jetsam-Leitfaden |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Praxis-Leitfaden für passive/aktive Smartphone-Kühlung bei langen Sitzungen |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Spezifikation des Transparenten Benchmark-Protokolls Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Tarkh v2.x Roadmap (`Tarkh CLI` TBA, v2.1-Tempo, qualitätsgeprüfte Kompaktvarianten, Auto-Profile) |

---

## Lizenz

Tarkh v2.0 verwendet eine transparente **Open-Source + Kommerzielle Dual-Lizenz** (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Engine, Mobile & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Dual-lizenziert unter **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% kostenlos und Open Source für Einzelpersonen, Forschende und AGPL-kompatible Open-Source-Projekte) **ODER** einer **[Tarkh Commercial & OEM License](../../../COMMERCIAL-LICENSE.md)** (für Closed-Source-Apps, iOS/Android-App-Store-Integration, OEM-/SoC-Vorinstallation oder kommerzielle SDK-Einbindung).
- **Transparentes Benchmark-Protokoll, Dokumentation & `TARKH001`-Spezifikation (`benchmarks/`, `docs/`)**: Permissiv lizenziert unter **[Apache-2.0](../../../benchmarks/LICENSE)** für freie Prüfung, Reproduktion und kompatible Werkzeuge.
- **Modellgewichte (`RTorney/*` auf Hugging Face)**: Abgeleitete quantisierte Gewichte behalten ihre jeweiligen Upstream-Modelllizenzen (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Beiträge & Hinweise**: Siehe [CLA.md](../../../CLA.md) und [NOTICE](../../../NOTICE).

---

## Neu in v2.2.1: Dokument-Studio, In-App-Browser, Kontinuierliches Diktat und Sprachsperre

- **Dokument-Studio (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: Live-Vorschau für A4-Dokumente, Excel-Tabellen und 16:9-Folien direkt in der App vor dem Export sowie direkte Ansicht angehängter Dateien.
- **Klickbare Quellen und In-App-Webbrowser**: Zitate `[1]`, Markdown-Links und die Quellenleiste aus Websuche und Deep Research öffnen sich direkt in Tarkh mit ergonomischer Schließen-Leiste.
- **Kontinuierliches Diktat mit manuellem Stopp**: Natürliche Sprechpausen unterbrechen die Aufnahme nicht; erst ein erneuter Tipp auf das Mikrofon beendet das Diktat.
- **16-Sprachen-Antwortsperre**: Hält Antworten zuverlässig in der gewählten App-Sprache, selbst bei überwiegend englischen Webquellen.
- **Zero-Root Laptop-Temperatur- und Frequenzschutz (Desktop)**: Automatische Laptop-Erkennung für kühlen, leisen Dauerbetrieb ohne Overhead auf Desktop oder Raspberry Pi 5.
