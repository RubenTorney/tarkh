<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Motore IA privato on-device, app mobile, desktop e Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <b>Italiano</b> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** è un ecosistema IA privato e autonomo alimentato dal nostro motore di inferenza C++20 ARM64 senza dipendenze (`quanta_core/`, `2.2 MiB`), dall'app Android in stile monocromatico svizzero (`quanta_app/`, APK ARM64 snello da `19.68 MB`), dalla **Web UI USB-C** integrata senza installazione, da **`tarkh-desktop` in puro Rust (binario statico da `700–747 KB`)** e dall'accelerazione **nativa per Raspberry Pi 5 (16 GB)** — con **quattro architetture native C++20**, una **Mobile Model Gallery selezionata che supera Unsloth Dynamic 2.0**, **blocco in RAM UMA non swappabile Vulkan KGSL (`0.0 MiB` di swap)**, **Continuità USB-C / Bluetooth**, **zero chiamate cloud e zero chiavi API**:

1. **`Nanbeige4.3-3B` (NUOVO motore nativo Looped 44L + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): `Mobile-GSQ-Q4_0` da `2.46 GiB` senza pruning + drafter DFlash2 block-8 preimpacchettato da `469 MiB` (avvio in `0.01 s`, senza perdita `0-ULP`) che raggiunge **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** su Galaxy S24 Ultra e **`6.61 tok/s`** su Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` 0%-pruned + Vision nativa + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): qualità live **`8.9 / 10`** su un **Galaxy S24 Ultra da 12 GB** standard (blocco Vulkan KGSL da `6.06 GiB` + MTP Dec-7 `SymQ2` da `246 MiB` → **`10.91 tok/s`** Python / **`15.08 tok/s`** modifica codice `2.21×`), **`15.20 tok/s` CLI / `14.41 tok/s` SSE live nativo su Raspberry Pi 5 (16 GB)** (`+95%` rispetto a `v4`, `0` swap), oltre al selettore nativo **Qwen4 Vision** con `quanta_core --mmproj` (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` 0%-pruned)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` bloccati al 100 % in RAM Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**), raggiungendo **`24.13 tok/s`** breve · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** tramite MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (KV `Q4_0` residente in RAM fino a `128K`)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): MoE a loop compatto da `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** con `0 MiB` di spill su disco) + pacchetti LoRA auto-speculativi a 1 passaggio opzionali (`89.5%–92.6%` di accettazione esatta).
5. **Tarkh Mobile Agent Gallery (oltre 10 modelli addestrati sotto i 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): GGUF mobili distillati e addestrati con QAT (`0.40–5.03 GB`) su Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 e `Tarkh-Slides-0.8B` (PPTX offline), superando l'ufficiale Unsloth Dynamic 2.0 di **`+11.6` fino a `+35.6` punti TPAI** a parità di dimensione o inferiore.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## Novità della `v1.3.0`

- **Motore nativo `Nanbeige4.3-3B` Looped 44L (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Transformer completo a loop 22×2 (`44` layer logici) con kernel NEON SDOT / `i8mm` `148× TileQ4_0_4r` + decodifica speculativa preimpacchettata `DF2P` DFlash2 block-8 (avvio in `0.01 s`, senza perdita `0-ULP`) — **`19.9 tok/s`** su Galaxy S24 Ultra (`3.67×` rispetto a `B=1`) e **`6.61 tok/s`** su Raspberry Pi 5 (`3.46×`).
- **Supporto nativo Raspberry Pi 5 (16 GB) e motore Turbo `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` pruning) raggiunge **`15.20 tok/s`** di picco CLI e **`14.41 tok/s`** HTTP SSE live (`0.32 s` TTFT, `77.5%–87.5%` accettazione MTP, `0` swap) su Pi 5 standard ARM Cortex-A76 (`2.4 GHz`) tramite kernel DOTPROD a blocchi interlacciati, routing MoE Flat-6, `lm_head` lazy a 3 fasi e sincronizzazione completa della cache KV dei prompt MTP lato server. Include l'installer in 1 comando [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) e binari musl statici precompilati `aarch64` (`684 KB`) e `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` in puro Rust (binario Linux statico da `700 KB`, zero crate)**: Workspace desktop monocromatico svizzero a 3 pannelli e gateway OpenAI con **telemetria `⚡ KV Cache %` live**, Think OFF predefinito, fissaggio del contesto `@file`, isolamento pulito del workspace in cartella temporanea e connessione in 1 clic al telefono (USB-C / Bluetooth), Raspberry Pi 5 o `quanta_core` locale.
- **Web UI USB-C aggiornata + Galleria modelli integrata**: Collega il telefono a qualsiasi PC via USB-C e apri `http://127.0.0.1:8080/` — nessuna installazione, banner arrotondati fluttuanti in stile monocromatico svizzero, selettore completo tema chiaro/scuro e una **galleria integrata di 11 modelli** per esaminare e cambiare modello direttamente dal browser.
- **Continuità Tarkh semplificata a 2 modalità (`[ Host | Client ]`)**: Collega due dispositivi Android (ad es. Galaxy S24 Ultra → Galaxy Tab) tramite **Bluetooth Classic SPP / BLE** — consumo minimo della batteria, zero consumo di hotspot Wi-Fi, funziona anche in modalità Aereo.
- **Vision nativa Qwen4-35B (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Supporto ViT 27L integrato per `mmproj-Qwen4-35B-A3B-Q8_0.gguf` direttamente in `quanta_core` (`2.93 s` di codifica immagine su Pi 5) con interruttore Vision a 1 tocco nel compositore.
- **Blocco RAM UMA non swappabile Vulkan KGSL (`--vk-lock`)**: Blocca `4.5–6.06 GiB` nella memoria UMA `HOST_CACHED` del driver GPU su Android senza root (`VmSwap = 0.0 MiB`, throughput `+31.5%` fino a `+53.4%`, TTFT `2.8×–4.5×` più veloce).
- **Conservazione del contesto multi-turno e memoria di ricerca web**: Mantiene intatti i fatti della ricerca web, i checkpoint del prefisso KV e i turni interrotti nei prompt successivi senza ricerche ridondanti.
- **Apple Silicon (macOS / iOS — *Build sperimentale · pronta per i test*)**: C-ABI in-process (`QuantaCore.xcframework`) compilata e verificata su CI `macos-15` per tutti e quattro i motori (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). Vedi [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Nuove interfacce e acquisizioni live in tempo reale `1.0×`

### 1. Raspberry Pi 5 nativo (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` Pruned) a `15.20 tok/s` CLI / `14.41 tok/s` SSE live

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE live in tempo reale 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> in streaming live a <code>14.41 tok/s</code> lato server (<code>0.32 s</code> TTFT, <code>77.5%</code> accettazione MTP, picco CLI <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Guarda MP4 telemetria 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Guarda il video completo di lancio v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

### 2. Web UI USB-C senza installazione e Galleria modelli integrata (servita direttamente dal telefono)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>Web UI USB-C (Modalità chiara)</b> — Workspace browser senza installazione servito via USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Guarda MP4 live 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Galleria modelli Web integrata</b> — Esplora e cambia i modelli mobili Tarkh direttamente dal browser del PC (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Modalità scura</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` in puro Rust (binario statico da `700 KB`, telemetria `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Modalità chiara)</b> — Workspace a 3 pannelli + <code>⚡ KV Cache %</code> live · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Guarda MP4 live 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Rust std puro, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Documentazione Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. Nuova UI dell'app Android Tarkh (APK ARM64 snello da `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>Hub Modelli consapevole della RAM</b> — Si adatta automaticamente ai dispositivi da 6–24 GB con badge di capacità live</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Condividi calcolo (USB-C e BT)</b> — OpenCode, Cline, Claude Code e Web UI in 1 tocco</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark Chat UI" /><br/>
      <sub><b>Workspace Obsidian Dark</b> — Chat offline, selettore Vision, esportazione PDF/PPTX e Continuità</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Benchmark di qualità e velocità

Integrato nativamente in `quanta_core/nanbeige.hpp` (`22×2 = 44` layer a loop, `TileQ4_0_4r` + drafter `DF2P` DFlash2 block-8, `0%` pruned, `2.46 GiB`):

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

## Tarkh Mobile Agent Gallery vs. Unsloth Dynamic 2.0 ufficiale

Ogni agente compatto in [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) è addestrato con la pipeline di distillazione consapevole della quantizzazione e model-soup di Tarkh e confrontato direttamente con i GGUF ufficiali Unsloth Dynamic 2.0 (guarda anche [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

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

## Gamma di modelli (100 % allineata con Hugging Face)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Nuovo `v1.3.0`)*

| Artefatto (live su HF) | Dimensione | Pruning | Qualità 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% senza perdita `0-ULP`** | `0.01 s` avvio · `acc 66–77%` | `0.01 s` avvio · `520 ms` verif. |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + PLE in streaming Flash (`0 MiB` di RAM per la tabella n-gram da 160M righe) + MTP Dec-7 nativo / DFlash2 / Vision nativa (`quanta_core/qwen4_vision.hpp`):

| Modello / Companion (live su HF) | Disco / RAM attiva | Pruning | Qualità (`Live` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% pruned)* | **`10.91`** Python · **`15.08`** Edit (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE live (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Adatto ad ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Telefoni 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` su RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% bit-exact** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | Drafter MTP mobile consigliato |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% bit-exact** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Vision nativa / DF2 | Vision 1-tocco (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** codifica ViT 256×256 su Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Modello / Companion (live su HF) | Dimensione / RAM attiva | Pruning / `K` | Blind KLD | S24 Ultra Breve / `16K` / `32K` (`0` swap) | Qualità live | Dispositivo target |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Flagship 12 GB — Campione Coding &amp; `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Telefoni 12 GB — Massima velocità pura** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | Prefetcher esperti a 2 layer | Senza perdita | Prefetcher streaming opzionale |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Modello / Companion (live su HF) | Dimensione | Pruning / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` spill) | Dispositivo target |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` liberi)* | **Telefoni 6–12 GB (Velocità `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` liberi)* | **Telefoni 8–12 GB (Qualità compatta)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` su RTX 3090 | *Solo 16 GB+* | **Telefoni 16 GB+, Pi 5, GPU desktop** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% senza perdita** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Rollback SWA KV bit-exact | Opzionale `--self-spec-lora` |

---

### 5. Galleria curata di agenti mobili sotto i 5B — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Nuovo `v1.3.0`)*

| Modello (1 tocco in Tarkh Models Hub e Galleria Web USB-C) | Dimensione | Punteggio rispetto a Unsloth Dynamic 2.0 | Fascia RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — batte Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · agente ibrido compatto | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` a `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Architettura Continuità &amp; Compute (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Guida utente completa dell'app**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **Server di calcolo (Web UI USB-C, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 nativo a `15.20 tok/s` + Nanbeige a `6.61 tok/s` + Gateway)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **Client pesante in puro Rust (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Build sperimentale · pronta per i test*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Installazione ed esecuzione in 60 secondi

1. **App Android (APK ARM64 snello da `19.68 MB`)**: Scarica `Tarkh-v1.3.1-arm64.apk` da [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (selezione automatica Dual-ISA `i8mm` + ARM64 portatile).
2. **Aggiungi modelli (Galleria o cartella diretta senza copia)**: Sfoglia **Tarkh → Models** per scaricare dalla galleria consapevole della RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), oppure copia i file `.gguf` direttamente in `/Android/media/dev.quanta.quanta_app/models/` e tocca **Rescan**.
3. **Collega PC, tablet o Raspberry Pi 5**:
   - **Web UI USB-C (nessuna installazione)**: Collega il telefono via USB-C, esegui `adb forward tcp:8080 tcp:8080` e apri `http://127.0.0.1:8080/` in qualsiasi browser desktop.
   - **Tarkh Desktop (binario Linux statico da `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Continuità Bluetooth (Telefono ↔ Tablet / PC)**: Apri **Tarkh Continuity (`Host | Client`)** o esegui `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` oppure avvia `quanta_core` nativamente (`15.20 tok/s` CLI / `14.41 tok/s` SSE live Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Compilazione dai sorgenti e verifiche

```bash
# 1. Compila i motori Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Esegui i test unitari C++20 sull'host (35/35 kernel + Nanbeige Looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verifica sintassi C-ABI Apple Silicon, bridge Bluetooth TKBT e autotest Tarkh Desktop in puro Rust
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Esegui analisi statica Flutter (0 problemi), suite di test (75/75 PASS) e build APK ARM64 snello <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
