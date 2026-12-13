<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Motor de IA privado en el dispositivo, app móvil, escritorio y Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <b>Español</b> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** es un ecosistema de IA privado y autónomo impulsado por nuestro motor de inferencia C++20 ARM64 sin dependencias (`quanta_core/`, `2.2 MiB`), nuestra aplicación Android monocromática suiza (`quanta_app/`, APK ARM64 ligero de `19.68 MB`), una **interfaz web USB-C** integrada sin instalación, **`tarkh-desktop` en Rust puro (binario estático de `700–747 KB`)** y aceleración **nativa para Raspberry Pi 5 (16 GB)** — con **cuatro arquitecturas nativas C++20**, una **galería curada de modelos móviles que supera a Unsloth Dynamic 2.0**, **bloqueo en RAM UMA no intercambiable Vulkan KGSL (`0.0 MiB` de swap)**, **Continuidad por USB-C / Bluetooth**, **cero llamadas a la nube y cero claves API**:

1. **`Nanbeige4.3-3B` (NUEVO motor nativo en bucle 44L + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): `Mobile-GSQ-Q4_0` de `2.46 GiB` sin poda + borrador DFlash2 bloque-8 preempaquetado de `469 MiB` (arranque en `0.01 s`, sin pérdida `0-ULP`) que alcanza **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** en Galaxy S24 Ultra y **`6.61 tok/s`** en Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` con `0%` de poda + Visión nativa + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): calidad en vivo de **`8.9 / 10`** en un **Galaxy S24 Ultra de 12 GB** de serie (bloqueo Vulkan KGSL de `6.06 GiB` + MTP Dec-7 `SymQ2` de `246 MiB` → **`10.91 tok/s`** en Python / **`15.08 tok/s`** en edición de código `2.21×`), **`15.20 tok/s` en CLI / `14.41 tok/s` en SSE en vivo nativo en Raspberry Pi 5 (16 GB)** (`+95%` frente a `v4`, `0` swap), además de selector nativo de **Qwen4 Vision** con `quanta_core --mmproj` (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` con `0%` de poda)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` bloqueados al 100 % en RAM Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**) alcanzando **`24.13 tok/s`** en contexto corto · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** mediante MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (KV `Q4_0` residente en RAM hasta `128K`)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): MoE en bucle compacto de `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** con `0 MiB` de desbordamiento a disco) + paquetes LoRA autoespeculativos de 1 pasada opcionales (`89.5%–92.6%` de aceptación exacta).
5. **Galería de agentes móviles Tarkh (más de 10 modelos entrenados por debajo de 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): GGUF móviles destilados y entrenados con QAT (`0.40–5.03 GB`) en Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 y `Tarkh-Slides-0.8B` (PPTX sin conexión), superando al Unsloth Dynamic 2.0 oficial entre **`+11.6` y `+35.6` puntos TPAI** a tamaño igual o menor.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## Novedades en `v1.3.0`

- **Motor nativo `Nanbeige4.3-3B` en bucle 44L (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Transformer completo en bucle 22×2 (`44` capas lógicas) con kernels NEON SDOT / `i8mm` `148× TileQ4_0_4r` + decodificación especulativa preempaquetada `DF2P` DFlash2 bloque-8 (arranque en `0.01 s`, sin pérdida `0-ULP`) — **`19.9 tok/s`** en Galaxy S24 Ultra (`3.67×` sobre `B=1`) y **`6.61 tok/s`** en Raspberry Pi 5 (`3.46×`).
- **Soporte nativo para Raspberry Pi 5 (16 GB) y motor Turbo `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` podado) alcanza **`15.20 tok/s`** de pico en CLI y **`14.41 tok/s`** en HTTP SSE en vivo (`0.32 s` TTFT, `77.5%–87.5%` de aceptación MTP, `0` swap) en una Pi 5 de serie con ARM Cortex-A76 (`2.4 GHz`) mediante kernels DOTPROD con bloques intercalados, enrutamiento MoE Flat-6, `lm_head` perezoso en 3 etapas y sincronización completa de caché KV de prompts MTP en el servidor. Incluye instalador de 1 comando [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) y binarios estáticos musl precompilados `aarch64` (`684 KB`) y `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` en Rust puro (binario estático Linux de `700 KB`, cero crates)**: Espacio de trabajo de escritorio monocromático suizo de 3 paneles y pasarela OpenAI con **telemetría `⚡ KV Cache %` en vivo**, modo Think desactivado por defecto, fijación de contexto `@file`, aislamiento limpio del espacio de trabajo en carpeta temporal y conexión en 1 clic a tu teléfono (USB-C / Bluetooth), Raspberry Pi 5 o `quanta_core` local.
- **Interfaz web USB-C mejorada + Galería de modelos integrada**: Conecta tu teléfono a cualquier PC por USB-C y abre `http://127.0.0.1:8080/` — sin instalación, banners flotantes redondeados en estilo monocromático suizo, selector completo de tema claro/oscuro y una **galería integrada de 11 modelos** para inspeccionar y cambiar modelos directamente desde el navegador.
- **Continuidad Tarkh simplificada en 2 modos (`[ Host | Client ]`)**: Conecta dos dispositivos Android (p. ej., Galaxy S24 Ultra → Galaxy Tab) por **Bluetooth Classic SPP / BLE** — bajo consumo de batería, cero gasto de punto de acceso Wi-Fi, funciona incluso en modo Avión.
- **Visión nativa Qwen4-35B (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Soporte ViT 27L integrado para `mmproj-Qwen4-35B-A3B-Q8_0.gguf` directamente dentro de `quanta_core` (codificación de imagen en `2.93 s` en Pi 5) con selector de ojo Vision de 1 toque en el compositor.
- **Bloqueo en RAM UMA no intercambiable Vulkan KGSL (`--vk-lock`)**: Bloquea `4.5–6.06 GiB` en memoria UMA `HOST_CACHED` del controlador GPU en Android sin root (`VmSwap = 0.0 MiB`, rendimiento `+31.5%` a `+53.4%`, TTFT `2.8×–4.5×` más rápido).
- **Conservación del contexto multiturno y memoria de búsqueda web**: Mantiene intactos los hechos de búsqueda web, los puntos de control de prefijo KV y los turnos detenidos a través de consultas posteriores sin búsquedas redundantes.
- **Apple Silicon (macOS / iOS — *Compilación experimental · lista para pruebas*)**: ABI en C en proceso (`QuantaCore.xcframework`) compilada y verificada en CI `macos-15` en los cuatro motores (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). Consulta [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Nuevas interfaces y capturas en tiempo real `1.0×`

### 1. Raspberry Pi 5 nativa (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` podado) a `15.20 tok/s` CLI / `14.41 tok/s` SSE en vivo

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE en vivo en tiempo real 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> transmitiendo en vivo a <code>14.41 tok/s</code> en servidor (<code>0.32 s</code> TTFT, <code>77.5%</code> aceptación MTP, pico CLI de <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Ver MP4 de telemetría 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Ver vídeo completo de lanzamiento v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

### 2. Interfaz web USB-C sin instalación y galería de modelos integrada (servida directamente por tu teléfono)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>Interfaz web USB-C (Modo claro)</b> — Espacio de navegador sin instalación servido por USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Ver MP4 en vivo 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Galería web de modelos integrada</b> — Explora y cambia modelos móviles de Tarkh directamente desde el navegador de tu PC (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Modo oscuro</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` en Rust puro (binario estático de `700 KB`, telemetría `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Modo claro)</b> — Espacio de 3 paneles + <code>⚡ KV Cache %</code> en vivo · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Ver MP4 en vivo 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Rust std puro, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Documentación Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. Nueva interfaz de la app Android de Tarkh (APK ARM64 ligero de `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>Centro de modelos adaptable a la RAM</b> — Se ajusta automáticamente a dispositivos de 6–24 GB con insignias de capacidad en vivo</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Compartir cómputo (USB-C y BT)</b> — OpenCode, Cline, Claude Code y Web UI en 1 toque</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark Chat UI" /><br/>
      <sub><b>Espacio Obsidian Dark</b> — Chat sin conexión, selector de Visión, exportación PDF/PPTX y Continuidad</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Benchmarks de calidad y velocidad

Integrado de forma nativa en `quanta_core/nanbeige.hpp` (`22×2 = 44` capas en bucle, `TileQ4_0_4r` + borrador DFlash2 bloque-8 `DF2P`, `0%` podado, `2.46 GiB`):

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

## Galería de agentes móviles Tarkh frente a Unsloth Dynamic 2.0 oficial

Cada agente compacto de [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) se entrena mediante la canalización de destilación consciente de cuantización y model-soup de Tarkh, y se compara directamente frente a los GGUF oficiales de Unsloth Dynamic 2.0 (mira también [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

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

## Catálogo de modelos (100 % alineado con Hugging Face)

### 1. `Nanbeige4.3-3B` (Bucle 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Nuevo `v1.3.0`)*

| Artefacto (en vivo en HF) | Tamaño | Poda | Calidad 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% sin pérdida `0-ULP`** | `0.01 s` arranque · `acc 66–77%` | `0.01 s` arranque · `520 ms` verif. |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

MoE híbrido de 35B + Gated DeltaNet + PLE transmitido por Flash (`0 MiB` de RAM para la tabla de n-gramas de 160M filas) + MTP Dec-7 nativo / DFlash2 / Visión nativa (`quanta_core/qwen4_vision.hpp`):

| Modelo / Complemento (en vivo en HF) | Disco / RAM activa | Poda | Calidad (`En vivo` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% podado)* | **`10.91`** Python · **`15.08`** Edición (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE en vivo (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Apto para ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Teléfonos 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` en RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% exacto a nivel de bit** | **`10.91`** Python · **`15.08`** Edición (`-218 MiB`) | Borrador MTP móvil recomendado |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% exacto a nivel de bit** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Visión nativa / DF2 | Visión 1 toque (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** codificación ViT 256×256 en Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Modelo / Complemento (en vivo en HF) | Tamaño / RAM activa | Poda / `K` | Blind KLD | S24 Ultra Corto / `16K` / `32K` (`0` swap) | Calidad en vivo | Dispositivo objetivo |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Tope de gama 12 GB — Campeón en código y `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Teléfonos 12 GB — Máxima velocidad bruta** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | Precargador de expertos de 2 capas | Sin pérdida | Precargador de streaming opcional |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Modelo / Complemento (en vivo en HF) | Tamaño | Poda / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` spill) | Dispositivo objetivo |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` libres)* | **Teléfonos 6–12 GB (Velocidad `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` libres)* | **Teléfonos 8–12 GB (Calidad compacta)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` en RTX 3090 | *Solo 16 GB+* | **Teléfonos 16 GB+, Pi 5, GPU de escritorio** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% sin pérdida** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Reversión SWA KV exacta a nivel de bit | Opcional `--self-spec-lora` |

---

### 5. Galería curada de agentes móviles bajo 5B — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Nuevo `v1.3.0`)*

| Modelo (1 toque en Tarkh Models Hub y galería web USB-C) | Tamaño | Puntuación destacada frente a Unsloth Dynamic 2.0 | Nivel de RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — ¡supera a Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · agente híbrido compacto | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` a `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Arquitectura de Continuidad y Cómputo (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Guía completa del usuario de la aplicación**: [APP-GUIDE.md](./APP-GUIDE.md)
- **Servidor de cómputo (Web UI USB-C, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 nativo a `15.20 tok/s` + Nanbeige a `6.61 tok/s` + pasarela)**: [RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **Cliente pesado en Rust puro (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Compilación experimental · lista para pruebas*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Instalación y ejecución en 60 segundos

1. **Aplicación Android (APK ARM64 ligero de `19.68 MB`)**: Descarga `Tarkh-v1.3.1-arm64.apk` desde [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (selección automática Dual-ISA `i8mm` + ARM64 portátil).
2. **Añadir modelos (Galería o carpeta sin copia)**: Explora **Tarkh → Models** para descargar desde la galería adaptable a la RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), o suelta archivos `.gguf` directamente en `/Android/media/dev.quanta.quanta_app/models/` y pulsa **Rescan**.
3. **Conectar PC, tableta o Raspberry Pi 5**:
   - **Web UI USB-C (sin instalación)**: Conecta el teléfono por USB-C, ejecuta `adb forward tcp:8080 tcp:8080` y abre `http://127.0.0.1:8080/` en cualquier navegador de escritorio.
   - **Tarkh Desktop (binario Linux estático de `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Continuidad Bluetooth (Teléfono ↔ Tableta / PC)**: Abre **Tarkh Continuity (`Host | Client`)** o ejecuta `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` o inicia `quanta_core` de forma nativa (`15.20 tok/s` CLI / `14.41 tok/s` SSE en vivo Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Compilación desde el código fuente y puertas de verificación

```bash
# 1. Compilar los motores Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Ejecutar las pruebas unitarias C++20 en host (35/35 kernels + Nanbeige en bucle 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verificar sintaxis C-ABI de Apple Silicon, puente Bluetooth TKBT y autoprueba de Tarkh Desktop en Rust puro
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Ejecutar análisis estático de Flutter (0 incidencias), suite de pruebas (75/75 PASS) y compilación de APK ARM64 ligero <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
