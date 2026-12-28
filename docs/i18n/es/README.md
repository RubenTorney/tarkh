<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Icono monocromo de Tarkh" />
</p>

<h1 align="center">Tarkh v2.4.3: Motor de IA Local Nativo, Móvil, Desktop y Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <strong>Español</strong> ·
  <a href="../pt/README.md">Português</a> ·
  <a href="../ru/README.md">Русский</a> ·
  <a href="../de/README.md">Deutsch</a> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Descargar Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-Pr%C3%B3ximamente%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — Próximamente (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Protocolo%20Transparente%20v2.0-2D6A4F?style=for-the-badge" alt="Protocolo Transparente de Benchmarks v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Descargas-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Descargas"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Lleva inteligencia local de clase frontera al teléfono de tu bolsillo y al escritorio frente a ti — sin GPU dedicada, sin nube y sin DGX B200."***

**Tarkh v2.0** es un motor de inferencia de IA local C++20 de código abierto y sin dependencias externas (`quanta_core`), acompañado de un ecosistema multidispositivo construido en torno al formato nativo autónomo **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — ejecutando **modelos MoE 35B, razonamiento en bucle 26.1B, MoE 15B y denso 4.17B con `0%` de poda de expertos y vocabulario completo exacto** de forma 100% offline en **Android**, **iPhone (iOS Beta)**, **Raspberry Pi 5 (`8 GB` y `16 GB`)** y **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(La interfaz interactiva **Tarkh CLI** queda **Próximamente (TBA)** para una versión futura.)*

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Ecosistema unificado de inferencia local Tarkh v2.0 (Tarkh CLI — Próximamente)" /><br/>
  <sub><i>Nota: la interfaz interactiva <b>Tarkh CLI</b> mostrada en el diagrama está <b>Próximamente (TBA)</b> — pospuesta más allá del lanzamiento v2.0 para una actualización futura.</i></sub>
</p>

---

## Novedades de Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 y Correcciones Markdown)

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` automáticos**: Reducen **`-28.1%` a `-28.3%`** la RAM KV (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) con **`3/3` agujas exactas y paridad SHA-256 100 % bit-exacta** en Galaxy S24 Ultra y Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** hasta **`256K` a `pp 56.64 / tg 21.39 t/s`** (`31.32 t/s` en `32K`, `25.12 t/s` en `128K`, `hot 61.0 MiB`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `34.36` en `32K`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (`53.04 / 23.05 t/s`, 3-pass exacto por defecto).
- **Raspberry Pi 5 (`16 GB`, Stock OS y [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: En TarkhOS v0.2: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON en `256K` (`+32.3%` vs v0.1, `Throt=0x0`)** · **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`12.94 t/s` en `32K`) · **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Correcciones Markdown y capturas en 16 idiomas**: Listas numeradas (`1, 2, 3, 4`), bloques de código `LTR` en árabe `RTL`, y galería actualizada en los 16 idiomas.

---

## Novedades de Tarkh v2.0

- **Formato nativo autónomo `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: Paquetes de archivo único que integran pesos de cuantización vectorial preempaquetados para el hardware (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), embeddings `INT8`, normas y routers exactos `BF16/FP32`, tokenizador y configuración. Kernels nativos `NEON / SDOT / i8mm` (ARM64), **Prefill Híbrido Vulkan 1.1 DP4A en Adreno 750** (conmutación automática CPU/GPU según RAM) y `AVX2` (x86-64) verificados con paridad `0-ULP`. Los cuatro campeones mantienen **`0%` de poda de expertos** y **100% de logits de vocabulario completo exacto**. Consulta [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **`TARKH-MFlashKV-Edge v2` automático (`Block-16 BinKV-Q4` + desbordamiento nativo desvinculado `f2fs` / `APFS` alineado a `4 KiB`) — Cero opciones hasta `256K`**: Activado **100% automáticamente** en los 4 campeones y en Android, iOS, Raspberry Pi 5 y Tarkh Desktop — paridad exacta **`0-ULP` (`0.000000e+00`)** demostrada en `MFlashKV` en frío, interoperabilidad guardar/restaurar `.kvcache`, truncado/restauración parcial y `128K`, con **Vault-7 `6,146` tokens Needle-in-a-Haystack** (`67%` en disco) recuperando `AMBER-FALCON-9421` exacto con **`95.6×` menos amplificación de lectura** (`1,559.23 → 16.30 MiB`). Reduce la RAM KV en `128K–256K` entre **`-84.1%` y `-90.3%`** — desbloqueando el **primer MoE 35B a `256K` en un teléfono de 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs `2,260 MiB`, **`-2.0 GiB` RAM**), `Qwen4-35B` a `128K` en **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) y **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) en **Raspberry Pi 5 16 GB**, y `Nanbeige4.3-3B` a `128K` con **`-8.84 GiB` RAM** (`978.1 vs 10,032 MiB`). Combinado con **Lazy Geometric KV**, `.kvcache` persistente (`159 ms` S24 Ultra, `34.9 ms` Pi 5) y **Auto-Compactación (`80%` + `/compact`)**.
- **Quanta Hot-Expert RAM Pool automático y aceleración Qwen4 v2.0 (sin flags CLI, cero pérdida de calidad)**: En dispositivos con RAM limitada (`8–12 GB` Android/iPhone, Raspberry Pi 5 `8 GB`), `quanta_core` fija automáticamente los expertos MoE calientes en RAM anónima (`RssAnon`) y lee los expertos fríos mediante `::pread()` sin contaminar caché (`POSIX_FADV_DONTNEED` en Linux/Android, `F_NOCACHE` + piso de seguridad Jetsam `os_proc_available_memory()` en iOS). Junto con nuestro **`ThreadPool` work-stealing 20/80**, **caché RAM nativa `.tarkh` PLE con `::pread()` `QD=6` en paralelo** y **escalado de router EMNLP 2026 *"Watch Your Norms"* (Eq. 4) `token_alpha`** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` con `K=6`). En dispositivos `>=16 GB`, los modelos permanecen 100% residentes en RAM sin sobrecarga. **Sin flags CLI.**
- **Paquetes Llave en Mano en 1 Clic + Lazy Vision (`0 ms` / `0 MiB` al arrancar)**: Instala paquetes completos listos para usar con un toque desde **Tarkh Mobile** o **Tarkh Desktop / Puente USB-C** — el **paquete 1 clic de `Qwen4-35B-A3B`** incluye Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, ViT de 27 capas)** con **`0 ms` de penalización de arranque y `0 MiB` de RAM en reposo** hasta que adjuntas tu primera imagen. Los 4 paquetes incluyen sus drafters sin pérdida (`DFLASH-2` / `EAGLE-3`) más **Prompt-Lookup sin pérdida** automático (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` exacto bit a bit).
- **Búsqueda Web y Deep Research Harness V2 (sin clave API, protegido contra SSRF)**: Búsqueda federada multiproveedor (`8` fuentes Rápida / `12–16` fuentes Deep Research) con **limpieza de consultas que preserva entidades**, **filtrado estricto por tema para fuentes técnicas/científicas** (GitHub, Hacker News, arXiv solo cuando corresponde), **reordenación de extractos Readability de página completa** y **notificaciones nativas al finalizar Deep Research** en Android y Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` en Rust puro) y renovación Móvil (16 idiomas)**: Cliente Rust puro sin dependencias externas para **Linux, macOS, Windows y Raspberry Pi 5 (`8 GB` y `16 GB`)** con **Enlace USB-C en 1 toque**, **cierre limpio de Desktop** (cero procesos huérfanos), **soporte de contexto remoto `256K`**, panel de diagnóstico en vivo, descargador Android **`ForegroundService`** reanudable, `QuantaCore.xcframework` nativo iOS Beta, perfiles limpios **`Eco / Equilibrado / Máx`** y **Benchmarks Comunitarios opcionales (`hardware-bench.yml`)**. *(**Tarkh CLI** interactivo — **Próximamente (TBA)**.)*

---

## Galería de capturas en vivo (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-es-live.png" width="100%" alt="Tarkh v2.0 Android en vivo (Español)" /><br/>
      <sub><b>Móvil en vivo (Español)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android en vivo (Français)" /><br/>
      <sub><b>Móvil en vivo (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android en vivo (简体中文)" /><br/>
      <sub><b>Móvil en vivo (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-es-live.png" width="92%" alt="Tarkh Desktop v2.4.3 en vivo y panel de diagnóstico (Español)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Rust puro · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: Próximamente (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Cuatro modelos campeones congelados de Tarkh v2.0

Los cuatro campeones utilizan **`0%` de poda de expertos**, **100% de logits de vocabulario completo exacto** (sin truncamiento con pérdida) y pesos unificados **`TARKH001` (`TVQ + PV-Tuning`)**:

| Modelo insignia | Arquitectura | Paquete Llave en Mano 1 Clic | bpw efectivo | Drafter compañero | Fidelidad 6 dominios vs BF16 | **Tool-Calling en vivo (16 tareas)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% poda) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(iguala a `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Bucles 48L (`K=8` exacto) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% giro JSON` | **`14/16 (87.5%)`** *(vs `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% poda) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(iguala `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Bucles 44L Denso | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs `BF16` y `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Por qué Tarkh v2.0 distribuye la versión completa `8.79 GiB` de `Qwen4-35B-A3B` (y no una variante `S` de 1 bit con pérdida):** En nuestra auditoría de calidad, un experimento `Qwen4-S` (`7.52 GiB`) con expertos fríos en 1 bit hizo caer `GSM8K` del `73.0%` al `10.0%` y fue puesto en cuarentena fuera de v2.0. En lugar de sacrificar calidad, Tarkh v2.0 entrega la compilación íntegra **`8.79 GiB` `TVQ2 + PV-Tuning`** de Qwen4 junto con nuestro **Quanta Hot-Expert RAM Pool** automático (`0%` pérdida de calidad) para teléfonos de 12 GB y Pi 5 de 8–16 GB, y recomienda **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** para teléfonos de 8 GB. Una variante compacta `S` validada por calidad (`>=1.5 bpw` `TVQ1.5`, protegiendo expertos de código y matemáticas) está prevista para v2.1; consulta [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Anatomía exacta de cuantización mixta por rol

Como cada rol tensorial tiene distinta sensibilidad, Tarkh v2.0 asigna precisión de forma explícita por rol — publicada íntegramente desde la cabecera `TARKH001` de cada archivo:

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Anatomía exacta de cuantización mixta por rol de Tarkh v2.0" />
</p>

---

## 2. Calidad multi-benchmark, frontera Pareto y Tool-Calling frente a referencias fiables

> **Filosofía de evaluación:** Nuestro objetivo **no** es "vencer" a Unsloth, Bartowski o llama.cpp. Usamos checkpoints en precisión completa **BF16 / Q8_0** y GGUFs comunitarios consolidados (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, oficiales **`Q4_K_M` / `Q3_K_M`**) como **referencias fiables de calidad** sobre el mismo pack determinista congelado (`seed=42`, `sha256=e5a5ec12...`) — ofreciendo una vara de medir honesta y verificable de cuánta fidelidad conserva Tarkh v2.0 dentro de la RAM de smartphones y Raspberry Pi. Informe completo y tablas `± SE`: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Protocolo abierto de reproducción: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Frontera Pareto Móvil Tarkh v2.0: calidad en 4 benchmarks frente a huella activa" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Calidad multi-benchmark de Tarkh v2.0 frente a BF16 y GGUFs comunitarios" />
</p>

### Resumen maestro de calidad (`Pack congelado seed=42`, `temp=0.0`, vocabulario completo exacto)

Las tareas generativas (`GSM8K`, `HumanEval`, `Tool-Calling 16 tareas`) de Tarkh v2.0 se ejecutaron directamente sobre el runtime real C++20 **`quanta_core`** leyendo los archivos `.tarkh` congelados:

| Familia de modelo | Variante | Tamaño activo | MMLU (`1,140`) | Prom. 4-Bench | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Calling 16 tareas** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(techo)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref.)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(ref. compacta)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(techo)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref.)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(ref. compacta)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Oficial `BF16` *(techo)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Oficial `Q4_K_M` *(ref.)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(ref. compacta)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Oficial `BF16` *(techo)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Oficial `Q4_K_M` *(ref.)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Comunidad `Q3_K_M` *(ref. compacta)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Resultados completos de `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, límites `± SE`, concordancia de elección y notas metodológicas (`†` imatrix WikiText-2, `‡` alineación BOS por bloque) están publicados en [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) y [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tool-Calling multilingüe en vivo y tamaño de Tarkh v2.0 frente a referencias" />
</p>

### Fidelidad distribucional (`Divergencia KL` vs referencias `BF16` / `Q8_0`)

Para medir la fidelidad de compresión con total transparencia, reportamos **Divergencia KL** (`KL(P_ref || P_quant)`) y **Coincidencia Top-1** junto con las referencias GGUF comunitarias (`llama-perplexity --kl-divergence` en `wikitext-2-raw-v1` test):

| Familia | Variante | Huella | Base ref. | Divergencia KL (`↓` menor es más fiel) | Coinc. Top-1 | Tool-Calling 16 tareas |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref.)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(compacta)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% giro JSON HC)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref.)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(compacta)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Oficial `Q4_K_M` *(ref.)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(compacta)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Oficial `Q4_K_M` *(ref.)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Comunidad `Q3_K_M` *(compacta)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Nota: El KL `6-dom` se mide frente a `BF16` completo en 6 dominios reservados (prosa, código, matemáticas, JSON, herramientas, multilingüe) con simulación de activaciones `INT8` (`a8=True`). El KL `WT2` se mide en `wikitext-2-raw-v1` test (bloques de `512` tokens). `*` Los pesos residentes de Qwen4-35B son `8.79 GiB` + tabla PLE `5.07 GiB` leída por `::pread()` sin readahead.*

---

## 3. Benchmarks de hardware reproducibles (`Protocolo Transparente v2.0` y sesiones reales)

Cada prueba separa estrictamente prefill (`pp`) de decodificación (`tg`), nunca cuenta tokens borrador rechazados, publica SHA256 exactos de binario/modelo, RAM/swap, lecturas térmicas, base `B=1` frente a especulativo sin pérdida y **escalado multicontexto no repetitivo con verificación Needle-in-a-Haystack de 3 campos**.

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Benchmarks multicontexto transparentes Tarkh v2.0 en Galaxy S24 Ultra y Raspberry Pi 5" />
</p>

### A. Escalado consolidado de 4 modelos en Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (automático)

Medido en **Galaxy S24 Ultra con refrigeración activa (`12 GB`, 2× ventiladores, control en frío de 4 sensores `batt 27.0–31.4 °C`)** con **cero flags**: `TARKH-MFlashKV-Edge v2` automático (`Block-16 BinKV-Q4` + spill desvinculado `f2fs`/`APFS` alineado a `4 KiB`), paridad exacta **`0-ULP` (`0.000000e+00`)** verificada en los 4 modelos `.tarkh` y **Vault-7 `6,146` tokens Needle-in-a-Haystack (`67%` en disco)** recordando `AMBER-FALCON-9421` exacto con **`95.6×` menos amplificación de lectura** (`1,559.23 → 16.30 MiB`):

| Campeón (`0%` poda, paquete 1 clic) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · RAM KV) | `256K` (`pp \| tg` · RAM KV) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — ¡1.er MoE 35B a 256K en móvil 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, `K=8` exacto) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — ¡antes imposible en 12 GB!) | — |

- **Picos en vivo Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** JSON estructurado / **`22.7 t/s`** Código · **`GSM8K-50 = 94.0%`** y **`26/26 (100% TC16 + Math10)`** con `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` auto)**: **`Qwen4-35B-A3B`** sostiene **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** logra **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** sostiene **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV).

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), bases `B=1` y sesiones multiturno reales

| Campeón (`0%` poda, vocabulario completo) | Dispositivo | Base `B=1` Decode / Prefill (t/s) | Especulativo sin pérdida / En vivo | Multicontexto verificado + Aguja `3/3` | Informe |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON vivo / **`22.7`** Código (`41.76` pico protocolo) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Código / **`10.58`** resumen Desktop vivo | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` plano, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Turno 1 app viva | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** sostenido (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(pico `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` pico JSON, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(pico `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Código (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Aguja) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **Validación EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` (`Qwen4-35B-A3B`):** Validado en **`94.0%` en `GSM8K-50`** y **`26/26 (100% TC16 + Math10)`** frente a `25/26` ingenuo — reduciendo lecturas UFS en `-27%` y sosteniendo **`pp 59.9 / tg 17.0 t/s` a `128K`** y **`pp 49.9 / tg 11.2 t/s` a `256K`** en **Galaxy S24 Ultra**, y **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` `B=1` puro / `7.96 t/s` JSON `128K`** en **Raspberry Pi 5 (`16 GB`)**.

### Reproduce en tu propio dispositivo (1 comando)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Smartphone Android por USB-C (p. ej. Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Benchmarks comunitarios opcionales y perfiles automáticos por dispositivo

Ejecuta `./quanta_core --model <model.tarkh> --bench-report` (o pulsa **Compartir mi benchmark (GitHub)** en Tarkh Mobile / Desktop) para enviar un informe JSON anonimizado (`tarkh-bench-report-v2` — dispositivo/SoC exacto, sensores térmicos, límites de frecuencia CPU, batería, perfil KV/MFlashKV y tiempos; cero prompts, cero datos personales) mediante [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). Estos datos calibran perfiles automáticos para flagships Android, iPhones, Pixels, Raspberry Pi 5 y Chromebooks manteniendo controles simples (**`Eco / Equilibrado / Máx`**).

---

## 4. Interfaces e inicio rápido

### A. Tarkh Desktop v2.4.3 (Rust puro · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Binario Rust puro de **`1.7 MiB`** sin dependencias externas que conecta por USB-C (Enlace 1 toque) a tu teléfono, por LAN a Raspberry Pi 5 (`8 GB` y `16 GB`), o directamente a `quanta_core` local — con `~/TarkhWorkspace` aislado, **Paquetes Llave en Mano en 1 Clic** (incluyendo descargas remotas en el teléfono por USB-C), **soporte de contexto remoto `256K`**, **cierre limpio sin procesos huérfanos**, **Búsqueda Web y Deep Research Harness V2**, **Auto-Compactación (`80%` + `/compact`)**, panel de diagnóstico en vivo, **Lazy Vision (`mmproj`, `0 ms`/`0 MiB` al arrancar)** e interfaz en 16 idiomas + STT opcional:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Guía completa de Desktop (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. App Android, iPhone / iOS Beta y Raspberry Pi 5

- **Android (`quanta_app/`)**: Descarga **`Tarkh-v2.0-arm64.apk`** en [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), abre **Modelos → Campeones Tarkh v2** y pulsa **Descargar paquete** para instalar un **Paquete Llave en Mano en 1 Clic** (descargas reanudables con `ForegroundService` — el paquete de Qwen4 incluye automáticamente Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** con `0 ms`/`0 MiB` en reposo). Consulta [Guía de la App Móvil (ES)](./APP-GUIDE.md) y [Servidor USB-C / BT (ES)](./USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Beta)**: Compila `QuantaCore.xcframework` de forma nativa con `bin/build-ios-experimental.sh` — soporte completo `.tarkh` con Quanta Hot-Expert RAM Pool automático (guarda Jetsam estricta `os_proc_available_memory()`) y **`TARKH-MFlashKV-Edge v2`** automático (`APFS` alineado a `4 KiB`). Consulta [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` y `16 GB`)**: Instalador en 1 comando `bash bin/install-raspberry-pi.sh` o `quanta_core --serve` + `tarkh-desktop` local (con `TARKH-MFlashKV-Edge v2` automático — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap en Pi 5 16 GB). Consulta [Guía Raspberry Pi 5 (ES)](./RASPBERRY-PI.md).

### C. Tarkh CLI — Próximamente (TBA)

El chat interactivo en terminal (**Tarkh CLI**) queda pospuesto más allá de Tarkh v2.0 y regresará en una actualización futura (**Próximamente / TBA**). En v2.0 utiliza **Tarkh Mobile**, **Tarkh Desktop** o el servidor local compatible con OpenAI (`quanta_core --serve`). Consulta [docs/ROADMAP.md](../../ROADMAP.md).

---

## Índice de documentación

| Guía | Descripción |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Informe de Calidad Multi-Benchmark y Frontera Pareto Móvil** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Protocolo abierto y determinista de evaluación de calidad (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | Formato `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool y arquitectura KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Protocolo completo de calidad, divergencia KL, tool-calling 16 tareas y velocidad transparente |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Guía de Tarkh Desktop v2.4.3 (Linux, macOS, Windows y Raspberry Pi 5 8 GB / 16 GB) |
| [APP-GUIDE.md](./APP-GUIDE.md) | Guía de la app móvil Android (16 idiomas, Deep Research V2, Auto-Compact, Lazy Vision, perfiles) |
| [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) | Convierte tu teléfono en un servidor de IA USB-C / LAN / Bluetooth en 1 toque |
| [RASPBERRY-PI.md](./RASPBERRY-PI.md) | Instalación nativa en Raspberry Pi 5 (8 GB y 16 GB), resultados reales y ajuste Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | Guía de compilación nativa `.tarkh` y seguridad Jetsam `QuantaCore.xcframework` para iPhone / iOS |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Guía práctica de refrigeración pasiva/activa de escritorio para inferencia sostenida en móvil |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Especificación del Protocolo Transparente de Benchmarks Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Hoja de ruta Tarkh v2.x (`Tarkh CLI` TBA, velocidad v2.1, variantes compactas validadas, perfiles auto) |

---

## Licencia

Tarkh v2.0 adopta una **Doble Licencia transparente Código Abierto + Comercial** (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Motor, Móvil y Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Doble licencia bajo **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% libre y de código abierto para particulares, investigadores y proyectos compatibles con AGPL) **O** una **[Licencia Comercial y OEM de Tarkh](../../../COMMERCIAL-LICENSE.md)** (para apps de código cerrado, publicación en App Store/Play Store, preinstalación OEM/SoC o integración SDK comercial).
- **Protocolo Transparente de Benchmarks, Documentación y Especificación `TARKH001` (`benchmarks/`, `docs/`)**: Licencia permisiva **[Apache-2.0](../../../benchmarks/LICENSE)** para auditar, reproducir y crear herramientas compatibles libremente.
- **Pesos de modelos (`RTorney/*` en Hugging Face)**: Los pesos cuantizados derivados conservan las licencias originales de sus modelos base (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Contribuciones y atribuciones**: Consulta [CLA.md](../../../CLA.md) y [NOTICE](../../../NOTICE).
