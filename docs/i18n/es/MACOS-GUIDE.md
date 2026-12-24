# Guía de Tarkh para macOS (Apple Silicon M1-M4 y Mac Intel x86_64 antiguos, 8 GB / 16 GB+)

**Idiomas (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | **Español** | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **Beta comunitaria para macOS (`v2.4.1-macos-beta.1` en la rama `feat/macos-intel-universal`)**
> Ejecuta modelos MoE Tarkh `.tarkh` de 15B a 35B (0% recortados) 100% sin conexión en **Apple Silicon (M1-M4)**, **Mac Intel antiguos de 2013-2020 (8 GB / 16 GB+)** y **Mac Intel anteriores a 2013**. Sin Python, sin Docker, sin claves en la nube, y con **los 16 idiomas de interfaz** integrados tanto en **Tarkh Desktop** como en **Tarkh.app**.

- **Descargar binarios Beta de macOS:** [Pre-Release en GitHub `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Enviar pruebas y benchmarks:** [Issue de Benchmark de Hardware](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Reportar un error / Comentarios](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Capturas reales de la interfaz en macOS

Tarkh en macOS ofrece exactamente la misma interfaz suiza monocromática, Cockpit de diagnóstico en tiempo real, Galería de modelos en 1 clic, pasarela IDE, servidor Wi-Fi LAN y selector de 16 idiomas que en Linux, Windows, Android y Raspberry Pi 5.

### Espacio de trabajo claro (Paper Light) y Cockpit de diagnóstico (macOS)
![Tarkh Desktop en macOS - Espacio de trabajo y Cockpit de diagnóstico](../../assets/screenshots/macos-desktop-cockpit.png)

### Motor local `quanta_core`, límite seguro de memoria y perfiles Eco / Balanced / Max
![Tarkh Desktop en macOS - Motor local quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### Galería de modelos en 1 clic (Campeones Tarkh v2)
![Tarkh Desktop en macOS - Galería de modelos](../../assets/screenshots/macos-desktop-gallery.png)

### Pasarela IDE y servidor Wi-Fi local (LAN)
![Tarkh Desktop en macOS - Pasarela IDE y servidor LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### Modo oscuro Obsidian y cambio de idioma en directo (16 idiomas)
![Tarkh Desktop en macOS - Modo oscuro Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop en macOS - Selector multilingüe en directo](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Qué Mac y qué binario elegir

| Generación de Mac | Arquitectura CPU e ISA | macOS mínimo | Binario recomendado |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (o Universal) |
| **Mac Intel antiguos (2013-2020: Haswell a Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (o Universal) |
| **Mac Intel anteriores a 2013 (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, sin AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Paquete Universal Mac (Intel 2013+ y Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

> **Detección automática:** el instalador en 1 línea detecta automáticamente Apple Silicon (incluso bajo Rosetta 2), Mac Intel 2013-2020 con AVX2 y Mac Intel previos a 2013 sin AVX2, verifica SHA-256 y elimina la cuarentena de Gatekeeper.

---

## 3. Modelos recomendados según la RAM del Mac (8 GB / 16 GB / 24+ GB)

| RAM del Mac | Mejor modelo diario | Modelo MoE más grande | Notas |
|---|---|---|---|
| **Mac de 8 GB** (Intel o M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) o **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, Hot-Expert Pool automático) | Mantén el contexto en 8K-32K para fluidez constante. |
| **Mac de 16 GB** (MacBook Pro / iMac / Mac mini Intel o Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% en RAM) e **`Inkling-2-Mini`** (`6.63 GiB`, 100% en RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + PLE `pread`, Hot-Expert Pool automático) | Sin saturación de swap gracias a `F_NOCACHE` y `vm_statistics64`. |
| **Mac de 24 GB - 64+ GB** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Los 3 campeones 100% residentes en RAM | Hasta `128K` / `256K` de contexto con `BinKV-Q4`. |

---

## 4. Instalación rápida (2 opciones)

### Opción A: Instalador en 1 línea (`tarkh-desktop` + `quanta_core`, recomendado)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Comprobación previa sin modificar el disco:

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash -s -- --check
```

Iniciar Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Opción B: Aplicación macOS nativa Universal (`Tarkh.app`)

1. Descarga **`Tarkh-macOS-universal.app.zip`** desde la [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Descomprime y mueve **`Tarkh.app`** a `/Applications/`.
3. Retira una sola vez la cuarentena de macOS Gatekeeper (beta comunitaria sin notarizar):

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

4. En la app, abre **Settings -> Language** para elegir cualquiera de los **16 idiomas soportados**.

---

## 5. Convierte un Mac antiguo de 16 GB en servidor IA Wi-Fi silencioso

```bash
tarkh --lan --no-open
```

Comparte Tarkh por tu Wi-Fi doméstico con teléfonos, portátiles y agentes de código (OpenCode, Claude Code, Cline, Roo) con token Bearer automático. Activa el perfil **Eco** para mantener los ventiladores silenciosos.

---

## 6. Compilar desde el código fuente en macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Mac Intel (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Mac Intel anterior a 2013 (SSE4.2, sin AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Ayúdanos a probar esta beta

Ejecuta `quanta_core --doctor` y comparte tu modelo de Mac, versión de macOS, binario probado y velocidades `pp` / `tg` (`tok/s`) en GitHub Issues.

Autor: Ruben Torney ([rubentorney.com](https://rubentorney.com))
