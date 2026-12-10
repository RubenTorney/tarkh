# Guía de la app móvil Tarkh — Instalación, configuración y uso diario (`v1.3.0`)

**Tarkh** es un espacio de trabajo Android 100 % privado y pensado para funcionar sin conexión (`quanta_app/`, **APK ARM64 ligero de `19.94 MB`**) impulsado por nuestro motor de inferencia C++20 ARM64 sin dependencias (`quanta_core`, `2.2 MB`). Ejecuta **cuatro arquitecturas nativas C++20** — **`Nanbeige4.3-3B` (Bucle 44L)**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`** e **`Inkling-2-Mini`** — junto con la **galería de agentes móviles Tarkh** completamente en el dispositivo, sin cuentas en la nube, sin telemetría y sin claves API.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Mobile Models Hub" /><br/>
      <sub><b>Centro de modelos adaptable a la RAM</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Compartir cómputo (USB-C y BT)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 Obsidian Dark Chat" /><br/>
      <sub><b>Espacio Obsidian Dark</b></sub>
    </td>
  </tr>
</table>

---

## 1. Requisitos del sistema y selección automática de hardware

| Nivel | RAM recomendada | Mejores modelos `v1.3.0` | Velocidad medida (Galaxy S24 Ultra, `--vk-lock`) |
|---|---:|---|---:|
| **Teléfonos de 4–6 GB** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`), **`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX), **`LFM2.5-1.2B`** (`0.70 GB`), **`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **Teléfonos de 8 GB** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`, **`Ministral-3-3B`** (`94.0 TPAI`), **`Qwen3-4B Apex`** (`95.5 TPAI`), **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`), **`28.5 tok/s`** (`Inkling`) |
| **Tope de gama de 12 GB** *(S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% podado), **`Qwen4-35B 96E`** (`4.54 GiB` bloqueados), o **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% podado, `6.06 GiB` bloqueados en Vulkan) | **`24.1–29.5 tok/s`** (`MiniCPM5`), **`15.9–20.9 tok/s`** (`Qwen4-96E`), **`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **Teléfonos de 16 GB+ / Tabletas / Pi 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% podado) | **`15.20 tok/s`** CLI (`14.41` en vivo) en Pi 5 · `15–30+ tok/s` móvil |

- **Bloqueo en RAM UMA no intercambiable Vulkan KGSL (`--vk-lock`)**: Reserva el bloque caliente del modelo (`4.5–6.1 GiB`) en memoria del controlador GPU `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` en Android sin root — reduciendo `RssAnon` en ~95 %, manteniendo **`VmSwap = 0.0 MiB`** y aumentando el rendimiento multiturno de **`+31.5%` a `+53.4%`** con un TTFT **`2.8×–4.5×` más rápido**.
- **Selección automática Dual-ISA**: Incluye tanto `libquanta_core.so` (ARMv8.2-A `dotprod+fp16` portátil) como `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) y elige automáticamente el binario seguro más rápido.
- **Impulso ADPF PowerHAL**: Registra los hilos de trabajo de los núcleos de rendimiento en `ADynamicPerformanceHintManager` de Android (`target=10 ms`) para sostener frecuencias máximas.

---

## 2. Instalación paso a paso (60 segundos)

### Paso 1 — Instalar el APK de Android
1. Descarga **`Tarkh-v1.3.0-arm64.apk`** (`19.94 MB`) desde [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (o instálalo por `adb install -r Tarkh-v1.3.0-arm64.apk`).
2. Permite **Install unknown apps** (instalar aplicaciones desconocidas) si se te solicita y abre **Tarkh**.

### Paso 2 — Elegir modelos de la galería adaptable a la RAM (o carpeta directa)
Abre **Models → Gallery** para explorar modelos probados previamente y filtrados automáticamente según la RAM real de tu teléfono:
- **Mejor modelo compacto todo terreno (0% podado, teléfonos 8 GB+)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf` (`2.46 GiB`, `80.42%` macro, `100%` Tool-Call) + `nanbeige43-dflash2-q4.pack` opcional (`469 MiB`, **`19.9 tok/s`** en S24 Ultra).
- **Agentes ultrarrápidos bajo 5B (teléfonos 4–12 GB)**: [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid` (`62 tok/s`), `Tarkh-Slides-0.8B` (PowerPoint sin conexión), `Ministral-3-3B`, `Qwen3-4B Apex` (`95.5 TPAI`), `Phi-4-mini`, `Llama-3.2`, `Gemma-3`, `Granite-4.0-Micro`.
- **MoE multimodal insignia de 35B (teléfonos 12 GB+)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2` (`0%` podado, `8.9/10`) + MTP Dec-7 `SymQ2` de `246 MiB` + `mmproj-Qwen4-35B-A3B-Q8_0.gguf` opcional (`586 MiB`, Visión nativa `Fixes #6`).
- **Insignia de 15B para programación y contexto largo 32K (teléfonos 12 GB)**: [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV` (`5.74 GiB`, `0` swap, `24.13 tok/s`).
- **Contexto compacto de `128K` (teléfonos 6–12 GB)**: [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo` (`3.17 GiB`, `19.3 tok/s @ 128K`).

**Carpeta directa sin copia (recomendado para GGUF de `5–16 GiB`)**: Copia los archivos `.gguf` / `.pack` / `mmproj-*.gguf` directamente en:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Luego pulsa **Rescan** en **Models → Installed**. ¡Sin permisos de almacenamiento y sin duplicar archivos!

### Paso 3 — Autocalibración (una sola vez)
Abre **Models → Engine** y pulsa **Auto-Calibrate** para que Tarkh mida la topología real de tus núcleos, el ancho de banda LPDDR y el margen disponible para el bloqueo UMA de Vulkan.

---

## 3. Funciones principales y cómo usarlas

### Modo dedicado y purga de RAM con 1 toque
Dentro de **Models → Engine → Phone memory**:
- **Medidor RAM / ZRAM en vivo e indicador Vulkan Lock**: Confirma que los pesos del modelo están fijados en memoria KGSL no intercambiable (`VmSwap = 0`).
- **Botón `Purge background RAM` en 1 toque**: Recupera `1.0–2.5 GiB` de memoria en caché en segundo plano antes de cargar `Qwen4-256E` o `MiniCPM5-Hybrid8L`.
- **Acceso directo `Airplane mode` en 1 toque**: Silencia radios en segundo plano y demonios de sincronización para obtener el máximo margen térmico y de memoria sostenido.

### Visión nativa Qwen4 en 1 toque (`mmproj`, `Fixes #6`)
- Coloca `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`) junto a tu GGUF `Qwen4-35B-A3B` en `/Android/media/dev.quanta.quanta_app/models/` (o impórtalo).
- Aparecerá un **icono de ojo de Visión** en la barra de herramientas del compositor — mantén Visión en **OFF** cuando programes solo con texto para ahorrar ~600 MiB de RAM, o cámbialo a **ON** para analizar fotos, documentos, gráficos y capturas de pantalla 100 % sin conexión dentro de `quanta_core`.

### Continuidad Tarkh simplificada en 2 modos (`[ Host | Client ]`)
Pulsa el icono de **Continuity (`⇄`)** en la barra superior:
- **`Host`**: Comparte el motor de cómputo local de tu teléfono por **Bluetooth / BLE** (bajo consumo de batería, cero gasto de zona Wi-Fi) o **USB-C** hacia tu PC. Pulsa **Stop sharing** en cualquier momento para desconectar limpiamente.
- **`Client`**: Conecta un segundo dispositivo Android (p. ej., Galaxy Tab) a tu teléfono por Bluetooth — chatea en la pantalla grande de la tableta usando la potencia del teléfono en tu bolsillo, y pulsa **Use local** cuando quieras volver a la ejecución local.

### Conservación de contexto multiturno, búsqueda de texto completo y exportación sin conexión
- **Contexto multiturno y recuerdo de búsqueda web conservados**: Los hallazgos de búsqueda web, los puntos de control de prefijo KV y los turnos detenidos permanecen intactos en el contexto de la conversación entre respuestas sucesivas sin búsquedas repetitivas innecesarias.
- **Obsidian Dark / Apple Frost Light**, **búsqueda de texto completo en el historial**, **eliminación por deslizamiento / selección múltiple**, **tarjetas `<think>` plegables**, **adjuntar PDF / `.docx` / `.pptx` / CSV / código** y **exportación sin conexión a PDF A4, PPTX 16:9, Markdown o código fuente**.
- **Búsqueda web opcional sin clave**: Activa **Web** en el compositor cuando necesites datos actualizados; déjalo en **OFF** para una privacidad al 100 % en modo Avión.

### Servidor de cómputo compartido (Web UI USB-C · Bluetooth · `tarkh-desktop`)
Abre **Models → Share** para servir:
- **Interfaz web USB-C sin instalación + Galería de modelos** (`http://127.0.0.1:8080/` tras `adb forward tcp:8080 tcp:8080`).
- **Cliente pesado `tarkh-desktop` en Rust puro** (`637 KB`, telemetría `⚡ KV Cache %`).
- **Puente Bluetooth RFCOMM** (`python3 bin/tarkh-bridge.py --bt auto --port 8080`) para portátiles y Raspberry Pi.
- **Preajustes de clientes en 1 toque** para **OpenCode**, **Claude Code**, **Cline / Roo** y **`curl`**.
- Consulta [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) y [RASPBERRY-PI.md](./RASPBERRY-PI.md).

---

## 4. Solución de problemas y consejos avanzados

- **Máxima RAM libre para `Qwen4-256E-Unpruned` (`15.42 GiB`) en un teléfono de 12 GB**: Pulsa **Purge background RAM** (y opcionalmente **Airplane mode**). Tarkh bloquea hasta `6.06 GiB` en memoria Vulkan KGSL mientras transmite fluidamente los expertos fríos desde UFS 4.0 con `0.0 MiB` de swap.
- **Arranque en frío instantáneo en `0.06 s` en `Qwen4`**: Preempaqueta una vez los tensores densos `Q4_0` con `./quanta_core --repack-q4-inplace <model.gguf>` (reversible mediante `--unpack-q4-inplace`).
- **Nota sobre generación de imágenes y Browser-Use**: Ambos módulos experimentales permanecen desactivados intencionadamente en la interfaz `v1.3.0` mientras sus motores móviles siguen optimizándose.
