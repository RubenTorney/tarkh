# Guía de la app móvil Tarkh: Instalación, configuración y uso diario (`v2.4.3`)

**Tarkh v2.0** es un espacio de trabajo de IA móvil 100% privado y offline por diseño (`quanta_app/`, **16 idiomas** completamente localizados con cambio instantáneo desde la barra superior), impulsado por nuestro motor de inferencia C++20 ARM64 sin dependencias (`quanta_core` + formato nativo autónomo **`.tarkh` (`TARKH001`)**). Ejecuta nuestros cuatro campeones v2.0 sin poda (`0%`) — **`Qwen4-35B-A3B` (`8.79 GiB`)**, **`Inkling-2-Mini` (`6.63 GiB`)**, **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** y **`Nanbeige4.3-3B` (`1.65 GiB`)** — completamente en el dispositivo, sin cuentas en la nube, sin telemetría y sin claves API.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-es-live.png" width="100%" alt="Tarkh v2.0 Android en vivo (English)" /><br/>
      <sub><b>Espacio Móvil en vivo (EN)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android en vivo (Français)" /><br/>
      <sub><b>Espacio Móvil (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android en vivo (简体中文)" /><br/>
      <sub><b>Espacio Móvil (简体中文)</b></sub>
    </td>
  </tr>
</table>

---

## Novedades de Tarkh Mobile v2.4.3

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` automáticos (sin flags)** : Activados por defecto en `Qwen4-35B-A3B` y `MiniCPM5-15B-A2.5B` con **paridad SHA-256 100 % bit-exacta** (`3/3` agujas en `4.6K`) y **`-28.1 %` a `-28.3 %` menos RAM KV** (`70.6 -> 50.6 MiB` en Qwen4, `99.8 -> 71.8 MiB` en MiniCPM5).
- **Benchmarks multicontexto verificados en Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`, `temp=0.0`)** :
  - **`Qwen4-35B-A3B` (`7.96 GiB`)**: `0.5K` `pp 89.79 / tg 32.36` (`pk 56.35`) · `32K` **`79.17 / 31.32 t/s`** · `64K` **`78.76 / 30.70 t/s`** · `128K` **`69.05 / 25.12 t/s`** · **`256K` `56.64 / 21.39 t/s`** (`hot 61.0 MiB`, SHA exacto).
  - **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**: `0.5K` **`190.44 / 77.88 t/s`** (`86.49` con `CoPrune-12` opcional) · `4.6K` **`150.81 / 19.71 t/s`** (`3/3`) · `16K` **`134.38 / 30.97 t/s`** · `32K` **`115.05 / 34.36 t/s`** · `64K` `63.50 / 9.34 t/s`.
  - **`Inkling-2-Mini` (`6.63 GiB`, 3-pass exacto por defecto)**: `0.5K` **`53.04 / 23.05 t/s`** (`+11.5 %` prefill) · `16K` **`39.98 / 19.20 t/s`**.
- **Corrección de listas numeradas Markdown (`1, 2, 3, 4`) y bloques de código en árabe RTL**: Las listas con líneas vacías mantienen la numeración secuencial y los bloques de código permanecen en dirección `LTR`.

---

## 1. Guía de modelos por RAM y ajuste automático por dispositivo

Tarkh v2.0 aplica una **UX sin flags ni opciones complejas**: **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + desbordamiento nativo desvinculado `f2fs` / `APFS` alineado a `4 KiB`, exacto `0-ULP`), **Lazy Geometric KV**, **Lazy Vision (`0 ms` / `0 MiB` al iniciar y en reposo)**, **Quanta Hot-Expert RAM Pool**, **Prompt-Lookup sin pérdida**, **caché persistente `.kvcache`**, **prefill híbrido Adreno 750 Vulkan** y **guarda especulativa adaptativa** funcionan **100% automáticamente por defecto** bajo los perfiles simples **`Eco / Equilibrado / Máx`**.

| Nivel de RAM | Paquete Llave en Mano 1 Clic recomendado | Contenido y arquitectura | Rendimiento verificado S24 Ultra ventilado (`12 GB`, 2× fans, `batt 27.0–31.4 °C`, sin flags) |
|---|---|---|---|
| **Móviles 4–6 GB y iPhone 6 GB** | **`Nanbeige4.3-3B · Tarkh v2.0`** *(+ agentes GGUF compactos opcionales `0.40–1.29 GB`)* | **`1.65 GiB`** `.tarkh` (`3.40 bpw`, 4.17B 2×22L Denso) + `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** Tool-Calling · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`** (`kv 72.5 MiB`) · `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`**) |
| **Móviles 8 GB y iPhone 8 GB** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4.04 GiB`** `.tarkh` (`2.31 bpw`, 15B MoE `160E`, 0% poda) + `0.03 GiB` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136.8 (peak) / 79.0 \| tg 41.5 (39.9) t/s`** · `16K`: **`87.8 \| 49.3 t/s`** (`acc 89.0%`) · `64K`: **`63.5 \| 32.8 t/s`** (`-77%` KV) · `128K`: **`46.8 \| 11.7 t/s`** (`-84.1%` KV, `+13.9×` Block-16) · `256K`: **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%`**) |
| **Flagships 12 GB** *(Galaxy S24/S25 Ultra, SD8 Gen 2/3/Elite, Pixel 9 Pro)* | **`Qwen4-35B-A3B · Tarkh v2.0`** *(o **`Inkling-2-Mini · Tarkh v2.0`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`)* | **`8.79 GiB`** `.tarkh` (`2.15 bpw`, 35B MoE `256E`, 0% poda) + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`pp 69.8 \| tg 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`** (`-35%`) · `32K`: **`65.4 \| 19.6`** (`-64%`) · `64K`: **`60.6 \| 17.4`** (`-78%`, `2.0×`) · `128K`: **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%`**) · **`256K`: `49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`**) · JSON vivo **`28.4`** / Código **`22.7 t/s`** · `K=6+Eq.4` **`GSM8K-50 94.0%`** · **Inkling-2**: `0.5K` **`22.9 \| 23.1`**, `64K` **`22.7 \| 14.9`**, `128K` **`31.9 \| 9.9 t/s`** (`-84.4%` KV) |
| **Móviles / Tablets 16 GB+** | **`Qwen4-35B-A3B · Tarkh v2.0`** *(Paquete Llave en Mano + Lazy Vision)* | **`8.79 GiB`** residente completo en RAM + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision | `0` fallos de página · Contexto completo `256K` vía `TARKH-MFlashKV-Edge v2` + restauración `.kvcache` instantánea (`159 ms`, TTFT `46.7×` más rápido) |

- **`TARKH-MFlashKV-Edge v2` automático (sin opciones)**: Combina `Block-16 BinKV-Q4`, desbordamiento nativo desvinculado `f2fs` (Android) / `APFS` (iOS) alineado a `4 KiB` y **Lazy Geometric KV** — verificado **`0-ULP` (`0.000000e+00`) bit a bit** en los 4 modelos `.tarkh`, recordando `AMBER-FALCON-9421` exacto en Vault-7 (`6,146` tokens, `67%` en disco) con **`95.6×` menos amplificación de lectura** (`1,559.23 → 16.30 MiB`).
- **Quanta Hot-Expert RAM Pool automático**: En Android y iPhone de 8–12 GB, Tarkh fija expertos MoE calientes en RAM anónima (`RssAnon`) y lee los fríos por `::pread()` sin contaminar caché (`POSIX_FADV_DONTNEED` en Android; `F_NOCACHE` + piso de seguridad Jetsam `os_proc_available_memory()` en iOS) — evitando el colapso de `kswapd` y cierres OOM con paridad exacta `0-ULP`.
- **Despacho automático Doble-ISA**: Incluye `libquanta_core.so` (ARMv8.2-A `dotprod+fp16`) y `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) y selecciona automáticamente el motor seguro más rápido.
- **Perfiles de energía (`Eco` / `Equilibrado` / `Máx`) y protección térmica**: Por defecto usa **`Equilibrado`**. Si el teléfono se calienta, Tarkh muestra un aviso en el chat con un botón en 1 toque **`Cambiar a Eco`** para estabilizar relojes y temperatura. *(**Tarkh CLI** interactivo queda **Próximamente (TBA)** para una versión futura.)*

---

## 2. Instalación paso a paso (60 segundos)

### Paso 1 — Instalar el APK de Android (o iOS Beta)
1. Descarga **`Tarkh-v2.0-arm64.apk`** desde [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (o instala mediante `adb install -r Tarkh-v2.0-arm64.apk`).
2. Permite **Instalar aplicaciones desconocidas** si se solicita y abre **Tarkh**. El idioma del sistema se detecta automáticamente entre **16 idiomas localizados** (toca el indicador de idioma en la barra superior para cambiar en cualquier momento).
3. *¿Usas iPhone?* Consulta [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) para la compilación nativa `QuantaCore.xcframework` de iOS Beta.

### Paso 2 — Paquetes Llave en Mano en 1 Clic (descargas resilientes en segundo plano o carpeta sin copia)
Abre **Modelos → Catálogo** (o pulsa **Instalar mejor modelo** en la pantalla inicial) para instalar **Paquetes Llave en Mano en 1 Clic** filtrados según la RAM real del dispositivo (también activables de forma remota desde **Tarkh Desktop** por USB-C):
- **Paquetes completos en 1 clic**: Cada campeón descarga todos los archivos requeridos de forma atómica — **`Qwen4-35B-A3B`** baja automáticamente Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`)**; **`MiniCPM5-15B`** baja Base (`4.04 GiB`) + `EAGLE-3` Tree-5 (`0.03 GiB`); **`Inkling-2-Mini`** baja Base (`6.63 GiB`) + `DFLASH-2` 16K (`0.21 GiB`); **`Nanbeige4.3-3B`** baja Base (`1.65 GiB`) + `DFLASH-2` 16K (`0.26 GiB`).
- **Android `ForegroundService` y WakeLock**: Las descargas de varios gigabytes corren en `ModelDownloadService` (servicio en primer plano `dataSync` con WakeLock parcial, bloqueo Wi-Fi y notificación en vivo con `%`, `MB/s`, `ETA` y `Cancelar`) — continúan sin cortes con la pantalla apagada.
- **Reanudación y verificación `ETag` (`If-Range`)**: Reanuda transferencias interrumpidas, gestiona HTTP `416` sin redescargar, reintenta caídas temporales (`2s → 5s → 10s`) y libera archivos `.part` al instante al cancelar.
- **Drafters compactos emparejados**: Empareja automáticamente cada modelo con su drafter sin pérdida `DFLASH-2` / `EAGLE-3`.

**Carpeta sin copia (opcional para transferencias USB locales):** Copia tus archivos `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` directamente en:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Luego pulsa **Reescanear** en **Modelos → Instalados** — sin permisos adicionales ni duplicación de archivos.

---

## 3. Funciones principales de Tarkh v2.0

### Búsqueda Web y Deep Research Harness V2 (sin clave API)
Mantén **Web** en **OFF** para privacidad 100% offline en modo avión, o activa **Web** / **Deep Research** cuando necesites datos actualizados:
- **Búsqueda Web Rápida (`8` fuentes)** y **Deep Research (`12–16` fuentes, expansión en 2 rondas)** — gratis y sin claves API.
- **Inteligencia Harness V2**: Incluye **limpieza de consultas que preserva entidades**, **filtrado estricto por tema en proveedores técnicos/científicos** (GitHub, Hacker News y arXiv solo para consultas técnicas/código/investigación) y **reordenación de extractos Readability de página completa**.
- **Notificaciones nativas al terminar Deep Research**: Inicia una síntesis multifuente, bloquea la pantalla o cambia de app y Android te avisará (`Deep Research listo`) en cuanto finalice el informe citado.

### Contexto largo (`256K`) con `TARKH-MFlashKV-Edge v2`, `.kvcache` y Auto-Compactación
- **`TARKH-MFlashKV-Edge v2` automático (`0.5K → 256K`)**: `Block-16 BinKV-Q4` + spill desvinculado `f2fs`/`APFS` a `4 KiB` + **Lazy Geometric KV** reducen la RAM KV `128K–256K` entre **`-84.1%` y `-90.3%`** (exacto `0-ULP` en los 4 modelos, **`95.6×` menos `pread`** en Vault-7) — desbloqueando `256K` en teléfonos de 12 GB (`Qwen4-35B` `260.9 MiB`, `MiniCPM5-15B` `394.5 MiB`) y `128K` en `Nanbeige4.3-3B` (`-8.84 GiB` RAM) sin opciones manuales.
- **Caché de prefijos persistente `.kvcache`**: Reanuda conversaciones tras cambiar de app o reiniciar en **`159 ms`** en Galaxy S24 Ultra (TTFT `46.7×` más rápido), con interoperabilidad `0-ULP` verificada con `MFlashKV-Edge v2`.
- **Auto-Compactación (umbral `80%`)**: Cuando una conversación alcanza el `80%` del contexto, Tarkh compacta los turnos antiguos en un resumen de memoria **conservando intactos los últimos 2 turnos**.

### Lazy Vision (`--mmproj`, `0 ms` / `0 MiB` en arranque y reposo)
- Incluido directamente en el **Paquete Llave en Mano 1 Clic de `Qwen4-35B-A3B`** (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB` / `586 MiB`), el codificador ViT de 27 capas permanece sin mapear al iniciar y durante chats de texto (**`0 ms` de arranque, `0 MiB` de RAM**) hasta que adjuntas la primera foto, captura, gráfico o documento.
- Pulsa el botón de adjuntar imagen cuando necesites análisis visual 100% offline.

### Conectar PC (USB-C) y Enlace en 1 toque (autenticación Bearer estricta)
Pulsa **Conectar PC (USB-C)** desde la barra superior o **Modelos → Conectar PC (USB-C)**:
- **Cero acceso sin autenticar**: Todos los endpoints `/v1/*` y `/tarkh/*` exigen `Authorization: Bearer <token>`, incluso en loopback.
- **Enlace USB-C en 1 toque**: Conecta tu PC por USB-C y ejecuta **`tarkh-desktop`**. Tu teléfono muestra una confirmación con código de 6 dígitos (**`¿Permitir que <client> se conecte? Código: 123-456`** `[Permitir]` `[Denegar]`) y genera un token dedicado de 256 bits por PC, revocable individualmente o todos a la vez.
- **Continuidad Bluetooth (`Host | Client`)**: Da potencia a una tablet o portátil mediante Bluetooth RFCOMM/BLE cifrado sin gastar batería en hotspot Wi-Fi.
- **Preajustes IDE en 1 toque** para **OpenCode**, **Claude Code**, **Cline / Roo** y **`curl`**. Consulta [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) y [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md).

### Benchmarks integrados en doble modo y envío comunitario opcional
Abre **Modelos → Benchmark** para ejecutar pruebas **Real Session KV (`2K→256K`)** o **Cold Lab Stress** directamente en tu teléfono y, si lo deseas, pulsa **Compartir mi benchmark (GitHub)** para enviar un informe anonimizado `tarkh-bench-report-v1` a [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) (cero prompts, cero números de serie, cero datos privados).

### Detalles para el uso diario
- **Modo Simple / Experto (persistente)**: Simple mantiene la interfaz limpia; Experto muestra `tok/s`, `TTFT`, % de acierto KV, indicadores ZRAM/RAM y calibración manual.
- **Arranque seguro para memoria**: Comprueba la RAM libre real antes de recargar el último modelo, mostrando un banner seguro **`Tocar para cargar <model>`** si otras apps ocupan demasiada memoria.
- **Continuación limpia y Deshacer nuevo chat**: **Continuar** completa respuestas truncadas sin prompts falsos; **Nuevo chat** incluye barra **Deshacer**.
- **Adjuntos y exportación offline**: Adjunta PDF / `.docx` / `.pptx` / CSV / código fuente y exporta respuestas offline a **PDF A4**, **PPTX 16:9**, **Markdown** o **código fuente** en **Obsidian Dark** o **Apple Frost Light**.

---

## 4. Solución de problemas y consejos prácticos

- **Máxima RAM libre para `Qwen4-35B-A3B` en móviles de 12 GB**: Abre **Modelos → Avanzado → Memoria del teléfono** y pulsa **Purgar RAM en segundo plano** (y opcionalmente **Modo avión**) antes de cargar el modelo.
- **¿Sesiones largas de programación en escritorio?** Sigue [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) (sin funda, carga bypass USB-C al 80%, pantalla OLED oscura al brillo mínimo con **Mantener pantalla activa (máxima velocidad)** activado, soporte/ventilador pequeño) para mantener la batería muy por debajo de `39.5 °C`.
- **¿Se calienta el móvil durante el chat?** Pulsa **Cambiar a Eco** en el aviso térmico del chat para aplicar ritmo Eco sin reiniciar el motor.

---

## Novedades v2.2.1: Estudio de Documentos, Navegador integrado, Dictado continuo y Bloqueo de idioma

- **Estudio de Documentos (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: previsualiza en directo documentos, hojas de cálculo y presentaciones 16:9 antes de exportar, y abre archivos adjuntos directamente dentro de Tarkh.
- **Fuentes clicables y navegador web integrado**: las citas `[1]`, enlaces Markdown y la barra de fuentes de Búsqueda Web y Deep Research se abren dentro de la app con barra inferior ergonómica para volver o cerrar en un toque.
- **Dictado continuo con parada manual**: sigue escuchando durante pausas naturales hasta que pulses de nuevo el botón de micrófono.
- **Bloqueo de idioma en 16 idiomas**: mantiene las respuestas en el idioma seleccionado incluso cuando las fuentes web están en inglés.
- **Protección térmica y de frecuencia sin root para portátiles (Desktop)**: detecta portátiles automáticamente y evita picos de temperatura sin afectar a sobremesa ni Raspberry Pi 5.
