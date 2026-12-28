# Tarkh v2.4.3 en Raspberry Pi 5 (`8 GB` y `16 GB` nativo + pasarela Pi 4 / 3 / Zero 2 W)

Ejecuta **Tarkh v2.0** en formato nativo `.tarkh` (**`TARKH001`, `0%` poda de expertos, vocabulario completo exacto, `TARKH-MFlashKV-Edge v2` automático sin opciones**) localmente en una **Raspberry Pi 5 (`8 GB` o `16 GB`, 4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`)** — con **Qwen4-35B-A3B (256E sin poda)** logrando **`7.96 t/s` JSON a `128K` usando solo `70.6 MiB` de RAM KV (`0` swap)** junto a **`pp 21.6 t/s`, `10.58 t/s` en resumen en vivo de Desktop**, y **MiniCPM5-15B-A2.5B** alcanzando **`17.84 tok/s`** sostenidos (`9.32 t/s` constantes en Desktop en vivo) — O convierte cualquier Raspberry Pi anterior (incluso una Pi Zero 2 W de `512 MB`) en un **espacio de trabajo IA LAN 24/7 y pasarela OpenAI** (con **contexto remoto `256K`** y **cierre limpio de Desktop**) alimentado por tu smartphone Tarkh vía **USB-C** o **Bluetooth**.

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Benchmarks multicontexto Tarkh v2.0 en Raspberry Pi 5 y Galaxy S24 Ultra" />
</p>

---

## Actualización Tarkh v2.4.3 y TarkhOS v0.2 (Raspberry Pi 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: En [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos): `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` vs v0.1, `Throt=0x0`)**. En Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**.
- **`MiniCPM5-15B-S` (`3.66 GiB`) y `Inkling-2-Mini-S` (`5.79 GiB`)**: En TarkhOS v0.2: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**.

---

## 1. Guía de compatibilidad Raspberry Pi 5 `8 GB` vs `16 GB`

Tarkh v2.0 se adapta automáticamente al `MemAvailable` real de tu placa mediante **Quanta Hot-Expert RAM Pool** y **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + spill desvinculado alineado a `4 KiB` + **Lazy Geometric KV**, exacto `0-ULP`) — **sin flags CLI**:

| Placa | Campeones `.tarkh` Tarkh v2.0 recomendados | Comportamiento de memoria | Aspectos destacados |
|---|---|---|---|
| **Raspberry Pi 5 (`8 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) · **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) | **100% residente en RAM** (`0` swap) para MiniCPM5 y Nanbeige; **Quanta Hot-Expert RAM Pool** automático + **`TARKH-MFlashKV-Edge v2`** (`-84%` a `-90.3%` RAM KV) permiten ejecutar `Inkling-2-Mini` (`6.63 GiB`) y `Qwen4-35B` (`8.79 GiB`) de forma segura sin colapso OOM | **`12.04–17.84 t/s`** (`MiniCPM5`) · **`9.32 t/s`** constantes en Desktop vivo · **`16/16`** Tool-Calling (`Nanbeige`) |
| **Raspberry Pi 5 (`16 GB`)** | **Los 4 campeones congelados**: **`Qwen4-35B-A3B`** (`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`), **`Inkling-2-Mini`** (`6.63 GiB`), **`MiniCPM5-15B`** (`4.04 GiB`), **`Nanbeige4.3-3B`** (`1.65 GiB`) | **100% residente en RAM** (`0` swap, Quanta Pool omitido automáticamente) + **`TARKH-MFlashKV-Edge v2`** automático + caché de prefijos `.kvcache` en NVMe/SD (**restauración `34.9 ms`**, TTFT `49.2×` más rápido) | **`Qwen4-35B`**: **`7.96 t/s` JSON @ `128K` (`kv 70.6 MiB`, `0` swap)** · `pp 21.6 t/s`, **`10.58 t/s`** resumen vivo · `pp 20.9` plano hasta `128K` · Prompt-Lookup **`19.93 t/s`** (`+87.5%`) |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | Cliente headless **`tarkh-desktop v2.0`** + `tarkh-bridge` conectado a tu móvil Tarkh por USB-C / Bluetooth | `< 6 MiB` RSS (binario Rust musl estático de `1.7 MiB`) · cierre limpio Desktop | Web UI completa + contexto remoto `256K` + pasarela OpenAI LAN (`:4173` / `:8081`) impulsada por tu teléfono |

---

## 2. Benchmarks verificados en Raspberry Pi 5 (`Tarkh v2.0`, `Cortex-A76 2.4 GHz`, `4T DOTPROD`)

### A. Streaming real en Tarkh Desktop y `MFlashKV-Edge v2` (`128K`)

| Modelo (`.tarkh` `0%` poda) | Rendimiento verificado en vivo y `MFlashKV-Edge v2` | Notas |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) | **`128K` `MFlashKV-Edge v2`: `7.96 t/s` JSON (`kv 70.6 MiB`, `0` swap)** · Desktop vivo **`pp 21.6 t/s`** / **`10.58 t/s`** resumen | 256E sin poda · paridad `0-ULP` · Vault-7 `95.6×` menos `pread` · Lazy Vision `0 ms`/`0 MiB` al arrancar |
| **`Qwen4-35B-A3B-Tarkh-v2`** (`K=6 + EMNLP 2026 Eq. 4`) | **`24.00 t/s`** Q1 `pp` (`+48%`) · **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** decode `B=1` puro | Validado **`GSM8K-50 = 94.0%`** y **`26/26 (100% TC16 + Math10)`** frente a `25/26` ingenuo |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | **`9.32 t/s` constantes** | Streaming fluido en Desktop en vivo (¡funciona en Pi 5 de **8 GB** y **16 GB**!) |

### B. Suite Protocolo Transparente v2.0 (`temp=0.0`, vocabulario completo exacto, Aguja `3/3`)

| Campeón (`.tarkh`, `0%` poda) | Base `B=1` Decode / Prefill | Especulativo sin pérdida pico / sostenido | Escalado multicontexto (Aguja `3/3`) | Informe |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** sostenido (`EAGLE-3 Tree-5`, `0 majflt`) | **`4K` tok** @ **`17.84 t/s`** (`pp 31.9`, `3/3` PASS) | — |
| **`Qwen4-35B-A3B`** (`8.79 GiB*`) | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** Código / **`9.17 t/s`** JSON (`DF2` / `E3`) | **`128K` tok** @ **`7.96 t/s` JSON** (`kv 70.6 MiB`, `0` swap; `4.87 t/s` pre-MFlashKV; **`pp 20.9` 100% plano**) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`** (`6.63 GiB`) | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`** (`acc 72%`, `0 majflt`) | `216` tok @ `5.76 t/s` (`3/3` PASS) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB`) | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` PASS) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **Prompt-Lookup sin pérdida (edición y refactorización de código)**: **`10.63 → 19.93 tok/s` (`+87.5%`, `100%` exacto bit a bit)** en Raspberry Pi 5.
- **Restauración persistente de prefijos `.kvcache` (`TKVC0001`)**: Restaura contexto multiturno desde NVMe/SD en **`34.9 ms`** (**TTFT `49.2×` más rápido**), con interoperabilidad `0-ULP` verificada con `TARKH-MFlashKV-Edge v2`.
- **Lazy Vision nativo Qwen4 (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB`, 27L ViT)**: **`0 ms` / `0 MiB` al iniciar y en reposo** hasta enviar la primera imagen (`2.93 s` codificación `256×256` en Pi 5).

---

## 3. Opción A — Inferencia local nativa en Raspberry Pi 5 (`8 GB` y `16 GB`)

### Paso 1 — Compilar `quanta_core` de forma nativa (`Cortex-A76 DOTPROD`)
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*(Consejo: configura el gobernador de CPU en `performance` con `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` y usa el Active Cooler oficial de Raspberry Pi.)*

### Paso 2 — Descargar los campeones `.tarkh` Tarkh v2.0 desde Hugging Face
- **Qwen4-35B-A3B** (`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + `586 MiB` `mmproj` opcional): [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B** (`4.04 GiB` + `29 MiB` `EAGLE-3`, ideal para Pi 5 **8 GB y 16 GB**): [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini** (`6.63 GiB` + `210 MiB` `DFLASH-2`): [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B** (`1.65 GiB` + `264 MiB` `DFLASH-2`, `16/16` Tool-Calling): [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### Paso 3 — Iniciar `quanta_core --serve` + `tarkh-desktop v2.0`
*(`TARKH-MFlashKV-Edge v2` y Quanta Hot-Expert RAM Pool se activan **100% automáticamente** — ¡sin flags de KV spill! La interfaz interactiva **Tarkh CLI** está **Próximamente (TBA)**; en v2.0 usa `quanta_core --serve` junto con `tarkh-desktop` o cualquier cliente OpenAI.)*
```bash
# Ejemplo 1: MiniCPM5-15B-A2.5B (cabe 100% en RAM en Pi 5 de 8 GB y 16 GB)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Ejemplo 2: Qwen4-35B-A3B (RAM completa en Pi 5 16 GB, o Quanta Pool + MFlashKV-Edge v2 auto en 8 GB)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Iniciar Tarkh Desktop v2.0 (UI Rust pura 1.7 MiB + Paquetes 1 Clic + Búsqueda Web V2 + Pasarela OpenAI LAN):
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-es-live.png" width="90%" alt="Tarkh Desktop v2.0 ejecutándose en Raspberry Pi 5 (Español)" />
</p>

- **Interfaz de trabajo**: `http://raspberrypi.local:4173/` (protegida por `--server-token` autogenerado en enlaces LAN)
- **Pasarela OpenAI**: `http://raspberrypi.local:8081/v1` — compatible con **OpenCode, Claude Code, Cline / Roo, Home Assistant** y cualquier SDK de OpenAI.

---

## 4. Opción B — Cliente headless y pasarela LAN en 1 comando (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Convierte cualquier Raspberry Pi en una **pasarela OpenAI LAN 24/7 y espacio de trabajo `tarkh-desktop`** alimentado por tu smartphone Tarkh por **USB-C** (recomendado) o **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (se reconecta automáticamente al enchufar el móvil; sin Bluetooth)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# O Bluetooth Classic SPP (con BlueZ activo)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# Verificar instalación
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Compilación cruzada de binarios estáticos Raspberry Pi desde cualquier PC Linux
```bash
./bin/build-desktop-release.sh dist/desktop-v2.0
```
Solo requiere `rustup` (`rustc` + `rust-lld` integrado) — produce binarios musl estáticos en Rust puro (`~1.7 MiB`, cero crates externos) para `x86_64`, `aarch64` (Pi 5/4/3 64-bit) y `armv7` (Pi 2/3/Zero 2 W 32-bit).

---

## 5. Comparte tu benchmark de Raspberry Pi

Ayuda a calibrar los perfiles automáticos de Tarkh v2.0 en distintas configuraciones de refrigeración, HATs NVMe y placas Pi 5 de 8 GB / 16 GB:
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
Envía el JSON anonimizado resultante mediante [Hardware Benchmark Report](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).
