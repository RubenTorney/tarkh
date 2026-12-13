# Tarkh en Raspberry Pi (Pi 5 nativo de 16 GB + cliente Pi 4 / Pi 3 / Pi 2 / Zero 2 W)

Ejecuta **`Qwen4-35B-A3B` (`256E-Unpruned` con `0%` de poda) hasta `15.20 tok/s`** y **`Nanbeige4.3-3B Tarkh Boost` (bucle `44L` + DFlash2) a `6.61 tok/s`** de forma nativa en una **Raspberry Pi 5 de 16 GB** — O convierte cualquier Raspberry Pi (incluso una Pi Zero 2 W de `512 MB`) en un **espacio de trabajo de IA en LAN sin monitor 24/7 y pasarela OpenAI** impulsado por tu smartphone Tarkh por **USB-C** o **Bluetooth Classic SPP**.

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · Captura SSE en vivo 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + MTP nativo transmitiendo a <code>14.41 tok/s</code> HTTP SSE en vivo (<code>0.32 s</code> TTFT, <code>77.5%</code> aceptación MTP, pico CLI de <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Ver MP4 de telemetría 1.0×</a></sub>
</p>

---

## Placas compatibles y binarios estáticos precompilados (`v1.3.1`)

`tarkh-desktop v1.3.1` está escrito en Rust `std` puro (cero crates externos) y compila a un **binario musl 100 % estático de `<700 KB` (`~6 MiB RSS`)** con telemetría **`⚡ KV Cache %`** en vivo y sin acoplamiento a versiones de glibc:

| Raspberry Pi OS | Arquitectura | Binario precompilado | Tamaño |
|---|---|---|---:|
| **64 bits** (Pi 5, Pi 4, Pi 3, Zero 2 W) | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32 bits** (Pi 2, Pi 3, Pi 4, Zero 2 W) | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **Puente (todas las Pi)** | Python 3 puro | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## Opción A — Inferencia local nativa de `Qwen4-35B-A3B` y `Nanbeige4.3-3B` en Raspberry Pi 5 (16 GB)

En una **Raspberry Pi 5 de 16 GB** (4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` a `2.4 GHz`, gobernador `performance`), compila y ejecuta **`quanta_core`** de forma nativa en la Pi junto con `tarkh-desktop v1.3.1` — **sin necesidad de smartphone ni Bluetooth**:

```bash
# 1. Compilar quanta_core nativo ARMv8.2+DOTPROD (motor v6.3) en Pi 5
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. Campeón de velocidad máxima: Qwen4-35B-A3B-256E sin poda (0%) + MTP nativo (pico CLI 15.20 tok/s · v6.3)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. O Tier-1 0-ULP sin pérdida Qwen4-35B-A3B-256E (K=8 completo, hasta 11.69 tok/s)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. O iniciar Nanbeige4.3-3B Tarkh Boost (Bucle 44L, 0% podado, 2.46 GiB) + DFlash2 (6.61 tok/s, 0-ULP)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Iniciar interfaz Tarkh Desktop v1.3.0 + pasarela OpenAI LAN (binario musl estático de 684 KB)
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Descarga los modelos para Pi 5 directamente desde Hugging Face:
- **`Qwen4-35B-A3B` (`256E-Unpruned-v2` + `Dec-7 Q40All` MTP)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost` (`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Benchmarks medidos y verificados en Raspberry Pi 5 (16 GB, `2.4 GHz`, `0` fallos de página, `throttled=0x0`)

#### 1. `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` podado) — Comparativa de pico y mejoras Turbo `v6.3`

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speed on Raspberry Pi 5" />
</p>

`v6.3` se apoya en `v5` (`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT, commit WY DeltaNet de 2 pasadas, mezcla fusionada sin RAM `HC=4`) con **kernels ARMv8.2 DOTPROD contiguos de bloques intercalados** en las 344 matrices densas `Q4_0`, **enrutamiento MoE Flat-6 ponderado por sensibilidad (`--moe-layer-k 6,6,6`)**, **`lm_head` perezoso en 3 etapas (`16K → 64K → 248K`)** y **sincronización completa de caché KV de prompts MTP en el servidor HTTP + giro activo del pool de hilos**:

| Configuración (`Qwen4-35B-A3B` en Pi 5 16 GB) | Poda | Prefill | Decodificación (`tok/s`) | Spec / Aceptación | RAM (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP (`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`)** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(Pico CLI · `+95%` vs `v4`)* · **`14.41 tok/s`** *(SSE en vivo)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(Desktop en vivo)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (`P3_JSON`, `K=8` completo)** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`+18.1%` vs `v4`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (media 4 prompts en inglés, `K=8` completo)** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`+20.2%` vs `v4` `7.78`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **Visión nativa `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, ViT 27L) | — | — | **`2.93 s`** *(frente a `4.64 s`, `1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B` (Bucle `22×2=44L`, `0%` podado) — `v4.1` Mobile-GSQ-Q4_0 + DFlash2 (`0-ULP` sin pérdida)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Measured Speed on Raspberry Pi 5" />
</p>

| Modelo / Modo (`Nanbeige4.3-3B` en Pi 5 16 GB) | Prefill de prompt | Decodificación (`tok/s`) | Verif. / ronda | RAM (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Código, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(en caliente, `acc=66.4%`, **`3.46×`** vs `v1 B=1`)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` arranque df2) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Prosa difícil, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(en caliente `acc=40.0%`, **`+66%`** vs `k=7` fijo)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (base `v4.1` `B=1`, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`+29.8%` vs `v1`)* | — | `2.46 GiB` (`0` majflt) |

---

## Opción B — Instalación de cliente y pasarela LAN en 1 comando (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Convierte cualquier Raspberry Pi en una **pasarela OpenAI LAN sin monitor + espacio de trabajo `tarkh-desktop`** impulsado por tu smartphone Tarkh por **USB-C** (recomendado si mantienes el Bluetooth desactivado en la Pi) o **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (se reconecta automáticamente al enchufar el teléfono; no requiere Bluetooth)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# O Bluetooth Classic SPP (solo en las Pi donde habilites BlueZ intencionadamente)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

Verifica la instalación al instante:

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Modo cable USB-C (menor latencia y cero sobrecarga inalámbrica)

Conecta tu teléfono Android a cualquier puerto USB de la Raspberry Pi (activa **USB Debugging** una vez en el teléfono y acepta el aviso RSA):

```bash
# Expón el cómputo del teléfono a toda tu LAN mediante el retransmisor TCP SSE integrado sin búfer:
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Inicia la interfaz Tarkh Desktop + pasarela OpenAI LAN:
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **Interfaz del espacio de trabajo**: `http://raspberrypi.local:4173/`
- **API de OpenAI**: `http://raspberrypi.local:8080/v1` (puente directo) o `http://raspberrypi.local:8081/v1` (pasarela)
- Compatible con **OpenCode, Claude Code, Cline, Home Assistant Extended OpenAI Conversation, curl** y cualquier SDK de OpenAI.

### Compilar binarios estáticos precompilados para Pi desde cualquier PC Linux

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

Solo requiere `rustup` (`rustc` + `rust-lld` integrado) — produce binarios musl estáticos para `x86_64` (`700 KB`), `aarch64` (`684 KB`) y `armv7` (`659 KB`) sin cadenas de compilación cruzada en C externas.
