# Tarkh no Raspberry Pi (Pi 5 nativo de 16 GB + cliente Pi 4 / Pi 3 / Pi 2 / Zero 2 W)

Execute **`Qwen4-35B-A3B` (`256E-Unpruned` com `0%` de poda) a até `15.20 tok/s`** e **`Nanbeige4.3-3B Tarkh Boost` (em loop `44L` + DFlash2) a `6.61 tok/s`** nativamente em um **Raspberry Pi 5 de 16 GB** — OU transforme qualquer Raspberry Pi (até um Pi Zero 2 W de `512 MB`) em um **workspace de IA em LAN headless 24/7 e gateway OpenAI** alimentado pelo seu smartphone Tarkh via **USB-C** ou **Bluetooth Classic SPP**.

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · Captura SSE ao vivo 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + MTP nativo transmitindo a <code>14.41 tok/s</code> HTTP SSE ao vivo (<code>0.32 s</code> TTFT, <code>77.5%</code> aceitação MTP, pico CLI de <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Assistir MP4 de telemetria 1.0×</a></sub>
</p>

---

## Placas suportadas e binários estáticos pré-compilados (`v1.3.1`)

O `tarkh-desktop v1.3.1` é escrito em Rust `std` puro (zero crates externos) e compila para um **binário musl 100 % estático de `<700 KB` (`~6 MiB RSS`)** com telemetria **`⚡ KV Cache %`** ao vivo e zero dependência de versão da glibc:

| Raspberry Pi OS | Arquitetura | Binário pré-compilado | Tamanho |
|---|---|---|---:|
| **64 bits** (Pi 5, Pi 4, Pi 3, Zero 2 W) | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32 bits** (Pi 2, Pi 3, Pi 4, Zero 2 W) | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **Ponte (todos os Pis)** | Python 3 puro | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## Opção A — Inferência local nativa de `Qwen4-35B-A3B` e `Nanbeige4.3-3B` no Raspberry Pi 5 (16 GB)

Em um **Raspberry Pi 5 de 16 GB** (4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` @ `2.4 GHz`, governador `performance`), compile e execute o **`quanta_core`** nativamente no Pi junto com o `tarkh-desktop v1.3.1` — **sem necessidade de smartphone nem Bluetooth**:

```bash
# 1. Compilar quanta_core nativo ARMv8.2+DOTPROD (motor v6.3) no Pi 5
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. Campeão de velocidade máxima: Qwen4-35B-A3B-256E sem poda (0%) + MTP nativo (pico CLI 15.20 tok/s · v6.3)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. Ou Tier-1 0-ULP sem perdas Qwen4-35B-A3B-256E (K=8 completo, até 11.69 tok/s)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. Ou iniciar Nanbeige4.3-3B Tarkh Boost (Loop 44L, 0% podado, 2.46 GiB) + DFlash2 (6.61 tok/s, 0-ULP)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Iniciar interface Tarkh Desktop v1.3.0 + gateway OpenAI LAN (binário musl estático de 684 KB)
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Baixe os modelos do Pi 5 diretamente do Hugging Face:
- **`Qwen4-35B-A3B` (`256E-Unpruned-v2` + `Dec-7 Q40All` MTP)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost` (`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Benchmarks medidos e verificados no Raspberry Pi 5 (16 GB, `2.4 GHz`, `0` falhas de página, `throttled=0x0`)

#### 1. `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` podado) — Comparativo de pico e ganhos do `v6.3` Turbo

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speed on Raspberry Pi 5" />
</p>

O `v6.3` avança sobre o `v5` (`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT, commit WY DeltaNet em 2 passagens, mistura fundida sem RAM `HC=4`) com **kernels ARMv8.2 DOTPROD contíguos intercalados em blocos** em todas as 344 matrizes densas `Q4_0`, **roteamento MoE Flat-6 ponderado por sensibilidade (`--moe-layer-k 6,6,6`)**, **`lm_head` preguiçoso em 3 estágios (`16K → 64K → 248K`)** e **sincronização completa de cache KV de prompts MTP no servidor HTTP + spin ativo do pool de threads**:

| Configuração (`Qwen4-35B-A3B` no Pi 5 16 GB) | Poda | Prefill | Decodificação (`tok/s`) | Spec / Aceitação | RAM (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP (`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`)** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(Pico CLI · `+95%` vs `v4`)* · **`14.41 tok/s`** *(SSE ao vivo)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(Desktop ao vivo)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (`P3_JSON`, `K=8` completo)** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`+18.1%` vs `v4`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (média de 4 prompts em inglês, `K=8` completo)** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`+20.2%` vs `v4` `7.78`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **Visão nativa `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, ViT 27L) | — | — | **`2.93 s`** *(reduzido de `4.64 s`, `1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B` (Loop `22×2=44L`, `0%` podado) — `v4.1` Mobile-GSQ-Q4_0 + DFlash2 (`0-ULP` sem perdas)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Measured Speed on Raspberry Pi 5" />
</p>

| Modelo / Modo (`Nanbeige4.3-3B` no Pi 5 16 GB) | Prefill de prompt | Decodificação (`tok/s`) | Verif. / rodada | RAM (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Código, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(aquecido, `acc=66.4%`, **`3.46×`** vs `v1 B=1`)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` boot df2) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Prosa difícil, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(aquecido `acc=40.0%`, **`+66%`** vs `k=7` fixo)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (`v4.1` baseline `B=1`, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`+29.8%` vs `v1`)* | — | `2.46 GiB` (`0` majflt) |

---

## Opção B — Instalação de cliente e gateway LAN em 1 comando (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Transforme qualquer Raspberry Pi em um **gateway OpenAI LAN headless + workspace `tarkh-desktop`** alimentado pelo seu smartphone Tarkh via **USB-C** (recomendado quando mantiver o Bluetooth desativado no Pi) ou **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (reconecta automaticamente sempre que o telefone é conectado; não requer Bluetooth)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Ou Bluetooth Classic SPP (apenas em Pis onde você ativar o BlueZ intencionalmente)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

Verifique a instalação imediatamente:

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Modo cabo USB-C (menor latência e zero sobrecarga sem fio)

Conecte seu telefone Android a qualquer porta USB do Raspberry Pi (ative **USB Debugging** uma vez no telefone e aceite a solicitação RSA):

```bash
# Expor a computação do telefone para toda a sua LAN via relay TCP SSE integrado sem buffering:
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Iniciar a interface Tarkh Desktop + gateway OpenAI LAN:
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **Interface do workspace**: `http://raspberrypi.local:4173/`
- **API OpenAI**: `http://raspberrypi.local:8080/v1` (ponte direta) ou `http://raspberrypi.local:8081/v1` (gateway)
- Compatível com **OpenCode, Claude Code, Cline, Home Assistant Extended OpenAI Conversation, curl** e qualquer SDK OpenAI.

### Compilando binários estáticos pré-compilados para Pi a partir de qualquer PC Linux

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

Requer apenas `rustup` (`rustc` + `rust-lld` integrado) — gera binários musl estáticos para `x86_64` (`700 KB`), `aarch64` (`684 KB`) e `armv7` (`659 KB`) sem toolchains cruzados em C externos.
