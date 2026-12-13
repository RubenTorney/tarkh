# Tarkh на Raspberry Pi (нативный Pi 5 16 GB + клиент Pi 4 / Pi 3 / Pi 2 / Zero 2 W)

Запускайте **`Qwen4-35B-A3B` (`256E-Unpruned`, `0%` прунинга) на скорости до `15.20 tok/s`** и **`Nanbeige4.3-3B Tarkh Boost` (цикл `44L` + DFlash2) на `6.61 tok/s`** нативно на **Raspberry Pi 5 (16 GB)** — ИЛИ превратите любую плату Raspberry Pi (вплоть до Pi Zero 2 W с `512 MB`) в **безэкранное ИИ-пространство в локальной сети 24/7 и OpenAI-шлюз**, работающие от вашего смартфона Tarkh по **USB-C** или **Bluetooth Classic SPP**.

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · Запись живого SSE 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + нативный MTP в потоке <code>14.41 tok/s</code> живого HTTP SSE (<code>0.32 s</code> TTFT, <code>77.5%</code> принятия MTP, пик CLI <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Смотреть MP4 телеметрии 1.0×</a></sub>
</p>

---

## Поддерживаемые платы и готовые статические бинарники (`v1.3.1`)

`tarkh-desktop v1.3.1` написан на чистом Rust `std` (ноль внешних крейтов) и компилируется в **100 % статический musl-бинарник размером `<700 KB` (`~6 MiB RSS`)** с живой телеметрией **`⚡ KV Cache %`** и без привязки к версии glibc:

| Raspberry Pi OS | Архитектура | Готовый бинарник | Размер |
|---|---|---|---:|
| **64-бит** (Pi 5, Pi 4, Pi 3, Zero 2 W) | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32-бит** (Pi 2, Pi 3, Pi 4, Zero 2 W) | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **Мост (все платы Pi)** | Чистый Python 3 | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## Вариант A — Нативный локальный инференс `Qwen4-35B-A3B` и `Nanbeige4.3-3B` на Raspberry Pi 5 (16 GB)

На **16 GB Raspberry Pi 5** (4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` на `2.4 GHz`, регулятор `performance`) скомпилируйте и запустите **`quanta_core`** нативно на Pi вместе с `tarkh-desktop v1.3.1` — **без смартфона и без Bluetooth**:

```bash
# 1. Скомпилировать нативный ARMv8.2+DOTPROD quanta_core (движок v6.3) на Pi 5
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. Чемпион пиковой скорости: Qwen4-35B-A3B-256E без прунинга (0%) + нативный MTP (пик CLI 15.20 tok/s · v6.3)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. Или Tier-1 0-ULP без потерь Qwen4-35B-A3B-256E (полный K=8, до 11.69 tok/s)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. Или запустить Nanbeige4.3-3B Tarkh Boost (Цикл 44L, 0% прунинга, 2.46 GiB) + DFlash2 (6.61 tok/s, 0-ULP)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Запустить интерфейс Tarkh Desktop v1.3.0 + OpenAI-шлюз для LAN (статический musl-бинарник 684 KB)
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Скачайте модели для Pi 5 напрямую с Hugging Face:
- **`Qwen4-35B-A3B` (`256E-Unpruned-v2` + `Dec-7 Q40All` MTP)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost` (`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Подтверждённые замеры производительности на Raspberry Pi 5 (16 GB, `2.4 GHz`, `0` ошибок страниц, `throttled=0x0`)

#### 1. `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` прунинга) — пиковые показатели и ускорение Turbo `v6.3`

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speed on Raspberry Pi 5" />
</p>

`v6.3` развивает `v5` (`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT, 2-проходный WY-коммит DeltaNet, объединённое микширование `HC=4` без доп. ОЗУ) за счёт **смежных блочно-чередующихся ядер ARMv8.2 DOTPROD** для всех 344 плотных матриц `Q4_0`, **чувствительно-взвешенной MoE-маршрутизации Flat-6 (`--moe-layer-k 6,6,6`)**, **3-этапной ленивой `lm_head` (`16K → 64K → 248K`)** и **полной серверной синхронизации KV-кэша промптов MTP + активного спиннинга пула потоков**:

| Конфигурация (`Qwen4-35B-A3B` на Pi 5 16 GB) | Прунинг | Предзаполнение | Декодирование (`tok/s`) | Spec / Принятие | ОЗУ (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP (`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`)** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(Пик CLI · `+95%` к `v4`)* · **`14.41 tok/s`** *(Живой SSE)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(Живой Desktop)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (`P3_JSON`, полный `K=8`)** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`+18.1%` к `v4`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (среднее по 4 англ. промптам, полный `K=8`)** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`+20.2%` к `v4` `7.78`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **Нативное зрение `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, 27L ViT) | — | — | **`2.93 s`** *(снижено с `4.64 s`, `1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B` (Цикл `22×2=44L`, `0%` прунинга) — `v4.1` Mobile-GSQ-Q4_0 + DFlash2 (`0-ULP` без потерь)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Measured Speed on Raspberry Pi 5" />
</p>

| Модель / Режим (`Nanbeige4.3-3B` на Pi 5 16 GB) | Предзаполнение промпта | Декодирование (`tok/s`) | Проверка / раунд | ОЗУ (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Код, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(прогретая, `acc=66.4%`, **`3.46×`** к `v1 B=1`)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` старт df2) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Сложная проза, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(прогретая `acc=40.0%`, **`+66%`** к фикс. `k=7`)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (база `v4.1` `B=1`, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`+29.8%` к `v1`)* | — | `2.46 GiB` (`0` majflt) |

---

## Вариант B — Установка клиента и LAN-шлюза в 1 команду (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Превратите любой Raspberry Pi в **безэкранный LAN OpenAI-шлюз + рабочую среду `tarkh-desktop`**, работающую от вашего смартфона Tarkh по **USB-C** (рекомендуется, если вы держите Bluetooth на Pi отключённым) или **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (автоматически переподключается при подключении телефона; Bluetooth не требуется)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Или Bluetooth Classic SPP (только на платах Pi, где вы намеренно включаете BlueZ)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

Проверьте установку сразу же:

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Режим USB-C кабеля (минимальная задержка и отсутствие беспроводных накладных расходов)

Подключите Android-смартфон к любому USB-порту Raspberry Pi (один раз включите **USB Debugging** на телефоне и примите RSA-запрос):

```bash
# Сделать вычисления телефона доступными во всей вашей LAN через встроенный небуферизованный SSE TCP-ретранслятор:
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Запустить интерфейс Tarkh Desktop + LAN OpenAI-шлюз:
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **Интерфейс рабочего пространства**: `http://raspberrypi.local:4173/`
- **OpenAI API**: `http://raspberrypi.local:8080/v1` (прямой мост) или `http://raspberrypi.local:8081/v1` (шлюз)
- Совместимо с **OpenCode, Claude Code, Cline, Home Assistant Extended OpenAI Conversation, curl** и любым OpenAI SDK.

### Сборка готовых статических бинарников для Pi с любого Linux-ПК

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

Требуется только `rustup` (`rustc` + встроенный `rust-lld`) — создаёт статические musl-бинарники для `x86_64` (`700 KB`), `aarch64` (`684 KB`) и `armv7` (`659 KB`) без внешних кросс-компиляторов C.
