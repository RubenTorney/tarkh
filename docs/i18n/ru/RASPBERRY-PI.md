# Tarkh v2.4.3 на Raspberry Pi 5 (нативно `8 GB` и `16 GB` + шлюз на Pi 4 / 3 / Zero 2 W)

Запускайте **Tarkh v2.0** в нативном формате `.tarkh` (`TARKH001`, `0%` прунинга экспертов, полный точный словарь, **автоматический `TARKH-MFlashKV-Edge v2` без флагов**) локально на **Raspberry Pi 5 (`8 GB` или `16 GB`, 4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`)** — где **Qwen4-35B-A3B (256E без прунинга)** выдаёт **`7.96 t/s` JSON на контексте `128K` всего при `70.6 MiB` KV RAM (`0` swap)** вместе с **`pp 21.6 t/s` и `10.58 t/s` в живой сводке Tarkh Desktop**, а **MiniCPM5-15B-A2.5B** держит **`17.84 tok/s`** стабильно (`9.32 t/s` ровно в Desktop) — ИЛИ превратите любой старый Raspberry Pi (вплоть до Pi Zero 2 W с `512 MB`) в **круглосуточный headless LAN ИИ-шлюз OpenAI** (с **удалённым контекстом `256K`** и **чистым завершением Desktop**), питаемый от вашего смартфона Tarkh по **USB-C** или **Bluetooth**.

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 — Мультиконтекстные бенчмарки скорости на Raspberry Pi 5 и Galaxy S24 Ultra" />
</p>

---

## Обновление Tarkh v2.4.3 и TarkhOS v0.2 (Raspberry Pi 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: На [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos): `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` к v0.1, `Throt=0x0`)**. Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**.
- **`MiniCPM5-15B-S` (`3.66 GiB`) и `Inkling-2-Mini-S` (`5.79 GiB`)**: На TarkhOS v0.2: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**.

---

## 1. Совместимость Raspberry Pi 5 `8 GB` vs `16 GB`

Tarkh v2.0 автоматически подстраивается под реальный `MemAvailable` вашей платы за счёт **Quanta Hot-Expert RAM Pool** и **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + выровненный по `4 KiB` несвязанный сброс + **Lazy Geometric KV**, побитовая точность `0-ULP`) — **без единого CLI-флага**:

| Плата | Рекомендуемые чемпионы `.tarkh` Tarkh v2.0 | Поведение памяти | Ключевые результаты |
|---|---|---|---|
| **Raspberry Pi 5 (`8 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) · **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) | **100% резидентно в RAM** (`0` swap) для MiniCPM5 и Nanbeige; автоматические **Quanta Hot-Expert RAM Pool** + **`TARKH-MFlashKV-Edge v2`** (`-84%` – `-90.3%` KV RAM) безопасно запускают `Inkling-2-Mini` (`6.63 GiB`) и `Qwen4-35B` (`8.79 GiB`) без OOM-троттлинга | **`12.04–17.84 t/s`** (`MiniCPM5`) · **`9.32 t/s`** ровно в Desktop · **`16/16`** Вызов инструментов (`Nanbeige`) |
| **Raspberry Pi 5 (`16 GB`)** | **Все 4 замороженных чемпиона**: **`Qwen4-35B-A3B`** (`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`), **`Inkling-2-Mini`** (`6.63 GiB`), **`MiniCPM5-15B`** (`4.04 GiB`), **`Nanbeige4.3-3B`** (`1.65 GiB`) | **100% резидентно в RAM** (`0` swap, Quanta Pool автоматически обходится) + автоматический **`TARKH-MFlashKV-Edge v2`** + кэш префиксов `.kvcache` на NVMe/SD (**восстановление за `34.9 ms`**, в `49.2×` быстрее TTFT) | **`Qwen4-35B`**: **`7.96 t/s` JSON @ `128K` (`kv 70.6 MiB`, `0` swap)** · `pp 21.6 t/s`, **`10.58 t/s`** живая сводка · `pp 20.9` ровно до `128K` · Prompt-Lookup **`19.93 t/s`** (`+87.5%`) |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | Headless **`tarkh-desktop v2.0`** + клиент `tarkh-bridge`, подключённый к смартфону Tarkh по USB-C / Bluetooth | `< 6 MiB` RSS (статический musl Rust-бинарник `1.7 MiB`) · чистое завершение Desktop | Полный Web UI + удалённый контекст `256K` + LAN OpenAI-шлюз (`:4173` / `:8081`) на базе вашего телефона |

---

## 2. Проверенные бенчмарки Raspberry Pi 5 (`Tarkh v2.0`, `Cortex-A76 2.4 GHz`, `4T DOTPROD`)

### A. Реальный стриминг Tarkh Desktop и `MFlashKV-Edge v2` (`128K`)

| Модель (`.tarkh`, `0%` прунинг) | Подтверждённая живая скорость и `MFlashKV-Edge v2` | Примечания |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) | **`128K` `MFlashKV-Edge v2`: `7.96 t/s` JSON (`kv 70.6 MiB`, `0` swap)** · Живой Desktop **`pp 21.6 t/s`** / **`10.58 t/s`** сводка | 256E без прунинга · паритет `0-ULP` · Vault-7 в `95.6×` меньше `pread` · Lazy Vision `0 ms`/`0 MiB` старт |
| **`Qwen4-35B-A3B-Tarkh-v2`** (`K=6 + EMNLP 2026 Eq. 4`) | **`24.00 t/s`** Q1 `pp` (`+48%`) · **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** чистый декод `B=1` | Подтверждено **`GSM8K-50 = 94.0%`** и **`26/26 (100% TC16 + Math10)`** против `25/26` наивного |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | **`9.32 t/s` стабильно** | Плавный живой стриминг в Tarkh Desktop (помещается на Pi 5 как **8 GB**, так и **16 GB**!) |

### B. Прозрачный протокол бенчмарков v2.0 (`temp=0.0`, полный точный словарь, Игла `3/3`)

| Чемпион (`.tarkh`, `0%` прунинг) | Базовый `B=1` Decode / Prefill | Lossless спекуляция Пик / Стабильно | Мультиконтекст (Игла `3/3`) | Отчёт |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** стабильно (`EAGLE-3 Tree-5`, `0 majflt`) | **`4K` ток** @ **`17.84 t/s`** (`pp 31.9`, `3/3` PASS) | — |
| **`Qwen4-35B-A3B`** (`8.79 GiB*`) | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** Код / **`9.17 t/s`** JSON (`DF2` / `E3`) | **`128K` ток** @ **`7.96 t/s` JSON** (`kv 70.6 MiB`, `0` swap; `4.87 t/s` до MFlashKV; **`pp 20.9` 100% ровно**) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`** (`6.63 GiB`) | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`** (`acc 72%`, `0 majflt`) | `216` ток @ `5.76 t/s` (`3/3` PASS) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB`) | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON (`0 majflt`) | **`2,468` ток** @ `2.46 t/s` (`3/3` PASS) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **Lossless Prompt-Lookup (редактирование и рефакторинг кода)**: **`10.63 → 19.93 tok/s` (`+87.5%`, `100%` побитово точно)** на Raspberry Pi 5!
- **Постоянное восстановление префикса `.kvcache` (`TKVC0001`)**: Восстанавливает многоходовый контекст с NVMe/SD за **`34.9 ms`** (в **`49.2×`** быстрее TTFT), с проверенной `0-ULP`-совместимостью с `TARKH-MFlashKV-Edge v2`.
- **Нативное Ленивое зрение Qwen4 (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB`, 27L ViT)**: **`0 ms` / `0 MiB` на запуске и в простое** до отправки первого изображения (`2.93 s` кодирование `256×256` на Pi 5).

---

## 3. Вариант A — Нативный локальный инференс на Raspberry Pi 5 (`8 GB` и `16 GB`)

### Шаг 1 — Соберите `quanta_core` нативно (`Cortex-A76 DOTPROD`)
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*(Совет: переключите governor CPU в `performance` командой `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` и используйте официальный кулер Raspberry Pi Active Cooler.)*

### Шаг 2 — Скачайте чемпионы Tarkh v2.0 `.tarkh` с Hugging Face
- **Qwen4-35B-A3B** (`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + опционально `586 MiB` `mmproj`): [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B** (`4.04 GiB` + `29 MiB` `EAGLE-3`, оптимально для Pi 5 **8 GB и 16 GB**): [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini** (`6.63 GiB` + `210 MiB` `DFLASH-2`): [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B** (`1.65 GiB` + `264 MiB` `DFLASH-2`, `16/16` Вызов инструментов): [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### Шаг 3 — Запустите `quanta_core --serve` + `tarkh-desktop v2.0`
*(`TARKH-MFlashKV-Edge v2` и Quanta Hot-Expert RAM Pool активируются **100% автоматически** — флаги сброса KV не нужны! Интерактивный **Tarkh CLI** — **Будет объявлен (TBA)** в будущей версии; в v2.0 используйте `quanta_core --serve` вместе с `tarkh-desktop` или любым OpenAI-клиентом.)*
```bash
# Пример 1: MiniCPM5-15B-A2.5B (полностью помещается в RAM на Pi 5 8 GB и 16 GB)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Пример 2: Qwen4-35B-A3B (Pi 5 16 GB полностью в RAM, или Pi 5 8 GB через авто Quanta Pool + MFlashKV-Edge v2)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Запуск Tarkh Desktop v2.0 (UI на чистом Rust 1.7 MiB + Бандлы в 1 клик + Веб-поиск V2 + LAN OpenAI-шлюз):
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-ru-live.png" width="90%" alt="Tarkh Desktop v2.0 на Raspberry Pi 5 (Русский)" />
</p>

- **Веб-интерфейс**: `http://raspberrypi.local:4173/` (защищён автогенерируемым `--server-token` при прослушивании LAN)
- **OpenAI-шлюз**: `http://raspberrypi.local:8081/v1` — совместим с **OpenCode, Claude Code, Cline / Roo, Home Assistant** и любым OpenAI SDK.

---

## 4. Вариант B — Headless-клиент и LAN-шлюз одной командой (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Превратите любой Raspberry Pi в **круглосуточный LAN ИИ-шлюз и рабочую среду `tarkh-desktop`**, работающую от вашего смартфона Tarkh по **USB-C** (рекомендуется) или **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (автопереподключение при подключении телефона; Bluetooth не требуется)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Или Bluetooth Classic SPP (при включённом BlueZ)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# Проверка установки
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Кросс-сборка статических бинарников для Raspberry Pi на любом Linux-ПК
```bash
./bin/build-desktop-release.sh dist/desktop-v2.0
```
Требуется только `rustup` (`rustc` + встроенный `rust-lld`) — собирает статические musl-бинарники на чистом Rust (`~1.7 MiB`, ноль крейтов) для `x86_64`, `aarch64` (Pi 5/4/3 64-bit) и `armv7` (Pi 2/3/Zero 2 W 32-bit).

---

## 5. Поделитесь бенчмарком вашего Raspberry Pi

Помогите откалибровать автопрофили Tarkh v2.0 для различных систем охлаждения, NVMe HAT и плат на 8 GB / 16 GB:
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
Отправьте выведенный анонимизированный JSON через [Отчёт аппаратного бенчмарка](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).
