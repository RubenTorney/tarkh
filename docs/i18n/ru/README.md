<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — приватный локальный ИИ-движок, мобильное приложение, десктоп и Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <b>Русский</b> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** — это полностью автономная приватная ИИ-экосистема на базе нашего движка инференса C++20 ARM64 без внешних зависимостей (`quanta_core/`, `2.2 MiB`), швейцарского монохромного Android-приложения (`quanta_app/`, компактный ARM64 APK `19.68 MB`), встроенного **USB-C Web UI** без установки, клиента **`tarkh-desktop` на чистом Rust (статический бинарный файл `700–747 KB`)** и **нативного ускорения на Raspberry Pi 5 (16 GB)** — с **четырьмя нативными архитектурами C++20**, отобранной **галереей мобильных моделей, превосходящей Unsloth Dynamic 2.0**, **фиксацией в невыгружаемой UMA-памяти Vulkan KGSL (`0.0 MiB` swap)**, **USB-C / Bluetooth Continuity**, **без облачных запросов и без API-ключей**:

1. **`Nanbeige4.3-3B` (НОВЫЙ нативный циклический движок 44L + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): `Mobile-GSQ-Q4_0` объёмом `2.46 GiB` без прунинга + предпакованный драфтер DFlash2 block-8 на `469 MiB` (запуск за `0.01 s`, без потерь `0-ULP`), достигающий **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** на Galaxy S24 Ultra и **`6.61 tok/s`** на Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (без прунинга `0%` `256E-Unpruned-v2` + нативное зрение + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): качество **`8.9 / 10`** в реальной работе на серийном **12 GB Galaxy S24 Ultra** (`6.06 GiB` фиксации Vulkan KGSL + `246 MiB` Dec-7 `SymQ2` MTP → **`10.91 tok/s`** Python / **`15.08 tok/s`** редактирование кода `2.21×`), **`15.20 tok/s` CLI / `14.41 tok/s` живой SSE нативно на Raspberry Pi 5 (16 GB)** (`+95%` к `v4`, `0` swap), а также нативный переключатель **Qwen4 Vision** (`quanta_core --mmproj`, `Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (без прунинга `0%` `160E-Hybrid8L-1KChat-v13PV`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` на 100 % зафиксированы в ОЗУ Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**), достигая **`24.13 tok/s`** на коротком контексте · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** через MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (резидентный в ОЗУ `Q4_0` KV-кэш на `128K`)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): компактная циклическая MoE-модель `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** при `0 MiB` сброса на диск) + опциональные 1-проходные самоспекулятивные LoRA-пакеты (`89.5%–92.6%` точного принятия).
5. **Галерея мобильных агентов Tarkh (10+ обученных моделей до 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): дистиллированные и QAT-обученные мобильные GGUF (`0.40–5.03 GB`) для семейств Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 и `Tarkh-Slides-0.8B` (офлайн PPTX), опережающие официальные Unsloth Dynamic 2.0 на **`+11.6` – `+35.6` баллов TPAI** при равном или меньшем размере.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## Что нового в `v1.3.0`

- **Нативный циклический 44L-движок `Nanbeige4.3-3B` (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Полный циклический Transformer 22×2 (`44` логических слоя) с ядрами NEON SDOT / `i8mm` `148× TileQ4_0_4r` + предпакованным спекулятивным декодированием DFlash2 block-8 `DF2P` (старт за `0.01 s`, без потерь `0-ULP`) — **`19.9 tok/s`** на Galaxy S24 Ultra (`3.67×` к `B=1`) и **`6.61 tok/s`** на Raspberry Pi 5 (`3.46×`).
- **Нативная поддержка Raspberry Pi 5 (16 GB) и турбо-движок `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` прунинга) достигает пиковых **`15.20 tok/s`** в CLI и **`14.41 tok/s`** в живом HTTP SSE (`0.32 s` TTFT, `77.5%–87.5%` принятия MTP, `0` swap) на серийной Pi 5 ARM Cortex-A76 (`2.4 GHz`) за счёт блочно-чередующихся ядер DOTPROD, MoE-маршрутизации Flat-6, 3-этапной ленивой `lm_head` и полной серверной синхронизации KV-кэша промптов MTP. Включает установщик в 1 команду [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) и готовые статические musl-бинарники `aarch64` (`684 KB`) и `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` на чистом Rust (`700 KB` статический Linux-бинарник, ноль внешних крейтов)**: 3-панельное настольное рабочее пространство в швейцарской монохромной эстетике и OpenAI-шлюз с **живой телеметрией `⚡ KV Cache %`**, отключённым по умолчанию Think-режимом, закреплением контекста `@file`, чистой изоляцией во временной папке и подключением в 1 клик к телефону (USB-C / Bluetooth), Raspberry Pi 5 или локальному `quanta_core`.
- **Обновлённый встроенный USB-C Web UI + встроенная галерея моделей**: Подключите телефон к любому ПК по USB-C и откройте `http://127.0.0.1:8080/` — без установки, с плавающими скруглёнными баннерами в швейцарском монохромном стиле, полным переключением светлой/тёмной темы и встроенной **галереей из 11 моделей** для просмотра и переключения прямо из браузера.
- **Упрощённый 2-режимный Tarkh Continuity (`[ Host | Client ]`)**: Связывайте два Android-устройства (например, Galaxy S24 Ultra → Galaxy Tab) по **Bluetooth Classic SPP / BLE** — минимальный расход заряда, без разряда от Wi-Fi точки доступа, работает даже в авиарежиме.
- **Нативное зрение Qwen4-35B (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Встроенная поддержка 27L ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf` прямо внутри `quanta_core` (`2.93 s` кодирование изображения на Pi 5) с переключателем Vision в 1 касание в окне ввода.
- **Фиксация в невыгружаемой UMA-памяти Vulkan KGSL (`--vk-lock`)**: Фиксирует `4.5–6.06 GiB` в памяти `HOST_CACHED` UMA-драйвера GPU на Android без root-прав (`VmSwap = 0.0 MiB`, пропускная способность выше на `+31.5%` – `+53.4%`, TTFT быстрее в `2.8×–4.5×`).
- **Сохранение многоходового контекста и результатов веб-поиска**: Сохраняет факты из веб-поиска, контрольные точки KV-префикса и остановленные ответы на протяжении последующих запросов без лишних повторных поисков.
- **Apple Silicon (macOS / iOS — *экспериментальная сборка · готова к тестированию*)**: Внутрипроцессный C-ABI (`QuantaCore.xcframework`) скомпилирован и проверен в CI `macos-15` для всех четырёх движков (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). См. [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Новые интерфейсы и записи в реальном времени `1.0×`

### 1. Нативный Raspberry Pi 5 (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` прунинга) на скорости `15.20 tok/s` CLI / `14.41 tok/s` Live SSE

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · Живой SSE в реальном времени 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> в живом потоке на скорости <code>14.41 tok/s</code> от сервера (<code>0.32 s</code> TTFT, <code>77.5%</code> принятия MTP, пик CLI <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Смотреть MP4 телеметрии 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Смотреть полный ролик релиза v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

### 2. USB-C Web UI без установки и встроенная галерея моделей (обслуживается прямо вашим телефоном)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>USB-C Web UI (Светлая тема)</b> — Браузерное рабочее пространство без установки по USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Смотреть живое MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Встроенная веб-галерея моделей</b> — Просматривайте и переключайте мобильные модели Tarkh прямо из браузера ПК (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Тёмная тема</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` на чистом Rust (`700 KB` статический бинарник, телеметрия `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Светлая тема)</b> — 3-панельное пространство + живая <code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Смотреть живое MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Чистый Rust std, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Документация Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. Новый интерфейс Android-приложения Tarkh (компактный ARM64 APK `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>Центр моделей с учётом ОЗУ</b> — Автоподбор под устройства 6–24 GB с живыми значками возможностей</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Общий доступ к вычислениям (USB-C и BT)</b> — OpenCode, Cline, Claude Code и Web UI в 1 касание</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark Chat UI" /><br/>
      <sub><b>Среда Obsidian Dark</b> — Офлайн-чат, переключатель Vision, экспорт PDF/PPTX и Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — бенчмарки качества и скорости

Встроен нативно в `quanta_core/nanbeige.hpp` (`22×2 = 44` циклических слоя, `TileQ4_0_4r` + драфтер DFlash2 block-8 `DF2P`, `0%` прунинга, `2.46 GiB`):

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

## Галерея мобильных агентов Tarkh против официального Unsloth Dynamic 2.0

Каждый компактный агент в [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) обучен с помощью пайплайна Tarkh для дистилляции с учётом квантования и model-soup и протестирован напрямую против официальных GGUF Unsloth Dynamic 2.0 (см. также [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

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

## Линейка моделей (на 100 % синхронизирована с Hugging Face)

### 1. `Nanbeige4.3-3B` (Циклическая 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Новинка `v1.3.0`)*

| Артефакт (на HF) | Размер | Прунинг | Качество по 5 бенчмаркам (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% без потерь `0-ULP`** | `0.01 s` старт · `acc 66–77%` | `0.01 s` старт · `520 ms` провер. |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + потоковый Flash PLE (`0 MiB` ОЗУ для таблицы n-грамм на 160M строк) + нативный Dec-7 MTP / DFlash2 / нативное зрение (`quanta_core/qwen4_vision.hpp`):

| Модель / Компаньон (на HF) | Диск / Активная ОЗУ | Прунинг | Качество (`В работе` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% прунинга)* | **`10.91`** Python · **`15.08`** Редакт. (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** Живой SSE (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Подходит для ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` ОЗУ) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Смартфоны 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` на RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% побитовая точность** | **`10.91`** Python · **`15.08`** Редакт. (`-218 MiB`) | Рекомендуемый мобильный MTP-драфтер |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% побитовая точность** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Нативное Vision / DF2 | Vision в 1 тап (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** кодирование ViT 256×256 на Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Модель / Компаньон (на HF) | Размер / Активная ОЗУ | Прунинг / `K` | Blind KLD | S24 Ultra Короткий / `16K` / `32K` (`0` swap) | Качество в работе | Целевое устройство |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Флагманы 12 GB — лидер для кода и `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Смартфоны 12 GB — пиковая скорость** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | 2-слойный префетчер экспертов | Без потерь | Опциональный потоковый префетчер |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Модель / Компаньон (на HF) | Размер | Прунинг / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` spill) | Целевое устройство |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` свободно)* | **Смартфоны 6–12 GB (Скорость `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` свободно)* | **Смартфоны 8–12 GB (Компактное качество)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` на RTX 3090 | *Только 16 GB+* | **Смартфоны 16 GB+, Pi 5, десктопные GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% без потерь** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Побитовый откат SWA KV | Опционально `--self-spec-lora` |

---

### 5. Отобранная галерея мобильных агентов до 5B — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Новинка `v1.3.0`)*

| Модель (в 1 касание в Tarkh Models Hub и веб-галерее USB-C) | Размер | Лучший результат против Unsloth Dynamic 2.0 | Класс ОЗУ |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` к Unsloth 0.6B — обходит Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · компактный гибридный агент | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` – `+26.2` к Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` к Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Архитектура Continuity и вычислений (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Полное руководство пользователя приложения**: [APP-GUIDE.md](./APP-GUIDE.md)
- **Вычислительный сервер (USB-C Web UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Нативный Qwen4 `15.20 tok/s` + Nanbeige `6.61 tok/s` + шлюз)**: [RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **Толстый клиент на чистом Rust (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Экспериментальная сборка · готова к тестам*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Установка и запуск за 60 секунд

1. **Android-приложение (компактный ARM64 APK `19.68 MB`)**: Скачайте `Tarkh-v1.3.1-arm64.apk` с [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (автовыбор Dual-ISA `i8mm` + переносимого ARM64).
2. **Добавьте модели (Галерея или папка без копирования)**: Откройте **Tarkh → Models**, чтобы скачать модели из галереи с учётом ОЗУ (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), либо поместите файлы `.gguf` напрямую в `/Android/media/dev.quanta.quanta_app/models/` и нажмите **Rescan**.
3. **Подключите ПК, планшет или Raspberry Pi 5**:
   - **USB-C Web UI (без установки)**: Подключите телефон по USB-C, выполните `adb forward tcp:8080 tcp:8080` и откройте `http://127.0.0.1:8080/` в любом десктопном браузере.
   - **Tarkh Desktop (`700 KB` статический Linux-бинарник)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (Телефон ↔ Планшет / ПК)**: Откройте **Tarkh Continuity (`Host | Client`)** или выполните `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` или запустите `quanta_core` нативно (`15.20 tok/s` CLI / `14.41 tok/s` живой SSE Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Сборка из исходников и проверочные тесты

```bash
# 1. Сборка Android-движков Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Запуск модульных тестов C++20 на хосте (35/35 ядер + циклический Nanbeige 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Проверка синтаксиса C-ABI Apple Silicon, Bluetooth-моста TKBT и самопроверки Tarkh Desktop на чистом Rust
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Запуск статического анализа Flutter (0 проблем), набора тестов (75/75 PASS) и сборки компактного ARM64 APK <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
