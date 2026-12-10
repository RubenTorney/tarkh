# Руководство по мобильному приложению Tarkh — установка, настройка и ежедневное использование (`v1.3.0`)

**Tarkh** — это на 100 % приватное, изначально офлайновое Android-приложение рабочего пространства (`quanta_app/`, **компактный ARM64 APK `19.94 MB`**) на базе нашего движка инференса C++20 ARM64 без внешних зависимостей (`quanta_core`, `2.2 MB`). Оно запускает **четыре нативные архитектуры C++20** — **`Nanbeige4.3-3B` (Циклическая 44L)**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`** и **`Inkling-2-Mini`** — а также отобранную **галерею мобильных агентов Tarkh** полностью на устройстве: без облачных аккаунтов, без телеметрии и без API-ключей.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Mobile Models Hub" /><br/>
      <sub><b>Центр моделей с учётом ОЗУ</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Общий доступ к вычислениям (USB-C и BT)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 Obsidian Dark Chat" /><br/>
      <sub><b>Среда Obsidian Dark</b></sub>
    </td>
  </tr>
</table>

---

## 1. Системные требования и аппаратная диспетчеризация

| Уровень | Рекомендуемая ОЗУ | Лучшие модели `v1.3.0` | Измеренная скорость (Galaxy S24 Ultra, `--vk-lock`) |
|---|---:|---|---:|
| **Смартфоны 4–6 GB** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`), **`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX), **`LFM2.5-1.2B`** (`0.70 GB`), **`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **Смартфоны 8 GB** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`, **`Ministral-3-3B`** (`94.0 TPAI`), **`Qwen3-4B Apex`** (`95.5 TPAI`), **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`), **`28.5 tok/s`** (`Inkling`) |
| **Флагманы 12 GB** *(S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% прунинга), **`Qwen4-35B 96E`** (`4.54 GiB` зафиксировано), или **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% прунинга, `6.06 GiB` зафиксировано в Vulkan!) | **`24.1–29.5 tok/s`** (`MiniCPM5`), **`15.9–20.9 tok/s`** (`Qwen4-96E`), **`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **Смартфоны 16 GB+ / Планшеты / Pi 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% прунинга) | **`15.20 tok/s`** CLI (`14.41` вживую) на Pi 5 · `15–30+ tok/s` на мобильных |

- **Фиксация в невыгружаемой UMA-памяти Vulkan KGSL (`--vk-lock`)**: Выделяет горячую область модели (`4.5–6.1 GiB`) в памяти GPU-драйвера `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` на Android без root — снижая `RssAnon` примерно на 95 %, удерживая **`VmSwap = 0.0 MiB`** и повышая скорость в многоходовых диалогах на **`+31.5%` – `+53.4%`** при ускорении TTFT в **`2.8×–4.5×`**.
- **Автоматическая диспетчеризация Dual-ISA**: Включает сразу два бинарника — `libquanta_core.so` (переносимый ARMv8.2-A `dotprod+fp16`) и `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) — и автоматически выбирает самый быстрый безопасный вариант.
- **Ускорение ADPF PowerHAL**: Регистрирует рабочие потоки производительных ядер в Android `ADynamicPerformanceHintManager` (`target=10 ms`) для удержания максимальных тактовых частот.

---

## 2. Пошаговая установка (60 секунд)

### Шаг 1 — Установите Android APK
1. Скачайте **`Tarkh-v1.3.0-arm64.apk`** (`19.94 MB`) из [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (или установите через `adb install -r Tarkh-v1.3.0-arm64.apk`).
2. При запросе разрешите установку из неизвестных источников (**Install unknown apps**) и откройте **Tarkh**.

### Шаг 2 — Выберите модели из галереи с учётом ОЗУ (или папки без копирования)
Откройте **Models → Gallery**, чтобы просмотреть проверенные модели, автоматически отфильтрованные под реальный объём ОЗУ вашего смартфона:
- **Лучшая универсальная компактная модель (0% прунинга, смартфоны 8 GB+)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf` (`2.46 GiB`, `80.42%` macro, `100%` Tool-Call) + опционально `nanbeige43-dflash2-q4.pack` (`469 MiB`, **`19.9 tok/s`** на S24 Ultra).
- **Сверхбыстрые агенты до 5B (смартфоны 4–12 GB)**: [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid` (`62 tok/s`), `Tarkh-Slides-0.8B` (офлайн PowerPoint), `Ministral-3-3B`, `Qwen3-4B Apex` (`95.5 TPAI`), `Phi-4-mini`, `Llama-3.2`, `Gemma-3`, `Granite-4.0-Micro`.
- **Флагманская мультимодальная MoE 35B (смартфоны 12 GB+)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2` (`0%` прунинга, `8.9/10`) + `246 MiB` Dec-7 `SymQ2` MTP + опционально `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`, нативное Vision `Fixes #6`).
- **Флагман 15B для кода и длинного контекста 32K (смартфоны 12 GB)**: [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV` (`5.74 GiB`, `0` swap, `24.13 tok/s`).
- **Компактный контекст `128K` (смартфоны 6–12 GB)**: [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo` (`3.17 GiB`, `19.3 tok/s @ 128K`).

**Папка прямого размещения без копирования (рекомендуется для GGUF `5–16 GiB`)**: Скопируйте файлы `.gguf` / `.pack` / `mmproj-*.gguf` напрямую в каталог:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Затем нажмите **Rescan** в **Models → Installed**. Никаких разрешений на доступ к хранилищу и никакого дублирования файлов!

### Шаг 3 — Автокалибровка (однократно)
Откройте **Models → Engine** и нажмите **Auto-Calibrate**, чтобы Tarkh измерил реальную топологию ядер, пропускную способность LPDDR и доступный запас памяти для фиксации Vulkan UMA.

---

## 3. Основные функции и как ими пользоваться

### Выделенный режим и очистка ОЗУ в 1 касание
В разделе **Models → Engine → Phone memory**:
- **Живой индикатор RAM / ZRAM и значок Vulkan Lock**: Подтверждает, что веса модели закреплены в невыгружаемой памяти KGSL (`VmSwap = 0`).
- **Кнопка `Purge background RAM` в 1 касание**: Освобождает `1.0–2.5 GiB` кэшированной фоновой памяти перед загрузкой `Qwen4-256E` или `MiniCPM5-Hybrid8L`.
- **Быстрый переключатель `Airplane mode` в 1 касание**: Отключает фоновые радиомодули и службы синхронизации для максимального длительного теплового и оперативного запаса.

### Нативное зрение Qwen4 в 1 касание (`mmproj`, `Fixes #6`)
- Поместите `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`) рядом с вашим GGUF-файлом `Qwen4-35B-A3B` в `/Android/media/dev.quanta.quanta_app/models/` (или импортируйте его).
- На панели инструментов поля ввода появится **пиктограмма глаза Vision** — оставляйте Vision выключенным (**OFF**) при текстовой работе с кодом, чтобы сэкономить ~600 MiB ОЗУ, или включайте (**ON**), чтобы анализировать фотографии, документы, графики и скриншоты на 100 % офлайн внутри `quanta_core`!

### Упрощённый 2-режимный Tarkh Continuity (`[ Host | Client ]`)
Нажмите на значок **Continuity (`⇄`)** на верхней панели:
- **`Host`**: Предоставьте доступ к локальному вычислительному движку вашего телефона по **Bluetooth / BLE** (низкий расход заряда, без нагрузки от Wi-Fi точки доступа) или **USB-C** для ПК. Нажмите **Stop sharing** в любой момент, чтобы корректно отключиться.
- **`Client`**: Подключите второе Android-устройство (например, Galaxy Tab) к вашему телефону по Bluetooth — общайтесь на большом экране планшета, используя мощность телефона в кармане, и нажмите **Use local** в любой момент для возврата к локальному выполнению.

### Сохранение многоходового контекста, полнотекстовый поиск и офлайн-экспорт
- **Сохранённый многоходовый контекст и память веб-поиска**: Найденные в вебе факты, контрольные точки KV-префикса и остановленные ходы сохраняются в контексте диалога при последующих запросах без лишних повторных поисков.
- **Obsidian Dark / Apple Frost Light**, **полнотекстовый поиск по истории**, **удаление смахиванием / мультивыбором**, **сворачиваемые карточки `<think>`**, **прикрепление PDF / `.docx` / `.pptx` / CSV / кода** и **офлайн-экспорт в A4 PDF, 16:9 PPTX, Markdown или исходный код**.
- **Опциональный веб-поиск без API-ключей**: Включайте **Web** в поле ввода, когда нужны свежие факты; оставляйте его **OFF** для 100% приватности в авиарежиме.

### Общий доступ к вычислительному серверу (USB-C Web UI · Bluetooth · `tarkh-desktop`)
Откройте **Models → Share**, чтобы раздать:
- **USB-C Web UI без установки + галерею моделей** (`http://127.0.0.1:8080/` после `adb forward tcp:8080 tcp:8080`).
- **Толстый клиент `tarkh-desktop` на чистом Rust** (`637 KB`, телеметрия `⚡ KV Cache %`).
- **Bluetooth RFCOMM-мост** (`python3 bin/tarkh-bridge.py --bt auto --port 8080`) для ноутбуков и Raspberry Pi.
- **Готовые пресеты в 1 касание** для **OpenCode**, **Claude Code**, **Cline / Roo** и **`curl`**.
- Подробнее см. [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) и [RASPBERRY-PI.md](./RASPBERRY-PI.md).

---

## 4. Устранение неполадок и полезные советы

- **Максимум свободной ОЗУ для `Qwen4-256E-Unpruned` (`15.42 GiB`) на смартфоне с 12 GB**: Нажмите **Purge background RAM** (и при желании **Airplane mode**). Tarkh фиксирует до `6.06 GiB` в памяти Vulkan KGSL, плавно подгружая холодные эксперты с UFS 4.0 при `0.0 MiB` swap.
- **Мгновенный холодный старт за `0.06 s` на `Qwen4`**: Один раз предварительно переупакуйте плотные тензоры `Q4_0` командой `./quanta_core --repack-q4-inplace <model.gguf>` (обратимо через `--unpack-q4-inplace`).
- **Примечание о генерации изображений и Browser-Use**: Оба экспериментальных модуля намеренно оставлены отключёнными в интерфейсе `v1.3.0`, пока их мобильные движки проходят дальнейшую оптимизацию.
