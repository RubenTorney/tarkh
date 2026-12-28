<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Монохромная иконка Tarkh" />
</p>

<h1 align="center">Tarkh v2.4.3: Нативный локальный ИИ-движок для смартфонов, ПК и Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <a href="../es/README.md">Español</a> ·
  <a href="../pt/README.md">Português</a> ·
  <strong>Русский</strong> ·
  <a href="../de/README.md">Deutsch</a> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Скачать Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Бета"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-%D0%91%D1%83%D0%B4%D0%B5%D1%82%20%D0%BE%D0%B1%D1%8A%D1%8F%D0%B2%D0%BB%D0%B5%D0%BD%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — Будет объявлен (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-%D0%9F%D1%80%D0%BE%D0%B7%D1%80%D0%B0%D1%87%D0%BD%D1%8B%D0%B9%20%D0%BF%D1%80%D0%BE%D1%82%D0%BE%D0%BA%D0%BE%D0%BB%20v2.0-2D6A4F?style=for-the-badge" alt="Прозрачный протокол бенчмарков v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20%D0%A1%D0%BA%D0%B0%D1%87%D0%B8%D0%B2%D0%B0%D0%BD%D0%B8%D0%B9-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Скачиваний"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Перенесите локальный ИИ передового уровня в смартфон в вашем кармане и на компьютер на вашем столе — без дискретного GPU, без облака и без DGX B200."***

**Tarkh v2.0** — это открытый нативный C++20-движок локального ИИ-инференса без внешних зависимостей (`quanta_core`) и мультиплатформенная экосистема на базе автономного аппаратно-упакованного формата весов **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — запускающая **35B MoE, 26.1B циклические модели рассуждений, 15B MoE и 4.17B плотные модели с 0% прунинга экспертов** полностью офлайн на **Android**, **iPhone (iOS Бета)**, **Raspberry Pi 5 (8 GB и 16 GB)** и **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(Интерактивный **Tarkh CLI** — **Будет объявлен (TBA)** в будущем обновлении.)*

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 — Единая экосистема локального ИИ (Tarkh CLI — Будет объявлен)" /><br/>
  <sub><i>Примечание: показанный на схеме интерактивный терминальный интерфейс <b>Tarkh CLI</b> имеет статус <b>Будет объявлен (TBA)</b> и отложен с релиза v2.0 на будущее обновление.</i></sub>
</p>

---

## Новое в Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 и исправления Markdown)

- **Автоматический `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: Снижает KV RAM на **`-28.1%`..`-28.3%`** (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) со **`3/3` иглами и 100% совпадением SHA-256** на Galaxy S24 Ultra и Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** до **`256K` при `pp 56.64 / tg 21.39 t/s`** (`31.32 t/s` на `32K`, `25.12 t/s` на `128K`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `34.36` на `32K`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (точный 3-pass по умолчанию).
- **Raspberry Pi 5 (`16 GB`, Stock OS и [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON на `256K` (`+32.3%` к v0.1, `Throt=0x0`)** · **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`12.94 t/s` на `32K`) · **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Исправления Markdown и 16 языков**: Нумерованные списки (`1, 2, 3, 4`), блоки кода `LTR` в арабском `RTL` и свежие скриншоты на всех 16 языках.

---

## Что нового в Tarkh v2.0

- **Автономный нативный формат `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: Единые самодостаточные файлы, содержащие аппаратно-упакованные векторно-квантованные веса (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), эмбеддинги `INT8`, точные нормы и роутеры `BF16/FP32`, токенизатор и конфигурацию модели. Нативные ядра `NEON / SDOT / i8mm` (ARM64), **гибридный префил Vulkan 1.1 DP4A на Adreno 750** (автопереключение CPU/GPU с учётом RAM) и `AVX2` (x86-64) проверены до паритета `0-ULP`. Все четыре чемпиона поставляются с **0% прунинга экспертов** и **100% точными логитами полного словаря**. Подробнее: [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **Автоматический `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + выровненный по `4 KiB` нативный несвязанный сброс `f2fs` / `APFS`) — без флагов до `256K`**: Включается **100% автоматически** на всех 4 чемпионах и платформах Android, iOS, Raspberry Pi 5 и Tarkh Desktop — доказана **побитовая точность `0-ULP` (`0.000000e+00`)** при чистом `MFlashKV`, сохранении/восстановлении `.kvcache`, усечении/частичном восстановлении и на `128K`, а тест **Vault-7 Needle-in-a-Haystack на `6,146` токенов** (`67%` сброшено на диск) безошибочно находит `AMBER-FALCON-9421` при **в `95.6×` меньшем усилении чтения** (`1,559.23 → 16.30 MiB`). Сокращает KV RAM на `128K–256K` на **`-84.1%` – `-90.3%`**, открывая **первый в мире запуск 35B MoE на контексте `256K` на смартфоне с 12 GB RAM** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` против `2,260 MiB`, **`-2.0 GiB` RAM**), `Qwen4-35B` на `128K` со скоростью **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) и **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) на **Raspberry Pi 5 16 GB**, а также `Nanbeige4.3-3B` на `128K` с экономией **`-8.84 GiB` RAM** (`978.1 vs 10,032 MiB`)! В связке с **Lazy Geometric KV**, постоянным `.kvcache` (`159 ms` на S24 Ultra, `34.9 ms` на Pi 5) и **автосжатием контекста (`80%` + `/compact`)**.
- **Автоматический Quanta Hot-Expert RAM Pool и ускорение Qwen4 v2.0 (без флагов, без потери качества)**: На устройствах с ограниченной памятью (`8–12 GB` Android/iPhone, `8 GB` Raspberry Pi 5) `quanta_core` автоматически закрепляет «горячие» MoE-эксперты в анонимной RAM (`RssAnon`), а «холодные» читает через `::pread()` без загрязнения кэша страниц (`POSIX_FADV_DONTNEED` на Linux/Android; `F_NOCACHE` + жёсткий защитный порог Jetsam через `os_proc_available_memory()` на iOS). В связке с **work-stealing `ThreadPool` 20/80**, **нативным RAM-кэшем PLE `.tarkh` с параллельным `QD=6` `::pread()`** и **масштабированием роутера `token_alpha` по EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` при `K=6`). На устройствах с `>=16 GB` модели полностью резидентны в RAM без накладных расходов. **Никаких CLI-флагов не требуется.**
- **Готовые бандлы галереи в 1 клик + Ленивое зрение (`0 ms` / `0 MiB` при старте)**: Устанавливайте полные готовые комплекты одним нажатием из **Tarkh Mobile** или **Tarkh Desktop / USB-C Remote Bridge** — **бандл `Qwen4-35B-A3B` в 1 клик** включает Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Ленивое зрение `mmproj` (`0.57 GiB`, 27-слойный ViT)** с **`0 ms` задержкой запуска и `0 MiB` RAM в простое**, пока вы не прикрепите первое изображение! Все 4 бандла включают согласованные lossless-драфтеры (`DFLASH-2` / `EAGLE-3`) плюс автоматический **Lossless Prompt-Lookup** (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` побитовая точность).
- **Веб-поиск и Deep Research Harness V2 (без API-ключей, защита от SSRF)**: Федеративный поиск по нескольким источникам (`8` источников Быстрый / `12–16` источников Deep Research) с **очисткой запросов с сохранением сущностей**, **строгой тематической фильтрацией источников для разработчиков и науки** (GitHub, Hacker News и arXiv опрашиваются только при релевантности), **переранжированием фрагментов полных страниц Readability** и **нативными уведомлениями о завершении Deep Research** на Android и Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` чистый Rust) и обновлённый Mobile (16 языков)**: Десктопный клиент на чистом Rust без сторонних крейтов для **Linux, macOS, Windows и Raspberry Pi 5 (8 GB и 16 GB)** с **подключением USB-C в 1 клик**, **чистым завершением Desktop** (ноль зависших дочерних процессов), **удалённым контекстом `256K`**, кокпитом живой диагностики, Android-загрузчиком на базе **`ForegroundService`** с докачкой, нативной iOS `QuantaCore.xcframework` Бета, простыми профилями **`Эко / Баланс / Макс`** и **добровольными бенчмарками сообщества (`hardware-bench.yml`)**. *(Интерактивный **Tarkh CLI** — **Будет объявлен (TBA)**.)*

---

## Галерея живых скриншотов (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ru-live.png" width="100%" alt="Tarkh v2.0 Android вживую (Русский)" /><br/>
      <sub><b>Mobile вживую (Русский)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android вживую (Français)" /><br/>
      <sub><b>Mobile вживую (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android вживую (简体中文)" /><br/>
      <sub><b>Mobile вживую (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-ru-live.png" width="92%" alt="Tarkh Desktop v2.4.3 на русском языке с диагностическим кокпитом" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Чистый Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: Будет объявлен (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Четыре замороженных модели-чемпиона Tarkh v2.0

Все четыре чемпиона используют **0% прунинга экспертов**, **100% точные логиты полного словаря** (без урезания словаря с потерей качества) и единые веса **`TARKH001` (`TVQ + PV-Tuning`)**:

| Модель-чемпион | Архитектура | Готовый бандл в 1 клик | Эфф. bpw | Драфтер в комплекте | Точность 6-доменов vs BF16 | **Вызов инструментов (16 задач)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% прунинг) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(на уровне `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (Точный `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(vs `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% прунинг) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(на уровне `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` отказ)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Плотная | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Почему Tarkh v2.0 поставляет полную `TVQ`-сборку `Qwen4-35B-A3B` на `8.79 GiB` (без 1-битного варианта `S`):** При аудите качества эксперимент `Qwen4-S` (`7.52 GiB`) с 1-битным сжатием холодных экспертов обрушил `GSM8K` с `73.0%` до `10.0%` и был исключён из v2.0. Вместо компромиссов по качеству Tarkh v2.0 выпускает единую полноценную сборку **`8.79 GiB` `TVQ2 + PV-Tuning`** в связке с автоматическим **Quanta Hot-Expert RAM Pool** (`0%` потерь качества) для смартфонов с 12 GB и Pi 5 на 8–16 GB, рекомендуя **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** для смартфонов с 8 GB RAM. Компактный вариант `S` с контролем качества (`>=1.5 bpw` `TVQ1.5`, защищающий экспертов кода и математики) запланирован на v2.1; см. [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Точная анатомия смешанной квантизации по ролям тензоров

Поскольку каждая роль тензора имеет свою чувствительность, Tarkh v2.0 явно распределяет точность по ролям — данные раскрыты напрямую из заголовка `TARKH001` каждого файла:

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 — Точная анатомия смешанной квантизации по ролям" />
</p>

---

## 2. Качество на мульти-бенчмарках, Парето-фронт и вызов инструментов vs эталонные ориентиры

> **Философия оценки:** Наша цель — **не** «победить» Unsloth, Bartowski или llama.cpp. Мы используем полноразрядные чекпоинты **BF16 / Q8_0** и проверенные GGUF-сборки сообщества (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, официальные **`Q4_K_M` / `Q3_K_M`**) как **надёжные эталонные ориентиры качества** на одном и том же замороженном детерминированном пакете (`seed=42`, `sha256=e5a5ec12...`), чтобы честно и проверяемо показать, сколько точности сохраняет Tarkh v2.0 в рамках памяти смартфонов и Raspberry Pi. Полный отчёт и таблицы `± SE`: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Открытый протокол воспроизведения: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 — Мобильный Парето-фронт: Качество по 4 бенчмаркам vs активная память" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 — Качество на мульти-бенчмарках vs BF16 и GGUF сообщества" />
</p>

### Сводная таблица качества (`Замороженный набор seed=42`, `temp=0.0`, полный точный словарь)

Генеративные задачи (`GSM8K`, `HumanEval`, `Вызов инструментов 16 задач`) для Tarkh v2.0 выполнялись напрямую на реальном C++20-движке **`quanta_core`**, читающем замороженные `.tarkh`-файлы:

| Семейство | Вариант | Активный размер | MMLU (`1,140`) | Ср. 4-Бенч | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Инструменты (16)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(потолок)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(реф)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(комп. реф)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(потолок)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(реф)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(комп. реф)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Официальный `BF16` *(потолок)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Официальный `Q4_K_M` *(реф)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(комп. реф)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Официальный `BF16` *(потолок)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Официальный `Q4_K_M` *(реф)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Сообщество `Q3_K_M` *(комп. реф)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Полные данные `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, границы `± SE`, совпадение выбора и методологические примечания (`†` imatrix WikiText-2, `‡` поблочное выравнивание BOS) опубликованы в [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) и [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 — Многоязычный вызов инструментов и размер vs эталоны" />
</p>

### Распределительная точность (`KL-дивергенция` vs эталоны `BF16` / `Q8_0`)

Чтобы прозрачно и без подтасовок оценить точность сжатия весов, мы приводим **KL-дивергенцию** (`KL(P_ref || P_quant)`) и **совпадение Top-1** на отложенных текстах вместе с проверенными GGUF-ориентирами (`llama-perplexity --kl-divergence` на тестовом `wikitext-2-raw-v1`):

| Семейство | Вариант | Размер | Базовый эталон | KL-дивергенция (`↓` ниже — точнее) | Совпадение Top-1 | Инструменты (16) |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(эталон)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(комп. реф)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(эталон)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(комп. реф)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Официальный `Q4_K_M` *(эталон)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(комп. реф)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Официальный `Q4_K_M` *(эталон)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Сообщество `Q3_K_M` *(комп. реф)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Примечание: KL `6-dom` измеряется относительно полного `BF16` по 6 отложенным доменам (проза, код, математика, JSON, инструменты, многоязычие) с симуляцией активаций `INT8` (`a8=True`). KL `WT2` измеряется на тестовом наборе `wikitext-2-raw-v1` (блоки по `512` токенов, оценивается вторая половина, как в `llama-perplexity --kl-divergence`). `*` Резидентные веса Qwen4-35B занимают `8.79 GiB` + таблица PLE `::pread()` объёмом `5.07 GiB` без упреждающего чтения.*

---

## 3. Воспроизводимые аппаратные бенчмарки (`Прозрачный протокол v2.0` и живые сессии)

Каждый бенчмарк ниже строго разделяет префил (`pp`) и декодирование (`tg`), никогда не засчитывает отклонённые токены драфтера, раскрывает точный SHA256 бинарника/модели, RAM/swap, показания термодатчиков, базовый `B=1` vs lossless спекуляцию и **масштабирование на уникальных неповторяющихся контекстах с проверкой фактов Needle-in-a-Haystack по 3 полям**.

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 — Прозрачные мультиконтекстные бенчмарки на Galaxy S24 Ultra и Raspberry Pi 5" />
</p>

### A. Сводное масштабирование 4 моделей на Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (Авто без флагов)

Измерено на **Galaxy S24 Ultra с активным охлаждением (`12 GB`, 2× активных вентилятора, холодный гейт по 4 датчикам `batt 27.0–31.4 °C`)** при **нуле дополнительных флагов**: автоматический `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + выровненный по `4 KiB` несвязанный сброс `f2fs`/`APFS`), доказанный **побитовый паритет `0-ULP` (`0.000000e+00`)** на всех 4 моделях `.tarkh` и тест **Vault-7 Needle-in-a-Haystack на `6,146` токенов (`67%` на диске)**, точно извлекающий `AMBER-FALCON-9421` при **в `95.6×` меньшем усилении чтения** (`1,559.23 → 16.30 MiB`):

| Чемпион (`0%` прунинг, Бандл 1 клик) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV RAM) | `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` сброс) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — первый 35B MoE на 256K на 12 GB смартфоне!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (пик) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` сброс) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, Точный `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` сброс) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` сброс) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — ранее невозможно на 12 GB!) | — |

- **Пики по доменам вживую на Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** структурированный JSON / **`22.7 t/s`** Код; **`GSM8K-50 = 94.0%`** и **`26/26 (100% TC16 + Math10)`** с `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Авто)**: **`Qwen4-35B-A3B`** держит **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** достигает **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** держит **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), базовые замеры `B=1` и живые многоходовые сессии

| Чемпион (`0%` прунинг, полный точный словарь) | Устройство | Базовый `B=1` Decode / Prefill (t/s) | Lossless Spec / Живые результаты | Проверенный мультиконтекст + Игла `3/3` | Отчёт |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** живой JSON / **`22.7`** Код (`41.76` пик протокола) | **`256K` ток** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Код / **`10.58`** живая сводка Desktop | **`256K` ток** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` ровно, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Ход 1 живого прил. | **`256K` ток** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** стабильно (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` ток** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(пик `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` пик JSON, `acc 69%`) | **`128K` ток** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` ток** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(пик `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Код (`16.0` @ `0.5K`) | **`128K` ток** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` ток** @ `2.46 t/s` (`3/3` Игла) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **Валидация `K=6` по EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) (`Qwen4-35B-A3B`):** Подтверждено **`94.0%` на `GSM8K-50`** и **`26/26 (100% TC16 + Math10)`** против `25/26` в наивном режиме — снижает чтения UFS на `-27%`, удерживая **`pp 59.9 / tg 17.0 t/s` на `128K`** и **`pp 49.9 / tg 11.2 t/s` на `256K`** на **Galaxy S24 Ultra**, а также **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` чистый `B=1` / `7.96 t/s` JSON на `128K`** на **Raspberry Pi 5 (`16 GB`)**.

### Воспроизведите на своём устройстве (1 команда)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Android-смартфон по USB-C (например, Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Добровольные бенчмарки сообщества и автопрофили устройств

Запустите `./quanta_core --model <model.tarkh> --bench-report` (или нажмите **Поделиться бенчмарком (GitHub)** в Tarkh Mobile / Desktop), чтобы отправить анонимизированный JSON-отчёт (`tarkh-bench-report-v2` — точная модель устройства/SoC, датчики температуры, лимиты частот CPU, заряд батареи, профиль KV/MFlashKV и тайминги; ноль промптов и личных данных) через [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). Телеметрия сообщества помогает формировать автоматические профили для флагманов Android, iPhone, Pixel, Raspberry Pi 5 и Chromebook — сохраняя простой выбор (**`Эко / Баланс / Макс`**) без перегруженности флагами CLI.

---

## 4. Интерфейсы и быстрый старт

### A. Tarkh Desktop v2.4.3 (Чистый Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Бинарник на чистом Rust размером **`1.7 MiB`** без зависимостей, подключающийся по USB-C (сопряжение в 1 клик) к вашему смартфону, по LAN к Raspberry Pi 5 (`8 GB` и `16 GB`) или напрямую к локальному `quanta_core` — с изолированным каталогом `~/TarkhWorkspace`, **готовыми бандлами галереи в 1 клик** (включая удалённую загрузку на телефон по USB-C), **поддержкой удалённого контекста `256K`**, **чистым завершением Desktop** (без осиротевших дочерних процессов), **веб-поиском и Deep Research Harness V2**, **автосжатием (`80%` + `/compact`)**, отправкой бенчмарков и багов на GitHub в 1 клик, живым диагностическим кокпитом (график декодирования, МГц по ядрам, KV RAM, Вт/°C), **Ленивым зрением (`mmproj`, `0 ms`/`0 MiB` при запуске)** и 16 языками интерфейса + опциональным STT:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Полное руководство по Desktop (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. Android-приложение, iPhone / iOS Бета и Raspberry Pi 5

- **Android (`quanta_app/`)**: Скачайте **`Tarkh-v2.0-arm64.apk`** из [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), откройте **Модели → Чемпионы Tarkh v2** и нажмите **Скачать бандл** для установки **готового бандла в 1 клик** (докачка через `ForegroundService` — комплект Qwen4 автоматически включает Base + PLE + `DFLASH-2` + **Ленивое зрение `mmproj`** с `0 ms`/`0 MiB` в простое). См. [Руководство Mobile (RU)](./APP-GUIDE.md) и [USB-C сервер вычислений (RU)](./USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Бета)**: Соберите `QuantaCore.xcframework` нативно скриптом `bin/build-ios-experimental.sh` — полная поддержка `.tarkh` с автоматическим Quanta Hot-Expert RAM Pool (строгая защита Jetsam через `os_proc_available_memory()`) и автоматическим **`TARKH-MFlashKV-Edge v2`** (`APFS` несвязанный сброс с выравниванием `4 KiB`). См. [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` и `16 GB`)**: Установщик одной командой `bash bin/install-raspberry-pi.sh` или локальный `quanta_core --serve` + `tarkh-desktop` (с автоматическим `TARKH-MFlashKV-Edge v2` — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap на Pi 5 16 GB). См. [Руководство Raspberry Pi 5 (RU)](./RASPBERRY-PI.md).

### C. Tarkh CLI — Будет объявлен (TBA)

Интерактивный терминальный чат (**Tarkh CLI**) отложен с релиза Tarkh v2.0 и вернётся в одном из будущих обновлений (**Будет объявлен / TBA**). В v2.0 используйте **Tarkh Mobile**, **Tarkh Desktop** или локальный OpenAI-совместимый сервер движка (`quanta_core --serve`). См. [docs/ROADMAP.md](../../ROADMAP.md).

---

## Оглавление документации

| Руководство | Описание |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Отчёт по мульти-бенчмаркам качества и мобильному Парето-фронту** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Открытый детерминированный протокол оценки качества (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | Формат `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool и архитектура KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Полный протокол качества, KL-дивергенции, вызова инструментов (16 задач) и скорости |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Руководство Tarkh Desktop v2.4.3 (Linux, macOS, Windows и Raspberry Pi 5 8 GB / 16 GB) |
| [APP-GUIDE.md](./APP-GUIDE.md) | Руководство по Android-приложению на русском (16 языков, Deep Research V2, автосжатие, зрение, профили) |
| [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) | Превратите смартфон в USB-C / LAN / Bluetooth ИИ-сервер с сопряжением в 1 клик |
| [RASPBERRY-PI.md](./RASPBERRY-PI.md) | Нативная установка на Raspberry Pi 5 (8 GB и 16 GB), реальные замеры и настройка Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | Нативная сборка iPhone / iOS `QuantaCore.xcframework` для `.tarkh` с защитой Jetsam |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Практическое руководство по пассивному/активному охлаждению смартфона для длительных сессий |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Спецификация Прозрачного протокола бенчмарков Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Дорожная карта Tarkh v2.x (`Tarkh CLI` TBA, ускорения v2.1, компактные варианты с гейтом качества, автопрофили) |

---

## Лицензия

Tarkh v2.0 распространяется по прозрачной **Двойной лицензии Open Source + Commercial** (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Движок, Mobile и Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Двойное лицензирование — **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% бесплатно и открыто для частных лиц, исследователей и AGPL-совместимых open-source проектов) **ИЛИ** **[Коммерческая и OEM-лицензия Tarkh](../../../COMMERCIAL-LICENSE.md)** (для проприетарных приложений, публикаций в App Store / Google Play, предустановки OEM/SoC и коммерческой интеграции SDK).
- **Прозрачный протокол бенчмарков, документация и спецификация `TARKH001` (`benchmarks/`, `docs/`)**: Пермиссивная лицензия **[Apache-2.0](../../../benchmarks/LICENSE)** для свободного аудита, воспроизведения и создания совместимых инструментов.
- **Веса моделей (`RTorney/*` на Hugging Face)**: Производные квантованные веса сохраняют соответствующие исходные лицензии моделей (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Вклад и атрибуция**: См. [CLA.md](../../../CLA.md) и [NOTICE](../../../NOTICE).
