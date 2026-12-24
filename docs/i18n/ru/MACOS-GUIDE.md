# Руководство Tarkh для macOS (Apple Silicon M1-M4 и старые Intel x86_64 Mac, 8 ГБ / 16 ГБ+)

**Языки (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | **Русский** | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **Бета-версия для сообщества macOS (`v2.4.1-macos-beta.1` в ветке `feat/macos-intel-universal`)**
> Запускайте полные MoE-модели Tarkh `.tarkh` от 15B до 35B (0% обрезки) полностью офлайн на **Apple Silicon (M1-M4)**, **старых Intel Mac 2013-2020 (8 ГБ / 16 ГБ+)** и **Intel Mac до 2013 года**. Без Python, без Docker, без облачных ключей, и **все 16 языков интерфейса** встроены в **Tarkh Desktop** и **Tarkh.app**.

- **Скачать бета-сборки для macOS:** [Pre-Release на GitHub `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Поделиться тестами и бенчмарками:** [Hardware Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Сообщить об ошибке / Отзыв](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Реальные скриншоты интерфейса на macOS

Tarkh на macOS предлагает тот же швейцарский монохромный интерфейс, живую панель диагностики, галерею моделей в 1 клик, шлюз IDE, Wi-Fi LAN-сервер и 16 языков, что и на Linux, Windows, Android и Raspberry Pi 5.

### Светлая тема Paper Light и диагностический Cockpit (macOS)
![Tarkh Desktop на macOS - Рабочее пространство и Cockpit](../../assets/screenshots/macos-desktop-cockpit.png)

### Локальный движок `quanta_core`, безопасный лимит памяти и профили Eco / Balanced / Max
![Tarkh Desktop на macOS - Локальный движок quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### Галерея моделей в 1 клик (Чемпионы Tarkh v2)
![Tarkh Desktop на macOS - Галерея моделей](../../assets/screenshots/macos-desktop-gallery.png)

### Шлюз IDE и домашний Wi-Fi сервер (LAN)
![Tarkh Desktop на macOS - Шлюз IDE и LAN-сервер](../../assets/screenshots/macos-desktop-ide-lan.png)

### Тёмная тема Obsidian и переключение 16 языков на лету
![Tarkh Desktop на macOS - Тёмная тема Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop на macOS - Переключение языков](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Какой Mac и какой бинарник выбрать?

| Поколение Mac | Архитектура CPU и ISA | Мин. macOS | Рекомендуемый бинарник |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (или Universal) |
| **Старые Intel Mac (2013-2020: Haswell - Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (или Universal) |
| **Intel Mac до 2013 года (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, без AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Универсальный пакет Mac (Intel 2013+ и Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Рекомендуемые модели по объёму ОЗУ Mac (8 ГБ / 16 ГБ / 24+ ГБ)

| ОЗУ Mac | Оптимальная модель на каждый день | Крупная MoE-модель | Примечания |
|---|---|---|---|
| **Mac 8 ГБ** (Intel или M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) или **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, авто Hot-Expert Pool) | Рекомендуемый контекст: 8K-32K. |
| **Mac 16 ГБ** (старый Intel MacBook Pro / iMac / Mac mini или Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% в ОЗУ) и **`Inkling-2-Mini`** (`6.63 GiB`, 100% в ОЗУ) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + PLE `pread`, авто Hot-Expert Pool) | Без перегрузки swap благодаря `F_NOCACHE` и `vm_statistics64`. |
| **Mac 24 ГБ - 64+ ГБ** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Все 3 чемпиона полностью в ОЗУ | Контекст до `128K` / `256K` с `BinKV-Q4`. |

---

## 4. Быстрая установка (2 варианта)

### Вариант A: Установщик в 1 строку (`tarkh-desktop` + `quanta_core`, рекомендуется)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Запуск Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Вариант B: Нативное Universal-приложение (`Tarkh.app`)

1. Скачайте **`Tarkh-macOS-universal.app.zip`** из [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Распакуйте и перенесите **`Tarkh.app`** в `/Applications/`.
3. Один раз снимите карантин Gatekeeper (бета-сборка без платной нотаризации Apple):

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. Тихий домашний Wi-Fi ИИ-сервер на старом Mac 16 ГБ

```bash
tarkh --lan --no-open
```

Позволяет подключаться со смартфонов, ноутбуков и код-агентов (OpenCode, Claude Code, Cline, Roo) по домашнему Wi-Fi с автоматическим Bearer-токеном.

---

## 6. Сборка из исходников на macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Старый Intel Mac до 2013 (SSE4.2, без AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Помогите с тестированием

Запустите `quanta_core --doctor` и поделитесь моделью Mac, версией macOS, бинарником и скоростью `pp` / `tg` (`tok/s`) в GitHub Issues.

Автор: Ruben Torney ([rubentorney.com](https://rubentorney.com))
