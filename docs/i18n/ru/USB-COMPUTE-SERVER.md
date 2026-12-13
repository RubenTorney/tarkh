# Использование смартфона как вычислительного сервера — USB-C Web UI, Tarkh Desktop и Bluetooth Continuity (`v1.3.1`)

**Tarkh `v1.3.1`** превращает любой современный Android-смартфон в **на 100 % приватный, безоблачный, совместимый с OpenAI мобильный сервер вычислений и агентов** (фиксированный порт `:8080`, постоянный ротируемый Bearer API-ключ, **нативные `tools`/`tool_calls` OpenAI**, встроенный **Web UI + галерея моделей без установки** и **фиксация в невыгружаемой памяти Vulkan KGSL до `6.06 GiB` без root-прав**) на базе **4 нативных мобильных движков (`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`)** и полной **галереи мобильных агентов Tarkh**.

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity & Compute Server Architecture — USB-C Web UI, Tarkh Desktop, Bluetooth Tablet Pairing, and Raspberry Pi 5" />
</p>

---

## Выберите режим (без перезагрузки модели!)

В Tarkh `v1.3.1` `quanta_core` **всегда слушает строго на `127.0.0.1:8080`** с обязательной аутентификацией по Bearer API-ключу для каждого запроса `/v1/*`.

| Режим | Где открыть | Задержка / Батарея | Для чего лучше всего подходит |
|---|---|---|---|
| **Режим 1 · USB-C Web UI + Галерея** | `http://127.0.0.1:8080/` в любом браузере на ПК после `adb forward` | `<0.3 ms` · Без установки | Мгновенный чат в браузере + переключение моделей на телефоне |
| **Режим 2 · Толстый клиент `tarkh-desktop`** | `./tarkh-desktop-linux-x86_64` (`700 KB` статический Rust) | `<0.3 ms` · `⚡ KV Cache %` | Локальный многофайловый редактор кода + `@file` контекст + LAN-шлюз |
| **Режим 3 · Bluetooth Continuity (Телефон ↔ Планшет / ПК)** | **Tarkh Continuity (`Host \| Client`)** или `bin/tarkh-bridge.py --bt` | `~15 ms` · Минимальный расход батареи, **без разряда от Wi-Fi** | Телефон в кармане питает планшет Samsung или ноутбук на 45W PD |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode" /></a><br/>
      <sub><b>USB-C Web UI (Без установки)</b> — Плавающие скруглённые баннеры + потоковый чат · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Смотреть MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Model Gallery" /><br/>
      <sub><b>Встроенная веб-галерея моделей</b> — Переключайте загруженные модели прямо из браузера ПК</sub>
    </td>
  </tr>
</table>

---

## Быстрый старт (30 секунд)

### Шаг 1 — Загрузите модель на телефоне
1. *(Опционально — от +1.5 до +2.5 GiB дополнительной ОЗУ!)* Нажмите **Models → Engine → Purge background RAM**, либо выполните по USB:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Загрузите любую модель `v1.3.0` (через **Models → Gallery** или прямым копированием в `/Android/media/dev.quanta.quanta_app/models/`):
   - **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `0%` прунинга, `80.4%` macro, **`19.9 tok/s`** на S24U с `nanbeige43-dflash2-q4.pack`).
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`** (`15.42 GiB` / `6.06 GiB` `--vk-lock`, `8.9/10`, **`10.91–15.08 tok/s`** с `246 MiB` Dec-7 `SymQ2` MTP).
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`** (`5.74 GiB`, `0` swap, **`24.13 tok/s`** короткий / **`15.69 tok/s` @ `16K`**).
   - **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, **`28.5 tok/s` @ `4K`** / **`19.3 tok/s` @ `128K`**).
3. Откройте **Models → Share** на телефоне, чтобы скопировать постоянный API-ключ и выбрать **USB-C** или **Bluetooth**.

---

### Режим 1 — USB-C (Web UI + OpenAI API + Галерея моделей)

```bash
# Одноразовый USB-туннель (или используйте ./bin/tarkh-usb-connect.sh 8080 для автопереподключения)
adb -d forward tcp:8080 tcp:8080

# Откройте Web UI без установки и галерею моделей в любом браузере:
#   http://127.0.0.1:8080/

# Проверьте OpenAI API напрямую:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### Режим 2 — `tarkh-desktop v1.3.1` (Толстый клиент на чистом Rust, `700 KB`)

Запустите сверхлёгкую настольную среду в швейцарской монохромной эстетике с прямым подключением к телефону (отображает живую телеметрию **`⚡ KV Cache %`**, поддерживает закрепление контекста `@file`, выключенный по умолчанию режим Think и светлую/тёмную темы):

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="Tarkh Desktop v1.3.0 Obsidian Dark connected over USB-C with live KV Cache telemetry" /></a><br/>
  <sub><b>Tarkh Desktop `v1.3.0` по USB-C</b> — Живая телеметрия <code>⚡ KV Cache %</code> + рабочая среда кода · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Смотреть MP4 1.0×</a></sub>
</p>

---

### Режим 3 — Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Телефон ↔ Планшет и Телефон ↔ ПК

Работает полностью автономно (в поездах, самолётах, при ограниченном Wi-Fi) с **минимальным расходом заряда телефона**, пока телефон быстро заряжается по USB-PD:

#### Телефон ↔ Android-планшет (Tarkh Continuity)
1. Один раз свяжите телефон и планшет в настройках Bluetooth Android.
2. На **телефоне** (вычислительный хост): нажмите значок **Continuity (`⇄`)** → **`Host`** → включите **Bluetooth / BLE ON**.
3. На **планшете** (клиент): нажмите **Continuity (`⇄`)** → **`Client`** → выберите ваш телефон (или отсканируйте QR-код сопряжения). Теперь каждое сообщение в чате на планшете выполняется на локальном движке вашего телефона и передаётся в реальном времени по зашифрованному Bluetooth! Нажмите **Use local** в любой момент, чтобы вернуться к локальному выполнению.

#### Телефон ↔ ПК / Ноутбук / Raspberry Pi (`bin/tarkh-bridge.py`)
1. Один раз выполните сопряжение телефона и компьютера в настройках Bluetooth операционной системы.
2. На телефоне: откройте **Models → Share → Bluetooth**, включите **Bluetooth RFCOMM Bridge ON** (и при необходимости нажмите **Make visible (Pair PC)**).
3. На ПК (ноль сторонних зависимостей — только стандартная библиотека Python 3.9+, в Linux используется современный BlueZ 5 D-Bus `ProfileManager1`):
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # Либо укажите Bluetooth MAC-адрес телефона явно:
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. И **Web UI (`http://127.0.0.1:8080/`)**, и **OpenAI API (`http://127.0.0.1:8080/v1`)** работают абсолютно одинаково поверх мультиплексированных фреймированных потоков `TKBT` v1 (`python3 bin/tarkh-bridge.py --self-test`).

---

## Подключение к OpenCode (встроенный терминал VS Code или CLI)

> **Совет по ускорению на мобильных (`v1.3.0` Native Tool Calling):** Задайте компактного агента `"tarkh-builder"` с `"tool_call": true` и базовыми инструментами (`shell`, `write`, `read`, `edit`, `webfetch`) — это сокращает накладные расходы промпта в `~7×`, сохраняя полноценное автономное выполнение инструментов! (Либо нажмите **OpenCode** в **Models → Share**, чтобы скопировать уже заполненный JSON.)

Добавьте `tarkh-phone` в `~/.config/opencode/opencode.json`:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PERSISTENT_API_KEY>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh On-Device Engine",
          "tool_call": true,
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "tarkh-builder": {
      "description": "Lean autonomous coding agent powered by Tarkh (USB-C / Bluetooth)",
      "mode": "primary",
      "model": "tarkh-phone/quanta-local",
      "prompt": "You are Tarkh, an expert coding agent running locally on a smartphone. Use tools concisely and write clean, complete code.",
      "tools": {
        "*": false,
        "shell": true,
        "bash": true,
        "read": true,
        "write": true,
        "edit": true,
        "webfetch": true
      }
    }
  }
}
```

```bash
opencode --agent tarkh-builder
```

---

## Подключение к Claude Code, Cline, Roo Code, Aider или Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

Для **Claude Code** (через локальный мост LiteLLM):
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## Архитектура безопасности

- **`quanta_core` никогда не открывает публичный сокет**: он всегда привязывается к `127.0.0.1:8080` и требует `Authorization: Bearer <tk-...>` для каждого запроса `/v1/*`.
- **Мост Bluetooth RFCOMM** включается **только явно (opt-in)**, требует зашифрованного Bluetooth-сопряжения на уровне ОС (`BLUETOOTH_CONNECT` в Android 12+) и проверяет Bearer API-ключ сквозным образом.
- Все удалённые мосты автоматически закрываются при нажатии **Stop sharing**, выгрузке модели или закрытии Tarkh.
