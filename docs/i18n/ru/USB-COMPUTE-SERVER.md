# Смартфон как вычислительный сервер — Сопряжение USB-C в 1 клик, Tarkh Desktop и Bluetooth Continuity (`v2.0`)

**Tarkh v2.0** превращает любой современный Android-смартфон в **100% приватный, бесоблачный OpenAI-совместимый мобильный сервер вычислений и агентов** (loopback `:8080`, строгая Bearer-авторизация на каждый ПК через **сопряжение USB-C в 1 клик**, нативные OpenAI `tools`/`tool_calls`, **Ленивое зрение `--mmproj` (`0 ms`/`0 MiB` при старте)**, автоматический **Quanta Hot-Expert RAM Pool**, автоматический **`TARKH-MFlashKV-Edge v2`** до **`256K` удалённого контекста** и **готовые бандлы галереи в 1 клик**, управляемые прямо из Tarkh Desktop через USB-C Remote Bridge), запускающий всех четырёх замороженных чемпионов **`.tarkh` (`TARKH001`)** с 0% прунинга (**`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, **`Nanbeige4.3-3B`**).

<p align="center">
  <img src="../../../reports/v2/i18n/ru/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 — Единая архитектура вычислительного сервера и мультиустройств (Tarkh CLI — Будет объявлен)" /><br/>
  <sub><i>Примечание: показанный на схеме интерактивный <b>Tarkh CLI</b> имеет статус <b>Будет объявлен (TBA)</b> для будущего обновления.</i></sub>
</p>

---

## 1. Выберите режим подключения (без перезагрузки модели)

В Tarkh v2.0 движок `quanta_core` **всегда слушает строго `127.0.0.1:8080`** и требует `Authorization: Bearer <token>` на каждом эндпоинте `/v1/*` и `/tarkh/*` — даже на loopback — поэтому ни одно стороннее приложение на телефоне не получит доступ к локальному движку без вашего явного согласия.

| Режим | Где открыть | Задержка / Батарея | Лучше всего подходит для |
|---|---|---|---|
| **Режим 1 · `tarkh-desktop v2.0` (USB-C в 1 клик)** | `./tarkh-desktop` (`1.7 MiB` чистый Rust; Linux / macOS / Windows / Pi 5) | `< 0.3 ms` · Живой кокпит + Веб-поиск V2 | Локальный редактор кода с множеством файлов, Deep Research V2, автосжатие, контекст `@file` и шлюз IDE |
| **Режим 2 · USB-C Web UI без установки** | `http://127.0.0.1:8080/` в любом браузере на ПК после `adb forward` | `< 0.3 ms` · Без установки | Мгновенный чат в браузере и переключение моделей на телефоне |
| **Режим 3 · Bluetooth Continuity (Телефон ↔ Планшет / ПК)** | **Tarkh Continuity (`Host \| Client`)** или `bin/tarkh-bridge.py --bt` | `~15 ms` · Низкий расход, **без расхода Wi-Fi** | Телефон в кармане питает планшет или ноутбук полностью офлайн |

---

## 2. Быстрый старт (30 секунд)

### Шаг 1 — Загрузите готовый бандл Tarkh v2.0 на телефон (или удалённо из Tarkh Desktop)
1. *(Опционально для 12 GB смартфонов)* Нажмите **Модели → Дополнительно → Память телефона → Очистить фоновую RAM**, либо по USB выполните:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Установите и загрузите любой **готовый бандл Tarkh v2.0 в 1 клик** из **Модели → Каталог** на смартфоне ИЛИ напрямую через **USB-C Remote Bridge** в **Tarkh Desktop** (`TARKH-MFlashKV-Edge v2` включается **100% автоматически** до `256K` с точностью `0-ULP` и экономией `-84.1%` – `-90.3%` KV RAM):
   - **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**, `0 ms`/`0 MiB` до первого изображения) — S24 Ultra с охлаждением: `0.5K` **`69.8 | 22.0 t/s`**, `16K` **`66.6 | 19.5`**, `64K` **`60.6 | 17.4`**, `128K` **`59.9 | 17.0 t/s`** (`-85.0%` KV), **`256K` `49.9 | 11.2 t/s`** (`-88.5%` / `-2.0 GiB` KV), живой JSON **`28.4 t/s`** / Код **`22.7 t/s`**, `15/16 (93.8%)` Инструменты, `GSM8K-50 94.0%`.
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5) — `0.5K` **`136.8 (пик) / 79.0 | 41.5 (39.9) t/s`**, `16K` **`87.8 | 49.3 t/s`**, `64K` **`63.5 | 32.8 t/s`**, `128K` **`46.8 | 11.7 t/s`** (`-84.1%` KV), **`256K` `28.6 | 8.2 t/s`** (`-87.6%` / `-2.73 GiB` KV).
   - **`Inkling-2-Mini-Tarkh-v2`** (`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K, Точный `K=8`) — `KL 0.135`, `14/16 (87.5%)` Инструменты, `0.5K` **`22.9 | 23.1 t/s`**, `64K` **`22.7 | 14.9`**, `128K` **`31.9 | 9.9 t/s`** (`-84.4%` KV).
   - **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K) — `16/16 (100%)` Инструменты, `0.5K` **`72.3 | 16.0 t/s`**, `128K` **`19.1 | 1.5 t/s`** (`-90.3%` / `-8.84 GiB` KV), подходит для смартфонов с 4–6 GB.

### Шаг 2 — Сопрягите ПК через USB-C в 1 клик (рекомендуется)
1. Подключите Android-смартфон к ПК по USB-C (однократно включив **Отладку по USB**) и запустите **`tarkh-desktop`**:
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. Нажмите **Сопрячь телефон** в Tarkh Desktop (`POST /tarkh/pair/request`).
3. На экране телефона появится подтверждение с 6-значным кодом:
   **`Разрешить подключение <имя ПК>? Код: 123-456` `[Разрешить]` `[Отклонить]`**
4. Нажмите **Разрешить** — Tarkh создаст выделенный 256-битный Bearer-токен для этого ПК и один раз передаст его десктопному клиенту. Любой ПК можно отозвать по отдельности или нажать **`Отозвать все`** в **Модели → Подключить ПК (USB-C)**.

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-ru-live.png" width="90%" alt="Tarkh Desktop v2.0 подключён по USB-C с живым диагностическим кокпитом (Русский)" />
</p>

### Ручной USB-C туннель (браузерный Web UI или прямой `curl`)
```bash
# Пробросьте порт 8080 по USB-C (или используйте ./bin/tarkh-usb-connect.sh 8080 для автопереподключения)
adb -d forward tcp:8080 tcp:8080

# Откройте Web UI без установки в браузере:
#   http://127.0.0.1:8080/

# Проверьте OpenAI API напрямую со своим Bearer-токеном:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Телефон ↔ Планшет и Телефон ↔ ПК

Работает на 100% офлайн (в поездах, самолётах, при ограниченном Wi-Fi) с минимальным расходом батареи:

- **Телефон ↔ Android-планшет (Tarkh Continuity)**: Один раз выполните сопряжение в настройках Bluetooth Android → нажмите **Continuity (`⇄`) → `Host`** на телефоне → нажмите **Continuity (`⇄`) → `Client`** на планшете и выберите телефон (или отсканируйте QR-код). Нажмите **Использовать локально**, чтобы вернуться обратно.
- **Телефон ↔ ПК / Ноутбук / Raspberry Pi (`bin/tarkh-bridge.py`)**: Сопрягите устройства в Bluetooth-настройках ОС → включите **Bluetooth RFCOMM Bridge** на телефоне → запустите на ПК (чистый stdlib Python 3):
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. Подключение кодинг-агентов (`OpenCode`, `Claude Code`, `Cline / Roo`)

> **Совет для полной скорости:** Держите включённым **Не выключать экран (макс. скорость)** в панели **Подключить ПК (USB-C)** при минимальной яркости и bypass-зарядке 80% ([docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)), чтобы Android не переводил движок на малые ядра CPU.

### Pi Coding Agent в 1 команду (самый быстрый на смартфоне · промпт `~1.3K`)
```bash
npm install -g @earendil-works/pi-coding-agent
python3 bin/tarkh-bridge.py --usb --pair-pi
pi --offline --no-skills --no-mcp
```
*(Всего 4 инструмента — `read`, `write`, `edit`, `bash` — и никаких скрытых запросов генерации заголовка, сбрасывающих KV-кэш.)*

### Автонастройка OpenCode в 1 команду
```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```
*(Поднимает `adb forward`, выводит 6-значный код на телефоне и автоматически записывает `~/.config/opencode/opencode.json` с правами `chmod 600`.)*

### OpenCode (`~/.config/opencode/opencode.json`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "small_model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PAIRING_TOKEN>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh v2.0 On-Device Engine (MFlashKV-Edge v2)",
          "tool_call": true,
          "limit": { "context": 262144, "output": 4096 }
        }
      }
    }
  }
}
```

### Claude Code / Cline / Roo Code / Aider
```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PAIRING_TOKEN>"
export OPENAI_MODEL="quanta-local"

# Для Claude Code через локальный мост LiteLLM:
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. Архитектура безопасности

- **Движок только на loopback + обязательная Bearer-авторизация**: `quanta_core` привязан исключительно к `127.0.0.1:8080` и требует `Authorization: Bearer <token>` для каждого запроса.
- **Отзываемые токены сопряжения на каждый ПК**: Каждый компьютер получает отдельный 256-битный токен после явного подтверждения 6-значного кода на экране смартфона; отзыв ПК мгновенно аннулирует токен.
- **Шифрованный мост Bluetooth**: Включается только вручную, требует системного Bluetooth-сопряжения (`BLUETOOTH_CONNECT`) и применяет сквозную Bearer-авторизацию.
- **Чистое выключение и завершение Desktop**: Все USB-C/Bluetooth-мосты и управляемые процессы Desktop корректно завершаются при нажатии **Остановить доступ**, выгрузке модели или выходе из Tarkh Desktop — без осиротевших процессов и зависших блокировок. *(Примечание: интерактивный **Tarkh CLI** — **Будет объявлен (TBA)** в будущем релизе.)*
