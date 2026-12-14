# Usar tu teléfono como servidor de cómputo — Enlace USB-C en 1 toque, Tarkh Desktop y Continuidad Bluetooth (`v2.0`)

**Tarkh v2.0** convierte cualquier smartphone Android moderno en un **servidor móvil de cómputo y agentes IA compatible con OpenAI, 100% privado y sin nube** (loopback `:8080`, autenticación Bearer estricta por PC mediante **Enlace USB-C en 1 toque**, `tools`/`tool_calls` nativos de OpenAI, **Lazy Vision `--mmproj` (`0 ms`/`0 MiB` al arrancar)**, **Quanta Hot-Expert RAM Pool** automático, **`TARKH-MFlashKV-Edge v2`** automático hasta **`256K` de contexto remoto** y **Paquetes Llave en Mano en 1 Clic** gestionables desde Tarkh Desktop a través del Puente Remoto USB-C), ejecutando los cuatro campeones congelados **`.tarkh` (`TARKH001`)** sin poda (`0%`) (**`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, **`Nanbeige4.3-3B`**).

<p align="center">
  <img src="../../../reports/v2/i18n/es/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Arquitectura unificada de servidor de cómputo y continuidad multidispositivo Tarkh v2.0 (Tarkh CLI — Próximamente)" /><br/>
  <sub><i>Nota: la interfaz interactiva <b>Tarkh CLI</b> mostrada en el esquema queda <b>Próximamente (TBA)</b> para una versión futura.</i></sub>
</p>

---

## 1. Elige tu modo de conexión (sin recargar el modelo)

En Tarkh v2.0, `quanta_core` **siempre escucha estrictamente en `127.0.0.1:8080`** y exige `Authorization: Bearer <token>` en cada endpoint `/v1/*` y `/tarkh/*` — incluso en loopback — para que ninguna otra app de tu teléfono acceda al motor local sin tu aprobación explícita.

| Modo | Dónde abrir | Latencia / Batería | Ideal para |
|---|---|---|---|
| **Modo 1 · `tarkh-desktop v2.0` (Enlace USB-C 1 toque)** | `./tarkh-desktop` (`1.7 MiB` Rust puro; Linux / macOS / Windows / Pi 5) | `< 0.3 ms` · Panel en vivo + Búsqueda Web V2 | Editor local multiarchivo, Deep Research V2, Auto-Compact, contexto `@file` y pasarela IDE |
| **Modo 2 · Interfaz Web USB-C sin instalación** | `http://127.0.0.1:8080/` en cualquier navegador tras `adb forward` | `< 0.3 ms` · Cero instalación | Chat inmediato en navegador y cambio de modelos en tu móvil |
| **Modo 3 · Continuidad Bluetooth (Teléfono ↔ Tablet / PC)** | **Tarkh Continuity (`Host \| Client`)** o `bin/tarkh-bridge.py --bt` | `~15 ms` · Bajo consumo, **sin gasto Wi-Fi** | Teléfono en el bolsillo impulsando una tablet o portátil 100% offline |

---

## 2. Inicio rápido (30 segundos)

### Paso 1 — Cargar un Paquete Llave en Mano Tarkh v2.0 en tu móvil (o remotamente desde Tarkh Desktop)
1. *(Opcional en teléfonos de 12 GB)* Pulsa **Modelos → Avanzado → Memoria del teléfono → Purgar RAM en segundo plano**, o por USB ejecuta:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Instala y carga cualquier **Paquete Llave en Mano Tarkh v2.0** desde **Modelos → Catálogo** en tu móvil O directamente mediante el **Puente Remoto USB-C** dentro de **Tarkh Desktop** (`TARKH-MFlashKV-Edge v2` se activa **100% automáticamente** hasta `256K` con paridad `0-ULP` y `-84.1%` a `-90.3%` de RAM KV):
   - **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**, `0 ms`/`0 MiB` en reposo hasta la primera imagen) — S24 Ultra ventilado: `0.5K` **`69.8 | 22.0 t/s`**, `16K` **`66.6 | 19.5`**, `64K` **`60.6 | 17.4`**, `128K` **`59.9 | 17.0 t/s`** (`-85.0%` KV), **`256K` `49.9 | 11.2 t/s`** (`-88.5%` / `-2.0 GiB` KV), JSON vivo **`28.4 t/s`** / Código **`22.7 t/s`**, `15/16 (93.8%)` Tool-Calling, `GSM8K-50 94.0%`.
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5) — `0.5K` **`136.8(pk) / 79.0 | 41.5 (39.9) t/s`**, `16K` **`87.8 | 49.3 t/s`**, `64K` **`63.5 | 32.8 t/s`**, `128K` **`46.8 | 11.7 t/s`** (`-84.1%` KV), **`256K` `28.6 | 8.2 t/s`** (`-87.6%` / `-2.73 GiB` KV).
   - **`Inkling-2-Mini-Tarkh-v2`** (`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K, `K=8` exacto) — `KL 0.135`, `14/16 (87.5%)` Tool-Calling, `0.5K` **`22.9 | 23.1 t/s`**, `64K` **`22.7 | 14.9`**, `128K` **`31.9 | 9.9 t/s`** (`-84.4%` KV).
   - **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K) — `16/16 (100%)` Tool-Calling, `0.5K` **`72.3 | 16.0 t/s`**, `128K` **`19.1 | 1.5 t/s`** (`-90.3%` / `-8.84 GiB` KV), ideal para móviles de 4–6 GB.

### Paso 2 — Enlazar tu PC mediante Enlace USB-C en 1 toque (recomendado)
1. Conecta tu móvil Android al PC por USB-C (con **Depuración USB** activada una sola vez) y ejecuta **`tarkh-desktop`**:
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. Haz clic en **Enlazar teléfono** en Tarkh Desktop (`POST /tarkh/pair/request`).
3. Tu teléfono mostrará una confirmación clara con código de 6 dígitos:
   **`¿Permitir que <PC name> se conecte? Código: 123-456` `[Permitir]` `[Denegar]`**
4. Pulsa **Permitir** — Tarkh genera un token Bearer dedicado de 256 bits para ese PC y lo entrega una sola vez al cliente de escritorio. Puedes revocar cualquier PC individualmente o pulsar **`Revocar todo`** en **Modelos → Conectar PC (USB-C)**.

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-es-live.png" width="90%" alt="Tarkh Desktop v2.0 conectado por USB-C con panel de diagnóstico en vivo (Español)" />
</p>

### Túnel USB-C manual (Web UI en navegador o `curl` directo)
```bash
# Redirigir el puerto 8080 por USB-C (o usa ./bin/tarkh-usb-connect.sh 8080 para reconexión automática)
adb -d forward tcp:8080 tcp:8080

# Abrir la Web UI sin instalación en tu navegador:
#   http://127.0.0.1:8080/

# Verificar la API OpenAI directamente con tu token Bearer:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Teléfono ↔ Tablet y Teléfono ↔ PC

Funciona 100% offline (trenes, vuelos, redes Wi-Fi restringidas) con consumo mínimo de batería:

- **Teléfono ↔ Tablet Android (Tarkh Continuity)**: Empareja una vez en ajustes Bluetooth de Android → pulsa **Continuity (`⇄`) → `Host`** en el teléfono → pulsa **Continuity (`⇄`) → `Client`** en la tablet y elige tu teléfono (o escanea el QR de enlace). Pulsa **Usar local** para volver cuando quieras.
- **Teléfono ↔ PC / Portátil / Raspberry Pi (`bin/tarkh-bridge.py`)**: Empareja una vez en Bluetooth del sistema → activa **Puente Bluetooth RFCOMM ON** en el teléfono → ejecuta en tu PC (solo biblioteca estándar Python 3):
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. Conectar agentes de programación (`OpenCode`, `Claude Code`, `Cline / Roo`)

> **Consejo de velocidad máxima:** Mantén **Mantener pantalla activa (máx. velocidad)** activado en **Conectar PC (USB-C)** con brillo mínimo y carga bypass al 80% ([docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)) para que Android no limite los núcleos grandes de CPU.

### Pi Coding Agent en 1 comando (el más rápido en móvil · prompt `~1.3K`)
```bash
npm install -g @earendil-works/pi-coding-agent
python3 bin/tarkh-bridge.py --usb --pair-pi
pi --offline --no-skills --no-mcp
```
*(Solo 4 herramientas — `read`, `write`, `edit`, `bash` — y cero solicitudes ocultas de título que expulsen la caché KV.)*

### OpenCode en 1 comando (emparejamiento automático)
```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```
*(Abre el túnel `adb forward`, muestra el código de 6 dígitos en el móvil y escribe `~/.config/opencode/opencode.json` con `chmod 600` automáticamente.)*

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

# Para Claude Code mediante puente local LiteLLM:
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. Arquitectura de seguridad

- **Motor exclusivo en loopback + Bearer obligatorio**: `quanta_core` se enlaza únicamente a `127.0.0.1:8080` y exige `Authorization: Bearer <token>` en cada petición.
- **Tokens de enlace revocables por PC**: Cada equipo emparejado recibe su propio token de 256 bits tras la aprobación explícita de 6 dígitos en la pantalla del teléfono; revocar un PC invalida su token al instante.
- **Puente Bluetooth cifrado**: Solo opcional (opt-in), requiere emparejamiento Bluetooth a nivel de sistema (`BLUETOOTH_CONNECT`) y exige autenticación Bearer de extremo a extremo.
- **Cierre limpio y desmontaje de Desktop**: Todos los puentes USB-C/Bluetooth y procesos gestionados por Desktop finalizan limpiamente al pulsar **Detener compartición**, descargar el modelo o cerrar Tarkh Desktop — sin procesos huérfanos ni bloqueos residuales. *(Nota: **Tarkh CLI** interactivo queda **Próximamente (TBA)** para una versión futura.)*
