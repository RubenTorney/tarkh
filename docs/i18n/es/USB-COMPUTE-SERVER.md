# Usar tu teléfono como servidor de cómputo — Web UI USB-C, Tarkh Desktop y Continuidad Bluetooth (`v1.3.1`)

**Tarkh `v1.3.1`** convierte cualquier smartphone Android moderno en un **servidor móvil de cómputo y agentes 100 % privado, sin nube y compatible con OpenAI** (puerto fijo `:8080`, clave API Bearer persistente y rotable, **`tools`/`tool_calls` nativos de OpenAI**, **Web UI + galería de modelos integrada sin instalación** y **bloqueo en RAM no intercambiable Vulkan KGSL de hasta `6.06 GiB` sin root**) en **4 motores móviles nativos (`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`)** además de toda la **galería de agentes móviles Tarkh**.

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity & Compute Server Architecture — USB-C Web UI, Tarkh Desktop, Bluetooth Tablet Pairing, and Raspberry Pi 5" />
</p>

---

## Elige tu modo (¡sin recargar el modelo!)

En Tarkh `v1.3.1`, `quanta_core` **siempre escucha estrictamente en `127.0.0.1:8080`** con autenticación mediante clave API Bearer exigida en cada llamada `/v1/*`.

| Modo | Dónde abrir | Latencia / Batería | Ideal para |
|---|---|---|---|
| **Modo 1 · Web UI USB-C + Galería** | `http://127.0.0.1:8080/` en cualquier navegador de PC tras `adb forward` | `<0.3 ms` · Sin instalación | Chat instantáneo en navegador + cambio de modelo en tu teléfono |
| **Modo 2 · Cliente pesado `tarkh-desktop`** | `./tarkh-desktop-linux-x86_64` (`700 KB` Rust estático) | `<0.3 ms` · `⚡ KV Cache %` | Editor local de código multiarchivo + contexto `@file` + pasarela LAN |
| **Modo 3 · Continuidad Bluetooth (Teléfono ↔ Tableta / PC)** | **Tarkh Continuity (`Host \| Client`)** o `bin/tarkh-bridge.py --bt` | `~15 ms` · Poca batería, **sin gasto de Wi-Fi** | Teléfono en el bolsillo alimentando una tableta Samsung o portátil con PD de 45W |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode" /></a><br/>
      <sub><b>Web UI USB-C (Sin instalación)</b> — Banners flotantes redondeados + chat en streaming · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Ver MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Model Gallery" /><br/>
      <sub><b>Galería web de modelos integrada</b> — Cambia los modelos cargados directamente desde tu navegador de PC</sub>
    </td>
  </tr>
</table>

---

## Inicio rápido (30 segundos)

### Paso 1 — Cargar un modelo en tu teléfono
1. *(Opcional — ¡+1.5 a +2.5 GiB de RAM extra!)* Pulsa **Models → Engine → Purge background RAM**, o ejecuta por USB:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Carga cualquier modelo `v1.3.0` (mediante **Models → Gallery** o copia directa en `/Android/media/dev.quanta.quanta_app/models/`):
   - **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `0%` podado, `80.4%` macro, **`19.9 tok/s`** en S24U con `nanbeige43-dflash2-q4.pack`).
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`** (`15.42 GiB` / `6.06 GiB` `--vk-lock`, `8.9/10`, **`10.91–15.08 tok/s`** con MTP Dec-7 `SymQ2` de `246 MiB`).
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`** (`5.74 GiB`, `0` swap, **`24.13 tok/s`** corto / **`15.69 tok/s` @ `16K`**).
   - **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, **`28.5 tok/s` @ `4K`** / **`19.3 tok/s` @ `128K`**).
3. Abre **Models → Share** en tu teléfono para copiar tu clave API persistente y elegir **USB-C** o **Bluetooth**.

---

### Modo 1 — USB-C (Web UI + API de OpenAI + Galería de modelos)

```bash
# Túnel USB puntual (o usa ./bin/tarkh-usb-connect.sh 8080 para reconexión automática)
adb -d forward tcp:8080 tcp:8080

# Abre la Web UI y galería de modelos sin instalación en cualquier navegador:
#   http://127.0.0.1:8080/

# Verifica la API de OpenAI directamente:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### Modo 2 — `tarkh-desktop v1.3.1` (Cliente pesado en Rust puro, `700 KB`)

Lanza el espacio de trabajo de escritorio monocromático suizo ultraligero conectado directamente a tu teléfono (muestra telemetría **`⚡ KV Cache %`** en vivo, admite fijación de contexto `@file`, modo Think desactivado por defecto y temas Claro/Oscuro):

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="Tarkh Desktop v1.3.0 Obsidian Dark connected over USB-C with live KV Cache telemetry" /></a><br/>
  <sub><b>Tarkh Desktop `v1.3.0` por USB-C</b> — Telemetría <code>⚡ KV Cache %</code> en vivo + espacio de código · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Ver MP4 1.0×</a></sub>
</p>

---

### Modo 3 — Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Teléfono ↔ Tableta y Teléfono ↔ PC

Funciona completamente sin conexión (trenes, aviones, Wi-Fi restringido) con **consumo mínimo de batería en el teléfono** mientras tu teléfono se carga rápido por USB-PD:

#### Teléfono ↔ Tableta Android (Tarkh Continuity)
1. Empareja el teléfono y la tableta una sola vez en los ajustes de Bluetooth de Android.
2. En el **teléfono** (host de cómputo): pulsa el icono de **Continuity (`⇄`)** → **`Host`** → activa **Bluetooth / BLE ON**.
3. En la **tableta** (cliente): pulsa **Continuity (`⇄`)** → **`Client`** → selecciona tu teléfono (o escanea el QR de emparejamiento). ¡Cada mensaje de chat en la tableta ahora se ejecuta en el motor local de tu teléfono y se transmite en vivo por Bluetooth cifrado! Pulsa **Use local** en cualquier momento para volver a la ejecución local.

#### Teléfono ↔ PC / Portátil / Raspberry Pi (`bin/tarkh-bridge.py`)
1. Empareja el teléfono y el ordenador una sola vez en los ajustes Bluetooth del sistema.
2. En tu teléfono: abre **Models → Share → Bluetooth**, activa **Bluetooth RFCOMM Bridge ON** (y pulsa **Make visible (Pair PC)** si hace falta).
3. En tu PC (cero dependencias externas — biblioteca estándar pura de Python 3.9+, usa BlueZ 5 D-Bus `ProfileManager1` moderno en Linux):
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # O especifica explícitamente la MAC Bluetooth del teléfono:
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. Tanto la **Web UI (`http://127.0.0.1:8080/`)** como la **API de OpenAI (`http://127.0.0.1:8080/v1`)** funcionan de forma idéntica sobre flujos multiplexados en tramas `TKBT` v1 (`python3 bin/tarkh-bridge.py --self-test`).

---

## Conectar con OpenCode (Terminal integrada de VS Code o CLI)

> **Consejo de velocidad móvil (`v1.3.0` Native Tool Calling):** Define un agente ligero `"tarkh-builder"` con `"tool_call": true` y las herramientas esenciales (`shell`, `write`, `read`, `edit`, `webfetch`) — reduciendo la sobrecarga del prompt en `~7×` mientras conserva la ejecución autónoma completa de herramientas. (O pulsa **OpenCode** dentro de **Models → Share** para copiar el JSON prellenado.)

Añade `tarkh-phone` a `~/.config/opencode/opencode.json`:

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

## Conectar con Claude Code, Cline, Roo Code, Aider o Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

Para **Claude Code** (mediante puente local LiteLLM):
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## Arquitectura de seguridad

- **`quanta_core` nunca expone un socket público**: siempre se enlaza a `127.0.0.1:8080` y exige `Authorization: Bearer <tk-...>` en cada petición `/v1/*`.
- **El puente Bluetooth RFCOMM** es **opcional bajo activación explícita**, requiere emparejamiento Bluetooth cifrado a nivel de sistema operativo (`BLUETOOTH_CONNECT` en Android 12+) y aplica la clave API Bearer de extremo a extremo.
- Todos los puentes remotos se cierran automáticamente cuando pulsas **Stop sharing**, descargas el modelo o cierras Tarkh.
