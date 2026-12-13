# Usando seu telefone como servidor de computação — Web UI USB-C, Tarkh Desktop e Continuidade Bluetooth (`v1.3.1`)

**Tarkh `v1.3.1`** transforma qualquer smartphone Android moderno em um **servidor móvel de computação e agentes 100 % privado, sem nuvem e compatível com OpenAI** (porta fixa `:8080`, chave de API Bearer persistente e rotacionável, **`tools`/`tool_calls` nativos da OpenAI**, **Web UI + Galeria de modelos integrada sem instalação** e **bloqueio em RAM não paginável Vulkan KGSL de até `6.06 GiB` sem root**) em **4 motores móveis nativos (`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`)** além de toda a **Galeria de Agentes Móveis Tarkh**.

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity & Compute Server Architecture — USB-C Web UI, Tarkh Desktop, Bluetooth Tablet Pairing, and Raspberry Pi 5" />
</p>

---

## Escolha seu modo (zero recarregamento de modelo!)

No Tarkh `v1.3.1`, o `quanta_core` **sempre escuta estritamente em `127.0.0.1:8080`** com autenticação por chave de API Bearer exigida em toda requisição `/v1/*`.

| Modo | Onde abrir | Latência / Bateria | Ideal para |
|---|---|---|---|
| **Modo 1 · Web UI USB-C + Galeria** | `http://127.0.0.1:8080/` em qualquer navegador do PC após `adb forward` | `<0.3 ms` · Zero instalação | Chat instantâneo no navegador + troca de modelos no telefone |
| **Modo 2 · Cliente pesado `tarkh-desktop`** | `./tarkh-desktop-linux-x86_64` (`700 KB` Rust estático) | `<0.3 ms` · `⚡ KV Cache %` | Editor de código local multiarquivo + contexto `@file` + gateway LAN |
| **Modo 3 · Continuidade Bluetooth (Telefone ↔ Tablet / PC)** | **Tarkh Continuity (`Host \| Client`)** ou `bin/tarkh-bridge.py --bt` | `~15 ms` · Baixo consumo, **sem drenar Wi-Fi** | Telefone no bolso alimentando um tablet Samsung ou notebook em PD de 45W |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode" /></a><br/>
      <sub><b>Web UI USB-C (Zero instalação)</b> — Banners flutuantes arredondados + chat em streaming · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Assistir MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Model Gallery" /><br/>
      <sub><b>Galeria de modelos Web integrada</b> — Troque os modelos carregados direto pelo navegador do seu PC</sub>
    </td>
  </tr>
</table>

---

## Início rápido (30 segundos)

### Passo 1 — Carregar um modelo no telefone
1. *(Opcional — +1.5 a +2.5 GiB de RAM extra!)* Toque em **Models → Engine → Purge background RAM**, ou execute via USB:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Carregue qualquer modelo `v1.3.0` (via **Models → Gallery** ou cópia direta para `/Android/media/dev.quanta.quanta_app/models/`):
   - **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `0%` podado, `80.4%` macro, **`19.9 tok/s`** no S24U com `nanbeige43-dflash2-q4.pack`).
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`** (`15.42 GiB` / `6.06 GiB` `--vk-lock`, `8.9/10`, **`10.91–15.08 tok/s`** com MTP Dec-7 `SymQ2` de `246 MiB`).
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`** (`5.74 GiB`, `0` swap, **`24.13 tok/s`** curto / **`15.69 tok/s` @ `16K`**).
   - **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, **`28.5 tok/s` @ `4K`** / **`19.3 tok/s` @ `128K`**).
3. Abra **Models → Share** no seu telefone para copiar sua chave de API persistente e escolher **USB-C** ou **Bluetooth**.

---

### Modo 1 — USB-C (Web UI + API OpenAI + Galeria de modelos)

```bash
# Túnel USB único (ou use ./bin/tarkh-usb-connect.sh 8080 para reconexão automática)
adb -d forward tcp:8080 tcp:8080

# Abra a Web UI e a Galeria de modelos sem instalação em qualquer navegador:
#   http://127.0.0.1:8080/

# Verifique a API OpenAI diretamente:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### Modo 2 — `tarkh-desktop v1.3.1` (Cliente pesado em Rust puro, `700 KB`)

Inicie o workspace desktop monocromático suíço ultraleve conectado diretamente ao seu telefone (exibe telemetria **`⚡ KV Cache %`** ao vivo, oferece suporte a fixação de contexto `@file`, modo Think desativado por padrão e temas Claro/Escuro):

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="Tarkh Desktop v1.3.0 Obsidian Dark connected over USB-C with live KV Cache telemetry" /></a><br/>
  <sub><b>Tarkh Desktop `v1.3.0` via USB-C</b> — Telemetria <code>⚡ KV Cache %</code> ao vivo + workspace de código · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Assistir MP4 1.0×</a></sub>
</p>

---

### Modo 3 — Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Telefone ↔ Tablet e Telefone ↔ PC

Funciona completamente offline (trens, aviões, Wi-Fi restrito) com **consumo mínimo de bateria no telefone** enquanto o aparelho carrega rápido via USB-PD:

#### Telefone ↔ Tablet Android (Tarkh Continuity)
1. Pareie o telefone e o tablet uma vez nas configurações de Bluetooth do Android.
2. No **telefone** (host de computação): toque no ícone **Continuity (`⇄`)** → **`Host`** → ative **Bluetooth / BLE ON**.
3. No **tablet** (cliente): toque em **Continuity (`⇄`)** → **`Client`** → selecione seu telefone (ou escaneie o QR de pareamento). Cada mensagem de chat no tablet agora roda no motor local do seu telefone e transmite ao vivo via Bluetooth criptografado! Toque em **Use local** a qualquer momento para voltar à execução local.

#### Telefone ↔ PC / Notebook / Raspberry Pi (`bin/tarkh-bridge.py`)
1. Pareie o telefone e o computador uma vez nas configurações de Bluetooth do sistema operacional.
2. No telefone: abra **Models → Share → Bluetooth**, ative **Bluetooth RFCOMM Bridge ON** (e toque em **Make visible (Pair PC)** se necessário).
3. No PC (zero dependências de terceiros — apenas biblioteca padrão do Python 3.9+, usa BlueZ 5 D-Bus `ProfileManager1` moderno no Linux):
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # Ou informe o endereço MAC Bluetooth do telefone explicitamente:
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. Tanto a **Web UI (`http://127.0.0.1:8080/`)** quanto a **API OpenAI (`http://127.0.0.1:8080/v1`)** funcionam exatamente da mesma forma sobre fluxos multiplexados em quadros `TKBT` v1 (`python3 bin/tarkh-bridge.py --self-test`).

---

## Conectar ao OpenCode (terminal integrado do VS Code ou CLI)

> **Dica de velocidade móvel (`v1.3.0` Native Tool Calling):** Defina um agente enxuto `"tarkh-builder"` com `"tool_call": true` e as ferramentas essenciais (`shell`, `write`, `read`, `edit`, `webfetch`) — reduzindo a sobrecarga do prompt em `~7×` enquanto mantém execução autônoma completa de ferramentas! (Ou toque em **OpenCode** dentro de **Models → Share** para copiar o JSON já preenchido.)

Adicione `tarkh-phone` a `~/.config/opencode/opencode.json`:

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

## Conectar ao Claude Code, Cline, Roo Code, Aider ou Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

Para **Claude Code** (via ponte local LiteLLM):
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## Arquitetura de segurança

- **`quanta_core` nunca expõe um socket público**: ele sempre vincula-se a `127.0.0.1:8080` e exige `Authorization: Bearer <tk-...>` em cada requisição `/v1/*`.
- **A ponte Bluetooth RFCOMM** é **opcional (opt-in)**, exige pareamento Bluetooth criptografado em nível de sistema operacional (`BLUETOOTH_CONNECT` no Android 12+) e aplica a chave de API Bearer de ponta a ponta.
- Todas as pontes remotas são encerradas automaticamente quando você toca em **Stop sharing**, descarrega o modelo ou fecha o Tarkh.
