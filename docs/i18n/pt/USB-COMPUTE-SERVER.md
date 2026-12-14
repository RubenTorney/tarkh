# Usando Seu Celular como Servidor de Computação — Pareamento USB-C em 1 Toque, Tarkh Desktop e Continuidade Bluetooth (`v2.0`)

O **Tarkh v2.0** transforma qualquer smartphone Android moderno em um **servidor móvel de computação e agentes de IA compatível com OpenAI, 100% privado e sem nuvem** (loopback `:8080`, autenticação Bearer estrita por PC via **Pareamento USB-C em 1 Toque**, chamadas nativas OpenAI `tools`/`tool_calls`, **Visão Sob Demanda `--mmproj` (`0 ms`/`0 MiB` no boot)**, **Quanta Hot-Expert RAM Pool** automático, **`TARKH-MFlashKV-Edge v2`** automático até **`256K` de contexto remoto** e **Pacotes Prontos da Galeria em 1 Clique** gerenciáveis direto do Tarkh Desktop pela Ponte Remota USB-C) executando todos os quatro campeões congelados **`.tarkh` (`TARKH001`)** com 0% de poda (**`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, **`Nanbeige4.3-3B`**).

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 — Arquitetura Unificada de Servidor de Computação e Continuidade Multidispositivo (Tarkh CLI — A Anunciar)" /><br/>
  <sub><i>Nota: O <b>Tarkh CLI</b> interativo mostrado na visão geral está <b>A Anunciar (TBA)</b> para uma versão futura.</i></sub>
</p>

---

## 1. Escolha Seu Modo de Conexão (Zero Recarga de Modelo)

No Tarkh v2.0, o `quanta_core` **sempre escuta exclusivamente em `127.0.0.1:8080`** e exige `Authorization: Bearer <token>` em todos os endpoints `/v1/*` e `/tarkh/*` — inclusive em loopback — garantindo que nenhum outro app no celular acesse seu motor local sem sua aprovação explícita.

| Modo | Onde Abrir | Latência / Bateria | Ideal Para |
|---|---|---|---|
| **Modo 1 · `tarkh-desktop v2.0` (Pareamento USB-C em 1 Toque)** | `./tarkh-desktop` (`1.7 MiB` Rust puro; Linux / macOS / Windows / Pi 5) | `< 0.3 ms` · Cockpit ao vivo + Busca Web V2 | Editor de código multiarquivo local, Deep Research V2, Auto-Compactação, contexto `@file` e gateway para IDEs |
| **Modo 2 · Interface Web USB-C Sem Instalação** | `http://127.0.0.1:8080/` em qualquer navegador desktop após `adb forward` | `< 0.3 ms` · Zero instalação | Chat instantâneo no navegador e troca rápida de modelos no celular |
| **Modo 3 · Continuidade Bluetooth (Celular ↔ Tablet / PC)** | **Tarkh Continuity (`Host \| Client`)** ou `bin/tarkh-bridge.py --bt` | `~15 ms` · Baixo consumo, **zero drenagem de Wi-Fi** | Celular no bolso alimentando um tablet ou notebook 100% offline |

---

## 2. Início Rápido (30 Segundos)

### Passo 1 — Carregue um Pacote Pronto 1 Clique do Tarkh v2.0 no Celular (ou Remotamente via Tarkh Desktop)
1. *(Opcional para celulares de 12 GB)* Toque em **Modelos → Avançado → Memória do telefone → Limpar RAM em segundo plano**, ou via USB execute:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Instale e carregue qualquer **Pacote Pronto 1 Clique do Tarkh v2.0** em **Modelos → Catálogo** no celular OU diretamente pela **Ponte Remota USB-C** no **Tarkh Desktop** (`TARKH-MFlashKV-Edge v2` ativa **100% automaticamente** até `256K` com paridade `0-ULP` e `-84.1%` a `-90.3%` de RAM KV):
   - **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**, `0 ms`/`0 MiB` em repouso até a primeira imagem) — S24 Ultra ventilado: `0.5K` **`69.8 | 22.0 t/s`**, `16K` **`66.6 | 19.5`**, `64K` **`60.6 | 17.4`**, `128K` **`59.9 | 17.0 t/s`** (`-85.0%` KV), **`256K` `49.9 | 11.2 t/s`** (`-88.5%` / `-2.0 GiB` KV), JSON ao vivo **`28.4 t/s`** / Código **`22.7 t/s`**, `15/16 (93.8%)` Tool-Calling, `GSM8K-50 94.0%`.
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5) — `0.5K` **`136.8 (pico) / 79.0 | 41.5 (39.9) t/s`**, `16K` **`87.8 | 49.3 t/s`**, `64K` **`63.5 | 32.8 t/s`**, `128K` **`46.8 | 11.7 t/s`** (`-84.1%` KV), **`256K` `28.6 | 8.2 t/s`** (`-87.6%` / `-2.73 GiB` KV).
   - **`Inkling-2-Mini-Tarkh-v2`** (`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K, `K=8` exato) — `KL 0.135`, `14/16 (87.5%)` Tool-Calling, `0.5K` **`22.9 | 23.1 t/s`**, `64K` **`22.7 | 14.9`**, `128K` **`31.9 | 9.9 t/s`** (`-84.4%` KV).
   - **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K) — `16/16 (100%)` Tool-Calling, `0.5K` **`72.3 | 16.0 t/s`**, `128K` **`19.1 | 1.5 t/s`** (`-90.3%` / `-8.84 GiB` KV), cabe em celulares de 4–6 GB.

### Passo 2 — Pareie Seu PC com Pareamento USB-C em 1 Toque (Recomendado)
1. Conecte o smartphone Android ao PC via USB-C (com **Depuração USB** ativada uma única vez) e execute o **`tarkh-desktop`**:
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. Clique em **Parear Telefone** no Tarkh Desktop (`POST /tarkh/pair/request`).
3. O celular exibirá uma confirmação clara com código de 6 dígitos:
   **`Permitir que <nome do PC> se conecte? Código: 123-456` `[Permitir]` `[Negar]`**
4. Toque em **Permitir** — o Tarkh gera um token Bearer exclusivo de 256 bits por PC e o entrega uma única vez ao cliente desktop. Você pode revogar qualquer PC individualmente ou tocar em **`Revogar todos`** a qualquer momento em **Modelos → Conectar PC (USB-C)**.

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-pt-live.png" width="90%" alt="Tarkh Desktop v2.0 conectado via USB-C com cockpit de diagnóstico ao vivo (Português)" />
</p>

### Túnel USB-C Manual (Interface Web no Navegador ou `curl` Direto)
```bash
# Encaminhe a porta 8080 via USB-C (ou use ./bin/tarkh-usb-connect.sh 8080 para reconexão automática)
adb -d forward tcp:8080 tcp:8080

# Abra a interface Web sem instalação no navegador:
#   http://127.0.0.1:8080/

# Teste a API OpenAI diretamente com seu token Bearer:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Celular ↔ Tablet e Celular ↔ PC

Funciona 100% offline (trens, voos, redes Wi-Fi restritas) com consumo mínimo de bateria:

- **Celular ↔ Tablet Android (Tarkh Continuity)**: Pareie uma vez nas configurações Bluetooth do Android → toque em **Continuidade (`⇄`) → `Host`** no celular → toque em **Continuidade (`⇄`) → `Client`** no tablet e escolha seu celular (ou leia o QR de pareamento). Toque em **Usar local** a qualquer momento para voltar.
- **Celular ↔ PC / Notebook / Raspberry Pi (`bin/tarkh-bridge.py`)**: Pareie uma vez nas configurações Bluetooth do sistema → ative **Ponte Bluetooth RFCOMM** no celular → execute no PC (Python 3 stdlib puro):
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. Conecte Agentes de Código (`OpenCode`, `Claude Code`, `Cline / Roo`)

> **Dica de velocidade máxima:** Mantenha **Manter tela ativa (velocidade máxima)** ligado em **Conectar PC (USB-C)** com brilho mínimo e carga bypass em 80% ([docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)) para evitar que o Android limite os núcleos grandes de CPU.

### Pi Coding Agent em 1 comando (mais rápido no celular · prompt `~1.3K`)
```bash
npm install -g @earendil-works/pi-coding-agent
python3 bin/tarkh-bridge.py --usb --pair-pi
pi --offline --no-skills --no-mcp
```
*(Apenas 4 ferramentas — `read`, `write`, `edit`, `bash` — e zero requisições ocultas de título que limpem o cache KV.)*

### OpenCode em 1 comando (pareamento automático)
```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```
*(Abre o túnel `adb forward`, solicita aprovação de 6 dígitos no celular e grava `~/.config/opencode/opencode.json` com `chmod 600` automaticamente.)*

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

# Para Claude Code via ponte local LiteLLM:
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. Arquitetura de Segurança

- **Motor Exclusivo em Loopback + Autenticação Bearer Obrigatória**: O `quanta_core` escuta somente em `127.0.0.1:8080` e exige `Authorization: Bearer <token>` em cada requisição.
- **Tokens de Pareamento Revogáveis por PC**: Cada computador pareado recebe seu próprio token de 256 bits após aprovação explícita de 6 dígitos na tela do celular; revogar um PC invalida seu token imediatamente.
- **Ponte Bluetooth Criptografada**: Apenas opt-in, requer pareamento Bluetooth no nível do SO (`BLUETOOTH_CONNECT`) e aplica autenticação Bearer de ponta a ponta.
- **Desligamento Limpo e Encerramento do Desktop**: Todas as pontes USB-C/Bluetooth e processos gerenciados pelo Desktop encerram-se de forma limpa ao tocar em **Parar compartilhamento**, descarregar o modelo ou sair do Tarkh Desktop — sem deixar processos órfãos nem travas residuais. *(Nota: O **Tarkh CLI** interativo está **A Anunciar (TBA)** para uma versão futura.)*
