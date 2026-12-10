# Guia do aplicativo móvel Tarkh — Instalação, configuração e uso diário (`v1.3.1`)

**Tarkh** é um workspace Android 100 % privado e offline por padrão (`quanta_app/`, **APK ARM64 enxuto de `19.68 MB`**), alimentado pelo nosso motor de inferência C++20 ARM64 sem dependências (`quanta_core`, `2.2 MB`). Ele executa **quatro arquiteturas nativas C++20** — **`Nanbeige4.3-3B` (Loop 44L)**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`** e **`Inkling-2-Mini`** — além da **Galeria de Agentes Móveis Tarkh** inteiramente no dispositivo, sem contas na nuvem, sem telemetria e sem chaves de API.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Mobile Models Hub" /><br/>
      <sub><b>Hub de Modelos com detecção de RAM</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Compartilhar computação (USB-C e BT)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark Chat" /><br/>
      <sub><b>Workspace Obsidian Dark</b></sub>
    </td>
  </tr>
</table>

---

## 1. Requisitos do sistema e despacho de hardware

| Categoria | RAM recomendada | Melhores modelos `v1.3.0` | Velocidade medida (Galaxy S24 Ultra, `--vk-lock`) |
|---|---:|---|---:|
| **Celulares de 4–6 GB** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`), **`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX), **`LFM2.5-1.2B`** (`0.70 GB`), **`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **Celulares de 8 GB** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`, **`Ministral-3-3B`** (`94.0 TPAI`), **`Qwen3-4B Apex`** (`95.5 TPAI`), **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`), **`28.5 tok/s`** (`Inkling`) |
| **Flagships de 12 GB** *(S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% podado), **`Qwen4-35B 96E`** (`4.54 GiB` bloqueados), ou **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% podado, `6.06 GiB` bloqueados no Vulkan!) | **`24.1–29.5 tok/s`** (`MiniCPM5`), **`15.9–20.9 tok/s`** (`Qwen4-96E`), **`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **Celulares de 16 GB+ / Tablets / Pi 5 (16 GB) / Macs** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% podado) | **`15.20 tok/s`** CLI (`14.41` ao vivo) no Pi 5 · `15–30+ tok/s` móvel |

- **Bloqueio em RAM UMA não paginável Vulkan KGSL (`--vk-lock`)**: Aloca o bloco quente do modelo (`4.5–6.1 GiB`) na memória do driver de GPU `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` em Android sem root — reduzindo `RssAnon` em ~95 %, mantendo **`VmSwap = 0.0 MiB`** e aumentando a taxa de transferência multiturno em **`+31.5%` a `+53.4%`** com TTFT **`2.8×–4.5×` mais rápido**.
- **Despacho automático Dual-ISA**: Inclui tanto `libquanta_core.so` (ARMv8.2-A `dotprod+fp16` portátil) quanto `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) e seleciona automaticamente o binário seguro mais rápido.
- **Impulso ADPF PowerHAL**: Registra as threads de trabalho dos núcleos de desempenho no `ADynamicPerformanceHintManager` do Android (`target=10 ms`) para sustentar clocks máximos.

---

## 2. Instalação passo a passo (60 segundos)

### Passo 1 — Instalar o APK Android
1. Baixe **`Tarkh-v1.3.1-arm64.apk`** (`19.68 MB`) em [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (ou envie via `adb install -r Tarkh-v1.3.1-arm64.apk`).
2. Permita **Install unknown apps** (instalar apps desconhecidos) se solicitado e abra o **Tarkh**.

### Passo 2 — Escolher modelos na galeria adaptada à RAM (ou pasta direta)
Abra **Models → Gallery** para navegar por modelos pré-testados e filtrados automaticamente conforme a RAM real do seu celular:
- **Melhor modelo compacto versátil (0% podado, celulares 8 GB+)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf` (`2.46 GiB`, `80.42%` macro, `100%` Tool-Call) + `nanbeige43-dflash2-q4.pack` opcional (`469 MiB`, **`19.9 tok/s`** no S24 Ultra).
- **Agentes ultrarrápidos abaixo de 5B (celulares 4–12 GB)**: [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid` (`62 tok/s`), `Tarkh-Slides-0.8B` (PowerPoint offline), `Ministral-3-3B`, `Qwen3-4B Apex` (`95.5 TPAI`), `Phi-4-mini`, `Llama-3.2`, `Gemma-3`, `Granite-4.0-Micro`.
- **MoE multimodal flagship de 35B (celulares 12 GB+)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2` (`0%` podado, `8.9/10`) + MTP Dec-7 `SymQ2` de `246 MiB` + `mmproj-Qwen4-35B-A3B-Q8_0.gguf` opcional (`586 MiB`, Visão nativa `Fixes #6`).
- **Flagship de 15B para programação e contexto longo de 32K (celulares 12 GB)**: [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV` (`5.74 GiB`, `0` swap, `24.13 tok/s`).
- **Contexto compacto `128K` (celulares 6–12 GB)**: [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo` (`3.17 GiB`, `19.3 tok/s @ 128K`).

**Pasta direta sem cópia (recomendado para GGUFs de `5–16 GiB`)**: Copie os arquivos `.gguf` / `.pack` / `mmproj-*.gguf` diretamente para:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Depois toque em **Rescan** em **Models → Installed**. Zero permissões de armazenamento, zero duplicação de arquivos!

### Passo 3 — Autocalibração (uma única vez)
Abra **Models → Engine** e toque em **Auto-Calibrate** para que o Tarkh meça a topologia real dos seus núcleos, largura de banda LPDDR e margem de bloqueio UMA do Vulkan.

---

## 3. Recursos principais e como usá-los

### Modo dedicado e limpeza de RAM com 1 toque
Em **Models → Engine → Phone memory**:
- **Medidor de RAM / ZRAM ao vivo e selo Vulkan Lock**: Confirma que os pesos do seu modelo estão fixados em memória KGSL não paginável (`VmSwap = 0`).
- **Botão `Purge background RAM` com 1 toque**: Libera `1.0–2.5 GiB` de memória em cache em segundo plano antes de carregar o `Qwen4-256E` ou `MiniCPM5-Hybrid8L`.
- **Atalho `Airplane mode` com 1 toque**: Silencia rádios em segundo plano e daemons de sincronização para máxima folga térmica e de RAM sustentada.

### Visão nativa Qwen4 em 1 toque (`mmproj`, `Fixes #6`)
- Coloque `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`) junto ao seu GGUF `Qwen4-35B-A3B` em `/Android/media/dev.quanta.quanta_app/models/` (ou importe-o).
- Um **ícone de olho Vision** aparecerá na barra de ferramentas do compositor — mantenha Vision em **OFF** durante programação somente texto para economizar ~600 MiB de RAM, ou ative **ON** para analisar fotos, documentos, gráficos e capturas de tela 100 % offline dentro do `quanta_core`!

### Continuidade Tarkh simplificada em 2 modos (`[ Host | Client ]`)
Toque no ícone **Continuity (`⇄`)** na barra superior:
- **`Host`**: Compartilhe o motor de computação local do seu celular via **Bluetooth / BLE** (baixo consumo de bateria, zero gasto de hotspot Wi-Fi) ou **USB-C** com seu PC. Toque em **Stop sharing** a qualquer momento para desconectar de forma limpa.
- **`Client`**: Conecte um segundo dispositivo Android (ex.: Galaxy Tab) ao seu telefone via Bluetooth — converse na tela grande do tablet usando o celular no bolso e toque em **Use local** a qualquer hora para retornar à execução local.

### Preservação de contexto multiturno, busca em texto completo e exportação offline
- **Contexto multiturno e memória de busca na Web preservados**: Resultados de busca na Web, checkpoints de prefixo KV e turnos interrompidos permanecem intactos no contexto da conversa entre prompts seguintes sem novas buscas redundantes.
- **Obsidian Dark / Apple Frost Light**, **busca em texto completo no histórico**, **exclusão por deslize / seleção múltipla**, **cartões `<think>` recolhíveis**, **anexo de PDF / `.docx` / `.pptx` / CSV / código** e **exportação offline para PDF A4, PPTX 16:9, Markdown ou código-fonte**.
- **Busca na Web opcional sem chave**: Ative **Web** no compositor quando precisar de fatos recentes; mantenha em **OFF** para 100 % de privacidade em modo avião.

### Compartilhar servidor de computação (Web UI USB-C · Bluetooth · `tarkh-desktop`)
Abra **Models → Share** para servir:
- **Web UI USB-C sem instalação + Galeria de modelos** (`http://127.0.0.1:8080/` após `adb forward tcp:8080 tcp:8080`).
- **Cliente pesado `tarkh-desktop` em Rust puro** (`700 KB`, telemetria `⚡ KV Cache %`).
- **Ponte Bluetooth RFCOMM** (`python3 bin/tarkh-bridge.py --bt auto --port 8080`) para notebooks e Raspberry Pi.
- **Predefinições de clientes em 1 toque** para **OpenCode**, **Claude Code**, **Cline / Roo** e **`curl`**.
- Consulte [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) e [RASPBERRY-PI.md](./RASPBERRY-PI.md).

---

## 4. Solução de problemas e dicas avançadas

- **Máxima RAM livre para `Qwen4-256E-Unpruned` (`15.42 GiB`) em um celular de 12 GB**: Toque em **Purge background RAM** (e opcionalmente em **Airplane mode**). O Tarkh bloqueia até `6.06 GiB` em memória Vulkan KGSL enquanto transmite especialistas frios suavemente a partir do UFS 4.0 com `0.0 MiB` de swap.
- **Inicialização a frio instantânea em `0.06 s` no `Qwen4`**: Pré-empacote os tensores densos `Q4_0` uma vez com `./quanta_core --repack-q4-inplace <model.gguf>` (reversível via `--unpack-q4-inplace`).
- **Nota sobre geração de imagens e Browser-Use**: Ambos os módulos experimentais permanecem desativados intencionalmente na interface `v1.3.0` enquanto seus motores móveis passam por otimizações adicionais.
