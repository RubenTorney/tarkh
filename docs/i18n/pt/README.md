<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Motor de IA privado no dispositivo, aplicativo móvel, desktop e Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <b>Português</b> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** é um ecossistema de IA privado e independente alimentado pelo nosso motor de inferência C++20 ARM64 sem dependências (`quanta_core/`, `2.2 MiB`), aplicativo Android monocromático suíço (`quanta_app/`, APK ARM64 enxuto de `19.68 MB`), **interface Web USB-C** integrada sem instalação, **`tarkh-desktop` em Rust puro (binário estático de `700–747 KB`)** e aceleração **nativa para Raspberry Pi 5 (16 GB)** — com **quatro arquiteturas nativas C++20**, uma **Galeria de Modelos Móveis selecionada que supera o Unsloth Dynamic 2.0**, **bloqueio em RAM UMA não paginável Vulkan KGSL (`0.0 MiB` de swap)**, **Continuidade via USB-C / Bluetooth**, **zero chamadas à nuvem e zero chaves de API**:

1. **`Nanbeige4.3-3B` (NOVO motor nativo em loop 44L + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): `Mobile-GSQ-Q4_0` de `2.46 GiB` sem poda + rascunhador (drafter) DFlash2 bloco-8 pré-empacotado de `469 MiB` (inicialização em `0.01 s`, sem perdas `0-ULP`), alcançando **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** no Galaxy S24 Ultra e **`6.61 tok/s`** no Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` com `0%` de poda + Visão nativa + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): qualidade ao vivo de **`8.9 / 10`** em um **Galaxy S24 Ultra de 12 GB** padrão (bloqueio Vulkan KGSL de `6.06 GiB` + MTP Dec-7 `SymQ2` de `246 MiB` → **`10.91 tok/s`** em Python / **`15.08 tok/s`** em edição de código `2.21×`), **`15.20 tok/s` em CLI / `14.41 tok/s` em SSE ao vivo nativo no Raspberry Pi 5 (16 GB)** (`+95%` vs `v4`, `0` swap), além de seletor nativo **Qwen4 Vision** com `quanta_core --mmproj` (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` com `0%` de poda)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` 100 % bloqueados em RAM Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**), atingindo **`24.13 tok/s`** curto · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** via MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (KV `Q4_0` residente em RAM até `128K`)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): MoE compacto em loop de `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** com `0 MiB` de spill em disco) + pacotes LoRA auto-especulativos de 1 passagem opcionais (`89.5%–92.6%` de aceitação exata).
5. **Galeria de Agentes Móveis Tarkh (10+ modelos treinados abaixo de 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): GGUFs móveis destilados e treinados com QAT (`0.40–5.03 GB`) em Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 e `Tarkh-Slides-0.8B` (PPTX offline), superando o Unsloth Dynamic 2.0 oficial em **`+11.6` a `+35.6` pontos TPAI** com tamanho igual ou menor.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## Novidades na `v1.3.0`

- **Motor nativo `Nanbeige4.3-3B` em loop 44L (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Transformer completo em loop 22×2 (`44` camadas lógicas) com kernels NEON SDOT / `i8mm` `148× TileQ4_0_4r` + decodificação especulativa pré-empacotada `DF2P` DFlash2 bloco-8 (`0.01 s` de inicialização, sem perdas `0-ULP`) — **`19.9 tok/s`** no Galaxy S24 Ultra (`3.67×` sobre `B=1`) e **`6.61 tok/s`** no Raspberry Pi 5 (`3.46×`).
- **Suporte nativo a Raspberry Pi 5 (16 GB) e motor Turbo `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` podado) atinge pico de **`15.20 tok/s`** em CLI e **`14.41 tok/s`** em HTTP SSE ao vivo (`0.32 s` TTFT, `77.5%–87.5%` de aceitação MTP, `0` swap) em Pi 5 padrão ARM Cortex-A76 (`2.4 GHz`) por meio de kernels DOTPROD com blocos intercalados, roteamento MoE Flat-6, `lm_head` lazy em 3 estágios e sincronização completa de cache KV de prompts MTP no servidor. Inclui instalador em 1 comando [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) e binários musl estáticos pré-compilados `aarch64` (`684 KB`) e `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` em Rust puro (binário Linux estático de `700 KB`, zero crates)**: Área de trabalho desktop monocromática suíça de 3 painéis e gateway OpenAI com **telemetria `⚡ KV Cache %` ao vivo**, modo Think desativado por padrão, fixação de contexto `@file`, isolamento limpo do workspace em pasta temporária e conexão em 1 clique ao seu telefone (USB-C / Bluetooth), Raspberry Pi 5 ou `quanta_core` local.
- **Interface Web USB-C aprimorada + Galeria de modelos integrada**: Conecte seu telefone a qualquer PC via USB-C e abra `http://127.0.0.1:8080/` — zero instalação, banners flutuantes arredondados em estilo monocromático suíço, alternância completa entre modo claro/escuro e uma **galeria integrada com 11 modelos** para inspecionar e alternar modelos diretamente no navegador.
- **Continuidade Tarkh simplificada em 2 modos (`[ Host | Client ]`)**: Conecte dois dispositivos Android (ex.: Galaxy S24 Ultra → Galaxy Tab) via **Bluetooth Classic SPP / BLE** — baixo consumo de bateria, zero drenagem de hotspot Wi-Fi, funciona até mesmo no modo Avião.
- **Visão nativa Qwen4-35B (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Suporte ViT 27L integrado ao `mmproj-Qwen4-35B-A3B-Q8_0.gguf` diretamente dentro do `quanta_core` (`2.93 s` de codificação de imagem no Pi 5) com alternância de Visão em 1 toque no compositor.
- **Bloqueio em RAM UMA não paginável Vulkan KGSL (`--vk-lock`)**: Bloqueia `4.5–6.06 GiB` na memória UMA `HOST_CACHED` do driver da GPU em Android sem root (`VmSwap = 0.0 MiB`, taxa de transferência `+31.5%` a `+53.4%`, TTFT `2.8×–4.5×` mais rápido).
- **Preservação de contexto multiturno e memória de busca na Web**: Mantém fatos de busca na Web, checkpoints de prefixo KV e turnos interrompidos intactos entre prompts seguintes, evitando buscas redundantes.
- **Apple Silicon (macOS / iOS — *Build experimental · pronta para testes*)**: C-ABI em processo (`QuantaCore.xcframework`) compilada e verificada no CI `macos-15` em todos os quatro motores (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). Veja [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Novas interfaces e capturas em tempo real `1.0×`

### 1. Raspberry Pi 5 nativo (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` podado) a `15.20 tok/s` CLI / `14.41 tok/s` SSE ao vivo

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE ao vivo em tempo real 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> transmitindo ao vivo a <code>14.41 tok/s</code> no servidor (<code>0.32 s</code> TTFT, <code>77.5%</code> aceitação MTP, pico CLI de <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Assistir MP4 de telemetria 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Assistir ao filme completo de lançamento v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

### 2. Interface Web USB-C sem instalação e Galeria de modelos integrada (servida diretamente pelo seu telefone)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>Interface Web USB-C (Modo claro)</b> — Espaço no navegador sem instalação servido via USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Assistir MP4 ao vivo 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Galeria de modelos Web integrada</b> — Navegue e troque modelos móveis do Tarkh diretamente pelo navegador do PC (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Modo escuro</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` em Rust puro (binário estático de `700 KB`, telemetria `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Modo claro)</b> — Workspace de 3 painéis + <code>⚡ KV Cache %</code> ao vivo · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Assistir MP4 ao vivo 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Rust std puro, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Documentação do Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. Nova interface do aplicativo Android Tarkh (APK ARM64 enxuto de `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>Hub de Modelos com detecção de RAM</b> — Ajusta-se automaticamente a aparelhos de 6–24 GB com selos de capacidade ao vivo</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Compartilhar computação (USB-C e BT)</b> — OpenCode, Cline, Claude Code e Web UI em 1 toque</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark Chat UI" /><br/>
      <sub><b>Workspace Obsidian Dark</b> — Chat offline, botão Vision, exportação PDF/PPTX e Continuidade</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Benchmarks de qualidade e velocidade

Integrado nativamente em `quanta_core/nanbeige.hpp` (`22×2 = 44` camadas em loop, `TileQ4_0_4r` + rascunhador DFlash2 bloco-8 `DF2P`, `0%` podado, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost vs Official Base on 5 Benchmarks" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Galeria de Agentes Móveis Tarkh vs. Unsloth Dynamic 2.0 oficial

Cada agente compacto em [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) é treinado com o pipeline de destilação consciente de quantização e model-soup do Tarkh e avaliado diretamente contra GGUFs oficiais do Unsloth Dynamic 2.0 (assista também a [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh Mobile Agent Gallery Pareto Frontier vs Official Unsloth Dynamic 2.0" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Direct Head-to-Head Benchmark Scores vs Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="Cross-Architecture Proof Across 10 Model Families" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides Offline Enterprise PPTX Model Benchmark" />
</p>

---

## Linha de modelos (100 % alinhada com o Hugging Face)

### 1. `Nanbeige4.3-3B` (Em loop 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Novo na `v1.3.0`)*

| Artefato (no ar no HF) | Tamanho | Poda | Qualidade 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% sem perdas `0-ULP`** | `0.01 s` boot · `acc 66–77%` | `0.01 s` boot · `520 ms` verif. |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + PLE transmitido via Flash (`0 MiB` de RAM para a tabela de n-gramas de 160M linhas) + MTP Dec-7 nativo / DFlash2 / Visão nativa (`quanta_core/qwen4_vision.hpp`):

| Modelo / Complemento (no ar no HF) | Disco / RAM ativa | Poda | Qualidade (`Ao vivo` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% podado)* | **`10.91`** Python · **`15.08`** Edição (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE ao vivo (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Cabe em ARM64 de 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Celulares 16 GB / GPUs / Apple Silicon | `132.6–168.0 tok/s` na RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% exato bit a bit** | **`10.91`** Python · **`15.08`** Edição (`-218 MiB`) | Drafter MTP móvel recomendado |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% exato bit a bit** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Visão nativa / DF2 | Visão em 1 toque (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** codificação ViT 256×256 no Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Modelo / Complemento (no ar no HF) | Tamanho / RAM ativa | Poda / `K` | Blind KLD | S24 Ultra Curto / `16K` / `32K` (`0` swap) | Qualidade ao vivo | Dispositivo alvo |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Flagships 12 GB — Campeão em código e `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Celulares 12 GB — Velocidade bruta máxima** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | Pré-carregador de especialistas de 2 camadas | Sem perdas | Pré-carregador de streaming opcional |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Modelo / Complemento (no ar no HF) | Tamanho | Poda / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` spill) | Dispositivo alvo |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` livres)* | **Celulares 6–12 GB (Velocidade `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` livres)* | **Celulares 8–12 GB (Qualidade compacta)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` na RTX 3090 | *Somente 16 GB+* | **Celulares 16 GB+, Pi 5, GPU desktop** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% sem perdas** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Reversão SWA KV exata bit a bit | Opcional `--self-spec-lora` |

---

### 5. Galeria selecionada de Agentes Móveis abaixo de 5B — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Novo na `v1.3.0`)*

| Modelo (1 toque no Tarkh Models Hub e na Galeria Web USB-C) | Tamanho | Pontuação destacada vs. Unsloth Dynamic 2.0 | Faixa de RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — supera o Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · agente híbrido compacto | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` a `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Arquitetura de Continuidade e Computação (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.1 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Guia completo do usuário do aplicativo**: [APP-GUIDE.md](./APP-GUIDE.md)
- **Servidor de computação (Web UI USB-C, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 nativo a `15.20 tok/s` + Nanbeige a `6.61 tok/s` + Gateway)**: [RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **Cliente pesado em Rust puro (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Build experimental · pronta para testes*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Instalar e executar em 60 segundos

1. **Aplicativo Android (APK ARM64 enxuto de `19.68 MB`)**: Baixe `Tarkh-v1.3.1-arm64.apk` em [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (despacho automático Dual-ISA `i8mm` + ARM64 portátil).
2. **Adicionar modelos (Galeria ou pasta sem cópia)**: Navegue até **Tarkh → Models** para baixar da galeria adaptada à RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), ou coloque arquivos `.gguf` diretamente em `/Android/media/dev.quanta.quanta_app/models/` e toque em **Rescan**.
3. **Conectar PC, tablet ou Raspberry Pi 5**:
   - **Web UI USB-C (Zero instalação)**: Conecte o telefone via USB-C, execute `adb forward tcp:8080 tcp:8080` e abra `http://127.0.0.1:8080/` em qualquer navegador desktop.
   - **Tarkh Desktop (binário Linux estático de `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Continuidade Bluetooth (Telefone ↔ Tablet / PC)**: Abra **Tarkh Continuity (`Host | Client`)** ou execute `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` ou execute o `quanta_core` nativamente (`15.20 tok/s` CLI / `14.41 tok/s` SSE ao vivo Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Compilação a partir do código-fonte e etapas de verificação

```bash
# 1. Compilar motores Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Executar testes unitários C++20 no host (35/35 kernels + Nanbeige em loop 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verificar sintaxe C-ABI Apple Silicon, ponte Bluetooth TKBT e autoteste Tarkh Desktop em Rust puro
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Executar análise estática Flutter (0 problemas), suíte de testes (75/75 PASS) e build do APK ARM64 enxuto <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
