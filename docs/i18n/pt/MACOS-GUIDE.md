# Guia Tarkh para macOS (Apple Silicon M1-M4 e Macs Intel x86_64 antigos, 8 GB / 16 GB+)

**Idiomas (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | **Português** | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **Beta comunitária para macOS (`v2.4.1-macos-beta.1` na branch `feat/macos-intel-universal`)**
> Rode modelos MoE Tarkh `.tarkh` de 15B a 35B (0% podados) 100% offline em **Apple Silicon (M1-M4)**, **Macs Intel antigos de 2013-2020 (8 GB / 16 GB+)** e **Macs Intel pré-2013**. Zero Python, zero Docker, zero chaves na nuvem, e **todos os 16 idiomas de interface** incluídos no **Tarkh Desktop** e no **Tarkh.app**.

- **Baixar binários Beta macOS:** [Pre-Release no GitHub `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Compartilhar benchmarks e feedback:** [Issue de Benchmark de Hardware](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Reportar bug / Feedback](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Capturas reais da interface no macOS

O Tarkh no macOS oferece exatamente a mesma interface suíça monocromática, Cockpit de diagnóstico ao vivo, Galeria de modelos em 1 clique, gateway IDE, servidor Wi-Fi LAN e os 16 idiomas do Linux, Windows, Android e Raspberry Pi 5.

### Espaço de trabalho Paper Light e Cockpit de diagnóstico (macOS)
![Tarkh Desktop no macOS - Workspace e Cockpit](../../assets/screenshots/macos-desktop-cockpit.png)

### Motor local `quanta_core`, limite seguro de memória e perfis Eco / Balanced / Max
![Tarkh Desktop no macOS - Motor local quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### Galeria de modelos em 1 clique (Campeões Tarkh v2)
![Tarkh Desktop no macOS - Galeria de modelos](../../assets/screenshots/macos-desktop-gallery.png)

### Gateway IDE e compartilhamento em servidor Wi-Fi local (LAN)
![Tarkh Desktop no macOS - Gateway IDE e LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### Modo escuro Obsidian e seletor de 16 idiomas ao vivo
![Tarkh Desktop no macOS - Modo escuro Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop no macOS - Interface multilíngue](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Qual Mac e qual binário?

| Geração do Mac | Arquitetura CPU e ISA | macOS mínimo | Binário recomendado |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (ou Universal) |
| **Macs Intel antigos (2013-2020: Haswell a Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (ou Universal) |
| **Macs Intel pré-2013 (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, sem AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Pacote Universal Mac (Intel 2013+ e Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Modelos recomendados por RAM do Mac (8 GB / 16 GB / 24+ GB)

| RAM do Mac | Melhor modelo diário | Modelo MoE maior | Notas |
|---|---|---|---|
| **Mac de 8 GB** (Intel ou M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) ou **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, Hot-Expert Pool automático) | Mantenha contexto entre 8K e 32K. |
| **Mac de 16 GB** (MacBook Pro / iMac / Mac mini Intel antigo ou Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% em RAM) e **`Inkling-2-Mini`** (`6.63 GiB`, 100% em RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + PLE `pread`, Hot-Expert Pool automático) | Zero swap thrashing com `F_NOCACHE` e `vm_statistics64`. |
| **Mac de 24 GB - 64+ GB** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Todos os 3 campeões 100% em RAM | Contexto até `128K` / `256K` com `BinKV-Q4`. |

---

## 4. Instalação rápida (2 opções)

### Opção A: Instalador em 1 linha (`tarkh-desktop` + `quanta_core`, recomendado)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Executar o Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Opção B: App nativo Universal macOS (`Tarkh.app`)

1. Baixe **`Tarkh-macOS-universal.app.zip`** na [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Descompacte e mova **`Tarkh.app`** para `/Applications/`.
3. Remova uma vez a quarentena do Gatekeeper (beta comunitária não notarizada):

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. Transforme um Mac antigo de 16 GB em servidor de IA Wi-Fi silencioso

```bash
tarkh --lan --no-open
```

Compartilha o Tarkh no Wi-Fi local com celulares, notebooks e agentes de código (OpenCode, Claude Code, Cline, Roo) com token Bearer automático.

---

## 6. Compilar a partir do código-fonte no macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Mac Intel (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Mac Intel pré-2013 (SSE4.2, sem AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Ajude a testar

Execute `quanta_core --doctor` e compartilhe o modelo do Mac, versão do macOS, binário testado e taxas `pp` / `tg` (`tok/s`) nas GitHub Issues.

Autor: Ruben Torney ([rubentorney.com](https://rubentorney.com))
