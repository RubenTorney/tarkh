# Guida Tarkh per macOS (Apple Silicon M1-M4 e vecchi Mac Intel x86_64, 8 GB / 16 GB+)

**Lingue (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | **Italiano** | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **Beta comunitaria per macOS (`v2.4.1-macos-beta.1` sul branch `feat/macos-intel-universal`)**
> Esegui modelli MoE Tarkh `.tarkh` da 15B a 35B (0% potati) 100% offline su **Apple Silicon (M1-M4)**, **vecchi Mac Intel 2013-2020 (8 GB / 16 GB+)** e **Mac Intel pre-2013**. Zero Python, zero Docker, zero chiavi cloud, con **tutte le 16 lingue dell'interfaccia** integrate sia in **Tarkh Desktop** sia in **Tarkh.app**.

- **Scarica i binari Beta macOS:** [Pre-Release GitHub `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Condividi test e benchmark:** [Issue Benchmark Hardware](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Segnala un bug / Feedback](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Screenshot reali dell'interfaccia su macOS

Tarkh su macOS offre la stessa interfaccia svizzera monocromatica, Cockpit diagnostico live, Galleria modelli in 1 clic, gateway IDE, server Wi-Fi LAN e 16 lingue disponibili su Linux, Windows, Android e Raspberry Pi 5.

### Area di lavoro Paper Light & Cockpit diagnostico live (macOS)
![Tarkh Desktop su macOS - Workspace e Cockpit diagnostico](../../assets/screenshots/macos-desktop-cockpit.png)

### Motore locale `quanta_core`, limite sicuro di memoria e profili Eco / Balanced / Max
![Tarkh Desktop su macOS - Motore locale quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### Galleria modelli in 1 clic (Campioni Tarkh v2)
![Tarkh Desktop su macOS - Galleria modelli](../../assets/screenshots/macos-desktop-gallery.png)

### Gateway IDE e condivisione server Wi-Fi locale (LAN)
![Tarkh Desktop su macOS - Gateway IDE e server LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### Modalità scura Obsidian e selettore 16 lingue dal vivo
![Tarkh Desktop su macOS - Modalità scura Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop su macOS - Interfaccia multilingua](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Quale Mac e quale binario?

| Generazione Mac | Architettura CPU e ISA | macOS minimo | Binario consigliato |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (o Universal) |
| **Vecchi Mac Intel (2013-2020: Haswell a Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (o Universal) |
| **Mac Intel pre-2013 (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, senza AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Pacchetto Universal Mac (Intel 2013+ e Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Modelli consigliati per RAM del Mac (8 GB / 16 GB / 24+ GB)

| RAM del Mac | Miglior modello quotidiano | Modello MoE più grande | Note |
|---|---|---|---|
| **Mac 8 GB** (Intel o M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) o **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, Hot-Expert Pool automatico) | Mantieni il contesto a 8K-32K. |
| **Mac 16 GB** (vecchio MacBook Pro / iMac / Mac mini Intel o Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% in RAM) e **`Inkling-2-Mini`** (`6.63 GiB`, 100% in RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + PLE `pread`, Hot-Expert Pool automatico) | Zero swap thrashing grazie a `F_NOCACHE` e `vm_statistics64`. |
| **Mac 24 GB - 64+ GB** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Tutti e 3 i campioni 100% in RAM | Contesto fino a `128K` / `256K` con `BinKV-Q4`. |

---

## 4. Installazione rapida (2 opzioni)

### Opzione A: Installer in 1 riga (`tarkh-desktop` + `quanta_core`, consigliato)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Avvio di Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Opzione B: App macOS nativa Universal (`Tarkh.app`)

1. Scarica **`Tarkh-macOS-universal.app.zip`** dalla [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Estrai e sposta **`Tarkh.app`** in `/Applications/`.
3. Rimuovi una volta sola la quarantena Gatekeeper (beta comunitaria non notarizzata):

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. Trasforma un vecchio Mac da 16 GB in un server IA Wi-Fi silenzioso

```bash
tarkh --lan --no-open
```

Condivide Tarkh in Wi-Fi locale con smartphone, notebook e agenti di codice (OpenCode, Claude Code, Cline, Roo) con token Bearer automatico.

---

## 6. Compilazione dai sorgenti su macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Mac Intel (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Vecchio Mac Intel pre-2013 (SSE4.2, senza AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Aiutaci a testare

Esegui `quanta_core --doctor` e condividi modello Mac, versione macOS, binario usato e velocità `pp` / `tg` (`tok/s`) su GitHub Issues.

Autore: Ruben Torney ([rubentorney.com](https://rubentorney.com))
