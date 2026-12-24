# Tarkh für macOS Anleitung (Apple Silicon M1-M4 & ältere Intel x86_64 Macs, 8 GB / 16 GB+)

**Sprachen (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | **Deutsch** | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **macOS Community-Beta (`v2.4.1-macos-beta.1` auf Branch `feat/macos-intel-universal`)**
> Führe unbeschnittene 15B- bis 35B-Tarkh-`.tarkh`-MoE-Modelle 100% offline auf **Apple Silicon (M1-M4)**, **älteren Intel-Macs 2013-2020 (8 GB / 16 GB+)** und **Intel-Macs vor 2013** aus. Kein Python, kein Docker, keine Cloud-API-Keys, und **alle 16 Oberflächensprachen** direkt in **Tarkh Desktop** und **Tarkh.app**.

- **macOS Beta-Binaries herunterladen:** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Benchmarks & Feedback teilen:** [Hardware-Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Fehler / Feedback melden](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Echte macOS-Oberflächen-Screenshots

Tarkh bietet unter macOS dieselbe minimalistische Schweizer Monochrom-Oberfläche, das Live-Diagnose-Cockpit, die 1-Klick-Modellgalerie, das IDE-Gateway, den WLAN-LAN-Server und alle 16 Sprachen wie unter Linux, Windows, Android und Raspberry Pi 5.

### Paper Light Workspace & Live-Diagnose-Cockpit (macOS)
![Tarkh Desktop unter macOS - Workspace und Diagnose-Cockpit](../../assets/screenshots/macos-desktop-cockpit.png)

### Lokale `quanta_core`-Engine, sicheres Speicherlimit & Eco / Balanced / Max Profile
![Tarkh Desktop unter macOS - Lokale quanta_core Engine](../../assets/screenshots/macos-desktop-engine.png)

### 1-Klick-Modellgalerie (Tarkh v2 Champions)
![Tarkh Desktop unter macOS - Modellgalerie](../../assets/screenshots/macos-desktop-gallery.png)

### IDE-Gateway & lokaler WLAN-Server (LAN)
![Tarkh Desktop unter macOS - IDE-Gateway und LAN-Freigabe](../../assets/screenshots/macos-desktop-ide-lan.png)

### Obsidian Dark Mode & Live-16-Sprachen-Umschalter
![Tarkh Desktop unter macOS - Obsidian Dark Mode](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop unter macOS - Live-Sprachumschaltung](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Welcher Mac und welches Binary?

| Mac-Generation | CPU-Architektur & ISA | Min. macOS | Empfohlenes Binary |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (oder Universal) |
| **Ältere Intel-Macs (2013-2020: Haswell bis Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (oder Universal) |
| **Intel-Macs vor 2013 (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, ohne AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Universal Mac-Paket (Intel 2013+ & Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

> **Automatische Hardware-Erkennung:** Der 1-Zeilen-Installer erkennt automatisch Apple Silicon (auch unter Rosetta 2), Intel-Macs 2013-2020 mit AVX2 und ältere Intel-Macs ohne AVX2, prüft SHA-256 und entfernt die Gatekeeper-Quarantäne.

---

## 3. Empfohlene Modelle nach Mac-RAM (8 GB / 16 GB / 24+ GB)

| Mac-RAM | Bestes Alltagsmodell | Größeres MoE-Modell | Hinweise |
|---|---|---|---|
| **8 GB Mac** (Intel oder M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) oder **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, automatischer Hot-Expert-Pool) | Kontext bei 8K-32K halten für optimale Reaktionszeit. |
| **16 GB Mac** (älteres Intel MacBook Pro / iMac / Mac mini oder Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% im RAM) & **`Inkling-2-Mini`** (`6.63 GiB`, 100% im RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE, automatischer Hot-Expert-Pool) | Kein Swap-Thrashing dank `F_NOCACHE`-Bypass und `vm_statistics64`. |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Alle 3 Champions 100% im RAM | Bis zu `128K` / `256K` Kontext mit `BinKV-Q4`. |

---

## 4. Schnellinstallation (2 Optionen)

### Option A: 1-Zeilen-Installer (`tarkh-desktop` + `quanta_core`, empfohlen)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Trockenlauf ohne Änderungen auf der Festplatte:

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash -s -- --check
```

Tarkh Desktop starten:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Option B: Native Universal macOS App (`Tarkh.app`)

1. Lade **`Tarkh-macOS-universal.app.zip`** aus dem [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1) herunter.
2. Entpacke und verschiebe **`Tarkh.app`** nach `/Applications/`.
3. Entferne einmalig das Gatekeeper-Quarantäne-Flag im Terminal (nicht notarisierte Community-Beta):

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

4. Wähle in **Settings -> Language** eine der **16 unterstützten Sprachen**.

---

## 5. Älteren 16-GB-Mac als leisen Heim-WLAN-KI-Server nutzen

```bash
tarkh --lan --no-open
```

Stellt Tarkh inklusive automatischem Bearer-Token für Smartphones, Laptops und Coding-Agents (OpenCode, Claude Code, Cline, Roo) im lokalen WLAN bereit. Wähle **Eco** für leisen Lüfterbetrieb.

---

## 6. Selbst kompilieren auf macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Älterer Intel Mac vor 2013 (SSE4.2, kein AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Hilf uns beim Testen

Führe `quanta_core --doctor` aus und teile Mac-Modell, macOS-Version, getestetes Binary sowie gemessene `pp` / `tg` (`tok/s`) in den GitHub Issues.

Autor: Ruben Torney ([rubentorney.com](https://rubentorney.com))
