# Panduan Tarkh untuk macOS (Apple Silicon M1-M4 & Mac Intel x86_64 Lama, 8 GB / 16 GB+)

**Bahasa (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | **Bahasa Indonesia** | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **Beta Komunitas macOS (`v2.4.1-macos-beta.1` pada branch `feat/macos-intel-universal`)**
> Jalankan model MoE Tarkh `.tarkh` 15B hingga 35B (0% dipangkas) 100% offline di **Apple Silicon (M1-M4)**, **Mac Intel lama 2013-2020 (8 GB / 16 GB+)**, dan **Mac Intel pra-2013**. Tanpa Python, tanpa Docker, tanpa kunci cloud, dengan **semua 16 bahasa antarmuka** terpasang di **Tarkh Desktop** dan **Tarkh.app**.

- **Unduh Biner Beta macOS:** [Pre-Release GitHub `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Bagikan Benchmark & Masukan:** [Issue Benchmark Hardware](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Laporkan Bug / Masukan](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Tangkapan Layar Asli Antarmuka macOS

Tarkh di macOS menghadirkan antarmuka Swiss-monokrom yang sama persis, Cockpit Diagnostik langsung, Galeri Model 1-Klik, Gateway IDE, Server Wi-Fi LAN, dan 16 bahasa seperti di Linux, Windows, Android, dan Raspberry Pi 5.

### Ruang Kerja Paper Light & Cockpit Diagnostik Langsung (macOS)
![Tarkh Desktop di macOS - Ruang Kerja dan Cockpit](../../assets/screenshots/macos-desktop-cockpit.png)

### Mesin Lokal `quanta_core`, Batas Memori Aman & Profil Eco / Balanced / Max
![Tarkh Desktop di macOS - Mesin Lokal quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### Galeri Model 1-Klik (Juara Tarkh v2)
![Tarkh Desktop di macOS - Galeri Model](../../assets/screenshots/macos-desktop-gallery.png)

### Gateway IDE & Server Wi-Fi Lokal (LAN)
![Tarkh Desktop di macOS - Gateway IDE dan LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### Mode Gelap Obsidian & Pengalih 16 Bahasa Langsung
![Tarkh Desktop di macOS - Mode Gelap Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop di macOS - Antarmuka Multibahasa](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Mac Mana dan Biner Mana?

| Generasi Mac | Arsitektur CPU & ISA | macOS Minimum | Biner Rekomendasi |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (atau Universal) |
| **Mac Intel Lama (2013-2020: Haswell ke Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (atau Universal) |
| **Mac Intel Pra-2013 (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, tanpa AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Paket Universal Mac (Intel 2013+ & Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Model Rekomendasi Berdasarkan RAM Mac (8 GB / 16 GB / 24+ GB)

| RAM Mac | Model Harian Terbaik | Model MoE Lebih Besar | Catatan |
|---|---|---|---|
| **Mac 8 GB** | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) atau **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, Hot-Expert Pool otomatis) | Gunakan konteks 8K-32K. |
| **Mac 16 GB** | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% di RAM) & **`Inkling-2-Mini`** (`6.63 GiB`, 100% di RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE, Hot-Expert Pool otomatis) | Bebas swap thrashing berkat `F_NOCACHE` dan `vm_statistics64`. |
| **Mac 24 GB - 64+ GB** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Semua 3 juara 100% di RAM | Konteks hingga `128K` / `256K` dengan `BinKV-Q4`. |

---

## 4. Instalasi Cepat (2 Opsi)

### Opsi A: Installer 1 Baris (`tarkh-desktop` + `quanta_core`, Disarankan)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Jalankan Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Opsi B: Aplikasi Native Universal macOS (`Tarkh.app`)

1. Unduh **`Tarkh-macOS-universal.app.zip`** dari [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Ekstrak dan pindahkan **`Tarkh.app`** ke `/Applications/`.
3. Hapus karantina Gatekeeper sekali di Terminal:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. Jadikan Mac 16 GB Lama sebagai Server AI Wi-Fi Rumah yang Senyap

```bash
tarkh --lan --no-open
```

Bagikan Tarkh ke ponsel, laptop, dan agen pemrograman (OpenCode, Claude Code, Cline, Roo) melalui Wi-Fi lokal dengan token Bearer otomatis.

---

## 6. Kompilasi dari Sumber di macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac Pra-2013 (SSE4.2, tanpa AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Bantu Kami Menguji

Jalankan `quanta_core --doctor` dan bagikan model Mac, versi macOS, biner yang diuji, serta hasil `pp` / `tg` (`tok/s`) di GitHub Issues.

Penulis: Ruben Torney ([rubentorney.com](https://rubentorney.com))
