<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Ikon Aplikasi Monokrom Tarkh" />
</p>

<h1 align="center">Tarkh v2.4.3: Mesin AI Lokal Native, Seluler, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <a href="../es/README.md">Español</a> ·
  <a href="../pt/README.md">Português</a> ·
  <a href="../ru/README.md">Русский</a> ·
  <a href="../de/README.md">Deutsch</a> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <strong>Bahasa Indonesia</strong> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Unduh Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-To%20Be%20Announced%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — Segera Diumumkan (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="Protokol Benchmark Transparan v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Unduhan"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Hadirkan kecerdasan lokal kelas terdepan ke ponsel di saku Anda dan meja di depan Anda — tanpa GPU diskrit, tanpa cloud, tanpa DGX B200."***

**Tarkh v2.0** adalah mesin inferensi AI lokal C++20 sumber terbuka tanpa dependensi eksternal (`quanta_core`) beserta ekosistem multi-perangkat yang dibangun di atas format bobot mandiri pra-kemas perangkat keras **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — menjalankan **model 35B MoE, 26.1B penalaran berulang, 15B MoE, dan 4.17B dense dengan 0% pruning** secara native dan 100% luring di **Android**, **iPhone (iOS Beta)**, **Raspberry Pi 5 (`8 GB` & `16 GB`)**, serta **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(**Tarkh CLI** interaktif — **Segera Diumumkan (TBA)** untuk rilis mendatang.)*

<p align="center">
  <img src="../../../reports/v2/i18n/id/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 Ekosistem Inferensi Lokal Terpadu (Tarkh CLI — Segera Diumumkan)" /><br/>
  <sub><i>Catatan: Antarmuka terminal interaktif <b>Tarkh CLI</b> pada ringkasan ekosistem berstatus <b>Segera Diumumkan (TBA)</b> — ditunda dari rilis awal v2.0 untuk hadir di pembaruan berikutnya.</i></sub>
</p>

---

## Yang Baru di Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 & Perbaikan Markdown)

- **Otomatis `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: Menghemat **`-28.1%` hingga `-28.3%`** RAM KV (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) dengan **`3/3` needle akurat dan paritas SHA-256 100% bit-exact** di Galaxy S24 Ultra dan Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** hingga **`256K` pada `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (Exact 3-pass default).
- **Raspberry Pi 5 (`16 GB`, Stock OS & [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON di `256K` (`+32.3%` vs v0.1, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Perbaikan UI Markdown & 16 Bahasa**: Daftar bernomor (`1, 2, 3, 4`), blok kode `LTR` pada bahasa Arab `RTL`, serta tangkapan layar terbaru untuk seluruh 16 bahasa.

---

## Yang Baru di Tarkh v2.0

- **Format Native Mandiri `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: Berkas tunggal yang memuat bobot terkuantisasi vektor pra-kemas perangkat keras (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), embedding `INT8`, norm & router eksak `BF16/FP32`, tokenizer, dan konfigurasi model. Kernel native `NEON / SDOT / i8mm` (ARM64), **Prefill Hibrida Adreno 750 Vulkan 1.1 DP4A** (perpindahan CPU/GPU otomatis sadar-RAM), dan `AVX2` (x86-64) terverifikasi setara `0-ULP`. Keempat juara hadir dengan **0% pruning expert** dan **logit kosakata penuh 100% eksak**. Lihat [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **`TARKH-MFlashKV-Edge v2` Otomatis (`Block-16 BinKV-Q4` + Spill Unlinked Native Selaras `4 KiB` pada `f2fs` / `APFS`) — Tanpa Opt-In hingga `256K`**: Aktif **100% otomatis** di keempat model juara serta Android, iOS, Raspberry Pi 5, dan Tarkh Desktop — terbukti **bit-eksak `0-ULP` (`0.000000e+00`)** pada `MFlashKV` baru, interoperabilitas simpan/pulihkan `.kvcache`, pemotongan/pemulihan parsial, dan `128K`, dengan uji **Vault-7 Needle-in-a-Haystack `6,146` token** (`67%` dialirkan ke disk) yang mengingat persis `AMBER-FALCON-9421` dengan **amplifikasi baca `95.6×` lebih rendah** (`1,559.23 → 16.30 MiB`). Memangkas RAM KV `128K–256K` sebesar **`-84.1%` hingga `-90.3%`** — menghadirkan **35B MoE `256K` pertama di ponsel 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs `2,260 MiB`, **`-2.0 GiB` RAM**), `Qwen4-35B` `128K` pada **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) dan **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) di **Raspberry Pi 5 16 GB**, serta `Nanbeige4.3-3B` `128K` dengan **`-8.84 GiB` RAM** (`978.1 vs 10,032 MiB`). Dipadukan dengan **Lazy Geometric KV**, `.kvcache` persisten (`159 ms` S24 Ultra, `34.9 ms` Pi 5), dan **Auto-Compact (`80%` + `/compact`)**.
- **Quanta Hot-Expert RAM Pool Otomatis & Peningkatan Runtime Qwen4 v2.0 (Tanpa Opt-In, Nol Penurunan Kualitas)**: Di perangkat ber-RAM terbatas (`8–12 GB` Android/iPhone, Raspberry Pi 5 `8 GB`), `quanta_core` secara otomatis menyematkan expert MoE panas di RAM anonim (`RssAnon`) sambil mengalirkan expert dingin melalui bypass `::pread()` tanpa polusi cache (`POSIX_FADV_DONTNEED` di Linux/Android, `F_NOCACHE` + batas aman Jetsam ketat `os_proc_available_memory()` di iOS). Dipadukan dengan **`ThreadPool` work-stealing 20/80**, **cache RAM PLE `.tarkh` native dengan `::pread()` paralel `QD=6`**, dan **penskalaan router `token_alpha` EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` pada `K=6`). Di perangkat `>=16 GB`, model menetap 100% penuh di RAM tanpa overhead. **Tanpa flag CLI.**
- **Bundel Galeri Siap Pakai 1-Klik + Lazy Vision (`0 ms` / `0 MiB` saat Boot)**: Pasang bundel lengkap siap pakai dalam sekali ketuk dari **Tarkh Mobile** atau **Tarkh Desktop / Bridge Jarak Jauh USB-C** — **Bundel Siap Pakai 1-Klik `Qwen4-35B-A3B`** mencakup Base (`8.79 GiB`) + PLE `pread` (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, ViT 27 lapis)** dengan **`0 ms` penalti boot dan `0 MiB` RAM siaga** hingga gambar pertama dilampirkan. Keempat bundel menyertakan drafter lossless selaras (`DFLASH-2` / `EAGLE-3`) plus **Prompt-Lookup lossless** otomatis (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` bit-eksak).
- **Pencarian Web & Deep Research Harness V2 (Tanpa API Key, Diperkuat Anti-SSRF)**: Pencarian federasi multi-penyedia (`8` sumber Cepat / `12–16` sumber Deep Research) dengan pembersihan kueri penjaga entitas, gerbang topik ketat untuk sumber developer/riset (GitHub, Hacker News, arXiv hanya dipanggil bila relevan), pemeringkatan ulang kutipan halaman penuh Readability berbasis kueri, serta notifikasi native selesainya Deep Research di Android maupun Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` Rust Murni) & Pembaruan Seluler (16 Bahasa)**: Klien desktop Rust murni tanpa crate eksternal untuk **Linux, macOS, Windows & Raspberry Pi 5 (`8 GB` & `16 GB`)** dengan **Pairing USB-C 1-Ketuk**, **penutupan Desktop bersih** (nol proses yatim), **dukungan konteks jarak jauh `256K`**, kokpit diagnostik live, pengunduh Android **`ForegroundService`** yang dapat dilanjutkan, iOS `QuantaCore.xcframework` Beta, profil daya ringkas **`Eco / Balanced / Max`**, dan **Benchmark Perangkat Keras Komunitas opt-in (`hardware-bench.yml`)**. *(**Tarkh CLI** interaktif — **Segera Diumumkan (TBA)**.)*

---

## Galeri Tangkapan Layar Langsung (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-id-live.png" width="100%" alt="Ruang Kerja Langsung Android Tarkh v2.0 (Bahasa Indonesia)" /><br/>
      <sub><b>Seluler Langsung (Bahasa Indonesia)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Ruang Kerja Langsung Android Tarkh v2.0 (Français)" /><br/>
      <sub><b>Seluler Langsung (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Ruang Kerja Langsung Android Tarkh v2.0 (简体中文)" /><br/>
      <sub><b>Seluler Langsung (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-id-live.png" width="92%" alt="Tarkh Desktop v2.4.3 Ruang Kerja Langsung &amp; Kokpit Diagnostik (Bahasa Indonesia)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Rust Murni · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: Segera Diumumkan (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Empat Model Juara Tarkh v2.0 Tetap

Keempat model juara menerapkan **0% pruning expert**, **logit kosakata penuh 100% eksak** (tanpa pemotongan kosakata lossy), dan bobot terpadu **`TARKH001` (`TVQ + PV-Tuning`)**:

| Model Unggulan | Arsitektur | Bundel Siap Pakai 1-Klik | bpw Efektif | Drafter Pendamping | Fidelitas 6-Domain vs BF16 | **Tool-Calling Langsung (16 Tugas)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% pruning) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(setara `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (`K=8` Eksak) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(vs `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% pruning) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(setara `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Dense | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Mengapa Tarkh v2.0 merilis build full-TVQ `8.79 GiB` untuk `Qwen4-35B-A3B` (tanpa varian `S` 1-bit yang lossy):** Dalam audit kualitas kami, eksperimen `Qwen4-S` (`7.52 GiB`) ber-expert dingin 1-bit menurunkan `GSM8K` dari `73.0%` menjadi `10.0%` sehingga dikarantina dari v2.0. Alih-alih mengorbankan kualitas, Tarkh v2.0 merilis satu build Qwen4 tanpa kompromi **`8.79 GiB` `TVQ2 + PV-Tuning`** yang dipasangkan dengan **Quanta Hot-Expert RAM Pool** otomatis (`0%` penurunan kualitas) untuk ponsel 12 GB dan Pi 5 8–16 GB, sekaligus merekomendasikan **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** untuk ponsel 8 GB. Varian ringkas `S` yang lolos gerbang kualitas (`>=1.5 bpw` `TVQ1.5`, melindungi expert kode & matematika) ditargetkan untuk v2.1; lihat [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Anatomi Kuantisasi Presisi Campuran Eksak per Peran

Karena setiap peran tensor memiliki sensitivitas berbeda, Tarkh v2.0 mengalokasikan presisi secara eksplisit menurut peran — diungkapkan sepenuhnya langsung dari header `TARKH001` tiap berkas:

<p align="center">
  <img src="../../../reports/v2/i18n/id/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 Anatomi Kuantisasi Presisi Campuran Eksak per Peran" />
</p>

---

## 2. Kualitas Multi-Benchmark, Batas Pareto & Tool-Calling vs Target Referensi Andal

> **Filosofi evaluasi:** Tujuan kami **bukan** untuk "mengalahkan" Unsloth, Bartowski, atau llama.cpp. Kami menggunakan checkpoint presisi penuh **BF16 / Q8_0** dan GGUF komunitas mapan (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, resmi **`Q4_K_M` / `Q3_K_M`**) sebagai **target referensi kualitas yang andal** pada paket deterministik tetap yang persis sama (`seed=42`, `sha256=e5a5ec12...`) — memberikan tolok ukur jujur dan dapat diverifikasi atas seberapa besar fidelitas yang dipertahankan Tarkh v2.0 dalam batas RAM smartphone dan Raspberry Pi. Laporan multi-benchmark lengkap & tabel `± SE` eksak: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Alat reproduksi terbuka: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/id/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 Batas Pareto Seluler: Kualitas 4-Benchmark vs Jejak RAM Aktif" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/id/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 Kualitas Multi-Benchmark vs BF16 dan GGUF Komunitas" />
</p>

### Ringkasan Kualitas Utama (`Paket Tetap seed=42`, `temp=0.0`, Full Vocab Eksak)

Tugas generatif (`GSM8K`, `HumanEval`, `Tool-Calling 16 Tugas`) untuk Tarkh v2.0 dijalankan langsung pada runtime C++20 **`quanta_core`** asli yang membaca berkas `.tarkh` tetap:

| Keluarga Model | Varian | Ukuran Aktif | MMLU (`1,140`) | Rerata 4-Bench | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Call 16 Tugas** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(plafon)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref.)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(ref. ringkas)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(plafon)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref.)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(ref. ringkas)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Resmi `BF16` *(plafon)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Resmi `Q4_K_M` *(ref.)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(ref. ringkas)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Resmi `BF16` *(plafon)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Resmi `Q4_K_M` *(ref.)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Komunitas `Q3_K_M` *(ref. ringkas)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Rincian lengkap `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, batas `± SE`, kesesuaian pilihan, dan catatan metodologi (`†` penajaman imatrix WikiText-2, `‡` penyelarasan BOS per potongan) diterbitkan di [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) dan [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/id/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 Tool-Calling Multibahasa Langsung &amp; Ukuran vs Target Referensi" />
</p>

<!-- KL_TABLE_START -->
### Fidelitas Distribusi (`Divergensi KL` vs Target Referensi `BF16` / `Q8_0`)

Untuk mengukur fidelitas kompresi bobot secara transparan tanpa memilih-milih hasil, kami melaporkan **Divergensi KL** (`KL(P_ref || P_quant)`) dan **Kecocokan Top-1** pada teks uji bersanding dengan baseline GGUF komunitas mapan (`llama-perplexity --kl-divergence` pada set uji `wikitext-2-raw-v1`):

| Keluarga Model | Varian | Jejak | Basis Referensi | Divergensi KL (`↓` lebih kecil lebih dekat) | Kecocokan Top-1 | Tool-Calling 16 Tugas |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(target ref.)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(ref. ringkas)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(target ref.)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(ref. ringkas)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Resmi `Q4_K_M` *(target ref.)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(ref. ringkas)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Resmi `Q4_K_M` *(target ref.)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Komunitas `Q3_K_M` *(ref. ringkas)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Catatan: KL `6-dom` diukur terhadap `BF16` penuh di 6 domain uji terpisah (prosa, kode, matematika, JSON, alat, multibahasa) dengan simulasi aktivasi `INT8` saat runtime (`a8=True`). KL `WT2` diukur pada set uji `wikitext-2-raw-v1` (potongan `512` token, paruh kedua dinilai, sesuai `llama-perplexity --kl-divergence`). `*` Bobot residen Qwen4-35B sebesar `8.79 GiB` + `5.07 GiB` tabel PLE `::pread()` tanpa readahead.*
<!-- KL_TABLE_END -->

---

## 3. Benchmark Perangkat Keras yang Reprodusibel (`Protokol Transparan v2.0` & Sesi Nyata)

Setiap benchmark di bawah ini memisahkan prefill (`pp`) dari decode (`tg`) secara ketat, tidak pernah menghitung token draf yang ditolak, mengungkapkan SHA256 biner/model secara eksak, RAM/swap, pembacaan termal, perbandingan Plain `B=1` vs Spekulatif Lossless, serta **skala multi-konteks unik tanpa pengulangan dengan gerbang uji ingatan faktual Needle-in-a-Haystack 3-bidang**.

<p align="center">
  <img src="../../../reports/v2/i18n/id/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Benchmark Multi-Konteks Transparan Tarkh v2.0 pada Galaxy S24 Ultra dan Raspberry Pi 5" />
</p>

<!-- HW_TABLE_START -->
### A. Skala Konsolidasi 4-Model di Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (Otomatis Tanpa Opt-In)

Diukur pada **Galaxy S24 Ultra berpendingin kipas (`12 GB`, 2× Kipas Aktif, Gerbang Dingin 4-Sensor `batt 27.0–31.4 °C`)** dengan **tanpa flag opt-in**: `TARKH-MFlashKV-Edge v2` otomatis (`Block-16 BinKV-Q4` + spill unlinked native selaras `4 KiB` pada `f2fs`/`APFS`), **paritas bit-eksak `0-ULP` (`0.000000e+00`)** terbukti di keempat model `.tarkh`, dan **Vault-7 Needle-in-a-Haystack `6,146` token (`67%` dialirkan ke disk)** mengingat persis `AMBER-FALCON-9421` dengan **amplifikasi baca `95.6×` lebih rendah** (`1,559.23 → 16.30 MiB`):

| Juara (`0%` pruning, Bundel 1-Klik) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · RAM KV) | `256K` (`pp \| tg` · RAM KV) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — MoE 35B 256K pertama di ponsel 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, `K=8` Eksak) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — sebelumnya mustahil di 12 GB!) | — |

- **Puncak Domain Langsung di Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** JSON terstruktur / **`22.7 t/s`** Kode; **`GSM8K-50 = 94.0%`** & **`26/26 (100% TC16 + Math10)`** dengan `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Otomatis)**: **`Qwen4-35B-A3B`** bertahan di **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** mencapai **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** bertahan di **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), Baseline Plain `B=1` & Sesi Multi-Giliran Langsung

| Juara (`0%` pruning, full vocab eksak) | Perangkat | Decode / Prefill Plain `B=1` (t/s) | Spekulatif Lossless / Sorotan Langsung | Multi-Konteks Terverifikasi + Needle `3/3` | Laporan |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON langsung / **`22.7`** Kode (`41.76` puncak protokol) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Kode / **`10.58`** ringkasan Desktop langsung | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` stabil, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Giliran 1 aplikasi langsung | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** berkelanjutan (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(puncak `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` puncak JSON, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(puncak `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Kode (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **Validasi EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` (`Qwen4-35B-A3B`):** Tervalidasi pada **`94.0%` di `GSM8K-50`** dan **`26/26 (100% TC16 + Math10)`** dibanding `25/26` naif — mengurangi pembacaan UFS hingga `-27%` sambil mempertahankan **`pp 59.9 / tg 17.0 t/s` pada `128K`** dan **`pp 49.9 / tg 11.2 t/s` pada `256K`** di **Galaxy S24 Ultra**, serta **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` murni `B=1` / `7.96 t/s` JSON `128K`** di **Raspberry Pi 5 (`16 GB`)**.

### Reproduksi di Perangkat Anda Sendiri (1 Perintah)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Smartphone Android via USB-C (mis. Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Benchmark Perangkat Keras Komunitas Opt-In & Profil Perangkat Otomatis

Jalankan `./quanta_core --model <model.tarkh> --bench-report` (atau ketuk **Bagikan benchmark saya (GitHub)** di Tarkh Mobile / Desktop) untuk mengirimkan laporan JSON anonim (`tarkh-bench-report-v2` — perangkat/SoC eksak, sensor termal, batas frekuensi CPU, level baterai, profil cache KV/MFlashKV & pewaktuan; nol prompt, nol data pribadi) melalui [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). Telemetri komunitas memasok profil penyetelan otomatis per perangkat di berbagai flagship Android, iPhone, Pixel, Raspberry Pi 5, dan Chromebook — menjaga kontrol pengguna tetap rapi (**`Eco / Balanced / Max`**) tanpa kerumitan flag CLI.

---

## 4. Antarmuka & Mulai Cepat

### A. Tarkh Desktop v2.4.3 (Rust Murni · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Biner Rust murni **`1.7 MiB`** tanpa dependensi yang terhubung via USB-C (Pairing 1-Ketuk) ke ponsel Anda, LAN ke Raspberry Pi 5 (`8 GB` & `16 GB`), atau langsung ke `quanta_core` lokal — lengkap dengan `~/TarkhWorkspace` terisolasi, **Bundel Galeri Siap Pakai 1-Klik** (termasuk unduhan ponsel jarak jauh via USB-C), **dukungan konteks jarak jauh `256K`**, **penutupan Desktop bersih** (nol proses anak yatim), **Web Search & Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, pelaporan Benchmark & Bug GitHub 1-Klik, kokpit diagnostik live (grafik decode, MHz per inti, RAM KV, Watt/°C), **Lazy Vision (`mmproj`, boot `0 ms`/`0 MiB`)**, serta antarmuka 16 bahasa + STT opsional:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Panduan Desktop lengkap (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. Aplikasi Android, iPhone / iOS Beta & Raspberry Pi 5

- **Android (`quanta_app/`)**: Unduh **`Tarkh-v2.0-arm64.apk`** dari [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), buka **Model → Juara Tarkh v2**, lalu ketuk **Unduh Bundel** untuk **Bundel Galeri Siap Pakai 1-Klik** (unduhan `ForegroundService` yang dapat dilanjutkan — bundel Qwen4 otomatis menyertakan Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** pada `0 ms`/`0 MiB` siaga). Lihat [docs/APP-GUIDE.md](../../APP-GUIDE.md) dan [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Beta)**: Bangun `QuantaCore.xcframework` secara native melalui `bin/build-ios-experimental.sh` — dukungan penuh mesin `.tarkh` dengan Quanta Hot-Expert RAM Pool otomatis (penjaga Jetsam ketat `os_proc_available_memory()`) dan **`TARKH-MFlashKV-Edge v2`** otomatis (spill unlinked selaras `4 KiB` pada `APFS`). Lihat [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: Pemasang 1 perintah `bash bin/install-raspberry-pi.sh` atau `quanta_core --serve` lokal + `tarkh-desktop` (termasuk `TARKH-MFlashKV-Edge v2` otomatis — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap di Pi 5 16 GB). Lihat [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md).

### C. Tarkh CLI — Segera Diumumkan (TBA)

Obrolan terminal interaktif (**Tarkh CLI**) ditunda dari Tarkh v2.0 dan akan kembali pada rilis mendatang (**Segera Diumumkan / TBA**). Di v2.0, gunakan **Tarkh Mobile**, **Tarkh Desktop**, atau server lokal kompatibel OpenAI (`quanta_core --serve`). Lihat [docs/ROADMAP.md](../../ROADMAP.md).

---

## Indeks Dokumentasi

| Panduan | Deskripsi |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Laporan Kualitas Multi-Benchmark & Pareto Seluler** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Protokol evaluasi kualitas deterministik terbuka (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | Format `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool & arsitektur KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Protokol lengkap kualitas, divergensi KL, tool-calling 16 tugas & kecepatan transparan |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Panduan Tarkh Desktop v2.4.3 (Linux, macOS, Windows & Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | Panduan aplikasi seluler Android (16 bahasa, Deep Research V2, Auto-Compact, Vision 1-ketuk, profil) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | Ubah ponsel Anda menjadi server AI USB-C / LAN / Bluetooth dengan Pairing 1-Ketuk |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | Pengaturan native Raspberry Pi 5 (8 GB & 16 GB), angka nyata & penyetelan Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | Build `.tarkh` native `QuantaCore.xcframework` iPhone / iOS & panduan aman Jetsam |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Panduan praktis pendinginan meja pasif/aktif untuk inferensi smartphone berkelanjutan |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Spesifikasi Protokol Benchmark Transparan Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Peta jalan Tarkh v2.x (`Tarkh CLI` TBA, kecepatan v2.1 & varian ringkas teruji kualitas, profil otomatis) |

---

## Lisensi

Tarkh v2.0 menggunakan **Lisensi Ganda Sumber Terbuka + Komersial** yang transparan (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Mesin, Seluler & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Berlisensi ganda di bawah **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% gratis dan sumber terbuka bagi individu, peneliti, dan proyek sumber terbuka kompatibel AGPL) **ATAU** **[Lisensi Komersial & OEM Tarkh](../../../COMMERCIAL-LICENSE.md)** (untuk aplikasi sumber tertutup, penyematan App Store iOS/Android, pra-instalasi OEM/SoC, atau integrasi SDK komersial).
- **Protokol Benchmark Transparan, Dokumentasi & Spesifikasi `TARKH001` (`benchmarks/`, `docs/`)**: Berlisensi permisif di bawah **[Apache-2.0](../../../benchmarks/LICENSE)** agar siapa pun bebas mengaudit, mereproduksi, dan membangun perkakas yang kompatibel.
- **Bobot Model (`RTorney/*` di Hugging Face)**: Bobot terkuantisasi turunan mempertahankan lisensi model hulu masing-masing (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Kontribusi & Atribusi**: Lihat [CLA.md](../../../CLA.md) dan [NOTICE](../../../NOTICE).

---

## Baru di v2.2.1: Studio Dokumen, Browser In-App, Dikte Berkelanjutan & Kunci 16 Bahasa

- **Studio Dokumen (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: pratinjau langsung dokumen A4, tabel Excel, dan slide 16:9 di dalam aplikasi sebelum ekspor, serta baca lampiran langsung di Tarkh.
- **Sumber dapat diklik & browser web in-app**: sitasi `[1]`, tautan Markdown, dan bilah sumber Pencarian Web / Deep Research terbuka langsung di dalam Tarkh dan mudah ditutup dengan satu ketukan.
- **Dikte berkelanjutan dengan henti manual**: tetap merekam saat jeda alami hingga Anda mengetuk tombol mikrofon lagi.
- **Kunci bahasa respons (16 bahasa)**: menjaga jawaban tetap sesuai bahasa aplikasi meski sumber web dominan berbahasa Inggris.
- **Pelindung termal & frekuensi laptop tanpa root (Desktop)**: mendeteksi laptop secara otomatis untuk menjaga suhu tetap dingin.
