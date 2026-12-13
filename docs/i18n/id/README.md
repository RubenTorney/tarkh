<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Ikon Aplikasi Monokrom Tarkh" />
</p>

<h1 align="center">Tarkh — Mesin AI Lokal Privat di Perangkat, Aplikasi Seluler, Desktop &amp; Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <b>Bahasa Indonesia</b> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** adalah ekosistem AI privat yang mandiri, ditenagai oleh mesin inferensi C++20 ARM64 tanpa ketergantungan eksternal (`quanta_core/`, `2.2 MiB`), aplikasi Android monokrom bergaya Swiss (`quanta_app/`, APK ARM64 ramping `19.68 MB`), **USB-C Web UI** tertanam tanpa instalasi, **aplikasi Rust murni `tarkh-desktop` (biner statis `700–747 KB`)**, serta akselerasi **native Raspberry Pi 5 (16 GB)** — dilengkapi **empat arsitektur C++20 native**, **Galeri Model Seluler terkurasi yang mengungguli Unsloth Dynamic 2.0**, **penguncian RAM UMA non-swap Vulkan KGSL (`0.0 MiB` swap)**, **Continuity via USB-C / Bluetooth**, **tanpa panggilan cloud, dan tanpa API key**:

1. **`Nanbeige4.3-3B` (BARU: Mesin Looped 44L Native + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): Model tanpa pemangkasan (zero-pruning) `2.46 GiB` `Mobile-GSQ-Q4_0` + drafter block-8 DFlash2 terkemas awal `469 MiB` (boot `0.01 s`, lossless `0-ULP`) yang mencapai **`80.42%` makro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** di Galaxy S24 Ultra, dan **`6.61 tok/s`** di Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` 0%-Pruned + Vision Native + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): Kualitas langsung **`8.9 / 10`** pada **Galaxy S24 Ultra 12 GB** standar (kunci Vulkan KGSL `6.06 GiB` + MTP Dec-7 `SymQ2` `246 MiB` → **`10.91 tok/s`** Python / **`15.08 tok/s`** Edit Kode `2.21×`), **`15.20 tok/s` CLI / `14.41 tok/s` SSE langsung secara native di Raspberry Pi 5 (16 GB)** (`+95%` dibanding `v4`, `0` swap), ditambah sakelar **Qwen4 Vision** native `quanta_core --mmproj` (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` 0%-Pruned)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): Mengunci 100% `5.74 GiB` di RAM Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**) hingga mencapai **`24.13 tok/s`** konteks pendek · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** melalui MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (`128K` KV `Q4_0` Menetap di RAM)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): MoE berulang ringkas `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** dengan `0 MiB` tumpahan ke disk) + paket LoRA Self-Speculative 1-pass opsional (penerimaan eksak `89.5%–92.6%`).
5. **Tarkh Mobile Agent Gallery (10+ Model Terlatih di Bawah 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): GGUF seluler hasil distilasi & pelatihan QAT (`0.40–5.03 GB`) di seluruh lini Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5, serta `Tarkh-Slides-0.8B` (PPTX luring), mengalahkan Unsloth Dynamic 2.0 resmi sebesar **`+11.6` hingga `+35.6` poin TPAI** pada ukuran setara atau lebih kecil.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Sorotan Rilis Tarkh v1.3.1" />
</p>

---

## Yang Baru di `v1.3.0`

- **Mesin `Nanbeige4.3-3B` Looped 44L Native (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Transformer berulang 22×2 penuh (`44` lapisan logis) dengan kernel `148× TileQ4_0_4r` NEON SDOT / `i8mm` + decoding spekulatif DFlash2 block-8 terkemas awal `DF2P` (boot `0.01 s`, lossless `0-ULP`) — **`19.9 tok/s`** di Galaxy S24 Ultra (`3.67×` dibanding `B=1`) dan **`6.61 tok/s`** di Raspberry Pi 5 (`3.46×`).
- **Dukungan Native Raspberry Pi 5 (16 GB) & Mesin Turbo `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` pemangkasan) mencapai puncak **`15.20 tok/s`** CLI dan **`14.41 tok/s`** HTTP SSE langsung (`0.32 s` TTFT, penerimaan MTP `77.5%–87.5%`, `0` swap) pada Pi 5 ARM Cortex-A76 standar (`2.4 GHz`) melalui kernel DOTPROD block-interleaved, perutean Flat-6 MoE, `lm_head` malas 3-tahap, dan sinkronisasi KV prompt penuh untuk MTP di sisi server. Dilengkapi skrip penginstal 1-perintah [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) dan biner statis musl prabangun untuk `aarch64` (`684 KB`) & `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` Rust Murni (Biner Linux Statis `700 KB`, Tanpa Crate Eksternal)**: Ruang kerja desktop 3-panel monokrom bergaya Swiss & gateway OpenAI dengan **telemetri langsung `⚡ KV Cache %`**, Think OFF sebagai bawaan, penyematan konteks `@file`, isolasi ruang kerja folder sementara yang bersih, dan koneksi 1-klik ke ponsel Anda (USB-C / Bluetooth), Raspberry Pi 5, atau `quanta_core` lokal.
- **USB-C Web UI Tertanam yang Ditingkatkan + Galeri Model Bawaan**: Hubungkan ponsel Anda ke PC mana pun lewat USB-C dan buka `http://127.0.0.1:8080/` — tanpa instalasi, spanduk membulat mengambang bergaya monokrom Swiss, mode terang/gelap penuh, serta **Galeri 11 model** tertanam untuk meninjau/beralih model langsung dari peramban Anda.
- **Tarkh Continuity 2-Mode yang Disederhanakan (`[ Host | Client ]`)**: Hubungkan dua perangkat Android (misalnya Galaxy S24 Ultra → Galaxy Tab) melalui **Bluetooth Classic SPP / BLE** — hemat baterai, tanpa menguras daya hotspot Wi-Fi, dan tetap berfungsi bahkan dalam Mode Pesawat.
- **Qwen4-35B Vision Native (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Dukungan ViT 27L `mmproj-Qwen4-35B-A3B-Q8_0.gguf` bawaan langsung di dalam `quanta_core` (`2.93 s` pengkodean gambar di Pi 5) dengan tombol sakelar Vision 1-ketuk di kolom komposer.
- **Penguncian RAM UMA Non-Swap Vulkan KGSL (`--vk-lock`)**: Mengunci `4.5–6.06 GiB` dalam memori UMA `HOST_CACHED` driver GPU pada Android tanpa root (`VmSwap = 0.0 MiB`, throughput `+31.5%` hingga `+53.4%`, TTFT `2.8×–4.5×` lebih cepat).
- **Pelestarian Konteks Multi-Giliran & Hasil Pencarian Web**: Menjaga fakta pencarian web, titik pemeriksaan prefiks KV, dan giliran yang dihentikan tetap utuh di seluruh prompt lanjutan tanpa pencarian ulang yang berlebihan.
- **Apple Silicon (macOS / iOS — *Build eksperimental · siap diuji*)**: C-ABI dalam proses (`QuantaCore.xcframework`) telah dikompilasi dan diverifikasi pada CI `macos-15` di keempat mesin (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). Lihat [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Antarmuka Baru & Rekaman Langsung `1.0×` Waktu Nyata

### 1. Raspberry Pi 5 (16 GB) Native — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` Pruned) pada `15.20 tok/s` CLI / `14.41 tok/s` SSE Langsung

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB melakukan streaming Qwen4-35B-A3B 0%-pruned secara langsung pada 14.41 tok/s (waktu nyata 1.0x, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE Langsung Waktu Nyata 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> streaming langsung pada <code>14.41 tok/s</code> server (<code>0.32 s</code> TTFT, penerimaan MTP <code>77.5%</code>, puncak CLI <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Tonton MP4 Telemetri 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Tonton Film Peluncuran Lengkap v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Peningkatan Kecepatan Qwen4-35B-A3B 0% Pruned quanta_core v4 ke v6.3 pada Raspberry Pi 5" />
</p>

### 2. USB-C Web UI Tanpa Instalasi & Galeri Model Tertanam (Disajikan Langsung oleh Ponsel Anda)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI Mode Terang dengan spanduk membulat mengambang" /></a><br/>
      <sub><b>USB-C Web UI (Mode Terang)</b> — Ruang kerja peramban tanpa instalasi melalui USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Tonton MP4 Langsung 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Galeri Model Bawaan di Tarkh v1.3.1 USB-C Web UI" /><br/>
      <sub><b>Galeri Model Web Bawaan</b> — Telusuri &amp; ganti model seluler Tarkh langsung dari peramban PC Anda (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Mode Gelap</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` Rust Murni (Biner Statis `700 KB`, Telemetri `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Mode Terang dengan telemetri KV Cache" /></a><br/>
      <sub><b>Tarkh Desktop (Mode Terang)</b> — Ruang kerja 3-panel + <code>⚡ KV Cache %</code> langsung · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Tonton MP4 Langsung 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Mode Gelap Obsidian" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Rust std murni, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Dokumentasi Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. UI Aplikasi Android Tarkh Baru (APK ARM64 Ramping `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Hub Model Android Tarkh v1.3.1 dan Galeri Sadar-RAM" /><br/>
      <sub><b>Models Hub Sadar-RAM</b> — Otomatis menyesuaikan perangkat 6–24 GB dengan lencana kapabilitas langsung</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 Berbagi Komputasi via USB-C dan Bluetooth" /><br/>
      <sub><b>Berbagi Komputasi (USB-C &amp; BT)</b> — 1-ketuk untuk OpenCode, Cline, Claude Code &amp; Web UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="UI Obrolan Obsidian Dark Tarkh v1.3.1" /><br/>
      <sub><b>Ruang Kerja Obsidian Dark</b> — Obrolan luring, sakelar Vision, ekspor PDF/PPTX &amp; Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Tolok Ukur Kualitas & Kecepatan

Dibangun secara native ke dalam `quanta_core/nanbeige.hpp` (`22×2 = 44` lapisan berulang, `TileQ4_0_4r` + drafter `DF2P` DFlash2 block-8, `0%` pemangkasan, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Perbandingan Nanbeige4.3-3B Tarkh Boost vs Basis Resmi pada 5 Tolok Ukur" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Kecepatan Nanbeige4.3-3B Tarkh Boost pada Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Kecepatan Nanbeige4.3-3B Tarkh Boost pada Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh Mobile Agent Gallery vs. Unsloth Dynamic 2.0 Resmi

Setiap agen ringkas di [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) dilatih menggunakan alur distilasi sadar-kuantisasi (QAT) & model-soup milik Tarkh serta diuji secara langsung head-to-head melawan GGUF Unsloth Dynamic 2.0 resmi (tonton juga [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Kurva Pareto Tarkh Mobile Agent Gallery vs Unsloth Dynamic 2.0 Resmi" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Skor Tolok Ukur Head-to-Head Langsung vs Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="Pembuktian Lintas Arsitektur pada 10 Keluarga Model" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tolok Ukur Model PPTX Perusahaan Luring Tarkh-Slides" />
</p>

---

## Jajaran Model (100% Selaras dengan Hugging Face)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Baru di `v1.3.0`)*

| Artefak (Tersedia di HF) | Ukuran | Pemangkasan | Kualitas 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` lossless** | Boot `0.01 s` · `acc 66–77%` | Boot `0.01 s` · verifikasi `520 ms` |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (`0 MiB` RAM untuk tabel n-gram 160M baris) + Native Dec-7 MTP / DFlash2 / Vision Native (`quanta_core/qwen4_vision.hpp`):

| Model / Pendamping (Tersedia di HF) | Disk / RAM Aktif | Pemangkasan | Kualitas (`Langsung` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% pruned)* | **`10.91`** Python · **`15.08`** Edit (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE Langsung (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Cocok untuk ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, RAM `3.53 GiB`) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Ponsel 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` di RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% bit-exact** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | Drafter MTP Seluler yang Direkomendasikan |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% bit-exact** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · draft `23.6 ms`) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Vision Native / DF2 | Vision 1-ketuk (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** encode ViT 256×256 di Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Model / Pendamping (Tersedia di HF) | Ukuran / RAM Aktif | Pemangkasan / `K` | Blind KLD | S24 Ultra Pendek / `16K` / `32K` (`0` swap) | Kualitas Langsung | Perangkat Target |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Flagship 12 GB — Juara Coding & `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Ponsel 12 GB — Kecepatan Murni Puncak** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | Prefetcher expert 2-lapisan | Lossless | Prefetcher streaming opsional |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Model / Pendamping (Tersedia di HF) | Ukuran | Pemangkasan / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` spill) | Perangkat Target |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(sisa `5.18 GiB`)* | **Ponsel 6–12 GB (Kecepatan `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(sisa `4.97 GiB`)* | **Ponsel 8–12 GB (Kualitas Ringkas)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` di RTX 3090 | *Khusus 16 GB+* | **Ponsel 16 GB+, Pi 5, GPU Desktop** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% lossless** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Rollback KV SWA bit-exact | Opsional `--self-spec-lora` |

---

### 5. Galeri Agen Seluler Sub-5B Terkurasi — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Baru di `v1.3.0`)*

| Model (1-Ketuk di Tarkh Models Hub &amp; Galeri Web USB-C) | Ukuran | Skor Unggulan vs. Unsloth Dynamic 2.0 | Kelas RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — mengalahkan Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · agen hibrida ringkas | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` hingga `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Arsitektur Continuity & Compute (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Arsitektur Continuity Tarkh v1.3.1 — USB-C Web UI, Pairing Tablet Bluetooth, Tarkh Desktop, dan Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Penskalaan Konteks Panjang MSA-2 dan QSA Tarkh v1.3.1 pada Samsung Galaxy S24 Ultra" />
</p>

- **Panduan Pengguna Aplikasi Lengkap**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **Compute Server (USB-C Web UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 `15.20 tok/s` + Nanbeige `6.61 tok/s` Native + Gateway)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **Klien Berat Rust Murni (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Build eksperimental · siap diuji*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Pasang & Jalankan dalam 60 Detik

1. **Aplikasi Android (APK ARM64 Ramping `19.68 MB`)**: Unduh `Tarkh-v1.3.1-arm64.apk` dari [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (auto-dispatch Dual-ISA `i8mm` + ARM64 portabel).
2. **Tambahkan Model (Galeri atau Folder Drop Zero-Copy)**: Telusuri **Tarkh → Models** untuk mengunduh dari galeri sadar-RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), atau letakkan file `.gguf` langsung ke `/Android/media/dev.quanta.quanta_app/models/` lalu ketuk **Rescan**.
3. **Hubungkan PC, Tablet, atau Raspberry Pi 5**:
   - **USB-C Web UI (Tanpa Instalasi)**: Hubungkan ponsel via USB-C, jalankan `adb forward tcp:8080 tcp:8080`, lalu buka `http://127.0.0.1:8080/` di peramban desktop mana pun.
   - **Tarkh Desktop (Biner Linux statis `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (Ponsel ↔ Tablet / PC)**: Buka **Tarkh Continuity (`Host | Client`)** atau jalankan `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: Jalankan `./bin/install-raspberry-pi.sh` atau luncurkan `quanta_core` secara native (`15.20 tok/s` CLI / `14.41 tok/s` SSE langsung Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Membangun dari Sumber & Gerbang Verifikasi

```bash
# 1. Bangun mesin Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Jalankan uji unit C++20 di host (35/35 kernel + Nanbeige looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Verifikasi sintaks C-ABI Apple Silicon, bridge Bluetooth TKBT & uji mandiri Tarkh Desktop Rust murni
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Jalankan analisis statis Flutter (0 masalah), rangkaian uji (75/75 LULUS), dan build APK ARM64 ramping <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
