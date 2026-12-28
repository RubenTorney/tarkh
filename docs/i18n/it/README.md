<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Icona monocromatica app Tarkh" />
</p>

<h1 align="center">Tarkh v2.4.3: Motore IA Locale Nativo, Mobile, Desktop &amp; Raspberry Pi 5</h1>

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
  <strong>Italiano</strong> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Scarica Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-To%20Be%20Announced%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — In arrivo (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="Protocollo di Benchmark Trasparente v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Download"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Portare intelligenza locale di classe frontiera nello smartphone in tasca e sulla scrivania davanti a te — senza GPU dedicata, senza cloud, senza DGX B200."***

**Tarkh v2.0** è un motore di inferenza IA locale C++20 open source e senza dipendenze (`quanta_core`) con un ecosistema multi-dispositivo costruito attorno al formato di pesi autonomo e pre-impacchettato per l'hardware **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — capace di eseguire **modelli 35B MoE, 26.1B a loop per il ragionamento, 15B MoE e 4.17B densi con 0% di pruning** in modo nativo e 100% offline su **Android**, **iPhone (iOS Beta)**, **Raspberry Pi 5 (`8 GB` & `16 GB`)** e **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(**Tarkh CLI** interattivo — **In arrivo (TBA)** in una versione futura.)*

<p align="center">
  <img src="../../../reports/v2/i18n/it/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 Ecosistema IA Locale Unificato (Tarkh CLI — In arrivo)" /><br/>
  <sub><i>Nota: l'interfaccia terminale interattiva <b>Tarkh CLI</b> presente nello schema dell'ecosistema è <b>In arrivo (TBA)</b> — rinviata rispetto al rilascio iniziale v2.0 per un aggiornamento successivo.</i></sub>
</p>

---

## Novità in Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 e Fix Markdown)

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` automatici**: Riducono la RAM KV del **`-28.1%` al `-28.3%`** (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) con **`3/3` needle esatti e parità SHA-256 100% bit-exact** su Galaxy S24 Ultra e Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** fino a **`256K` a `pp 56.64 / tg 21.39 t/s`** (`31.32 t/s` a `32K`, `25.12 t/s` a `128K`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `34.36` a `32K`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (3-pass esatto predefinito).
- **Raspberry Pi 5 (`16 GB`, Stock OS e [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON a `256K` (`+32.3%` vs v0.1, `Throt=0x0`)** · **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`12.94 t/s` a `32K`) · **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Fix UI Markdown e 16 lingue**: Elenchi numerati continui (`1, 2, 3, 4`), blocchi di codice `LTR` in arabo `RTL` e nuovi screenshot nativi in tutte le 16 lingue.

---

## Novità di Tarkh v2.0

- **Formato nativo autonomo `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: Pacchetti in un unico file che integrano pesi con quantizzazione vettoriale pre-impacchettata per l'hardware (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), embedding `INT8`, norme e router esatti `BF16/FP32`, tokenizer e configurazione del modello. Kernel nativi `NEON / SDOT / i8mm` (ARM64), **Prefill Ibrido Adreno 750 Vulkan 1.1 DP4A** (commutazione automatica CPU/GPU consapevole della RAM) e `AVX2` (x86-64) verificati a parità `0-ULP`. Tutti e quattro i campioni offrono **0% di pruning degli esperti** e **logit 100% esatti sull'intero vocabolario**. Vedi [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **`TARKH-MFlashKV-Edge v2` automatico (`Block-16 BinKV-Q4` + spill nativo non collegato allineato a `4 KiB` su `f2fs` / `APFS`) — Zero opt-in fino a `256K`**: Attivo **100% automaticamente** su tutti e 4 i modelli campioni e su Android, iOS, Raspberry Pi 5 e Tarkh Desktop — dimostrato **`0-ULP` (`0.000000e+00`) bit-esatto** su `MFlashKV` a freddo, interoperabilità salvataggio/ripristino `.kvcache`, troncamento/ripristino parziale e `128K`, con test **Vault-7 Needle-in-a-Haystack da `6,146` token** (`67%` su disco) che recupera esattamente `AMBER-FALCON-9421` con un'amplificazione di lettura **`95.6×` inferiore** (`1,559.23 → 16.30 MiB`). Riduce la RAM KV a `128K–256K` dal **`-84.1%` al `-90.3%`** — sbloccando il **primo MoE 35B a `256K` su uno smartphone da 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs `2,260 MiB`, **`-2.0 GiB` di RAM**), `Qwen4-35B` a `128K` a **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) e **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) su **Raspberry Pi 5 16 GB**, e `Nanbeige4.3-3B` a `128K` a **`-8.84 GiB` di RAM** (`978.1 vs 10,032 MiB`). Abbinato a **Lazy Geometric KV**, `.kvcache` persistente (`159 ms` S24 Ultra, `34.9 ms` Pi 5) e **Auto-Compact (`80%` + `/compact`)**.
- **Quanta Hot-Expert RAM Pool automatico & Boost runtime Qwen4 v2.0 (zero opt-in, zero perdita di qualità)**: Sui dispositivi con RAM limitata (`8–12 GB` Android/iPhone, Raspberry Pi 5 `8 GB`), `quanta_core` fissa automaticamente gli esperti MoE caldi in RAM anonima (`RssAnon`) trasmettendo in streaming gli esperti freddi tramite un bypass `::pread()` a inquinamento zero (`POSIX_FADV_DONTNEED` su Linux/Android, `F_NOCACHE` + soglia rigida Jetsam `os_proc_available_memory()` su iOS). Combinato con il nostro **`ThreadPool` work-stealing 20/80**, la **cache RAM PLE nativa `.tarkh` con `::pread()` parallelo `QD=6`** e il **ridimensionamento router `token_alpha` EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` a `K=6`). Su dispositivi `>=16 GB`, i modelli restano al 100% residenti in RAM senza alcun overhead. **Nessun flag CLI richiesto.**
- **Bundle Galleria Chiavi in Mano in 1 Clic + Vision Pigramente Caricata (`0 ms` / `0 MiB` all'avvio)**: Installa pacchetti completi pronti all'uso con un solo tocco da **Tarkh Mobile** o **Tarkh Desktop / Bridge Remoto USB-C** — il **Bundle Chiavi in Mano 1-Clic di `Qwen4-35B-A3B`** include Base (`8.79 GiB`) + PLE `pread` (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, ViT a 27 layer)** con **`0 ms` di penalità all'avvio e `0 MiB` di RAM a riposo** finché non alleghi la prima immagine. Tutti e 4 i bundle includono i rispettivi drafter lossless allineati (`DFLASH-2` / `EAGLE-3`) più il **Prompt-Lookup lossless** automatico (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` bit-esatto).
- **Ricerca Web & Deep Research Harness V2 (zero chiavi API, protetto contro SSRF)**: Ricerca federata multi-provider (`8` fonti in modalità Rapida / `12–16` fonti in Deep Research) con pulizia query che preserva le entità, filtraggio tematico rigoroso per fonti dev/ricerca (GitHub, Hacker News, arXiv interrogati solo quando pertinenti), re-ranking degli estratti completi con Readability orientato alla query e notifiche native di completamento Deep Research su Android e Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` Rust puro) & Mobile rinnovati (16 lingue)**: Client desktop in puro Rust senza crate esterne per **Linux, macOS, Windows e Raspberry Pi 5 (`8 GB` & `16 GB`)** con **Pairing USB-C 1-Tap**, **chiusura pulita di Desktop** (zero processi orfani), **supporto al contesto remoto `256K`**, cockpit diagnostico live, downloader Android **`ForegroundService`** riprendibile, `QuantaCore.xcframework` nativo iOS Beta, profili energetici puliti **`Eco / Balanced / Max`** e **Benchmark Hardware della Community opt-in (`hardware-bench.yml`)**. *(**Tarkh CLI** interattivo — **In arrivo (TBA)**.)*

---

## Galleria di screenshot live (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-it-live.png" width="100%" alt="Tarkh v2.0 Android Workspace Live (Italiano)" /><br/>
      <sub><b>Mobile Live (Italiano)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android Workspace Live (Français)" /><br/>
      <sub><b>Mobile Live (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android Workspace Live (简体中文)" /><br/>
      <sub><b>Mobile Live (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-it-live.png" width="92%" alt="Tarkh Desktop v2.4.3 Workspace Live &amp; Cockpit Diagnostico (Italiano)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Rust puro · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: In arrivo (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Quattro modelli campioni Tarkh v2.0 fissi

Tutti e quattro i campioni utilizzano **0% di pruning degli esperti**, **logit 100% esatti sull'intero vocabolario** (nessun troncamento lossy del vocabolario) e pesi unificati **`TARKH001` (`TVQ + PV-Tuning`)**:

| Modello Campione | Architettura | Bundle Chiavi in Mano 1-Clic | bpw effettivo | Drafter companion | Fedeltà 6-Domini vs BF16 | **Tool-Calling Live (16 Task)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% pruning) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(pari a `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (`K=8` esatto) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(vs `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% pruning) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(pari a `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` ast.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Denso | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Perché Tarkh v2.0 distribuisce la build completa full-TVQ da `8.79 GiB` di `Qwen4-35B-A3B` (e nessuna variante `S` 1-bit lossy):** Durante il nostro audit di qualità, un esperimento `Qwen4-S` (`7.52 GiB`) con esperti freddi a 1-bit ha fatto crollare `GSM8K` dal `73.0%` al `10.0%` ed è stato escluso dalla v2.0. Anziché scendere a compromessi sulla qualità, Tarkh v2.0 distribuisce l'unica build `Qwen4` senza compromessi da **`8.79 GiB` `TVQ2 + PV-Tuning`** abbinata al nostro **Quanta Hot-Expert RAM Pool** automatico (`0%` perdita di qualità) per telefoni da 12 GB e Pi 5 da 8–16 GB, consigliando **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** per i telefoni da 8 GB. Una variante compatta `S` validata sulla qualità (`>=1.5 bpw` `TVQ1.5`, proteggendo esperti codice & matematica) è prevista per la v2.1; vedi [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Anatomia esatta della quantizzazione a precisione mista per ruolo

Poiché ogni ruolo tensore ha una diversa sensibilità, Tarkh v2.0 assegna esplicitamente la precisione per ruolo — pubblicata integralmente direttamente dall'header `TARKH001` di ogni file:

<p align="center">
  <img src="../../../reports/v2/i18n/it/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 Anatomia esatta della quantizzazione a precisione mista per ruolo" />
</p>

---

## 2. Qualità multi-benchmark, frontiera di Pareto e tool-calling rispetto ai riferimenti affidabili

> **Filosofia di valutazione:** Il nostro obiettivo **non** è "battere" Unsloth, Bartowski o llama.cpp. Usiamo checkpoint a piena precisione **BF16 / Q8_0** e GGUF consolidati della community (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, ufficiali **`Q4_K_M` / `Q3_K_M`**) come **target di riferimento affidabili per la qualità** sullo stesso identico pack deterministico fisso (`seed=42`, `sha256=e5a5ec12...`) — offrendo a tutti un metro onesto e verificabile di quanta fedeltà Tarkh v2.0 preserva nei limiti di RAM di smartphone e Raspberry Pi. Report completo multi-benchmark e tabelle esatte `± SE`: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Suite di riproduzione aperta: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/it/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 Frontiera Pareto Mobile: Qualità 4-Benchmark vs Impronta Attiva" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/it/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 Qualità Multi-Benchmark vs BF16 e GGUF Community" />
</p>

### Riepilogo qualità master (`Pack fisso seed=42`, `temp=0.0`, vocabolario completo esatto)

I task generativi (`GSM8K`, `HumanEval`, `Tool-Calling 16 Task`) per Tarkh v2.0 sono stati eseguiti direttamente sul runtime nativo C++20 **`quanta_core`** leggendo i file `.tarkh` fissi:

| Famiglia Modello | Variante | Dimensione Attiva | MMLU (`1,140`) | Media 4-Bench | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Call 16 Task** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(tetto)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(rif.)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(rif. compatto)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(tetto)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(rif.)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(rif. compatto)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Ufficiale `BF16` *(tetto)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Ufficiale `Q4_K_M` *(rif.)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(rif. compatto)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Ufficiale `BF16` *(tetto)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Ufficiale `Q4_K_M` *(rif.)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(rif. compatto)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *I dettagli completi di `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, gli intervalli `± SE`, l'accordo di scelta e le note metodologiche (`†` affinamento imatrix su WikiText-2, `‡` allineamento BOS per blocco) sono pubblicati in [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) e [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/it/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 Tool-Calling Multilingua Live e Dimensioni vs Riferimenti" />
</p>

<!-- KL_TABLE_START -->
### Fedeltà distribuzionale (`Divergenza KL` vs riferimenti `BF16` / `Q8_0`)

Per misurare la fedeltà della compressione dei pesi in modo trasparente senza selezione arbitraria, riportiamo la **Divergenza KL** (`KL(P_ref || P_quant)`) e il **Top-1 Match** su testo di validazione accanto alle baseline GGUF consolidate della community (`llama-perplexity --kl-divergence` su test `wikitext-2-raw-v1`):

| Famiglia Modello | Variante | Impronta | Base di Riferimento | Divergenza KL (`↓` minore è più fedele) | Top-1 Match | Tool-Calling 16 Task |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(rif.)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(rif. compatto)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(rif.)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(rif. compatto)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Ufficiale `Q4_K_M` *(rif.)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(rif. compatto)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Ufficiale `Q4_K_M` *(rif.)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(rif. compatto)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Nota: la KL `6-dom` è misurata rispetto a `BF16` completo su 6 domini held-out (prosa, codice, matematica, JSON, tool, multilingua) con simulazione attivazioni `INT8` a runtime (`a8=True`). La KL `WT2` è misurata sul test set `wikitext-2-raw-v1` (blocchi da `512` token, seconda metà valutata, in linea con `llama-perplexity --kl-divergence`). `*` I pesi residenti di Qwen4-35B occupano `8.79 GiB` + `5.07 GiB` di tabella PLE `::pread()` senza readahead.*
<!-- KL_TABLE_END -->

---

## 3. Benchmark hardware riproducibili (`Protocollo Trasparente v2.0` & sessioni live reali)

Ogni benchmark riportato di seguito separa rigorosamente il prefill (`pp`) dalla decodifica (`tg`), non conta mai i token draft scartati, dichiara gli SHA256 esatti di binari e modelli, RAM/swap, letture termiche, confronto Plain `B=1` vs Speculativo Lossless e **scaling multi-contesto non ripetitivo con verifica fattuale Needle-in-a-Haystack a 3 campi**.

<p align="center">
  <img src="../../../reports/v2/i18n/it/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Benchmark Trasparenti Multi-Contesto Tarkh v2.0 su Galaxy S24 Ultra e Raspberry Pi 5" />
</p>

<!-- HW_TABLE_START -->
### A. Scaling consolidato 4 modelli su Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (Zero opt-in automatico)

Misurato su un **Galaxy S24 Ultra con raffreddamento attivo (`12 GB`, 2× ventole attive, gate termico a freddo 4 sensori `batt 27.0–31.4 °C`)** con **zero flag opt-in**: `TARKH-MFlashKV-Edge v2` automatico (`Block-16 BinKV-Q4` + spill nativo non collegato allineato a `4 KiB` su `f2fs`/`APFS`), **parità bit-esatta `0-ULP` (`0.000000e+00`)** provata su tutti e 4 i modelli `.tarkh`, e **Vault-7 Needle-in-a-Haystack da `6,146` token (`67%` su disco)** che recupera esattamente `AMBER-FALCON-9421` con un'amplificazione di lettura **`95.6×` inferiore** (`1,559.23 → 16.30 MiB`):

| Campione (`0%` pruning, Bundle 1-Clic) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · RAM KV) | `256K` (`pp \| tg` · RAM KV) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — 1º MoE 35B a 256K su telefono 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, `K=8` esatto) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — prima impossibile su 12 GB!) | — |

- **Picchi live per dominio su Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** JSON strutturato / **`22.7 t/s`** Codice; **`GSM8K-50 = 94.0%`** & **`26/26 (100% TC16 + Math10)`** con `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Auto)**: **`Qwen4-35B-A3B`** mantiene **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** raggiunge **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** mantiene **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), baseline Plain `B=1` & sessioni live multi-turno

| Campione (`0%` pruning, full vocab esatto) | Dispositivo | Decode / Prefill Plain `B=1` (t/s) | Speculativo Lossless / Picchi Live | Multi-Contesto Verificato + Needle `3/3` | Report |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON live / **`22.7`** Codice (`41.76` picco protocollo) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Codice / **`10.58`** riepilogo Desktop live | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` costante, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Turno 1 app live | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** sostenuto (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(picco `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` picco JSON, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(picco `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Codice (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **Validazione EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` (`Qwen4-35B-A3B`):** Validata al **`94.0%` su `GSM8K-50`** e **`26/26 (100% TC16 + Math10)`** rispetto a `25/26` naive — riducendo le letture UFS del `-27%` e sostenendo **`pp 59.9 / tg 17.0 t/s` a `128K`** e **`pp 49.9 / tg 11.2 t/s` a `256K`** su **Galaxy S24 Ultra**, nonché **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` `B=1` puro / `7.96 t/s` JSON `128K`** su **Raspberry Pi 5 (`16 GB`)**.

### Riproduci sul tuo dispositivo (1 comando)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Smartphone Android via USB-C (es. Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Benchmark hardware della community opt-in & profili automatici per dispositivo

Esegui `./quanta_core --model <model.tarkh> --bench-report` (oppure tocca **Condividi il mio benchmark (GitHub)** in Tarkh Mobile / Desktop) per inviare un report JSON anonimizzato (`tarkh-bench-report-v2` — dispositivo/SoC esatto, sensori termici, limiti di frequenza CPU, livello batteria, profilo cache KV/MFlashKV e tempistiche; zero prompt, zero dati personali) tramite [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). La telemetria della community alimenta profili di ottimizzazione automatici per ogni dispositivo tra flagship Android, iPhone, Pixel, Raspberry Pi 5 e Chromebook — mantenendo i controlli utente puliti (**`Eco / Balanced / Max`**) senza caos di flag CLI.

---

## 4. Interfacce e avvio rapido

### A. Tarkh Desktop v2.4.3 (Rust puro · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Binario in puro Rust da **`1.7 MiB`** senza dipendenze che si connette via USB-C (Pairing 1-Tap) al telefono, via LAN al Raspberry Pi 5 (`8 GB` & `16 GB`), o direttamente al motore locale `quanta_core` — con `~/TarkhWorkspace` isolato, **Bundle Galleria Chiavi in Mano 1-Clic** (inclusi download remoti su telefono via USB-C), **supporto al contesto remoto `256K`**, **chiusura pulita di Desktop** (zero processi figli orfani), **Web Search & Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, invio benchmark e bug su GitHub in 1 clic, cockpit diagnostico live (sparkline decode, MHz per core, RAM KV, Watt/°C), **Lazy Vision (`mmproj`, avvio `0 ms`/`0 MiB`)**, e interfaccia in 16 lingue + STT opzionale:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Guida completa Desktop (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. App Android, iPhone / iOS Beta & Raspberry Pi 5

- **Android (`quanta_app/`)**: Scarica **`Tarkh-v2.0-arm64.apk`** da [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), apri **Modelli → Campioni Tarkh v2** e tocca **Scarica Bundle** per un **Bundle Galleria Chiavi in Mano 1-Clic** (download riprendibili `ForegroundService` — il bundle Qwen4 include automaticamente Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** a `0 ms`/`0 MiB` a riposo). Vedi [docs/APP-GUIDE.md](../../APP-GUIDE.md) e [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Beta)**: Compila `QuantaCore.xcframework` nativamente tramite `bin/build-ios-experimental.sh` — supporto completo del motore `.tarkh` con Quanta Hot-Expert RAM Pool automatico (guardia Jetsam rigida `os_proc_available_memory()`) e **`TARKH-MFlashKV-Edge v2`** automatico (spill non collegato allineato a `4 KiB` su `APFS`). Vedi [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: Installer in 1 comando `bash bin/install-raspberry-pi.sh` o esecuzione locale `quanta_core --serve` + `tarkh-desktop` (con `TARKH-MFlashKV-Edge v2` automatico — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap su Pi 5 16 GB). Vedi [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md).

### C. Tarkh CLI — In arrivo (TBA)

La chat interattiva da terminale (**Tarkh CLI**) è rinviata rispetto a Tarkh v2.0 e tornerà in un rilascio futuro (**In arrivo / TBA**). Nella v2.0 usa **Tarkh Mobile**, **Tarkh Desktop** o il server locale compatibile OpenAI (`quanta_core --serve`). Vedi [docs/ROADMAP.md](../../ROADMAP.md).

---

## Indice della documentazione

| Guida | Descrizione |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Report Multi-Benchmark sulla Qualità & Pareto Mobile** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Protocollo aperto e deterministico di valutazione qualità (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | Formato `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool e architettura KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Protocollo completo di qualità, divergenza KL, tool-calling 16 task e velocità trasparente |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Guida a Tarkh Desktop v2.4.3 (Linux, macOS, Windows e Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | Guida all'app mobile Android (16 lingue, Deep Research V2, Auto-Compact, Vision 1-tap, profili) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | Trasforma il tuo telefono in un server IA USB-C / LAN / Bluetooth con pairing 1-tap |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | Configurazione nativa Raspberry Pi 5 (8 GB & 16 GB), numeri reali e tuning Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | Build nativa `QuantaCore.xcframework` `.tarkh` per iPhone / iOS e guida sicura Jetsam |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Guida pratica al raffreddamento passivo/attivo da scrivania per inferenza sostenuta su smartphone |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Specifica del Protocollo di Benchmark Trasparente Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Roadmap Tarkh v2.x (`Tarkh CLI` TBA, velocità v2.1 e varianti compatte validate sulla qualità, profili automatici) |

---

## Licenza

Tarkh v2.0 adotta una **Doppia Licenza Open Source + Commerciale** trasparente (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Motore, Mobile & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Doppia licenza **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% gratuita e open source per singoli, ricercatori e progetti open source compatibili AGPL) **OPPURE** **[Licenza Commerciale & OEM Tarkh](../../../COMMERCIAL-LICENSE.md)** (per app closed-source, integrazione App Store iOS/Android, pre-installazione OEM/SoC o SDK commerciali).
- **Protocollo di Benchmark Trasparente, Documentazione & Specifica `TARKH001` (`benchmarks/`, `docs/`)**: Licenza permissiva **[Apache-2.0](../../../benchmarks/LICENSE)** affinché chiunque possa verificare, riprodurre e sviluppare liberamente strumenti compatibili.
- **Pesi dei Modelli (`RTorney/*` su Hugging Face)**: I pesi quantizzati derivati mantengono le rispettive licenze originali dei modelli upstream (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Contributi e Attribuzioni**: Vedi [CLA.md](../../../CLA.md) e [NOTICE](../../../NOTICE).

---

## Novità v2.2.1: Studio Documenti, Browser integrato, Dettatura continua e Blocco lingua

- **Studio Documenti (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: anteprima dal vivo di documenti A4, tabelle Excel e slide 16:9 direttamente nell'app prima di esportare, più lettura rapida degli allegati.
- **Fonti cliccabili e browser web integrato**: citazioni `[1]`, link Markdown e barra fonti di Ricerca Web e Deep Research si aprono dentro Tarkh con chiusura ergonomica in un tocco.
- **Dettatura continua con stop manuale**: le pause naturali non interrompono la dettatura finché non premi di nuovo il microfono.
- **Blocco lingua (16 lingue)**: mantiene le risposte nella lingua selezionata anche con fonti web in inglese.
- **Protezione termica e frequenza senza root per laptop (Desktop)**: rilevamento automatico dei laptop per mantenere temperature basse senza overhead su desktop o Raspberry Pi 5.
