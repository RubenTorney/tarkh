<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Tarkh मोनोक्रोम ऐप आइकन" />
</p>

<h1 align="center">Tarkh v2.4.3: नेटिव ऑन-डिवाइस AI इंजन, मोबाइल, डेस्कटॉप और Raspberry Pi 5</h1>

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
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <strong>हिन्दी</strong> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh v2.0 Android APK डाउनलोड करें"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS बीटा"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-To%20Be%20Announced%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — जल्द घोषित किया जाएगा (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="पारदर्शी बेंचमार्क प्रोटोकॉल v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ डाउनलोड"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"अपनी जेब के फ़ोन और सामने की डेस्क पर फ्रंटियर-क्लास लोकल इंटेलिजेंस लाएँ — बिना अलग GPU, बिना क्लाउड, और बिना DGX B200 के।"***

**Tarkh v2.0** एक ओपन-सोर्स, ज़ीरो-डिपेंडेंसी C++20 लोकल AI इन्फ़रेंस इंजन (`quanta_core`) और मल्टी-डिवाइस इकोसिस्टम है, जिसे स्व-निहित **`.tarkh` (`TARKH001`)** हार्डवेयर-प्रीपैक्ड वेट फ़ॉर्मेट (`TVQ + PV-Tuning`) पर बनाया गया है — जो **0% एक्सपर्ट प्रूनिंग वाले 35B MoE, 26.1B लूप्ड रीज़निंग, 15B MoE और 4.17B डेंस मॉडल** को **Android**, **iPhone (iOS बीटा)**, **Raspberry Pi 5 (8 GB & 16 GB)** और **Tarkh Desktop (Linux / macOS / Windows / Pi 5)** पर पूरी तरह ऑफ़लाइन चलाता है। *(इंटरैक्टिव **Tarkh CLI** — आगामी रिलीज़ के लिए **घोषणा जल्द (TBA)**।)*

<p align="center">
  <img src="../../../reports/v2/i18n/hi/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 एकीकृत लोकल AI इन्फ़रेंस इकोसिस्टम (Tarkh CLI — जल्द ही)" /><br/>
  <sub><i>नोट: इकोसिस्टम आरेख में दिखाया गया इंटरैक्टिव <b>Tarkh CLI</b> अभी <b>घोषणा जल्द (TBA)</b> स्थिति में है — इसे v2.0 रिलीज़ से आगे के अपडेट के लिए स्थगित किया गया है।</i></sub>
</p>

---

## Tarkh v2.4.3 में नया क्या है (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 और Markdown सुधार)

- **स्वचालित `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: Galaxy S24 Ultra और Raspberry Pi 5 पर **`3/3` सटीक नीडल व 100% SHA-256 समतुल्यता** के साथ KV RAM में **`-28.1%` से `-28.3%`** की कमी (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5)।
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** **`256K` पर `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`CoPrune-12`: `86.49`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (डिफ़ॉल्ट Exact 3-pass)।
- **Raspberry Pi 5 (`16 GB`, Stock OS व [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON (`256K`, v0.1 से `+32.3%`, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**।
- **Markdown UI सुधार व 16 भाषा स्क्रीनशॉट**: क्रमांकित सूचियाँ (`1, 2, 3, 4`), अरबी `RTL` में `LTR` कोड ब्लॉक और सभी 16 भाषाओं के नए मूल स्क्रीनशॉट।

---

## Tarkh v2.0 में नया क्या है

- **स्व-निहित `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`) नेटिव फ़ॉर्मेट**: एकल फ़ाइल बंडल जिसमें हार्डवेयर-प्रीपैक्ड वेक्टर-क्वांटाइज़्ड वेट (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), `INT8` एम्बेडिंग्स, सटीक `BF16/FP32` नॉर्म व राउटर, टोकनाइज़र और मॉडल कॉन्फ़िग शामिल हैं। नेटिव `NEON / SDOT / i8mm` (ARM64), **Adreno 750 Vulkan 1.1 DP4A हाइब्रिड प्रीफ़िल** (RAM-सचेत ऑटो CPU/GPU स्विच) और `AVX2` (x86-64) कर्नेल `0-ULP` समतुल्यता पर सत्यापित हैं। चारों चैंपियन **0% एक्सपर्ट प्रूनिंग** और **100% सटीक पूर्ण-वोकैब लॉजिट्स** के साथ आते हैं। देखें [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)।
- **स्वचालित `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-संरेखित नेटिव `f2fs` / `APFS` अनलिंक्ड स्पिल) — `256K` तक ज़ीरो ऑप्ट-इन**: चारों चैंपियनों और Android, iOS, Raspberry Pi 5 व Tarkh Desktop पर **100% स्वतः सक्रिय** — ताज़ा `MFlashKV`, `.kvcache` सेव/रीस्टोर, ट्रंकेट/आंशिक रीस्टोर और `128K` में **`0-ULP` (`0.000000e+00`) बिट-सटीक** प्रमाणित, और **Vault-7 `6,146`-टोकन Needle-in-a-Haystack** (`67%` डिस्क पर स्पिल) में **`95.6×` कम रीड एम्प्लिफ़िकेशन** (`1,559.23 → 16.30 MiB`) के साथ सटीक `AMBER-FALCON-9421` रिकॉल करता है। यह `128K–256K` KV RAM को **`-84.1%` से `-90.3%`** तक कम करता है — जिससे **12 GB फ़ोन पर पहला `256K` 35B MoE** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` बनाम `2,260 MiB`, **`-2.0 GiB` RAM बचत**), **Raspberry Pi 5 16 GB** पर `128K` `Qwen4-35B` **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) व **`7.96 t/s` JSON** (`70.6 MiB`, `0` स्वैप), और `128K` `Nanbeige4.3-3B` (**`-8.84 GiB` RAM बचत**, `978.1` बनाम `10,032 MiB`) संभव होता है! इसके साथ **Lazy Geometric KV**, स्थायी `.kvcache` (`159 ms` S24 Ultra, `34.9 ms` Pi 5) और **Auto-Compact (`80%` + `/compact`)** शामिल हैं।
- **स्वचालित Quanta Hot-Expert RAM Pool और Qwen4 v2.0 रनटाइम बूस्ट (ज़ीरो ऑप्ट-इन, शून्य गुणवत्ता हानि)**: सीमित मेमोरी वाले उपकरणों (`8–12 GB` Android/iPhone, `8 GB` Raspberry Pi 5) पर, `quanta_core` सक्रिय MoE एक्सपर्ट्स को स्वचालित रूप से अनाम RAM (`RssAnon`) में पिन करता है और कोल्ड एक्सपर्ट्स को ज़ीरो-पॉल्यूशन `::pread()` बाईपास (`POSIX_FADV_DONTNEED` Linux/Android पर, `F_NOCACHE` + `os_proc_available_memory()` सख्त Jetsam सुरक्षा सीमा iOS पर) के ज़रिए स्ट्रीम करता है। यह **20/80 वर्क-स्टीलिंग `ThreadPool`**, **समानांतर `QD=6` `::pread()` के साथ नेटिव `.tarkh` PLE RAM कैश**, और **EMNLP 2026 *"Watch Your Norms"* (Eq. 4) `token_alpha` राउटर स्केलिंग** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` पर `K=6`) के साथ कार्य करता है। `>=16 GB` उपकरणों पर मॉडल बिना किसी ओवरहेड के 100% RAM में रहते हैं। **किसी CLI फ़्लैग की आवश्यकता नहीं।**
- **1-क्लिक टर्नकी गैलरी बंडल + Lazy Vision (`0 ms` / `0 MiB` बूट)**: **Tarkh Mobile** या **Tarkh Desktop / USB-C रिमोट ब्रिज** से एक टैप में पूर्ण तैयार बंडल इंस्टॉल करें — **`Qwen4-35B-A3B` के 1-क्लिक टर्नकी बंडल** में बेस (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, 27-लेयर ViT)** शामिल हैं, जिनमें पहली छवि संलग्न करने तक **`0 ms` बूट विलंब और `0 MiB` निष्क्रिय RAM** लगती है! चारों बंडलों में उनके संरेखित लॉसलेस ड्राफ़्टर (`DFLASH-2` / `EAGLE-3`) और स्वचालित **लॉसलेस Prompt-Lookup** (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` बिट-सटीक) शामिल हैं।
- **वेब सर्च और Deep Research Harness V2 (शून्य API कुंजी, SSRF-सुरक्षित)**: फ़ेडरेटेड मल्टी-प्रोवाइडर सर्च (`8` स्रोत त्वरित / `12–16` स्रोत Deep Research) जिसमें **एंटिटी-संरक्षित क्वेरी क्लीनिंग**, **सख्त विषय-आधारित डेवलपर/अनुसंधान स्रोत** (केवल प्रासंगिक होने पर GitHub, Hacker News, arXiv), **क्वेरी-केंद्रित Readability पूर्ण-पृष्ठ अंश रीरैंकिंग**, और Android व Tarkh Desktop दोनों पर **नेटिव Deep Research पूर्णता सूचनाएँ** शामिल हैं।
- **Tarkh Desktop (`1.7 MiB` शुद्ध Rust) और मोबाइल का संपूर्ण नवीनीकरण (16 भाषाएँ)**: **Linux, macOS, Windows और Raspberry Pi 5 (8 GB & 16 GB)** के लिए ज़ीरो-क्रेट शुद्ध Rust डेस्कटॉप क्लाइंट — **1-टैप USB-C पेयरिंग**, **क्लीन डेस्कटॉप शटडाउन** (कोई अनाथ प्रक्रिया नहीं), **`256K` रिमोट संदर्भ समर्थन**, लाइव डायग्नोस्टिक कॉकपिट, Android **`ForegroundService`** फिर से शुरू होने वाला डाउनलोडर, नेटिव iOS `QuantaCore.xcframework` बीटा, सरल **`Eco / Balanced / Max`** पावर प्रोफ़ाइल और **ऑप्ट-इन कम्युनिटी हार्डवेयर बेंचमार्क (`hardware-bench.yml`)**। *(इंटरैक्टिव **Tarkh CLI** — **घोषणा जल्द (TBA)**।)*

---

## लाइव स्क्रीनशॉट गैलरी (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-hi-live.png" width="100%" alt="Tarkh v2.0 Android लाइव वर्कस्पेस (हिन्दी)" /><br/>
      <sub><b>मोबाइल लाइव (हिन्दी)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android लाइव वर्कस्पेस (Français)" /><br/>
      <sub><b>मोबाइल लाइव (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android लाइव वर्कस्पेस (简体中文)" /><br/>
      <sub><b>मोबाइल लाइव (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-hi-live.png" width="92%" alt="Tarkh Desktop v2.4.3 लाइव वर्कस्पेस और डायग्नोस्टिक कॉकपिट (हिन्दी)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (शुद्ध Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: घोषणा जल्द (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. चार फ़्रोज़न Tarkh v2.0 चैंपियन मॉडल

चारों चैंपियन **0% एक्सपर्ट प्रूनिंग**, **100% सटीक पूर्ण-वोकैब लॉजिट्स** (कोई हानिकारक शब्दकोश कटौती नहीं) और एकीकृत **`TARKH001` (`TVQ + PV-Tuning`)** वेट का उपयोग करते हैं:

| प्रमुख मॉडल | आर्किटेक्चर | 1-क्लिक टर्नकी बंडल | प्रभावी bpw | साथी ड्राफ़्टर | BF16 बनाम 6-डोमेन सटीकता | **लाइव टूल-कॉलिंग (16-टास्क)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% प्रून) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(`UD-IQ2_XXS` 21.79 GiB के बराबर)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-लूप 48L (सटीक `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(`UD-IQ2_XXS` 7.90 GiB: 12/16 से बेहतर)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% प्रून) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(`IQ2_M` 5.41 GiB के बराबर; `92.3%` JSON, `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-लूप 44L डेंस | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(`BF16` व `Q4_K_M`: 15/16 से बेहतर)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Tarkh v2.0 पूर्ण-TVQ `8.79 GiB` `Qwen4-35B-A3B` बिल्ड ही क्यों देता है (हानिकारक 1-बिट `S` वेरिएंट क्यों नहीं):** हमारे गुणवत्ता ऑडिट में 1-बिट कोल्ड-एक्सपर्ट `Qwen4-S` (`7.52 GiB`) प्रयोग ने `GSM8K` को `73.0%` से गिराकर `10.0%` कर दिया था, इसलिए उसे v2.0 से अलग कर दिया गया। गुणवत्ता से समझौता करने के बजाय, Tarkh v2.0 12 GB फ़ोन और 8–16 GB Pi 5 के लिए स्वचालित **Quanta Hot-Expert RAM Pool** (`0%` गुणवत्ता हानि) के साथ एकल **`8.79 GiB` `TVQ2 + PV-Tuning`** Qwen4 बिल्ड प्रदान करता है, जबकि 8 GB फ़ोन के लिए **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** की अनुशंसा करता है। कोड व गणित एक्सपर्ट्स की सुरक्षा करने वाला गुणवत्ता-सत्यापित कॉम्पैक्ट `S` वेरिएंट (`>=1.5 bpw` `TVQ1.5`) v2.1 के लिए लक्षित है; देखें [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)।

### सटीक भूमिका-आधारित मिश्रित-परिशुद्धता क्वांटाइज़ेशन संरचना

चूँकि हर टेंसर भूमिका की संवेदनशीलता अलग होती है, Tarkh v2.0 प्रत्येक भूमिका को स्पष्ट रूप से परिशुद्धता आवंटित करता है — जिसे प्रत्येक फ़ाइल के `TARKH001` हेडर से पूरी पारदर्शिता के साथ दिखाया गया है:

<p align="center">
  <img src="../../../reports/v2/i18n/hi/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 सटीक भूमिका-आधारित मिश्रित-परिशुद्धता क्वांटाइज़ेशन संरचना" />
</p>

---

## 2. मल्टी-बेंचमार्क गुणवत्ता, पारेटो फ़्रंटियर और विश्वसनीय संदर्भ लक्ष्यों बनाम टूल-कॉलिंग

> **मूल्यांकन दर्शन:** हमारा लक्ष्य Unsloth, Bartowski या llama.cpp को "हराना" **नहीं** है। हम पूर्ण-परिशुद्धता **BF16 / Q8_0** चेकपॉइंट और प्रतिष्ठित कम्युनिटी GGUFs (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, आधिकारिक **`Q4_K_M` / `Q3_K_M`**) को एक ही फ़्रोज़न नियतात्मक पैक (`seed=42`, `sha256=e5a5ec12...`) पर **विश्वसनीय गुणवत्ता संदर्भ लक्ष्य** के रूप में उपयोग करते हैं — ताकि हर कोई ईमानदारी और सत्यापन के साथ देख सके कि स्मार्टफोन और Raspberry Pi की RAM सीमा में Tarkh v2.0 कितनी गुणवत्ता सुरक्षित रखता है। पूर्ण मल्टी-बेंचमार्क पेपर व सटीक `± SE` तालिकाएँ: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · ओपन रिप्रोडक्शन हार्नेस: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**।

<p align="center">
  <img src="../../../reports/v2/i18n/hi/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 मोबाइल पारेटो फ़्रंटियर: 4-बेंचमार्क गुणवत्ता बनाम सक्रिय RAM आकार" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/hi/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 BF16 और कम्युनिटी GGUFs बनाम मल्टी-बेंचमार्क गुणवत्ता" />
</p>

### मुख्य गुणवत्ता सारांश (`फ़्रोज़न पैक seed=42`, `temp=0.0`, सटीक पूर्ण वोकैब)

Tarkh v2.0 के जनरेटिव कार्य (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`) सीधे वास्तविक C++20 **`quanta_core`** रनटाइम पर फ़्रोज़न `.tarkh` फ़ाइलों के साथ चलाए गए थे:

| मॉडल परिवार | वेरिएंट | सक्रिय आकार | MMLU (`1,140`) | 4-बेंच औसत | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16-टास्क टूल-कॉल** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(शीर्ष)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(संदर्भ)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(कॉम्पैक्ट संदर्भ)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(शीर्ष)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(संदर्भ)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(कॉम्पैक्ट संदर्भ)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Official `BF16` *(शीर्ष)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Official `Q4_K_M` *(संदर्भ)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(कॉम्पैक्ट संदर्भ)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Official `BF16` *(शीर्ष)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Official `Q4_K_M` *(संदर्भ)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(कॉम्पैक्ट संदर्भ)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *पूर्ण `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, `± SE` सीमाएँ, विकल्प सहमति और पद्धतिगत टिप्पणियाँ (`†` imatrix WikiText-2 शार्पनिंग, `‡` प्रति-चंक BOS संरेखण) [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) और [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) में प्रकाशित हैं।*

<p align="center">
  <img src="../../../reports/v2/i18n/hi/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 लाइव बहुभाषी टूल-कॉलिंग और संदर्भ बेसलाइन बनाम आकार" />
</p>

<!-- KL_TABLE_START -->
### वितरण सटीकता (`BF16` / `Q8_0` संदर्भ लक्ष्यों बनाम `KL Divergence`)

बिना किसी चुनिंदा डेटा के वेट-संपीड़न सटीकता को पारदर्शी रूप से मापने के लिए, हम स्थापित कम्युनिटी GGUF बेसलाइन (`wikitext-2-raw-v1` टेस्ट पर `llama-perplexity --kl-divergence`) के साथ **KL Divergence** (`KL(P_ref || P_quant)`) और **Top-1 Agreement** प्रकाशित करते हैं:

| मॉडल परिवार | वेरिएंट | आकार | संदर्भ आधार | KL Divergence (`↓` कम बेहतर है) | Top-1 मिलान | 16-टास्क टूल-कॉलिंग |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-डोमेन)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(संदर्भ लक्ष्य)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(कॉम्पैक्ट संदर्भ)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-डोमेन)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(संदर्भ लक्ष्य)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(कॉम्पैक्ट संदर्भ)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-डोमेन)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Official `Q4_K_M` *(संदर्भ लक्ष्य)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(कॉम्पैक्ट संदर्भ)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-डोमेन)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Official `Q4_K_M` *(संदर्भ लक्ष्य)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(कॉम्पैक्ट संदर्भ)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *नोट: `6-dom` KL को रनटाइम `INT8` सक्रियण सिमुलेशन (`a8=True`) के साथ 6 हेल्ड-आउट डोमेन (गद्य, कोड, गणित, JSON, टूल, बहुभाषी) पर पूर्ण `BF16` के विरुद्ध मापा गया है। `WT2` KL को `wikitext-2-raw-v1` टेस्ट (`512`-टोकन चंक, दूसरे भाग के स्कोर किए गए टोकन, `llama-perplexity --kl-divergence` के समान) पर मापा गया है। `*` Qwen4-35B रेज़िडेंट वेट `8.79 GiB` + `5.07 GiB` ज़ीरो-रीडअहेड `::pread()` PLE तालिका हैं।*
<!-- KL_TABLE_END -->

---

## 3. पुनरुत्पाद्य हार्डवेयर बेंचमार्क (`पारदर्शी प्रोटोकॉल v2.0` और वास्तविक लाइव सत्र)

नीचे दिया गया हर बेंचमार्क प्रीफ़िल (`pp`) को डिकोड (`tg`) से सख्ती से अलग रखता है, अस्वीकृत ड्राफ़्ट टोकनों को कभी नहीं गिनता, सटीक बाइनरी/मॉडल SHA256, RAM/स्वैप, थर्मल रीडिंग, सामान्य `B=1` बनाम लॉसलेस स्पेक्युलेटिव और **3-फ़ील्ड Needle-in-a-Haystack तथ्यात्मक रिकॉल गेट के साथ अद्वितीय गैर-दोहराव मल्टी-कॉन्टेक्स्ट स्केलिंग** का खुलासा करता है।

<p align="center">
  <img src="../../../reports/v2/i18n/hi/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Galaxy S24 Ultra और Raspberry Pi 5 पारदर्शी मल्टी-कॉन्टेक्स्ट बेंचमार्क" />
</p>

<!-- HW_TABLE_START -->
### A. समेकित 4-मॉडल Galaxy S24 Ultra (`12 GB`) स्केलिंग — `TARKH-MFlashKV-Edge v2` (ज़ीरो ऑप्ट-इन ऑटो)

**फ़ैन-कूल्ड Galaxy S24 Ultra (`12 GB`, 2× सक्रिय फ़ैन, 4-सेंसर कोल्ड गेट `batt 27.0–31.4 °C`)** पर **बिना किसी ऑप्ट-इन फ़्लैग** के मापा गया: स्वचालित `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB`-संरेखित नेटिव `f2fs`/`APFS` अनलिंक्ड स्पिल), चारों `.tarkh` मॉडलों पर **`0-ULP` (`0.000000e+00`) बिट-सटीक समतुल्यता** प्रमाणित, और **Vault-7 `6,146`-टोकन Needle-in-a-Haystack (`67%` स्पिल)** में **`95.6×` कम रीड एम्प्लिफ़िकेशन** (`1,559.23 → 16.30 MiB`) के साथ सटीक `AMBER-FALCON-9421` रिकॉल:

| चैंपियन (`0%` प्रून, 1-क्लिक बंडल) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV RAM) | `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — 12 GB फ़ोन पर पहला 256K 35B MoE!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, सटीक `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — पहले 12 GB पर असंभव!) | — |

- **Galaxy S24 Ultra लाइव डोमेन शीर्ष (`Qwen4-35B`)**: **`28.4 t/s`** संरचित JSON / **`22.7 t/s`** कोड; `K=6 + EMNLP 2026 Eq. 4` के साथ **`GSM8K-50 = 94.0%`** और **`26/26 (100% TC16 + Math10)`**।
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` ऑटो)**: **`Qwen4-35B-A3B`** **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` स्वैप) बनाए रखता है; **`MiniCPM5-15B`** **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`) प्राप्त करता है; **`Inkling-2-Mini`** **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV) देता है!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), सामान्य `B=1` बेसलाइन और लाइव मल्टी-टर्न सत्र

| चैंपियन (`0%` प्रून, सटीक पूर्ण वोकैब) | डिवाइस | सामान्य `B=1` डिकोड / प्रीफ़िल (t/s) | लॉसलेस स्पेक / लाइव मुख्य बिंदु | सत्यापित मल्टी-कॉन्टेक्स्ट + Needle `3/3` | रिपोर्ट |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** लाइव JSON / **`22.7`** कोड (`41.76` प्रोटोकॉल शीर्ष) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** कोड / **`10.58`** लाइव डेस्कटॉप सारांश | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` स्थिर, `0` स्वैप) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** टर्न 1 लाइव ऐप | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** निरंतर (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(शीर्ष `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` JSON शीर्ष, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(शीर्ष `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** कोड (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` सत्यापन (`Qwen4-35B-A3B`):** **`GSM8K-50` पर `94.0%`** और **`26/26 (100% TC16 + Math10)`** बनाम सामान्य `25/26` पर सत्यापित — UFS रीड्स को `-27%` कम करते हुए **Galaxy S24 Ultra** पर `128K` में **`pp 59.9 / tg 17.0 t/s`** व `256K` में **`pp 49.9 / tg 11.2 t/s`**, और **Raspberry Pi 5 (`16 GB`)** पर **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` शुद्ध `B=1` / `7.96 t/s` `128K` JSON** बनाए रखता है।

### अपने डिवाइस पर स्वयं पुनरुत्पादित करें (1 कमांड)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# USB-C के ज़रिए Android स्मार्टफोन (जैसे Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### ऑप्ट-इन कम्युनिटी हार्डवेयर बेंचमार्क और स्वचालित डिवाइस प्रोफ़ाइल

अनाम JSON रिपोर्ट (`tarkh-bench-report-v2` — सटीक डिवाइस/SoC, थर्मल सेंसर, CPU फ़्रीक्वेंसी सीमा, बैटरी स्तर, KV/MFlashKV कैश प्रोफ़ाइल व टाइमिंग; कोई प्रॉम्प्ट नहीं, कोई व्यक्तिगत डेटा नहीं) सबमिट करने के लिए `./quanta_core --model <model.tarkh> --bench-report` चलाएँ (या Tarkh Mobile / Desktop में **Share my benchmark (GitHub)** टैप करें) और [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) पर साझा करें। कम्युनिटी टेलीमेट्री Android फ़्लैगशिप, iPhones, Pixels, Raspberry Pi 5 और Chromebooks के लिए स्वचालित डिवाइस-वार ट्यूनिंग प्रोफ़ाइल तैयार करती है — जिससे उपयोगकर्ता नियंत्रण सरल (**`Eco / Balanced / Max`**) बने रहते हैं।

---

## 4. इंटरफ़ेस और त्वरित शुरुआत

### A. Tarkh Desktop v2.4.3 (शुद्ध Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

ज़ीरो-डिपेंडेंसी **`1.7 MiB`** शुद्ध Rust बाइनरी जो USB-C (1-टैप पेयरिंग) से आपके फ़ोन, LAN से Raspberry Pi 5 (`8 GB` & `16 GB`), या सीधे लोकल `quanta_core` से जुड़ती है — आइसोलेटेड `~/TarkhWorkspace`, **1-क्लिक टर्नकी गैलरी बंडल** (रिमोट USB-C फ़ोन डाउनलोड सहित), **`256K` रिमोट संदर्भ समर्थन**, **क्लीन डेस्कटॉप शटडाउन**, **वेब सर्च और Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, 1-क्लिक GitHub बेंचमार्क व बग रिपोर्टिंग, लाइव डायग्नोस्टिक कॉकपिट (डिकोड स्पार्कलाइन, प्रति-कोर MHz, KV RAM, वॉट/°C), **Lazy Vision (`mmproj`, `0 ms`/`0 MiB` बूट)** और 16-भाषा UI + वैकल्पिक STT के साथ:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

पूर्ण डेस्कटॉप गाइड (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**।

### B. Android ऐप, iPhone / iOS बीटा और Raspberry Pi 5

- **Android (`quanta_app/`)**: [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) से **`Tarkh-v2.0-arm64.apk`** डाउनलोड करें, **Models → Tarkh v2 Champions** खोलें और **1-क्लिक टर्नकी गैलरी बंडल** के लिए **Download Bundle** टैप करें (`ForegroundService` फिर से शुरू होने वाला डाउनलोड — Qwen4 के टर्नकी बंडल में बेस + PLE + `DFLASH-2` + `0 ms`/`0 MiB` निष्क्रिय **Lazy Vision `mmproj`** स्वतः शामिल हैं)। देखें [docs/APP-GUIDE.md](../../APP-GUIDE.md) और [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md)।
- **iPhone / iOS (बीटा)**: `bin/build-ios-experimental.sh` से नेटिव `QuantaCore.xcframework` बिल्ड करें — स्वचालित Quanta Hot-Expert RAM Pool (`os_proc_available_memory()` सख्त Jetsam सुरक्षा) और स्वचालित **`TARKH-MFlashKV-Edge v2`** (`APFS` `4 KiB`-संरेखित अनलिंक्ड स्पिल) के साथ पूर्ण `.tarkh` इंजन समर्थन। देखें [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md)।
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: 1-कमांड इंस्टॉलर `bash bin/install-raspberry-pi.sh` या लोकल `quanta_core --serve` + `tarkh-desktop` (स्वचालित `TARKH-MFlashKV-Edge v2` सहित — Pi 5 16 GB पर **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` स्वैप)। देखें [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md)।

### C. Tarkh CLI — घोषणा जल्द (TBA)

इंटरैक्टिव टर्मिनल चैट (**Tarkh CLI**) को Tarkh v2.0 से स्थगित कर दिया गया है और यह भविष्य की रिलीज़ में आएगा (**To Be Announced**)। v2.0 में **Tarkh Mobile**, **Tarkh Desktop**, या लोकल OpenAI-संगत इंजन सर्वर (`quanta_core --serve`) का उपयोग करें। देखें [docs/ROADMAP.md](../../ROADMAP.md)।

---

## दस्तावेज़ीकरण अनुक्रमणिका

| गाइड | विवरण |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **मल्टी-बेंचमार्क गुणवत्ता और मोबाइल पारेटो रिपोर्ट** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | ओपन नियतात्मक गुणवत्ता मूल्यांकन प्रोटोकॉल (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | `TARKH001` (`TVQ + PV-Tuning`) फ़ॉर्मेट, Quanta Hot-Expert RAM Pool और 256K KV आर्किटेक्चर |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | संपूर्ण गुणवत्ता, KL Divergence, 16-टास्क टूल-कॉलिंग और पारदर्शी गति प्रोटोकॉल |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Tarkh Desktop v2.4.3 गाइड (Linux, macOS, Windows और Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | Android मोबाइल ऐप गाइड (16 भाषाएँ, Deep Research V2, Auto-Compact, 1-टैप Vision, प्रोफ़ाइल) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | अपने फ़ोन को 1-टैप पेयर्ड USB-C / LAN / Bluetooth AI सर्वर में बदलें |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | नेटिव Raspberry Pi 5 (8 GB & 16 GB) सेटअप, लाइव आँकड़े और Cortex-A76 ट्यूनिंग |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` नेटिव `.tarkh` बिल्ड और Jetsam-सुरक्षित गाइड |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | निरंतर स्मार्टफोन इन्फ़रेंस के लिए व्यावहारिक पैसिव/एक्टिव डेस्क कूलिंग गाइड |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Tarkh पारदर्शी बेंचमार्क प्रोटोकॉल v2.0 विनिर्देश |
| [docs/ROADMAP.md](../../ROADMAP.md) | Tarkh v2.x रोडमैप (`Tarkh CLI` TBA, v2.1 गति व गुणवत्ता-सत्यापित कॉम्पैक्ट वेरिएंट, ऑटो-प्रोफ़ाइल) |

---

## लाइसेंस

Tarkh v2.0 एक पारदर्शी **ओपन सोर्स + वाणिज्यिक दोहरे लाइसेंस** का उपयोग करता है (कॉपीराइट © 2026 [Ruben Torney](https://rubentorney.com)):

- **इंजन, मोबाइल और डेस्कटॉप (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: **[GNU AGPL-3.0-or-later](../../../LICENSE)** (व्यक्तियों, शोधकर्ताओं और AGPL-संगत ओपन-सोर्स परियोजनाओं के लिए 100% मुफ़्त व ओपन सोर्स) **अथवा** **[Tarkh वाणिज्यिक एवं OEM लाइसेंस](../../../COMMERCIAL-LICENSE.md)** (बंद-स्रोत ऐप्स, iOS/Android App Store वितरण, OEM/SoC प्री-इंस्टॉलेशन, या वाणिज्यिक SDK एकीकरण के लिए) के तहत दोहरे-लाइसेंस प्राप्त।
- **पारदर्शी बेंचमार्क प्रोटोकॉल, दस्तावेज़ और `TARKH001` विनिर्देश (`benchmarks/`, `docs/`)**: **[Apache-2.0](../../../benchmarks/LICENSE)** के तहत उदारतापूर्वक लाइसेंस प्राप्त ताकि कोई भी स्वतंत्र रूप से ऑडिट, पुनरुत्पादन और संगत टूलिंग बना सके।
- **मॉडल वेट (`RTorney/*` Hugging Face पर)**: व्युत्पन्न क्वांटाइज़्ड वेट अपने संबंधित अपस्ट्रीम मॉडल लाइसेंस (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`) बनाए रखते हैं।
- **योगदान और श्रेय**: देखें [CLA.md](../../../CLA.md) और [NOTICE](../../../NOTICE)।

---

## v2.2.1 की नई सुविधाएँ: दस्तावेज़ स्टूडियो, इन-ऐप वेब ब्राउज़र, निरंतर वॉइस टाइपिंग और 16-भाषा लॉक

- **दस्तावेज़ स्टूडियो (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: एक्सपोर्ट करने से पहले ऐप के भीतर दस्तावेज़, Excel तालिका और 16:9 स्लाइड का लाइव पूर्वावलोकन देखें और संलग्न फ़ाइलें सीधे पढ़ें।
- **क्लिक करने योग्य स्रोत और इन-ऐप वेब ब्राउज़र**: वेब सर्च और Deep Research के `[1]` संदर्भ, Markdown लिंक और नीचे की स्रोत पट्टी सीधे Tarkh के भीतर खुलती है और एक टैप में बंद हो जाती है।
- **मैन्युअल स्टॉप के साथ निरंतर वॉइस टाइपिंग**: बोलते समय स्वाभाविक विराम पर बंद नहीं होता; माइक बटन दोबारा दबाने पर रुकता है।
- **16-भाषा उत्तर लॉक**: अंग्रेज़ी वेब स्रोत होने पर भी उत्तर चुनी हुई ऐप भाषा में ही रहता है।
- **बिना रूट लैपटॉप थर्मल और फ़्रीक्वेंसी गार्ड (Desktop)**: लैपटॉप को स्वतः पहचानकर तापमान और पंखे को शांत रखता है।
