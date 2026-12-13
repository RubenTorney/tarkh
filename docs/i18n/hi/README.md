<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh मोनोक्रोम ऐप आइकन" />
</p>

<h1 align="center">Tarkh — निजी ऑन-डिवाइस AI इंजन, मोबाइल ऐप, डेस्कटॉप और Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <b>हिन्दी</b> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** एक आत्मनिर्भर निजी AI इकोसिस्टम है, जो हमारे निर्भरता-रहित C++20 ARM64 इन्फ़रेंस इंजन (`quanta_core/`, `2.2 MiB`), स्विस-मोनोक्रोम Android ऐप (`quanta_app/`, स्लिम `19.68 MB` ARM64 APK), बिल्ट-इन ज़ीरो-इंस्टॉल **USB-C Web UI**, **प्योर-Rust `tarkh-desktop` (`700–747 KB` स्टैटिक बाइनरी)** और **नेटिव Raspberry Pi 5 (16 GB)** एक्सेलेरेशन द्वारा संचालित है — जिसमें **चार नेटिव C++20 आर्किटेक्चर**, **Unsloth Dynamic 2.0 को पछाड़ने वाली क्यूरेटेड मोबाइल मॉडल गैलरी**, **Vulkan KGSL नॉन-स्वैपेबल UMA RAM लॉकिंग (`0.0 MiB` swap)**, **USB-C / Bluetooth Continuity**, **ज़ीरो क्लाउड कॉल और ज़ीरो API कीज़** शामिल हैं:

1. **`Nanbeige4.3-3B` (नया: नेटिव Looped 44L इंजन + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): ज़ीरो-प्रूनिंग `2.46 GiB` `Mobile-GSQ-Q4_0` + `469 MiB` प्रीपैक्ड DFlash2 block-8 ड्राफ़्टर (`0.01 s` बूट, `0-ULP` लॉसलेस) जो **`80.42%` मैक्रो** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), Galaxy S24 Ultra पर **`19.9 tok/s`** और Raspberry Pi 5 पर **`6.61 tok/s`** की गति देता है।
2. **`Qwen4-35B-A3B` (0%-प्रून्ड `256E-Unpruned-v2` + नेटिव Vision + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): स्टॉक **12 GB Galaxy S24 Ultra** पर **`8.9 / 10`** लाइव गुणवत्ता (`6.06 GiB` Vulkan KGSL लॉक + `246 MiB` Dec-7 `SymQ2` MTP → **`10.91 tok/s`** Python / **`15.08 tok/s`** कोड एडिट `2.21×`), **Raspberry Pi 5 (16 GB) पर नेटिव `15.20 tok/s` CLI / `14.41 tok/s` लाइव SSE** (`v4` की तुलना में `+95%`, `0` swap), साथ में नेटिव `quanta_core --mmproj` **Qwen4 Vision** टॉगल (`Fixes #6`)।
3. **`MiniCPM5-15B-A2.5B` (0%-प्रून्ड `160E-Hybrid8L-1KChat-v13PV`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): Vulkan KGSL RAM में 100% लॉक किया गया `5.74 GiB` (`-31.0%` KLD, **`8.8 / 10`**) जो MSA-2 + `K8V4` के ज़रिए शॉर्ट कॉन्टेक्स्ट में **`24.13 tok/s`** · **`16K` पर `15.69 tok/s`** (`3.23×`) · **`32K` पर `12.84 tok/s`** प्राप्त करता है।
4. **`Inkling-2-Mini` (`128K` RAM-रेज़िडेंट `Q4_0` KV)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): कॉम्पैक्ट `3.17–3.27 GiB` लूप्ड MoE (`28.5 tok/s` `B=1`, **`128K` पर `19.3 tok/s`** डिस्क स्पिल `0 MiB` के साथ) + वैकल्पिक 1-पास LoRA Self-Speculative पैक (`89.5%–92.6%` सटीक स्वीकृति)।
5. **Tarkh Mobile Agent Gallery (5B से छोटे 10+ प्रशिक्षित मॉडल)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 और `Tarkh-Slides-0.8B` (ऑफ़लाइन PPTX) के डिस्टिल्ड और QAT-प्रशिक्षित मोबाइल GGUF (`0.40–5.03 GB`), जो समान या छोटे आकार में आधिकारिक Unsloth Dynamic 2.0 को **`+11.6` से `+35.6` TPAI अंकों** से पछाड़ते हैं।

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 रिलीज़ की मुख्य विशेषताएं" />
</p>

---

## `v1.3.0` में नया क्या है

- **नेटिव `Nanbeige4.3-3B` Looped 44L इंजन (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: `148× TileQ4_0_4r` NEON SDOT / `i8mm` कर्नेल के साथ पूर्ण 22×2 लूप्ड ट्रांसफ़ॉर्मर (`44` लॉजिकल लेयर्स) + प्रीपैक्ड `DF2P` DFlash2 block-8 स्पेक्युलेटिव डिकोडिंग (`0.01 s` बूट, `0-ULP` लॉसलेस) — Galaxy S24 Ultra पर **`19.9 tok/s`** (`B=1` की तुलना में `3.67×`) और Raspberry Pi 5 पर **`6.61 tok/s`** (`3.46×`)।
- **नेटिव Raspberry Pi 5 (16 GB) सपोर्ट और `v6.3` Turbo इंजन**: `Qwen4-35B-A3B 256E-Unpruned` (`0%` प्रून्ड) स्टॉक Pi 5 ARM Cortex-A76 (`2.4 GHz`) पर ब्लॉक-इंटरलीव्ड DOTPROD कर्नेल, Flat-6 MoE रूटिंग, 3-स्टेज लेज़ी `lm_head` और फुल सर्वर MTP प्रॉम्प्ट KV-सिंक के ज़रिए **`15.20 tok/s`** CLI पीक और **`14.41 tok/s`** लाइव HTTP SSE (`0.32 s` TTFT, `77.5%–87.5%` MTP स्वीकृति, `0` swap) प्राप्त करता है। इसमें 1-कमांड इंस्टॉलर [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) और प्रीबिल्ट स्टैटिक musl `aarch64` (`684 KB`) तथा `armv7` (`659 KB`) बाइनरी शामिल हैं।
- **प्योर-Rust `tarkh-desktop v1.3.1` (`700 KB` स्टैटिक Linux बाइनरी, शून्य बाहरी crates)**: **लाइव `⚡ KV Cache %` टेलीमेट्री**, डिफ़ॉल्ट Think OFF, `@file` कॉन्टेक्स्ट पिनिंग, स्वच्छ अस्थायी-फ़ोल्डर वर्कस्पेस आइसोलेशन और आपके फ़ोन (USB-C / Bluetooth), Raspberry Pi 5 या स्थानीय `quanta_core` से 1-क्लिक कनेक्शन के साथ 3-पैन स्विस-मोनोक्रोम डेस्कटॉप वर्कस्पेस और OpenAI गेटवे।
- **अपग्रेडेड एम्बेडेड USB-C Web UI + बिल्ट-इन मॉडल गैलरी**: अपने फ़ोन को USB-C से किसी भी PC में प्लग करें और `http://127.0.0.1:8080/` खोलें — बिना किसी इंस्टॉलेशन के, फ़्लोटिंग राउंडेड स्विस-मोनोक्रोम बैनर, पूर्ण डार्क/लाइट टॉगल और सीधे ब्राउज़र से मॉडल देखने/बदलने के लिए बिल्ट-इन **11-मॉडल गैलरी**।
- **सरलीकृत 2-मोड Tarkh Continuity (`[ Host | Client ]`)**: दो Android डिवाइस (जैसे Galaxy S24 Ultra → Galaxy Tab) को **Bluetooth Classic SPP / BLE** से कनेक्ट करें — कम बैटरी खपत, Wi-Fi हॉटस्पॉट से बैटरी खर्च नहीं, और एयरप्लेन मोड में भी काम करता है।
- **Qwen4-35B नेटिव Vision (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: सीधे `quanta_core` के भीतर बिल्ट-इन 27L ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf` सपोर्ट (Pi 5 पर `2.93 s` इमेज एनकोड) और कंपोज़र में 1-टैप Vision आई टॉगल।
- **Vulkan KGSL नॉन-स्वैपेबल UMA RAM लॉक (`--vk-lock`)**: अनरूटेड Android पर GPU-ड्राइवर `HOST_CACHED` UMA मेमोरी में `4.5–6.06 GiB` लॉक करता है (`VmSwap = 0.0 MiB`, `+31.5%` से `+53.4%` थ्रूपुट, `2.8×–4.5×` तेज़ TTFT)।
- **मल्टी-टर्न कॉन्टेक्स्ट और वेब-सर्च रिकॉल संरक्षण**: अनावश्यक दोबारा खोज किए बिना फ़ॉलो-अप प्रॉम्प्ट में वेब-सर्च तथ्य, KV प्रीफ़िक्स चेकपॉइंट और रुके हुए टर्न सुरक्षित रखता है।
- **Apple Silicon (macOS / iOS — *प्रायोगिक बिल्ड · परीक्षण के लिए तैयार*)**: इन-प्रोसेस C-ABI (`QuantaCore.xcframework`) को चारों इंजन (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`) पर `macos-15` CI में कंपाइल और सत्यापित किया गया है। देखें [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)।

---

## नए इंटरफ़ेस और लाइव `1.0×` रीयल-टाइम कैप्चर

### 1. नेटिव Raspberry Pi 5 (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` प्रून्ड) `15.20 tok/s` CLI / `14.41 tok/s` लाइव SSE पर

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB पर 0%-प्रून्ड Qwen4-35B-A3B 14.41 tok/s पर लाइव स्ट्रीमिंग (1.0x रीयल टाइम, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · 1.0× रीयल-टाइम लाइव SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> सर्वर पर <code>14.41 tok/s</code> पर लाइव स्ट्रीमिंग (<code>0.32 s</code> TTFT, <code>77.5%</code> MTP स्वीकृति, <code>15.20 tok/s</code> CLI पीक, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">1.0× टेलीमेट्री MP4 देखें</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">पूर्ण v1.3.0 लॉन्च फ़िल्म देखें</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Raspberry Pi 5 पर Qwen4-35B-A3B 0% Pruned quanta_core v4 से v6.3 स्पीडअप" />
</p>

### 2. ज़ीरो-इंस्टॉल USB-C Web UI और एम्बेडेड मॉडल गैलरी (सीधे आपके फ़ोन से सेवित)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="फ़्लोटिंग राउंडेड बैनर के साथ Tarkh v1.3.1 USB-C Web UI लाइट मोड" /></a><br/>
      <sub><b>USB-C Web UI (लाइट मोड)</b> — USB-C के ज़रिए ज़ीरो-इंस्टॉल ब्राउज़र वर्कस्पेस · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">1.0× लाइव MP4 देखें</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI बिल्ट-इन मॉडल गैलरी" /><br/>
      <sub><b>बिल्ट-इन वेब मॉडल गैलरी</b> — सीधे अपने PC ब्राउज़र से Tarkh मोबाइल मॉडल ब्राउज़ और स्विच करें (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">डार्क मोड</a>)</sub>
    </td>
  </tr>
</table>

### 3. प्योर-Rust `tarkh-desktop v1.3.1` (`700 KB` स्टैटिक बाइनरी, `⚡ KV Cache %` टेलीमेट्री)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="KV Cache टेलीमेट्री के साथ Tarkh Desktop v1.3.0 लाइट मोड" /></a><br/>
      <sub><b>Tarkh Desktop (लाइट मोड)</b> — 3-पैन वर्कस्पेस + लाइव <code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">1.0× लाइव MP4 देखें</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 डार्क मोड" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — प्योर Rust std, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">डेस्कटॉप डॉक्स</a>)</sub>
    </td>
  </tr>
</table>

### 4. नया Tarkh Android ऐप UI (`19.68 MB` स्लिम ARM64 APK)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android मॉडल हब और RAM-अवेयर गैलरी" /><br/>
      <sub><b>RAM-अवेयर Models Hub</b> — लाइव क्षमता बैज के साथ 6–24 GB डिवाइस के लिए स्वतः फ़िट</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="USB-C और Bluetooth के माध्यम से Tarkh v1.3.1 कंप्यूट शेयर" /><br/>
      <sub><b>कंप्यूट शेयर (USB-C &amp; BT)</b> — OpenCode, Cline, Claude Code और Web UI के लिए 1-टैप</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 Obsidian Dark चैट UI" /><br/>
      <sub><b>Obsidian Dark वर्कस्पेस</b> — ऑफ़लाइन चैट, Vision टॉगल, PDF/PPTX एक्सपोर्ट और Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — गुणवत्ता और गति बेंचमार्क

`quanta_core/nanbeige.hpp` में नेटिव रूप से निर्मित (`22×2 = 44` लूप्ड लेयर्स, `TileQ4_0_4r` + `DF2P` DFlash2 block-8 ड्राफ़्टर, `0%` प्रून्ड, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="5 बेंचमार्क पर Nanbeige4.3-3B Tarkh Boost बनाम आधिकारिक बेस" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Samsung Galaxy S24 Ultra पर Nanbeige4.3-3B Tarkh Boost की गति (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Raspberry Pi 5 पर Nanbeige4.3-3B Tarkh Boost की गति (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh Mobile Agent Gallery बनाम आधिकारिक Unsloth Dynamic 2.0

[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) में प्रत्येक कॉम्पैक्ट एजेंट Tarkh की क्वांटाइज़ेशन-अवेयर डिस्टिलेशन और मॉडल-सूप पाइपलाइन से प्रशिक्षित है और आधिकारिक Unsloth Dynamic 2.0 GGUF के साथ सीधे आमने-सामने बेंचमार्क किया गया है ([`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4) भी देखें):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh Mobile Agent Gallery पारेतो फ्रंटियर बनाम आधिकारिक Unsloth Dynamic 2.0" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Unsloth Dynamic 2.0 के मुकाबले सीधा आमने-सामने बेंचमार्क स्कोर" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="10 मॉडल परिवारों में क्रॉस-आर्किटेक्चर प्रमाण" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides ऑफ़लाइन एंटरप्राइज़ PPTX मॉडल बेंचमार्क" />
</p>

---

## मॉडल लाइनअप (Hugging Face के साथ 100% संरेखित)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(`v1.3.0` में नया)*

| आर्टिफ़ैक्ट (HF पर उपलब्ध) | आकार | प्रूनिंग | 5-Bench गुणवत्ता (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` लॉसलेस** | `0.01 s` बूट · `acc 66–77%` | `0.01 s` बूट · `520 ms` सत्यापन |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (160M-पंक्ति n-gram तालिका के लिए `0 MiB` RAM) + नेटिव Dec-7 MTP / DFlash2 / नेटिव Vision (`quanta_core/qwen4_vision.hpp`):

| मॉडल / सहयोगी फ़ाइल (HF पर उपलब्ध) | डिस्क / सक्रिय RAM | प्रूनिंग | गुणवत्ता (`लाइव` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% प्रून्ड)* | **`10.91`** Python · **`15.08`** Edit (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** लाइव SSE (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | 8–16 GB ARM64 के लिए उपयुक्त |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16 GB फ़ोन / GPU / Apple Silicon | RTX 3090 पर `132.6–168.0 tok/s` |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% बिट-एग्ज़ैक्ट** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | अनुशंसित मोबाइल MTP ड्राफ़्टर |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% बिट-एग्ज़ैक्ट** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` ड्राफ़्ट) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | नेटिव Vision / DF2 | 1-टैप Vision (`Fixes #6`) · `2.02×` DF2 | Pi 5 पर **`2.93 s`** 256×256 ViT एनकोड |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| मॉडल / सहयोगी फ़ाइल (HF पर उपलब्ध) | आकार / सक्रिय RAM | प्रूनिंग / `K` | Blind KLD | S24 Ultra शॉर्ट / `16K` / `32K` (`0` swap) | लाइव गुणवत्ता | लक्ष्य डिवाइस |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB फ़्लैगशिप — कोडिंग और `32K` चैंपियन** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12 GB फ़ोन — अधिकतम रॉ स्पीड** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | 2-लेयर एक्सपर्ट प्रीफ़ेचर | लॉसलेस | वैकल्पिक स्ट्रीमिंग प्रीफ़ेचर |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| मॉडल / सहयोगी फ़ाइल (HF पर उपलब्ध) | आकार | प्रूनिंग / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` स्पिल) | लक्ष्य डिवाइस |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` खाली)* | **6–12 GB फ़ोन (`128K` स्पीड)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` खाली)* | **8–12 GB फ़ोन (कॉम्पैक्ट गुणवत्ता)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | RTX 3090 पर `61.7 tok/s` | *केवल 16 GB+* | **16 GB+ फ़ोन, Pi 5, डेस्कटॉप GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% लॉसलेस** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | बिट-एग्ज़ैक्ट SWA KV रोलबैक | वैकल्पिक `--self-spec-lora` |

---

### 5. क्यूरेटेड सब-5B मोबाइल एजेंट गैलरी — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(`v1.3.0` में नया)*

| मॉडल (Tarkh Models Hub और USB-C वेब गैलरी में 1-टैप) | आकार | Unsloth Dynamic 2.0 की तुलना में मुख्य स्कोर | RAM स्तर |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (Unsloth 0.6B से `+35.6` — Unsloth 2B से भी आगे!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · कॉम्पैक्ट हाइब्रिड एजेंट | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (Unsloth से `+11.6` से `+26.2`) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (Unsloth से `+13.4`) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Continuity और कंप्यूट आर्किटेक्चर (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity आर्किटेक्चर — USB-C Web UI, Bluetooth टैबलेट पेयरिंग, Tarkh Desktop और Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Samsung Galaxy S24 Ultra पर Tarkh v1.3.1 MSA-2 और QSA लॉन्ग-कॉन्टेक्स्ट स्केलिंग" />
</p>

- **पूर्ण ऐप उपयोगकर्ता गाइड**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **कंप्यूट सर्वर (USB-C Web UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (नेटिव `15.20 tok/s` Qwen4 + `6.61 tok/s` Nanbeige + गेटवे)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **प्योर-Rust हैवी क्लाइंट (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *प्रायोगिक बिल्ड · परीक्षण के लिए तैयार*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## 60 सेकंड में इंस्टॉल करें और चलाएं

1. **Android ऐप (`19.68 MB` स्लिम ARM64 APK)**: [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) से `Tarkh-v1.3.1-arm64.apk` डाउनलोड करें (Dual-ISA `i8mm` + पोर्टेबल ARM64 ऑटो-डिस्पैच)।
2. **मॉडल जोड़ें (गैलरी या ज़ीरो-कॉपी ड्रॉप फ़ोल्डर)**: RAM-अवेयर गैलरी (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`) से डाउनलोड करने के लिए **Tarkh → Models** ब्राउज़ करें, या `.gguf` फ़ाइलों को सीधे `/Android/media/dev.quanta.quanta_app/models/` में डालें और **Rescan** पर टैप करें।
3. **PC, टैबलेट या Raspberry Pi 5 कनेक्ट करें**:
   - **USB-C Web UI (ज़ीरो इंस्टॉल)**: फ़ोन को USB-C के ज़रिए प्लग करें, `adb forward tcp:8080 tcp:8080` चलाएं और किसी भी डेस्कटॉप ब्राउज़र में `http://127.0.0.1:8080/` खोलें।
   - **Tarkh Desktop (`700 KB` स्टैटिक Linux बाइनरी)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (फ़ोन ↔ टैबलेट / PC)**: **Tarkh Continuity (`Host | Client`)** खोलें या `python3 bin/tarkh-bridge.py --bt auto --port 8080` चलाएं।
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh` चलाएं या `quanta_core` को नेटिव रूप से लॉन्च करें (`15.20 tok/s` CLI / `14.41 tok/s` लाइव SSE Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B)।

---

## सोर्स से बिल्ड करना और सत्यापन गेट्स

```bash
# 1. Dual-ISA ARM64 Android इंजन बिल्ड करें (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. होस्ट C++20 यूनिट टेस्ट चलाएं (35/35 कर्नेल + Nanbeige looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Apple Silicon C-ABI सिंटैक्स, Bluetooth TKBT ब्रिज और प्योर-Rust Tarkh Desktop सेल्फ़-टेस्ट सत्यापित करें
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Flutter स्टैटिक विश्लेषण (0 समस्याएं), टेस्ट सूट (75/75 PASS) और स्लिम <20 MB ARM64 APK बिल्ड चलाएं
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
