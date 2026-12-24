# macOS के लिए Tarkh गाइड (Apple Silicon M1-M4 और पुराने Intel x86_64 Mac, 8 GB / 16 GB+)

**भाषाएँ (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | **हिन्दी** | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **macOS कम्युनिटी बीटा (ब्रांच `feat/macos-intel-universal`, प्री-रिलीज़ `v2.4.1-macos-beta.1`)**
> **Apple Silicon (M1-M4)**, **2013-2020 के पुराने Intel Mac (8 GB / 16 GB+)** और **2013 से पहले के Intel Mac** पर 15B से 35B तक के 0%-प्रून्ड Tarkh `.tarkh` MoE मॉडल 100% ऑफलाइन चलाएँ। कोई Python नहीं, कोई Docker नहीं, कोई क्लाउड API की नहीं, और **सभी 16 इंटरफ़ेस भाषाएँ** **Tarkh Desktop** व **Tarkh.app** दोनों में उपलब्ध हैं।

- **macOS बीटा बाइनरी डाउनलोड करें:** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **बेंचमार्क और फ़ीडबैक साझा करें:** [Hardware Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [बग रिपोर्ट / फ़ीडबैक](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. macOS इंटरफ़ेस के असली स्क्रीनशॉट

macOS पर Tarkh वही स्विस-मोनोक्रोम UI, लाइव डायग्नोस्टिक कॉकपिट, 1-क्लिक मॉडल गैलरी, IDE गेटवे, LAN Wi-Fi सर्वर और 16 भाषाएँ देता है जो Linux, Windows, Android और Raspberry Pi 5 पर हैं।

### लाइट वर्कस्पेस (Paper Light) और लाइव डायग्नोस्टिक कॉकपिट (macOS)
![macOS पर Tarkh Desktop - वर्कस्पेस और कॉकपिट](../../assets/screenshots/macos-desktop-cockpit.png)

### लोकल `quanta_core` इंजन, सेफ़ मेमोरी लिमिट और Eco / Balanced / Max प्रोफ़ाइल
![macOS पर Tarkh Desktop - लोकल quanta_core इंजन](../../assets/screenshots/macos-desktop-engine.png)

### 1-क्लिक मॉडल गैलरी (Tarkh v2 चैंपियन)
![macOS पर Tarkh Desktop - मॉडल गैलरी](../../assets/screenshots/macos-desktop-gallery.png)

### IDE गेटवे और होम Wi-Fi LAN सर्वर
![macOS पर Tarkh Desktop - IDE गेटवे और LAN शेयरिंग](../../assets/screenshots/macos-desktop-ide-lan.png)

### Obsidian डार्क मोड और लाइव 16-भाषा स्विचर
![macOS पर Tarkh Desktop - डार्क मोड](../../assets/screenshots/macos-desktop-dark.png)
![macOS पर Tarkh Desktop - बहुभाषी इंटरफ़ेस](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. कौन-सा Mac और कौन-सी बाइनरी?

| Mac जनरेशन | CPU आर्किटेक्चर और ISA | न्यूनतम macOS | अनुशंसित बाइनरी |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (या Universal) |
| **पुराने Intel Mac (2013-2020: Haswell से Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (या Universal) |
| **2013 से पहले के Intel Mac (2011-2012)** | `x86_64` (SSE4.2, बिना AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Universal Mac बंडल (Intel 2013+ और Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Mac RAM के अनुसार अनुशंसित मॉडल (8 GB / 16 GB / 24+ GB)

| Mac RAM | रोज़मर्रा के लिए सर्वश्रेष्ठ | बड़ा MoE मॉडल | नोट्स |
|---|---|---|---|
| **8 GB Mac** | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) या **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, ऑटो Hot-Expert Pool) | कॉन्टेक्स्ट 8K-32K रखें। |
| **16 GB Mac** | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% RAM में) और **`Inkling-2-Mini`** (`6.63 GiB`, 100% RAM में) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE, ऑटो Hot-Expert Pool) | `F_NOCACHE` और `vm_statistics64` से स्वैप थ्रैशिंग नहीं। |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | तीनों मॉडल 100% RAM में | `BinKV-Q4` के साथ `128K` / `256K` तक कॉन्टेक्स्ट। |

---

## 4. त्वरित इंस्टॉलेशन (2 विकल्प)

### विकल्प A: 1-लाइन इंस्टॉलर (`tarkh-desktop` + `quanta_core`, अनुशंसित)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

चलाएँ:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### विकल्प B: नेटिव Universal ऐप (`Tarkh.app`)

1. [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1) से **`Tarkh-macOS-universal.app.zip`** डाउनलोड करें।
2. अनज़िप करके **`Tarkh.app`** को `/Applications/` में रखें।
3. टर्मिनल में एक बार Gatekeeper क्वारंटाइन हटाएँ:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. पुराने 16 GB Mac को शांत होम Wi-Fi AI सर्वर बनाएँ

```bash
tarkh --lan --no-open
```

ऑटो Bearer टोकन के साथ अपने घर के Wi-Fi पर फ़ोन, लैपटॉप और कोडिंग एजेंट्स (OpenCode, Claude Code, Cline, Roo) से जोड़ें।

---

## 6. macOS पर सोर्स से बिल्ड करें

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# 2013 से पुराना Intel Mac (SSE4.2, बिना AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. टेस्टिंग में मदद करें

`quanta_core --doctor` चलाएँ और अपना Mac मॉडल, macOS वर्ज़न, बाइनरी और `pp` / `tg` (`tok/s`) GitHub Issues पर साझा करें।

लेखक: Ruben Torney ([rubentorney.com](https://rubentorney.com))
