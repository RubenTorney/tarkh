# دليل Tarkh لنظام macOS (أجهزة Apple Silicon M1-M4 وأجهزة Intel x86_64 Mac القديمة، 8 جيجابايت / 16 جيجابايت+)

**اللغات (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | **العربية** | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **إصدار تجريبي مجتمعي لنظام macOS (`v2.4.1-macos-beta.1` على الفرع `feat/macos-intel-universal`)**
> شغّل نماذج MoE من Tarkh بصيغة `.tarkh` بحجم 15B إلى 35B دون أي تقليم (0%) محلياً وبشكل كامل دون إنترنت على **Apple Silicon (M1-M4)** و**أجهزة Intel Mac القديمة 2013-2020 (8 / 16 جيجابايت+)** و**أجهزة Intel Mac قبل 2013**. بدون Python وبدون Docker وبدون مفاتيح سحابية، مع **جميع لغات الواجهة الـ 16** مدمجة في **Tarkh Desktop** و**Tarkh.app**.

- **تحميل ملفات macOS التجريبية:** [إصدار GitHub التجريبي `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **مشاركة الاختبارات والأداء:** [تقرير قياس الأداء](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [الإبلاغ عن خطأ / ملاحظات](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. لقطات شاشة حقيقية للواجهة على macOS

يوفر Tarkh على macOS نفس الواجهة السويسرية أحادية اللون ولوحة التشخيص الحية ومعرض النماذج بنقرة واحدة وبوابة IDE وخادم Wi-Fi المحلي والـ 16 لغة المتوفرة على Linux وWindows وAndroid وRaspberry Pi 5.

### مساحة العمل الفاتحة (Paper Light) ولوحة التشخيص الحية (macOS)
![Tarkh Desktop على macOS - مساحة العمل ولوحة التشخيص](../../assets/screenshots/macos-desktop-cockpit.png)

### المحرك المحلي `quanta_core` والحد الآمن للذاكرة وأوضاع Eco / Balanced / Max
![Tarkh Desktop على macOS - المحرك المحلي quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### معرض النماذج بنقرة واحدة (أبطال Tarkh v2)
![Tarkh Desktop على macOS - معرض النماذج](../../assets/screenshots/macos-desktop-gallery.png)

### بوابة IDE وخادم الشبكة المنزلية عبر Wi-Fi (LAN)
![Tarkh Desktop على macOS - بوابة IDE وخادم LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### الوضع الداكن Obsidian وتبديل الـ 16 لغة مباشرة
![Tarkh Desktop على macOS - الوضع الداكن](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop على macOS - واجهة متعددة اللغات](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. أي جهاز Mac وأي ملف تنفيذي؟

| جيل جهاز Mac | معمارية المعالج | أدنى إصدار macOS | الملف الموصى به |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (أو Universal) |
| **أجهزة Intel Mac القديمة (2013-2020)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (أو Universal) |
| **أجهزة Intel Mac قبل 2013 (2011-2012)** | `x86_64` (SSE4.2 بدون AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **الحزمة الشاملة Universal Mac** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. النماذج الموصى بها حسب ذاكرة Mac (8 / 16 / 24+ جيجابايت)

| ذاكرة Mac | أفضل نموذج يومي | نموذج MoE أكبر | ملاحظات |
|---|---|---|---|
| **Mac بذاكرة 8 جيجابايت** | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) أو **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB` مع Hot-Expert Pool تلقائي) | يُنصح بسياق 8K-32K. |
| **Mac بذاكرة 16 جيجابايت** | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` بالكامل في RAM) و**`Inkling-2-Mini`** (`6.63 GiB` بالكامل في RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE مع Hot-Expert Pool تلقائي) | بدون ضغط على swap بفضل `F_NOCACHE` و`vm_statistics64`. |
| **Mac بذاكرة 24 - 64+ جيجابايت** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | جميع النماذج الثلاثة بالكامل في RAM | سياق حتى `128K` / `256K` عبر `BinKV-Q4`. |

---

## 4. التثبيت السريع (خياران)

### الخيار أ: مثبت بسطر واحد (`tarkh-desktop` + `quanta_core`، موصى به)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

التشغيل:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### الخيار ب: تطبيق macOS الشامل الأصلي (`Tarkh.app`)

1. حمّل **`Tarkh-macOS-universal.app.zip`** من [إصدار `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. فك الضغط وانقل **`Tarkh.app`** إلى `/Applications/`.
3. أزل سمة Gatekeeper مرة واحدة عبر Terminal:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. تحويل جهاز Mac قديم بذاكرة 16 جيجابايت إلى خادم ذكاء اصطناعي منزلي عبر Wi-Fi

```bash
tarkh --lan --no-open
```

يتيح تشغيل Tarkh على شبكتك المنزلية مع رمز Bearer تلقائي للهواتف والحواسيب ووكلاء البرمجة (OpenCode وClaude Code وCline وRoo).

---

## 6. البناء من المصدر على macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac قبل 2013 (SSE4.2 بدون AVX2، macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. ساعدنا في الاختبار

شغّل `quanta_core --doctor` وشاركنا طراز جهاز Mac وإصدار macOS والملف التنفيذي وسرعة `pp` / `tg` (`tok/s`) عبر GitHub Issues.

المؤلف: Ruben Torney ([rubentorney.com](https://rubentorney.com))
