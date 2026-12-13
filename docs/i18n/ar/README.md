<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="أيقونة تطبيق Tarkh أحادية اللون" />
</p>

<h1 align="center" dir="rtl">Tarkh — محرك ذكاء اصطناعي خاص على الجهاز، تطبيق هاتف، سطح مكتب وRaspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <b>العربية</b></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**منظومة Tarkh `v1.3.1`** هي بيئة ذكاء اصطناعي خاصة ومكتفية ذاتيًا، تعتمد على محرك الاستدلال C++20 ARM64 الخالي من التبعيات (`quanta_core/`، بحجم `2.2 MiB`)، وتطبيق Android أحادي اللون بالطابع السويسري (`quanta_app/`، بملف APK ARM64 خفيف بحجم `19.68 MB`)، و**واجهة الويب عبر USB-C** المدمجة دون تثبيت، و**تطبيق سطح المكتب بلغة Rust الخالصة `tarkh-desktop` (ملف ثنائي ساكن بحجم `700–747 KB`)**، وتسريع **Raspberry Pi 5 (16 GB) الأصلي** — مع **أربع معماريات C++20 أصلية**، و**معرض نماذج محمولة منتقى يتفوّق على Unsloth Dynamic 2.0**، و**قفل ذاكرة UMA RAM غير القابلة للتبديل عبر Vulkan KGSL (`0.0 MiB` swap)**، وميزة **Continuity عبر USB-C / Bluetooth**، **دون أي استدعاءات سحابية ودون أي مفاتيح API**:

1. **نموذج `Nanbeige4.3-3B` (جديد: محرك Looped 44L الأصلي + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): نموذج دون تقليم بحجم `2.46 GiB` بصيغة `Mobile-GSQ-Q4_0` مع مُولِّد مسودة DFlash2 block-8 مُحزَّم مسبقًا بحجم `469 MiB` (إقلاع `0.01 s`، دون فقدان `0-ULP`) يحقق **`80.42%` macro** (**`100%` Tool-Call**، **`84.2%` MBPP+**، **`87.3%` GSM8K**)، وسرعة **`19.9 tok/s`** على Galaxy S24 Ultra، و**`6.61 tok/s`** على Raspberry Pi 5.
2. **نموذج `Qwen4-35B-A3B` (نسخة `256E-Unpruned-v2` بتقليم `0%` + الرؤية الأصلية + محرك `v6.3` Turbo لـ Raspberry Pi 5)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): جودة فعلية تبلغ **`8.9 / 10`** على هاتف **Galaxy S24 Ultra بذاكرة 12 GB** قياسي (قفل Vulkan KGSL بحجم `6.06 GiB` + وحدة MTP Dec-7 `SymQ2` بحجم `246 MiB` → **`10.91 tok/s`** في Python / **`15.08 tok/s`** في تعديل الشيفرة `2.21×`)، وسرعة **`15.20 tok/s` عبر CLI / `14.41 tok/s` عبر SSE المباشر أصالةً على Raspberry Pi 5 (16 GB)** (`+95%` مقارنةً بـ `v4`، مع `0` swap)، إضافةً إلى زر تبديل **Qwen4 Vision** الأصلي عبر `quanta_core --mmproj` (`Fixes #6`).
3. **نموذج `MiniCPM5-15B-A2.5B` (نسخة `160E-Hybrid8L-1KChat-v13PV` بتقليم `0%`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): مقفل بنسبة 100% بحجم `5.74 GiB` داخل ذاكرة Vulkan KGSL (`-31.0%` KLD، جودة **`8.8 / 10`**) محققًا **`24.13 tok/s`** للسياق القصير · **`15.69 tok/s` عند `16K`** (`3.23×`) · **`12.84 tok/s` عند `32K`** عبر MSA-2 + `K8V4`.
4. **نموذج `Inkling-2-Mini` (ذاكرة KV `Q4_0` بسعة `128K` مقيمة في RAM)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): بنية MoE متكررة مدمجة بحجم `3.17–3.27 GiB` (`28.5 tok/s` عند `B=1`، و**`19.3 tok/s` عند `128K`** دون أي تسرب للقرص `0 MiB`) + حزم LoRA Self-Speculative اختيارية بمرور واحد (بنسبة قبول دقيقة `89.5%–92.6%`).
5. **معرض وكلاء Tarkh للأجهزة المحمولة (أكثر من 10 نماذج مدرَّبة دون 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): ملفات GGUF محمولة مُقطَّرة ومدرَّبة بـ QAT (`0.40–5.03 GB`) عبر عائلات Qwen3 وQwen3.5 وMinistral-3 وGranite-4.0 وPhi-4-mini وLlama-3.2 وGemma-3 وSmolLM3 وLFM2.5 و`Tarkh-Slides-0.8B` (عروض PPTX دون إنترنت)، متفوقةً على Unsloth Dynamic 2.0 الرسمي بفارق **`+11.6` إلى `+35.6` نقطة TPAI** بالحجم نفسه أو أصغر.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="أبرز مميزات إصدار Tarkh v1.3.1" />
</p>

---

## ما الجديد في `v1.3.0`

- **محرك `Nanbeige4.3-3B` Looped 44L الأصلي (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: معمارية Transformer متكررة 22×2 كاملة (`44` طبقة منطقية) مع نوى `148× TileQ4_0_4r` NEON SDOT / `i8mm` + فك ترميز تخميني DFlash2 block-8 مُحزَّم مسبقًا `DF2P` (إقلاع `0.01 s`، دون فقدان `0-ULP`) — بسرعة **`19.9 tok/s`** على Galaxy S24 Ultra (`3.67×` مقارنةً بـ `B=1`) و**`6.61 tok/s`** على Raspberry Pi 5 (`3.46×`).
- **دعم Raspberry Pi 5 (16 GB) الأصلي ومحرك `v6.3` Turbo**: يحقق `Qwen4-35B-A3B 256E-Unpruned` (بتقليم `0%`) ذروة **`15.20 tok/s`** عبر CLI و**`14.41 tok/s`** عبر بث HTTP SSE المباشر (`0.32 s` لزمن أول رمز TTFT، وقبول MTP بنسبة `77.5%–87.5%`، مع `0` swap) على معالج Pi 5 ARM Cortex-A76 القياسي (`2.4 GHz`) عبر نوى DOTPROD المتداخلة الكتل، وتوجيه Flat-6 MoE، و`lm_head` الكسول ثلاثي المراحل، ومزامنة ذاكرة KV الكاملة للمُوجِّه مع MTP على الخادم. يتضمن مثبِّتًا بأمر واحد [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) وملفات ثنائية ساكنة musl مبنية مسبقًا لمعماريات `aarch64` (`684 KB`) و`armv7` (`659 KB`).
- **تطبيق `tarkh-desktop v1.3.1` بلغة Rust الخالصة (ملف ثنائي ساكن لـ Linux بحجم `700 KB` دون أي crates خارجية)**: مساحة عمل مكتبية ثلاثية الأجزاء بالطابع السويسري أحادي اللون وبوابة OpenAI تتضمن **قياس `⚡ KV Cache %` الحي**، وتعطيل وضع Think افتراضيًا، وتثبيت سياق `@file`، وعزلًا نظيفًا لمجلد العمل المؤقت، واتصالًا بنقرة واحدة بهاتفك (عبر USB-C / Bluetooth)، أو Raspberry Pi 5، أو `quanta_core` المحلي.
- **واجهة الويب عبر USB-C المدمجة والمحسَّنة + معرض النماذج المدمج**: وصِّل هاتفك بأي كمبيوتر عبر USB-C وافتح `http://127.0.0.1:8080/` — دون أي تثبيت، مع أشرطة عائمة مستديرة بالطابع السويسري أحادي اللون، وتبديل كامل بين الوضعين الفاتح والداكن، و**معرض مدمج يضم 11 نموذجًا** لاستعراض النماذج والتبديل بينها مباشرةً من متصفحك.
- **وضع Tarkh Continuity المبسَّط ثنائي الأنماط (`[ Host | Client ]`)**: اربط جهازي Android (مثل Galaxy S24 Ultra → Galaxy Tab) عبر **Bluetooth Classic SPP / BLE** — استهلاك منخفض للبطارية، دون استنزاف نقطة اتصال Wi-Fi، ويعمل حتى في وضع الطيران.
- **الرؤية الأصلية لنموذج Qwen4-35B (`quanta_core/qwen4_vision.hpp`، `Fixes #6`)**: دعم مدمج لمسقِط ViT ذي 27 طبقة `mmproj-Qwen4-35B-A3B-Q8_0.gguf` مباشرةً داخل `quanta_core` (ترميز الصورة خلال `2.93 s` على Pi 5) مع زر عين لتبديل Vision بنقرة واحدة في صندوق الكتابة.
- **قفل ذاكرة UMA RAM غير القابلة للتبديل عبر Vulkan KGSL (`--vk-lock`)**: يقفل `4.5–6.06 GiB` في ذاكرة UMA `HOST_CACHED` التابعة لمشغِّل GPU على أجهزة Android غير المكسورة الحماية (`VmSwap = 0.0 MiB`، مع زيادة الإنتاجية بنسبة `+31.5%` إلى `+53.4%`، وتسريع TTFT بمقدار `2.8×–4.5×`).
- **الحفاظ على السياق متعدد الأدوار ونتائج البحث على الويب**: يحتفظ بحقائق البحث على الويب، ونقاط التحقق لبادئة KV، والأدوار المتوقفة سليمةً عبر المطالبات اللاحقة دون إعادة بحث غير ضرورية.
- **أجهزة Apple Silicon (macOS / iOS — *نسخة تجريبية · جاهزة للاختبار*)**: واجهة C-ABI داخل العملية (`QuantaCore.xcframework`) مُجمَّعة ومُتحقَّق منها على CI `macos-15` عبر المحركات الأربعة جميعها (`Qwen4`، `MiniCPM5`، `Inkling-2`، `Nanbeige4.3`). راجع [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## الواجهات الجديدة والتسجيلات المباشرة بالزمن الحقيقي `1.0×`

### 1. دعم Raspberry Pi 5 (16 GB) الأصلي — `Qwen4-35B-A3B` (`256E-Unpruned`، تقليم `0%`) بسرعة `15.20 tok/s` CLI / `14.41 tok/s` SSE مباشر

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB يبث نموذج Qwen4-35B-A3B دون تقليم مباشرة بسرعة 14.41 tok/s (بالزمن الحقيقي 1.0x، quanta_core v6.3)" />
  </a><br/>
  <sub dir="rtl"><b>Raspberry Pi 5 (16 GB) · بث SSE مباشر بالزمن الحقيقي 1.0×</b> — نموذج <code>Qwen4-35B-A3B 256E-Unpruned</code> يبث مباشرةً من الخادم بسرعة <code>14.41 tok/s</code> (زمن <code>0.32 s</code> TTFT، قبول MTP بنسبة <code>77.5%</code>، ذروة CLI تبلغ <code>15.20 tok/s</code>، و<code>0</code> swap، وتردد <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">مشاهدة فيديو القياس MP4 بسرعة 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">مشاهدة فيلم إطلاق v1.3.0 الكامل</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="تسريع Qwen4-35B-A3B بتقليم 0% من quanta_core v4 إلى v6.3 على Raspberry Pi 5" />
</p>

### 2. واجهة الويب عبر USB-C دون تثبيت ومعرض النماذج المدمج (تُقدَّم مباشرةً من هاتفك)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="واجهة ويب USB-C في Tarkh v1.3.1 بالوضع الفاتح مع أشرطة عائمة مستديرة" /></a><br/>
      <sub dir="rtl"><b>واجهة الويب عبر USB-C (الوضع الفاتح)</b> — مساحة عمل في المتصفح دون تثبيت عبر USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">مشاهدة فيديو MP4 المباشر 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="معرض النماذج المدمج في واجهة ويب USB-C لـ Tarkh v1.3.1" /><br/>
      <sub dir="rtl"><b>معرض نماذج الويب المدمج</b> — تصفح نماذج Tarkh المحمولة وبدِّل بينها مباشرةً من متصفح جهازك (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">الوضع الداكن</a>)</sub>
    </td>
  </tr>
</table>

### 3. عميل `tarkh-desktop v1.3.1` بلغة Rust الخالصة (ملف ثنائي ساكن `700 KB`، قياس `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 بالوضع الفاتح مع قياس KV Cache" /></a><br/>
      <sub dir="rtl"><b>Tarkh Desktop (الوضع الفاتح)</b> — مساحة عمل ثلاثية الأجزاء + قياس <code>⚡ KV Cache %</code> المباشر · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">مشاهدة فيديو MP4 المباشر 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 بالوضع الداكن Obsidian" /><br/>
      <sub dir="rtl"><b>Tarkh Desktop (Obsidian Dark)</b> — مكتبة Rust std الخالصة، <code>700 KB</code> على x86_64 / <code>684 KB</code> على Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">وثائق سطح المكتب</a>)</sub>
    </td>
  </tr>
</table>

### 4. واجهة تطبيق Tarkh الجديدة لنظام Android (ملف APK ARM64 خفيف بحجم `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="مركز نماذج Tarkh v1.3.1 لنظام Android والمعرض المراعي لحجم RAM" /><br/>
      <sub dir="rtl"><b>مركز النماذج المراعي لـ RAM</b> — يتلاءم تلقائيًا مع أجهزة 6–24 GB مع شارات قدرات مباشرة</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="مشاركة الحوسبة عبر USB-C وBluetooth في Tarkh v1.3.1" /><br/>
      <sub dir="rtl"><b>مشاركة الحوسبة (USB-C وBT)</b> — اتصال بنقرة واحدة مع OpenCode وCline وClaude Code وWeb UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="واجهة الدردشة Obsidian Dark في Tarkh v1.3.1" /><br/>
      <sub dir="rtl"><b>مساحة عمل Obsidian Dark</b> — محادثة دون إنترنت، وزر Vision، وتصدير PDF/PPTX، وContinuity</sub>
    </td>
  </tr>
</table>

---

## اختبارات الجودة والسرعة لنموذج `Nanbeige4.3-3B` Tarkh Boost

مدمج أصالةً داخل `quanta_core/nanbeige.hpp` (`22×2 = 44` طبقة متكررة، نواة `TileQ4_0_4r` + مُولِّد مسودة `DF2P` DFlash2 block-8، تقليم `0%`، حجم `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="اختبار Nanbeige4.3-3B Tarkh Boost مقابل النسخة الأساسية الرسمية على 5 معايير" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="سرعة Nanbeige4.3-3B Tarkh Boost على Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="سرعة Nanbeige4.3-3B Tarkh Boost على Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## معرض وكلاء Tarkh للأجهزة المحمولة مقارنةً بنماذج Unsloth Dynamic 2.0 الرسمية

كل وكيل مدمج في [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) مُدرَّب بخط معالجة Tarkh للتقطير المراعي للتكميم (QAT) ومزج النماذج (model-soup)، ومُختبَر وجهًا لوجه ضد ملفات GGUF الرسمية من Unsloth Dynamic 2.0 (شاهد أيضًا [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="حدود باريتو لمعرض وكلاء Tarkh المحمول مقارنةً بـ Unsloth Dynamic 2.0 الرسمي" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="نتائج المقارنة المباشرة وجهًا لوجه مع Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="إثبات التفوق عبر 10 عائلات معمارية للنماذج" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="اختبار نموذج Tarkh-Slides المؤسسي لإنشاء PPTX دون إنترنت" />
</p>

---

## تشكيلة النماذج (متطابقة 100% مع Hugging Face)

### 1. نموذج `Nanbeige4.3-3B` (بنية Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(جديد في `v1.3.0`)*

| الملف المنشور (متاح على HF) | الحجم | التقليم | جودة 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | جهاز Galaxy S24 Ultra (`--vk-lock`) | جهاز Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2، `3.67×`)* | **`6.61 tok/s`** *(+DFlash2، `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% دون فقدان `0-ULP`** | إقلاع `0.01 s` · `acc 66–77%` | إقلاع `0.01 s` · تحقق `520 ms` |

---

### 2. نموذج `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

نموذج هجين 35B MoE + Gated DeltaNet + تدفق Flash PLE (`0 MiB` من RAM لجدول n-gram المكوّن من 160 مليون صف) + وحدة Dec-7 MTP أصلية / DFlash2 / رؤية أصلية (`quanta_core/qwen4_vision.hpp`):

| النموذج / الملف المرافق (متاح على HF) | القرص / RAM النشطة | التقليم | الجودة (`مباشر` / `Blind PPL`) | جهاز S24 Ultra (`quanta_core v1.3.0`) | جهاز Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% تقليم)* | **`10.91`** Python · **`15.08`** تعديل (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE مباشر (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | مناسب لأجهزة ARM64 بذاكرة 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`، RAM `3.53 GiB`) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | هواتف 16 GB / بطاقات GPU / Apple Silicon | `132.6–168.0 tok/s` على RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% مطابق بالبت** | **`10.91`** Python · **`15.08`** تعديل (`-218 MiB`) | مُولِّد مسودة MTP الموصى به للهواتف |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% مطابق بالبت** | `1.92×` CPU | **`15.20 tok/s`** على Pi 5 (`87.5%` acc · مسودة `23.6 ms`) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | رؤية أصلية / DF2 | رؤية بنقرة واحدة (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** لترميز ViT بدقة 256×256 على Pi 5 |

---

### 3. نموذج `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| النموذج / الملف المرافق (متاح على HF) | الحجم / RAM النشطة | التقليم / `K` | Blind KLD | جهاز S24 Ultra قصير / `16K` / `32K` (`0` swap) | الجودة الفعلية | الجهاز المستهدف |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`، `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **الأجهزة الرائدة 12 GB — بطل البرمجة و`32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`، `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **هواتف 12 GB — أقصى سرعة خام** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | مجلِّب مسبق للخبراء من طبقتين | دون فقدان | مجلِّب تدفق اختياري |

---

### 4. نموذج `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| النموذج / الملف المرافق (متاح على HF) | الحجم | التقليم / `K` | Blind KLD / Top-1 | جهاز S24 Ultra `4K` (`B=1` / `pp256`) | جهاز S24 Ultra `128K` (`0` تسرب) | الجهاز المستهدف |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`، `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(فائض `5.18 GiB`)* | **هواتف 6–12 GB (سرعة `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`، `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(فائض `4.97 GiB`)* | **هواتف 8–12 GB (جودة مدمجة)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`، `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` على RTX 3090 | *لأجهزة 16 GB+ فقط* | **هواتف 16 GB+، وPi 5، وGPU سطح المكتب** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% دون فقدان** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | تراجع SWA KV دقيق بالبت | خيار `--self-spec-lora` |

---

### 5. معرض وكلاء الأجهزة المحمولة المنتقين دون 5B — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(جديد في `v1.3.0`)*

| النموذج (بنقرة واحدة داخل Tarkh Models Hub ومعرض ويب USB-C) | الحجم | النتيجة البارزة مقارنةً بـ Unsloth Dynamic 2.0 | فئة RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` مقارنةً بـ Unsloth 0.6B — ويتفوق على Unsloth 2B!) · `62 tok/s` على S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` على S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` على S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` على S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · وكيل هجين مدمج | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` إلى `+26.2` مقارنةً بـ Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` مقارنةً بـ Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## معمارية Continuity والحوسبة (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="معمارية الاستمرارية Tarkh v1.3.1 — واجهة ويب USB-C، اقتران الجهاز اللوحي عبر Bluetooth، Tarkh Desktop، وRaspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="توسيع السياق الطويل عبر MSA-2 وQSA في Tarkh v1.3.1 على Samsung Galaxy S24 Ultra" />
</p>

- **دليل مستخدم التطبيق الكامل**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **خادم الحوسبة (واجهة ويب USB-C، Bluetooth RFCOMM، OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **جهاز Raspberry Pi 5 / Linux ARM64 (أداء `15.20 tok/s` لـ Qwen4 + `6.61 tok/s` لـ Nanbeige أصالةً + البوابة)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **العميل المتكامل بلغة Rust الخالصة (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **أجهزة Apple Silicon (iOS / iPadOS / macOS — *نسخة تجريبية · جاهزة للاختبار*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## التثبيت والتشغيل خلال 60 ثانية

1. **تطبيق Android (ملف APK ARM64 خفيف بحجم `19.68 MB`)**: حمِّل `Tarkh-v1.3.1-arm64.apk` من [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (توزيع تلقائي ثنائي التعليمات `i8mm` + ARM64 المحمول).
2. **إضافة النماذج (المعرض أو مجلد السحب دون نسخ Zero-Copy)**: تصفح **Tarkh → Models** للتنزيل من المعرض المراعي لحجم RAM (`Nanbeige4.3-3B Tarkh Boost`، `Tarkh-Agent-Mobile-GGUF`، `Qwen4-35B`، `MiniCPM5-15B`، `Inkling-2-Mini`)، أو ضع ملفات `.gguf` مباشرةً داخل `/Android/media/dev.quanta.quanta_app/models/` ثم اضغط **Rescan**.
3. **توصيل الكمبيوتر أو الجهاز اللوحي أو Raspberry Pi 5**:
   - **واجهة الويب عبر USB-C (دون تثبيت)**: وصِّل الهاتف عبر USB-C، ونفِّذ `adb forward tcp:8080 tcp:8080`، ثم افتح `http://127.0.0.1:8080/` في أي متصفح سطح مكتب.
   - **تطبيق Tarkh Desktop (ملف ثنائي ساكن لـ Linux بحجم `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **استمرارية Bluetooth (الهاتف ↔ الجهاز اللوحي / الكمبيوتر)**: افتح **Tarkh Continuity (`Host | Client`)** أو شغِّل `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **جهاز Raspberry Pi 5 (16 GB)**: شغِّل `./bin/install-raspberry-pi.sh` أو أطلق `quanta_core` أصالةً (`15.20 tok/s` CLI / `14.41 tok/s` SSE مباشر لـ Qwen4-35B، و`6.61 tok/s` لـ Nanbeige4.3-3B).

---

## البناء من المصدر وبوابات التحقق

```bash
# 1. بناء محركات Android ثنائية التعليمات ARM64 ‏(libquanta_core.so + libquanta_core_i8mm.so، عبر NDK 28)
./bin/build-quanta-core.sh

# 2. تشغيل اختبارات الوحدة لـ C++20 على المضيف (35/35 نواة + Nanbeige looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. التحقق من بنية C-ABI لـ Apple Silicon، وجسر Bluetooth TKBT، والاختبار الذاتي لـ Tarkh Desktop بلغة Rust الخالصة
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. تشغيل التحليل الساكن لـ Flutter (0 مشاكل)، وحزمة الاختبارات (75/75 ناجح)، وبناء APK ARM64 خفيف بحجم <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
