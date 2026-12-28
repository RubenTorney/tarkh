<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="أيقونة تطبيق Tarkh أحادية اللون" />
</p>

<h1 align="center" dir="rtl">Tarkh v2.4.3: محرك ذكاء اصطناعي محلي أصلي للهاتف وسطح المكتب وRaspberry Pi 5</h1>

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
  <a href="../hi/README.md">हिन्दी</a> ·
  <strong>العربية</strong>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="تنزيل Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS تجريبي"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-To%20Be%20Announced%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — يُعلن لاحقًا (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="بروتوكول القياس الشفاف v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face أكثر من 104K تنزيل"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

<div dir="rtl">

> ***"اجلب ذكاءً محليًا من الفئة الرائدة إلى الهاتف في جيبك والمكتب أمامك — دون بطاقة GPU منفصلة، ودون سحابة، ودون DGX B200."***

**Tarkh v2.0** هو محرك استدلال ذكاء اصطناعي محلي مفتوح المصدر بلغة C++20 دون أي تبعيات خارجية (`quanta_core`)، ومنظومة متعددة الأجهزة مبنية حول صيغة الأوزان المكتفية ذاتيًا **`.tarkh` (`TARKH001`)** المُحزَّمة مسبقًا للعتاد (`TVQ + PV-Tuning`) — لتشغيل نماذج **35B MoE، والاستدلال الحلقي 26.1B، و15B MoE، والكثيف 4.17B بتقليم خبراء `0%`** أصالةً دون إنترنت على **Android**، و**iPhone (iOS Beta)**، و**Raspberry Pi 5 (8 GB & 16 GB)**، و**Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(أداة **Tarkh CLI** التفاعلية — **يُعلن لاحقًا (TBA)** في إصدار قادم.)*

</div>

<p align="center">
  <img src="../../../reports/v2/i18n/ar/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="منظومة الاستدلال المحلي الموحّدة Tarkh v2.0 (Tarkh CLI — قريبًا)" /><br/>
  <sub dir="rtl"><i>ملاحظة: واجهة الطرفية <b>Tarkh CLI</b> الظاهرة في مخطط المنظومة بحالة <b>يُعلن لاحقًا (TBA)</b> — مؤجّلة عن إصدار v2.0 لتعود في تحديث لاحق.</i></sub>
</p>

---

<div dir="rtl">

## ما الجديد في Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4` و`MFlashKV v3.2` وTarkhOS v0.2 وإصلاحات Markdown)

- **تفعيل تلقائي لـ `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: يخفض ذاكرة KV RAM بنسبة **`-28.1%` إلى `-28.3%`** (`50.6 MiB` لـ Qwen4 و`71.8 MiB` لـ MiniCPM5) مع **`3/3` إبر دقيقة وتطابق SHA-256 بنسبة 100%** على Galaxy S24 Ultra وRaspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** حتى **`256K` بسرعة `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` مع `CoPrune-12`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (الوضع الافتراضي 3-pass الدقيق).
- **Raspberry Pi 5 (`16 GB`, Stock OS و[TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON عند `256K` (`+32.3%` مقابل v0.1, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **إصلاحات واجهة Markdown و16 لغة**: إصلاح القوائم المرقّمة (`1, 2, 3, 4`), وتثبيت كتل البرمجة باتجاه `LTR` داخل المحادثات العربية `RTL`, وتحديث لقطات الشاشة لجميع اللغات الـ 16.

</div>

---

<div dir="rtl">

## ما الجديد في Tarkh v2.0

- **صيغة `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`) الأصلية المكتفية ذاتيًا**: حزم ملف واحد تضم الأوزان المُكمَّمة متجهيًا والمُحزَّمة مسبقًا للعتاد (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`)، وتضمينات `INT8`، والمعايير والموجّهات الدقيقة `BF16/FP32`، ومقسِّم الرموز، وإعدادات النموذج. نوى أصلية `NEON / SDOT / i8mm` (ARM64)، و**تمهيد هجين Adreno 750 Vulkan 1.1 DP4A** (تبديل تلقائي بين CPU/GPU حسب الذاكرة)، و`AVX2` (x86-64) مُتحقَّق منها بدقة `0-ULP`. الأبطال الأربعة جميعهم يأتون بـ **تقليم خبراء `0%`** و**لوغاريتمات كاملة المفردات بنسبة `100%`**. راجع [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **نظام `TARKH-MFlashKV-Edge v2` التلقائي (`Block-16 BinKV-Q4` + تفريغ أصلي غير مرتبط بمحاذاة `4 KiB` على `f2fs` / `APFS`) — تلقائي دون أي إعداد حتى `256K`**: مفعَّل **تلقائيًا بنسبة `100%`** عبر الأبطال الأربعة ومنصات Android وiOS وRaspberry Pi 5 وTarkh Desktop — مُثبت **مطابق بالبت `0-ULP` (`0.000000e+00`)** عبر `MFlashKV` الجديد، وحفظ/استعادة `.kvcache`، والقص/الاستعادة الجزئية، و`128K`، مع اجتياز اختبار **Vault-7 Needle-in-a-Haystack لـ `6,146` رمزًا** (`67%` مفرَّغ على القرص) باستدعاء دقيق لقيمة `AMBER-FALCON-9421` وبانخفاض **`95.6×` في تضخيم القراءة** (`1,559.23 → 16.30 MiB`). يخفض ذاكرة KV RAM عند `128K–256K` بنسبة **`-84.1%` إلى `-90.3%`** — ليُطلق **أول نموذج 35B MoE بسياق `256K` على هاتف 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`، و`260.9 MiB` مقابل `2,260 MiB`، أي **توفير `-2.0 GiB` RAM**)، و`Qwen4-35B` عند `128K` بسرعة **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) و**`7.96 t/s` JSON** (`70.6 MiB`، `0` swap) على **Raspberry Pi 5 16 GB**، و`Nanbeige4.3-3B` عند `128K` (**توفير `-8.84 GiB` RAM**، `978.1` مقابل `10,032 MiB`)! مقترنًا بـ **Lazy Geometric KV**، وملف `.kvcache` الدائم (`159 ms` على S24 Ultra، و`34.9 ms` على Pi 5)، و**الضغط التلقائي (`80%` + `/compact`)**.
- **تجمّع Quanta Hot-Expert RAM Pool التلقائي وتعزيز تشغيل Qwen4 v2.0 (تلقائي دون أعلام CLI، وصفر خسارة جودة)**: على الأجهزة محدودة الذاكرة (`8–12 GB` Android/iPhone، و`8 GB` Raspberry Pi 5)، يثبّت `quanta_core` تلقائيًا خبراء MoE النشطين في الذاكرة المجهولة (`RssAnon`) بينما يبثّ الخبراء الباردين عبر تجاوز `::pread()` دون تلويث للذاكرة (`POSIX_FADV_DONTNEED` على Linux/Android، و`F_NOCACHE` + حد أمان Jetsam الصارم `os_proc_available_memory()` على iOS). مقترنًا بـ **مجمع خيوط `ThreadPool` بتقنية work-stealing 20/80**، و**ذاكرة PLE المؤقتة الأصلية `.tarkh` مع `::pread()` متوازٍ `QD=6`**، و**تحجيم موجّه `token_alpha` من ورقة EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`، و`26/26` `100%` `TC16 + Math10` عند `K=6`). على أجهزة `>=16 GB` تبقى النماذج مقيمة بالكامل في RAM بنسبة 100% دون أي عبء إضافي. **لا حاجة لأي أعلام CLI.**
- **حزم المعرض الجاهزة بنقرة واحدة + الرؤية الكسولة Lazy Vision (`0 ms` / `0 MiB` عند الإقلاع)**: ثبّت الحزم الجاهزة بالكامل بنقرة واحدة من **Tarkh Mobile** أو **Tarkh Desktop / جسر USB-C** — تشمل **حزمة `Qwen4-35B-A3B` بنقرة واحدة** النموذج الأساسي (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **الرؤية الكسولة `mmproj` (`0.57 GiB`، ViT بـ 27 طبقة)** مع **`0 ms` عبء إقلاع و`0 MiB` ذاكرة RAM في الخمول** حتى تُرفق صورتك الأولى! تشمل جميع الحزم الأربع مولّدات المسودة المتوافقة دون فقدان (`DFLASH-2` / `EAGLE-3`) مع **Prompt-Lookup دون فقدان** تلقائيًا (`+38.0%` على S24 Ultra، و`+87.5%` على Pi 5، بدقة بت `100%`).
- **محرك البحث على الويب والبحث المعمّق Deep Research Harness V2 (دون مفتاح API، محصَّن ضد SSRF)**: بحث موحّد متعدد المزوّدين (`8` مصادر للبحث السريع / `12–16` مصدرًا للبحث المعمّق) مع **تنظيف استعلام يحافظ على الكيانات**، و**بوابات صارمة لمصادر المطورين والبحث العلمي** (استعلام GitHub وHacker News وarXiv فقط عند الصلة)، و**إعادة ترتيب مقتطفات الصفحات الكاملة عبر Readability**، و**إشعارات أصلية لاكتمال البحث المعمّق** على كل من Android وTarkh Desktop.
- **تطبيق Tarkh Desktop (`1.7 MiB` بلغة Rust الخالصة) وتحديث شامل لتطبيق الهاتف (16 لغة)**: عميل سطح مكتب بلغة Rust الخالصة دون أي crates خارجية لأنظمة **Linux وmacOS وWindows وRaspberry Pi 5 (8 GB & 16 GB)** مع **اقتران USB-C بنقرة واحدة**، و**إيقاف نظيف لسطح المكتب** (دون عمليات يتيمة)، و**دعم سياق عن بُعد حتى `256K`**، ولوحة تشخيص حية، ومحرك تنزيل Android **`ForegroundService`** قابل للاستئناف، وحزمة iOS الأصلية `QuantaCore.xcframework` Beta، وأوضاع طاقة واضحة **`Eco / Balanced / Max`**، و**معايير عتاد مجتمعية اختيارية (`hardware-bench.yml`)**. *(أداة **Tarkh CLI** — **يُعلن لاحقًا (TBA)**.)*

</div>

---

<h2 dir="rtl">معرض لقطات الشاشة الحية (v2.4.3)</h2>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ar-live.png" width="100%" alt="مساحة عمل Tarkh v2.0 الحية على Android (العربية (RTL))" /><br/>
      <sub dir="rtl"><b>الهاتف المباشر (العربية (RTL))</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="مساحة عمل Tarkh v2.0 الحية على Android (Français)" /><br/>
      <sub dir="rtl"><b>الهاتف المباشر (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="مساحة عمل Tarkh v2.0 الحية على Android (简体中文)" /><br/>
      <sub dir="rtl"><b>الهاتف المباشر (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-ar-live.png" width="92%" alt="مساحة عمل Tarkh Desktop v2.4.3 الحية ولوحة التشخيص (العربية)" /><br/>
      <sub dir="rtl"><b>Tarkh Desktop v2.4.3 (Rust الخالصة · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: يُعلن لاحقًا (TBA)</i></sub>
    </td>
  </tr>
</table>

---

<div dir="rtl">

## 1. أبطال Tarkh v2.0 الأربعة المثبَّتون

تعتمد النماذج البطلة الأربعة جميعها على **تقليم خبراء `0%`**، و**لوغاريتمات كاملة المفردات بنسبة `100%`** (دون أي بتر فاقد للمفردات)، وأوزان **`TARKH001` (`TVQ + PV-Tuning`)** الموحّدة:

| النموذج الرائد | المعمارية | الحزمة الجاهزة بنقرة واحدة | bpw الفعلي | مولّد المسودة المرافق | الدقة عبر 6 مجالات مقابل BF16 | **استدعاء الأدوات الحي (16 مهمة)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`، تقليم 0%) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(يطابق `UD-IQ2_XXS` بحجم 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-حلقات 48L (دقيق `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(مقابل `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`، top-16، تقليم 0%) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(يطابق `IQ2_M` 5.41 GiB؛ `92.3%` JSON، `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L كثيف | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(مقابل `BF16` و`Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **لماذا يطرح Tarkh v2.0 نسخة `Qwen4-35B-A3B` الكاملة بحجم `8.79 GiB` (دون نسخة `S` أحادية البت):** خلال تدقيق الجودة، أدّت تجربة `Qwen4-S` (`7.52 GiB`) بضغط الخبراء الباردين إلى 1-بت إلى تراجع `GSM8K` من `73.0%` إلى `10.0%` فاستُبعدت من v2.0. وبدلًا من التضحية بالجودة، يقدّم Tarkh v2.0 نسخة **`8.79 GiB` `TVQ2 + PV-Tuning`** الكاملة دون تنازل مع **Quanta Hot-Expert RAM Pool** التلقائي (`0%` خسارة جودة) لهواتف 12 GB وPi 5 بذاكرة 8–16 GB، ويوصي بـ **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** لهواتف 8 GB. ومن المخطط طرح نسخة `S` مدمجة محكومة ببوابة جودة (`>=1.5 bpw` `TVQ1.5` مع حماية خبراء الكود والرياضيات) في v2.1؛ راجع [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### البنية الدقيقة للتكميم المختلط حسب الدور

لأن لكل دور موتر حساسية مختلفة، يوزّع Tarkh v2.0 الدقة صراحةً حسب الدور — ويُفصَح عنها بالكامل مباشرةً من ترويسة `TARKH001` لكل ملف:

</div>

<p align="center">
  <img src="../../../reports/v2/i18n/ar/tarkh_v2_quantization_anatomy.svg" width="100%" alt="البنية الدقيقة للتكميم المختلط حسب الدور في Tarkh v2.0" />
</p>

---

<div dir="rtl">

## 2. الجودة متعددة المعايير وحدود باريتو واستدعاء الأدوات مقابل الأهداف المرجعية

> **فلسفة التقييم:** هدفنا **ليس** «هزيمة» Unsloth أو Bartowski أو llama.cpp. بل نستخدم نقاط الدقة الكاملة **BF16 / Q8_0** وملفات GGUF المجتمعية الموثوقة (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**، و**Bartowski `IQ2_M`**، والنسخ الرسمية **`Q4_K_M` / `Q3_K_M`**) بوصفها **أهداف جودة مرجعية موثوقة** على الحزمة الحتمية المثبّتة نفسها (`seed=42`, `sha256=e5a5ec12...`) — لمنح الجميع مقياسًا صادقًا وقابلًا للتحقق لمقدار الدقة التي يحفظها Tarkh v2.0 ضمن حدود ذاكرة الهواتف وRaspberry Pi. الورقة الكاملة وجداول `± SE` الدقيقة: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · منصة التكرار المفتوحة: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

</div>

<p align="center">
  <img src="../../../reports/v2/i18n/ar/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="حدود باريتو للهاتف في Tarkh v2.0: جودة 4 معايير مقابل حجم RAM النشطة" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/ar/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="الجودة متعددة المعايير في Tarkh v2.0 مقابل BF16 وملفات GGUF المجتمعية" />
</p>

<div dir="rtl">

### ملخص الجودة الرئيسي (`حزمة مثبّتة seed=42`، `temp=0.0`، مفردات كاملة دقيقة)

نُفّذت المهام التوليدية (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`) لـ Tarkh v2.0 مباشرةً على محرك التشغيل الفعلي C++20 **`quanta_core`** بقراءة ملفات `.tarkh` المثبّتة:

| عائلة النموذج | النسخة | الحجم النشط | MMLU (`1,140`) | متوسط 4 معايير | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **استدعاء الأدوات (16 مهمة)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(السقف)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(مرجع)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(مرجع مدمج)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(السقف)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(مرجع)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(مرجع مدمج)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Official `BF16` *(السقف)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Official `Q4_K_M` *(مرجع)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(مرجع مدمج)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Official `BF16` *(السقف)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Official `Q4_K_M` *(مرجع)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(مرجع مدمج)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *تفاصيل `ARC-Challenge (1,172)` و`HellaSwag (1,000)` و`WinoGrande (1,267)` وحدود `± SE` ونسبة توافق الاختيارات والملاحظات المنهجية (`†` حدة WikiText-2 بـ imatrix، و`‡` محاذاة BOS لكل مقطع) منشورة في [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) و[docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

</div>

<p align="center">
  <img src="../../../reports/v2/i18n/ar/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="استدعاء الأدوات متعدد اللغات والحجم في Tarkh v2.0 مقابل الخطوط المرجعية" />
</p>

<div dir="rtl">

<!-- KL_TABLE_START -->
### الدقة التوزيعية (`KL Divergence` مقابل الأهداف المرجعية `BF16` / `Q8_0`)

لقياس دقة ضغط الأوزان بشفافية دون انتقاء، ننشر **KL Divergence** (`KL(P_ref || P_quant)`) و**تطابق Top-1** على نصوص اختبار محجوزة إلى جانب مراجع GGUF المجتمعية (`llama-perplexity --kl-divergence` على اختبار `wikitext-2-raw-v1`):

| عائلة النموذج | النسخة | الحجم | الأساس المرجعي | KL Divergence (`↓` الأقل أقرب) | تطابق Top-1 | استدعاء الأدوات (16 مهمة) |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6 مجالات)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(هدف مرجعي)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(مرجع مدمج)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6 مجالات)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(هدف مرجعي)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(مرجع مدمج)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6 مجالات)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Official `Q4_K_M` *(هدف مرجعي)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(مرجع مدمج)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6 مجالات)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Official `Q4_K_M` *(هدف مرجعي)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(مرجع مدمج)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *ملاحظة: يُقاس `6-dom` KL مقابل `BF16` الكامل عبر 6 مجالات محجوزة (النثر، الكود، الرياضيات، JSON، الأدوات، متعدد اللغات) مع محاكاة تنشيطات `INT8` (`a8=True`). ويُقاس `WT2` KL على اختبار `wikitext-2-raw-v1` (مقاطع من `512` رمزًا، احتساب النصف الثاني بما يطابق `llama-perplexity --kl-divergence`). `*` الأوزان المقيمة لـ Qwen4-35B هي `8.79 GiB` + جدول PLE بـ `::pread()` دون قراءة مسبقة بحجم `5.07 GiB`.*
<!-- KL_TABLE_END -->

---

## 3. قياسات العتاد القابلة للتكرار (`البروتوكول الشفاف v2.0` والجلسات الحية الفعلية)

يفصل كل قياس أدناه التمهيد (`pp`) عن التوليد (`tg`) بصرامة، ولا يحتسب رموز المسودة المرفوضة أبدًا، ويفصح عن بصمة SHA256 الدقيقة للملف الثنائي والنموذج، واستهلاك RAM/swap، وقراءات الحرارة، ووضع `B=1` القياسي مقابل التخميني دون فقدان، و**توسّع السياق المتعدد بنصوص غير مكررة مع بوابة استدعاء حقائق Needle-in-a-Haystack بثلاثة حقول**.

</div>

<p align="center">
  <img src="../../../reports/v2/i18n/ar/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="قياسات Tarkh v2.0 الشفافة متعددة السياقات على Galaxy S24 Ultra وRaspberry Pi 5" />
</p>

<div dir="rtl">

<!-- HW_TABLE_START -->
### A. توسّع النماذج الأربعة الموحَّد على Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (تلقائي تمامًا)

مقاس على **Galaxy S24 Ultra مبرَّد بمراوح (`12 GB`، مروحتان نشطتان 2×، بوابة برودة بأربعة حساسات `batt 27.0–31.4 °C`)** **دون أي أعلام تشغيل اختيارية**: نظام `TARKH-MFlashKV-Edge v2` التلقائي (`Block-16 BinKV-Q4` + تفريغ أصلي غير مرتبط بمحاذاة `4 KiB` على `f2fs`/`APFS`)، و**تطابق بالبت `0-ULP` (`0.000000e+00`)** مُثبت عبر جميع ملفات `.tarkh` الأربعة، واجتياز **Vault-7 Needle-in-a-Haystack لـ `6,146` رمزًا (`67%` مفرَّغ)** باستدعاء دقيق لـ `AMBER-FALCON-9421` مع **تضخيم قراءة أقل بـ `95.6×`** (`1,559.23 → 16.30 MiB`):

| البطل (`0%` تقليم، حزمة بنقرة واحدة) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV RAM) | `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — أول 35B MoE بـ 256K على هاتف 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K، دقيق `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — مستحيل سابقًا على 12 GB!) | — |

- **ذروة المجالات الحية على Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** لـ JSON المنظَّم / **`22.7 t/s`** للكود؛ و**`GSM8K-50 = 94.0%`** و**`26/26 (100% TC16 + Math10)`** باستخدام `K=6 + EMNLP 2026 Eq. 4`.
- **جهاز Raspberry Pi 5 (`16 GB`، `0.5K → 256K` `MFlashKV-Edge v2` التلقائي)**: يحافظ **`Qwen4-35B-A3B`** على **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`، ذاكرة KV `170.5–260.9 MiB`، `0` swap)؛ ويصل **`MiniCPM5-15B`** إلى **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`)؛ ويحافظ **`Inkling-2-Mini`** على **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`، ذاكرة KV `384.6 MiB`)!

### B. جهاز Raspberry Pi 5 (`16 GB` / `8 GB`)، وخطوط `B=1` القياسية، والجلسات الحية متعددة الأدوار

| البطل (`0%` تقليم، مفردات كاملة دقيقة) | الجهاز | التوليد / التمهيد القياسي `B=1` (t/s) | أبرز نتائج التخميني دون فقدان / الحي | سياق متعدد مُتحقَّق + Needle `3/3` | التقرير |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON حي / **`22.7`** كود (`41.76` ذروة البروتوكول) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** كود / **`10.58`** ملخص Desktop حي | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` ثابت, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** الدور 1 تطبيق حي | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** مستدام (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(ذروة `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` ذروة JSON, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(ذروة `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** كود (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **التحقق من `K=6` وفق ورقة EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) لنموذج `Qwen4-35B-A3B`:** مُتحقَّق منه عند **`94.0%` على `GSM8K-50`** و**`26/26 (100% TC16 + Math10)`** مقابل `25/26` تقليديًا — مع خفض قراءات UFS بنسبة `-27%` والحفاظ على **`pp 59.9 / tg 17.0 t/s` عند `128K`** و**`pp 49.9 / tg 11.2 t/s` عند `256K`** على **Galaxy S24 Ultra**، و**`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` `B=1` خالص / `7.96 t/s` `128K` JSON** على **Raspberry Pi 5 (`16 GB`)**.

### كرّر القياس على جهازك بأمر واحد

</div>

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Android smartphone over USB-C (e.g. Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

<div dir="rtl">

### قياسات العتاد المجتمعية الاختيارية وملفات الضبط التلقائي للأجهزة

شغِّل `./quanta_core --model <model.tarkh> --bench-report` (أو انقر **Share my benchmark (GitHub)** في Tarkh Mobile / Desktop) لإرسال تقرير JSON مجهول الهوية (`tarkh-bench-report-v2` — الجهاز/المعالج الدقيق، حساسات الحرارة، حدود تردد CPU، مستوى البطارية، ملف KV/MFlashKV والتوقيتات؛ دون أي مطالبات ودون أي بيانات شخصية) عبر [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). تغذّي القياسات المجتمعية ملفات ضبط تلقائية لكل جهاز عبر هواتف Android الرائدة وiPhone وPixel وRaspberry Pi 5 وChromebook — مع إبقاء عناصر التحكم بسيطة (**`Eco / Balanced / Max`**) دون تعقيد أعلام CLI.

---

## 4. الواجهات والبدء السريع

### A. تطبيق Tarkh Desktop v2.4.3 (Rust الخالصة · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

ملف ثنائي بلغة Rust الخالصة دون تبعيات بحجم **`1.7 MiB`** يتصل عبر USB-C (اقتران بنقرة واحدة) بهاتفك، أو عبر LAN بـ Raspberry Pi 5 (`8 GB` & `16 GB`)، أو مباشرةً بمحرك `quanta_core` المحلي — مع مساحة عمل معزولة `~/TarkhWorkspace`، و**حزم المعرض الجاهزة بنقرة واحدة** (بما في ذلك التنزيل عن بُعد على الهاتف عبر USB-C)، و**دعم سياق عن بُعد `256K`**، و**إيقاف نظيف لسطح المكتب**، و**البحث على الويب والبحث المعمّق V2**، و**الضغط التلقائي (`80%` + `/compact`)**، وإبلاغ GitHub عن القياسات والأخطاء بنقرة واحدة، ولوحة التشخيص الحية (مخطط سرعة التوليد، تردد MHz لكل نواة، ذاكرة KV RAM، واط/°C)، و**Lazy Vision (`mmproj`، إقلاع `0 ms`/`0 MiB`)**، وواجهة بـ 16 لغة مع STT اختياري:

</div>

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

<div dir="rtl">

دليل سطح المكتب الكامل (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. تطبيق Android، وiPhone / iOS Beta، وRaspberry Pi 5

- **تطبيق Android (`quanta_app/`)**: حمِّل **`Tarkh-v2.0-arm64.apk`** من [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest)، وافتح **Models → Tarkh v2 Champions**، ثم انقر **Download Bundle** لتثبيت **حزمة المعرض الجاهزة بنقرة واحدة** (تنزيلات قابلة للاستئناف عبر `ForegroundService` — تضم حزمة Qwen4 تلقائيًا Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** بعبء `0 ms`/`0 MiB` في الخمول). راجع [docs/APP-GUIDE.md](../../APP-GUIDE.md) و[docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md).
- **أجهزة iPhone / iOS (تجريبي)**: ابنِ حزمة `QuantaCore.xcframework` أصالةً عبر `bin/build-ios-experimental.sh` — دعم كامل لمحرك `.tarkh` مع Quanta Hot-Expert RAM Pool التلقائي (حارس Jetsam الصارم `os_proc_available_memory()`) ونظام **`TARKH-MFlashKV-Edge v2`** التلقائي (تفريغ غير مرتبط بمحاذاة `4 KiB` على `APFS`). راجع [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **جهاز Raspberry Pi 5 (`8 GB` & `16 GB`)**: مثبّت بأمر واحد `bash bin/install-raspberry-pi.sh` أو تشغيل محلي عبر `quanta_core --serve` + `tarkh-desktop` (بما يشمل `TARKH-MFlashKV-Edge v2` التلقائي — **`7.96 t/s` JSON @ `128K`**، و`kv 70.6 MiB`، و`0` swap على Pi 5 16 GB). راجع [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md).

### C. أداة Tarkh CLI — يُعلن لاحقًا (TBA)

أُجِّلت واجهة المحادثة الطرفية التفاعلية (**Tarkh CLI**) عن Tarkh v2.0 وستعود في إصدار مستقبلي (**To Be Announced**). في v2.0 استخدم **Tarkh Mobile**، أو **Tarkh Desktop**، أو خادم المحرك المحلي المتوافق مع OpenAI (`quanta_core --serve`). راجع [docs/ROADMAP.md](../../ROADMAP.md).

---

## فهرس التوثيق

| الدليل | الوصف |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **تقرير الجودة متعددة المعايير وحدود باريتو للهاتف** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | بروتوكول تقييم الجودة الحتمي المفتوح (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | صيغة `TARKH001` (`TVQ + PV-Tuning`)، وتجمّع Quanta Hot-Expert RAM Pool، ومعمارية KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | البروتوكول الكامل للجودة، وKL Divergence، واستدعاء الأدوات (16 مهمة)، والقياس الشفاف للسرعة |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | دليل Tarkh Desktop v2.4.3 لأنظمة Linux وmacOS وWindows وRaspberry Pi 5 (8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | دليل تطبيق Android للهاتف (16 لغة، Deep Research V2، Auto-Compact، رؤية بنقرة واحدة، الأوضاع) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | حوِّل هاتفك إلى خادم ذكاء اصطناعي مقترن بنقرة واحدة عبر USB-C / LAN / Bluetooth |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | إعداد Raspberry Pi 5 الأصلي (8 GB & 16 GB)، والأرقام الحية، وضبط Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | دليل بناء `QuantaCore.xcframework` الأصلي لصيغة `.tarkh` وأمان Jetsam على iPhone / iOS |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | دليل عملي للتبريد السلبي/النشط على المكتب للاستدلال المستدام على الهاتف |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | مواصفات بروتوكول القياس الشفاف Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | خارطة طريق Tarkh v2.x (`Tarkh CLI` TBA، وتسريع v2.1، والنسخ المدمجة المحكومة بالجودة، والملفات التلقائية) |

---

## الترخيص

يعتمد Tarkh v2.0 على **ترخيص مزدوج شفاف (مفتوح المصدر + تجاري)** (حقوق النشر © 2026 [Ruben Torney](https://rubentorney.com)):

- **المحرك، وتطبيق الهاتف، وسطح المكتب (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: مرخَّصة ترخيصًا مزدوجًا بموجب **[GNU AGPL-3.0-or-later](../../../LICENSE)** (مجاني ومفتوح المصدر 100% للأفراد والباحثين والمشاريع المتوافقة مع AGPL) **أو** **[الترخيص التجاري وترخيص OEM من Tarkh](../../../COMMERCIAL-LICENSE.md)** (للتطبيقات مغلقة المصدر، أو النشر في متاجر iOS/Android، أو التثبيت المسبق من شركات OEM/SoC، أو دمج SDK التجاري).
- **بروتوكول القياس الشفاف، والتوثيق، ومواصفات `TARKH001` (`benchmarks/`, `docs/`)**: مرخَّصة بتساهل بموجب **[Apache-2.0](../../../benchmarks/LICENSE)** لتمكين الجميع من التدقيق والتكرار وبناء الأدوات المتوافقة بحرية.
- **أوزان النماذج (`RTorney/*` على Hugging Face)**: تحتفظ الأوزان المُكمَّمة المشتقة بتراخيص النماذج الأصلية المقابلة (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **المساهمات والإسنادات**: راجع [CLA.md](../../../CLA.md) و[NOTICE](../../../NOTICE).

</div>

---

## الجديد في v2.2.1: استوديو المستندات، متصفح مدمج، إملاء مستمر، وتثبيت 16 لغة

- **استوديو المستندات (Word `.docx`، Excel `.xlsx`، PowerPoint `.pptx`، PDF `.pdf`، Markdown `.md`)**: معاينة فورية داخل التطبيق للمستندات وجداول Excel وشرائح 16:9 قبل التصدير، مع فتح المرفقات مباشرة دون مغادرة Tarkh.
- **مصادر قابلة للنقر ومتصفح ويب مدمج**: تفتح الاقتباسات `[1]` وروابط Markdown وشريط المصادر في البحث والبحث المتعمق مباشرة داخل Tarkh مع إغلاق مريح بلمسة واحدة.
- **إملاء صوتي مستمر بإيقاف يدوي**: لا يتوقف تلقائياً أثناء التوقفات الطبيعية في الكلام ويستمر حتى تضغط على زر الميكروفون مجدداً.
- **تثبيت لغة الرد (16 لغة)**: يحافظ تلقائياً على لغة التطبيق المختارة حتى عندما تكون مصادر الويب بالإنجليزية.
- **حماية حرارية وترددية للحواسيب المحمولة دون صلاحيات root (Desktop)**: يكتشف الحاسوب المحمول تلقائياً للحفاظ على الحرارة منخفضة دون أي عبء على الحواسيب المكتبية أو Raspberry Pi 5.
