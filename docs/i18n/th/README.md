<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="ไอคอนแอป Tarkh สไตล์โมโนโครม" />
</p>

<h1 align="center">Tarkh — เอนจิน AI ส่วนตัวบนอุปกรณ์ แอปมือถือ เดสก์ท็อป และ Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <b>ไทย</b> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** คือระบบนิเวศ AI ส่วนตัวแบบครบวงจรที่ทำงานด้วยตนเองทั้งหมด ขับเคลื่อนด้วยเอนจินอนุมาน C++20 ARM64 แบบไร้ dependency (`quanta_core/`, `2.2 MiB`), แอป Android โมโนโครมสไตล์สวิส (`quanta_app/`, ไฟล์ APK ARM64 ขนาดกะทัดรัด `19.68 MB`), **USB-C Web UI** แบบฝังตัวที่ไม่ต้องติดตั้ง, **แอปเดสก์ท็อป Rust แท้ `tarkh-desktop` (สแตติกไบนารีขนาด `700–747 KB`)**, และการเร่งความเร็วแบบ **Native บน Raspberry Pi 5 (16 GB)** — พร้อม **สถาปัตยกรรม C++20 แบบ Native สี่สถาปัตยกรรม**, **คลังโมเดลมือถือ (Mobile Model Gallery) ที่คัดสรรมาเป็นพิเศษและทำคะแนนเหนือกว่า Unsloth Dynamic 2.0**, **การล็อก RAM UMA แบบไม่ swap ผ่าน Vulkan KGSL (`0.0 MiB` swap)**, **ฟีเจอร์ Continuity ผ่าน USB-C / Bluetooth**, **ไม่เรียกใช้คลาวด์ และไม่ต้องใช้ API key**:

1. **`Nanbeige4.3-3B` (ใหม่: เอนจิน Looped 44L แบบ Native + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): โมเดลแบบไม่ตัดทอน (Zero-pruning) ขนาด `2.46 GiB` `Mobile-GSQ-Q4_0` + drafter แบบ block-8 DFlash2 ที่แพ็กล่วงหน้าขนาด `469 MiB` (บูต `0.01 s`, ไม่สูญเสียความแม่นยำ `0-ULP`) ทำคะแนนได้ **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), ความเร็ว **`19.9 tok/s`** บน Galaxy S24 Ultra และ **`6.61 tok/s`** บน Raspberry Pi 5
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` ตัดทอน 0% + Vision แบบ Native + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): คุณภาพการใช้งานจริง **`8.9 / 10`** บน **Galaxy S24 Ultra 12 GB** เครื่องเดิมจากโรงงาน (ล็อก Vulkan KGSL `6.06 GiB` + MTP Dec-7 `SymQ2` `246 MiB` → **`10.91 tok/s`** Python / **`15.08 tok/s`** แก้ไขโค้ด `2.21×`), **`15.20 tok/s` CLI / `14.41 tok/s` SSE สดแบบ Native บน Raspberry Pi 5 (16 GB)** (`+95%` เทียบกับ `v4`, `0` swap) พร้อมสวิตช์ **Qwen4 Vision** แบบ Native ผ่าน `quanta_core --mmproj` (`Fixes #6`)
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` ตัดทอน 0%)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): ล็อก 100% ขนาด `5.74 GiB` ใน RAM ของ Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**) ทำความเร็ว **`24.13 tok/s`** บริบทสั้น · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** ผ่าน MSA-2 + `K8V4`
4. **`Inkling-2-Mini` (KV `Q4_0` `128K` พำนักถาวรใน RAM)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): โมเดล MoE แบบวนซ้ำขนาดกะทัดรัด `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** โดยไม่ล้นลงดิสก์ `0 MiB`) + แพ็ก LoRA Self-Speculative แบบ 1-pass ให้เลือกใช้ (อัตราการยอมรับแม่นยำ `89.5%–92.6%`)
5. **Tarkh Mobile Agent Gallery (โมเดลฝึกสอนขนาดต่ำกว่า 5B มากกว่า 10 รุ่น)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): ไฟล์ GGUF สำหรับมือถือที่ผ่านการกลั่นและฝึกแบบ QAT (`0.40–5.03 GB`) ครอบคลุมตระกูล Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 และ `Tarkh-Slides-0.8B` (สร้าง PPTX ออฟไลน์) ทำคะแนนเหนือกว่า Unsloth Dynamic 2.0 อย่างเป็นทางการ **`+11.6` ถึง `+35.6` คะแนน TPAI** ที่ขนาดเท่ากันหรือเล็กกว่า

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="ไฮไลต์การเปิดตัว Tarkh v1.3.1" />
</p>

---

## มีอะไรใหม่ใน `v1.3.0`

- **เอนจิน `Nanbeige4.3-3B` Looped 44L แบบ Native (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: สถาปัตยกรรม Transformer แบบวนซ้ำ 22×2 เต็มรูปแบบ (`44` เลเยอร์เชิงตรรกะ) พร้อมเคอร์เนล `148× TileQ4_0_4r` NEON SDOT / `i8mm` + การถอดรหัสเชิงคาดการณ์ DFlash2 block-8 ที่แพ็กล่วงหน้า `DF2P` (บูต `0.01 s`, ไม่สูญเสีย `0-ULP`) — **`19.9 tok/s`** บน Galaxy S24 Ultra (`3.67×` เทียบกับ `B=1`) และ **`6.61 tok/s`** บน Raspberry Pi 5 (`3.46×`)
- **รองรับ Raspberry Pi 5 (16 GB) แบบ Native และเอนจิน Turbo `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (ตัดทอน `0%`) ทำความเร็วสูงสุด **`15.20 tok/s`** บน CLI และ **`14.41 tok/s`** ผ่าน HTTP SSE สด (`0.32 s` TTFT, อัตราการยอมรับ MTP `77.5%–87.5%`, `0` swap) บน Pi 5 ARM Cortex-A76 มาตรฐาน (`2.4 GHz`) ผ่านเคอร์เนล DOTPROD แบบ block-interleaved, การกำหนดเส้นทาง Flat-6 MoE, `lm_head` แบบ lazy 3 ขั้นตอน และการซิงค์ KV ทั้งพรอมต์สำหรับ MTP ฝั่งเซิร์ฟเวอร์ มาพร้อมตัวติดตั้ง 1 คำสั่ง [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) และไบนารีสแตติก musl สำเร็จรูปสำหรับ `aarch64` (`684 KB`) และ `armv7` (`659 KB`)
- **`tarkh-desktop v1.3.1` เขียนด้วย Rust แท้ (สแตติกไบนารี Linux `700 KB` ไร้ crate ภายนอก)**: พื้นที่ทำงานเดสก์ท็อป 3 ช่องสไตล์โมโนโครมสวิสและเกตเวย์ OpenAI พร้อม **ตัววัดค่า `⚡ KV Cache %` แบบเรียลไทม์**, ปิด Think เป็นค่าเริ่มต้น, ปักหมุดบริบท `@file`, แยกโฟลเดอร์ทำงานชั่วคราวอย่างสะอาด และเชื่อมต่อ 1 คลิกไปยังโทรศัพท์ของคุณ (USB-C / Bluetooth), Raspberry Pi 5 หรือ `quanta_core` ในเครื่อง
- **USB-C Web UI แบบฝังตัวรุ่นอัปเกรด + คลังโมเดลในตัว**: เสียบโทรศัพท์เข้ากับ PC เครื่องใดก็ได้ผ่าน USB-C แล้วเปิด `http://127.0.0.1:8080/` — ไม่ต้องติดตั้ง แบนเนอร์ลอยทรงโค้งมนสไตล์โมโนโครมสวิส สลับโหมดสว่าง/มืดเต็มรูปแบบ และ **คลัง 11 โมเดล** ในตัวเพื่อตรวจสอบหรือสลับโมเดลได้โดยตรงจากเบราว์เซอร์
- **Tarkh Continuity 2 โหมดแบบเรียบง่าย (`[ Host | Client ]`)**: เชื่อมต่ออุปกรณ์ Android สองเครื่อง (เช่น Galaxy S24 Ultra → Galaxy Tab) ผ่าน **Bluetooth Classic SPP / BLE** — ประหยัดแบตเตอรี่ ไม่เปลืองพลังงานจากการเปิดฮอตสปอต Wi-Fi และใช้งานได้แม้ในโหมดเครื่องบิน
- **Qwen4-35B Vision แบบ Native (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: รองรับ ViT 27L `mmproj-Qwen4-35B-A3B-Q8_0.gguf` ในตัวโดยตรงภายใน `quanta_core` (เข้ารหัสภาพใน `2.93 s` บน Pi 5) พร้อมปุ่มสลับ Vision แบบแตะครั้งเดียวในช่องพิมพ์ข้อความ
- **การล็อก RAM UMA แบบไม่ swap ผ่าน Vulkan KGSL (`--vk-lock`)**: ล็อกหน่วยความจำ `4.5–6.06 GiB` ไว้ในหน่วยความจำ UMA `HOST_CACHED` ของไดรเวอร์ GPU บน Android ที่ไม่ได้รูท (`VmSwap = 0.0 MiB`, ปริมาณงานเพิ่มขึ้น `+31.5%` ถึง `+53.4%`, TTFT เร็วขึ้น `2.8×–4.5×`)
- **การรักษาบริบทหลายรอบสนทนาและผลการค้นหาเว็บ**: เก็บข้อเท็จจริงจากการค้นหาเว็บ จุดตรวจสอบ KV prefix และเทิร์นที่หยุดไว้ให้คงอยู่ครบถ้วนตลอดการถามต่อเนื่องโดยไม่ต้องค้นหาซ้ำโดยไม่จำเป็น
- **Apple Silicon (macOS / iOS — *บิลด์ทดลอง · พร้อมให้ทดสอบแล้ว*)**: C-ABI แบบทำงานในโพรเซสเดียวกัน (`QuantaCore.xcframework`) คอมไพล์และตรวจสอบผ่านบน `macos-15` CI ครบทั้งสี่เอนจิน (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`) ดูรายละเอียดที่ [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## อินเทอร์เฟซใหม่และบันทึกวิดีโอเรียลไทม์ `1.0×`

### 1. Raspberry Pi 5 (16 GB) แบบ Native — `Qwen4-35B-A3B` (`256E-Unpruned`, ตัดทอน `0%`) ที่ `15.20 tok/s` CLI / `14.41 tok/s` SSE สด

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB สตรีม Qwen4-35B-A3B แบบไม่ตัดทอนสดที่ 14.41 tok/s (ความเร็ว 1.0x เรียลไทม์, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE สดเรียลไทม์ 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> สตรีมสดจากเซิร์ฟเวอร์ที่ <code>14.41 tok/s</code> (<code>0.32 s</code> TTFT, อัตราการยอมรับ MTP <code>77.5%</code>, สูงสุดบน CLI <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">ดูวิดีโอ Telemetry MP4 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">ดูวิดีโอเปิดตัว v1.3.0 ฉบับเต็ม</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="ความเร็วที่เพิ่มขึ้นของ Qwen4-35B-A3B 0% Pruned จาก quanta_core v4 เป็น v6.3 บน Raspberry Pi 5" />
</p>

### 2. USB-C Web UI แบบไม่ต้องติดตั้งและคลังโมเดลในตัว (ให้บริการโดยตรงจากโทรศัพท์ของคุณ)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI โหมดสว่างพร้อมแบนเนอร์ลอยทรงโค้งมน" /></a><br/>
      <sub><b>USB-C Web UI (โหมดสว่าง)</b> — พื้นที่ทำงานบนเบราว์เซอร์แบบไม่ต้องติดตั้งผ่าน USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">ดูวิดีโอสด MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="คลังโมเดลในตัวบน Tarkh v1.3.1 USB-C Web UI" /><br/>
      <sub><b>คลังโมเดลบนเว็บในตัว</b> — เรียกดูและสลับโมเดลมือถือ Tarkh ได้โดยตรงจากเบราว์เซอร์บน PC (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">โหมดมืด</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` Rust แท้ (สแตติกไบนารี `700 KB`, ตัววัด `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 โหมดสว่างพร้อมตัววัด KV Cache" /></a><br/>
      <sub><b>Tarkh Desktop (โหมดสว่าง)</b> — พื้นที่ทำงาน 3 ช่อง + <code>⚡ KV Cache %</code> แบบเรียลไทม์ · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">ดูวิดีโอสด MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 โหมดมืด Obsidian" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Rust std แท้, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">เอกสาร Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. UI แอป Android Tarkh ใหม่ (APK ARM64 ขนาดกะทัดรัด `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="ศูนย์รวมโมเดล Android Tarkh v1.3.1 และคลังแบบรู้ขนาด RAM" /><br/>
      <sub><b>Models Hub รู้ขนาด RAM</b> — ปรับเข้ากับอุปกรณ์ 6–24 GB อัตโนมัติพร้อมป้ายแสดงความสามารถ</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 แชร์พลังประมวลผลผ่าน USB-C และ Bluetooth" /><br/>
      <sub><b>แชร์การประมวลผล (USB-C &amp; BT)</b> — แตะครั้งเดียวสำหรับ OpenCode, Cline, Claude Code และ Web UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="UI แชต Obsidian Dark ของ Tarkh v1.3.1" /><br/>
      <sub><b>พื้นที่ทำงาน Obsidian Dark</b> — แชตออฟไลน์, สวิตช์ Vision, ส่งออก PDF/PPTX และ Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — ผลทดสอบคุณภาพและความเร็ว

สร้างเข้าสู่ `quanta_core/nanbeige.hpp` แบบ Native (`22×2 = 44` เลเยอร์วนซ้ำ, `TileQ4_0_4r` + drafter `DF2P` DFlash2 block-8, ตัดทอน `0%`, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="ผลทดสอบ Nanbeige4.3-3B Tarkh Boost เทียบกับรุ่นพื้นฐานทางการบน 5 ชุดทดสอบ" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="ความเร็ว Nanbeige4.3-3B Tarkh Boost บน Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="ความเร็ว Nanbeige4.3-3B Tarkh Boost บน Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh Mobile Agent Gallery เทียบกับ Unsloth Dynamic 2.0 อย่างเป็นทางการ

เอเจนต์ขนาดกะทัดรัดทุกรุ่นใน [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) ผ่านการฝึกด้วยไปป์ไลน์ quantization-aware distillation & model-soup ของ Tarkh และวัดผลแบบตัวต่อตัวเทียบกับไฟล์ GGUF อย่างเป็นทางการของ Unsloth Dynamic 2.0 (ดูเพิ่มเติมที่ [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="เส้นโค้ง Pareto ของ Tarkh Mobile Agent Gallery เทียบกับ Unsloth Dynamic 2.0 อย่างเป็นทางการ" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="คะแนนเปรียบเทียบแบบตัวต่อตัวกับ Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="การพิสูจน์ข้ามสถาปัตยกรรมครอบคลุม 10 ตระกูลโมเดล" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="ผลทดสอบโมเดลสร้าง PPTX ระดับองค์กรแบบออฟไลน์ Tarkh-Slides" />
</p>

---

## รายชื่อโมเดลทั้งหมด (ตรงกับ Hugging Face 100%)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(ใหม่ใน `v1.3.0`)*

| อาร์ติแฟกต์ (พร้อมใช้งานบน HF) | ขนาด | การตัดทอน | คุณภาพ 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` ไม่สูญเสีย** | บูต `0.01 s` · `acc 66–77%` | บูต `0.01 s` · ตรวจยืนยัน `520 ms` |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + Flash-Streamed PLE (ใช้ RAM `0 MiB` สำหรับตาราง n-gram 160 ล้านแถว) + Dec-7 MTP แบบ Native / DFlash2 / Vision แบบ Native (`quanta_core/qwen4_vision.hpp`):

| โมเดล / ไฟล์เสริม (พร้อมใช้งานบน HF) | ดิสก์ / RAM ที่ใช้งาน | การตัดทอน | คุณภาพ (`ใช้งานจริง` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(ไม่ตัดทอน 0%)* | **`10.91`** Python · **`15.08`** Edit (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE สด (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | เหมาะกับ ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, RAM `3.53 GiB`) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | โทรศัพท์ 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` บน RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% ตรงกันทุกบิต** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | MTP Drafter แนะนำสำหรับมือถือ |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% ตรงกันทุกบิต** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · ร่าง `23.6 ms`) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Vision แบบ Native / DF2 | Vision แตะ 1 ครั้ง (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** เข้ารหัส ViT 256×256 บน Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| โมเดล / ไฟล์เสริม (พร้อมใช้งานบน HF) | ขนาด / RAM ที่ใช้งาน | การตัดทอน / `K` | Blind KLD | S24 Ultra สั้น / `16K` / `32K` (`0` swap) | คุณภาพใช้งานจริง | อุปกรณ์เป้าหมาย |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **เรือธง 12 GB — แชมป์เขียนโค้ด & `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **มือถือ 12 GB — ความเร็วสูงสุดดิบ** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | ตัวโหลดล่วงหน้า expert 2 เลเยอร์ | ไม่สูญเสีย | ตัวโหลดล่วงหน้าแบบสตรีมมิง (ทางเลือก) |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| โมเดล / ไฟล์เสริม (พร้อมใช้งานบน HF) | ขนาด | การตัดทอน / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` ล้น) | อุปกรณ์เป้าหมาย |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(เหลือ `5.18 GiB`)* | **มือถือ 6–12 GB (ความเร็ว `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(เหลือ `4.97 GiB`)* | **มือถือ 8–12 GB (คุณภาพกะทัดรัด)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` บน RTX 3090 | *เฉพาะ 16 GB+* | **มือถือ 16 GB+, Pi 5, GPU เดสก์ท็อป** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **ไม่สูญเสีย 100%** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | ย้อนกลับ SWA KV ตรงทุกบิต | ตัวเลือก `--self-spec-lora` |

---

### 5. คลังเอเจนต์มือถือขนาดต่ำกว่า 5B ที่คัดสรร — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(ใหม่ใน `v1.3.0`)*

| โมเดล (แตะ 1 ครั้งใน Tarkh Models Hub &amp; คลังเว็บ USB-C) | ขนาด | คะแนนเด่นเทียบกับ Unsloth Dynamic 2.0 | ระดับ RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` เทียบกับ Unsloth 0.6B — ชนะแม้กระทั่ง Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · เอเจนต์ไฮบริดขนาดกะทัดรัด | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` ถึง `+26.2` เทียบกับ Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` เทียบกับ Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## สถาปัตยกรรม Continuity และการประมวลผล (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="สถาปัตยกรรม Continuity ของ Tarkh v1.3.1 — USB-C Web UI, การจับคู่แท็บเล็ตผ่าน Bluetooth, Tarkh Desktop และ Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="การขยายบริบทยาว MSA-2 และ QSA ของ Tarkh v1.3.1 บน Samsung Galaxy S24 Ultra" />
</p>

- **คู่มือผู้ใช้แอปฉบับเต็ม**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **เซิร์ฟเวอร์ประมวลผล (USB-C Web UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 `15.20 tok/s` + Nanbeige `6.61 tok/s` แบบ Native + เกตเวย์)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **ไคลเอนต์ประสิทธิภาพสูงด้วย Rust แท้ (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *บิลด์ทดลอง · พร้อมให้ทดสอบแล้ว*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## ติดตั้งและใช้งานภายใน 60 วินาที

1. **แอป Android (APK ARM64 ขนาดกะทัดรัด `19.68 MB`)**: ดาวน์โหลด `Tarkh-v1.3.1-arm64.apk` จาก [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (สลับใช้งาน Dual-ISA `i8mm` + ARM64 มาตรฐานโดยอัตโนมัติ)
2. **เพิ่มโมเดล (จากคลังหรือโฟลเดอร์วางไฟล์แบบ Zero-Copy)**: เปิด **Tarkh → Models** เพื่อดาวน์โหลดจากคลังแบบรู้ขนาด RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`) หรือวางไฟล์ `.gguf` ลงใน `/Android/media/dev.quanta.quanta_app/models/` แล้วแตะ **Rescan**
3. **เชื่อมต่อ PC, แท็บเล็ต หรือ Raspberry Pi 5**:
   - **USB-C Web UI (ไม่ต้องติดตั้ง)**: เสียบสาย USB-C เข้ากับโทรศัพท์ รัน `adb forward tcp:8080 tcp:8080` แล้วเปิด `http://127.0.0.1:8080/` ในเบราว์เซอร์เดสก์ท็อปใดก็ได้
   - **Tarkh Desktop (สแตติกไบนารี Linux `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (โทรศัพท์ ↔ แท็บเล็ต / PC)**: เปิด **Tarkh Continuity (`Host | Client`)** หรือรัน `python3 bin/tarkh-bridge.py --bt auto --port 8080`
   - **Raspberry Pi 5 (16 GB)**: รัน `./bin/install-raspberry-pi.sh` หรือเปิด `quanta_core` แบบ Native (`15.20 tok/s` CLI / `14.41 tok/s` SSE สด Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B)

---

## การสร้างจากซอร์สโค้ดและชุดตรวจสอบความถูกต้อง

```bash
# 1. คอมไพล์เอนจิน Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. รันยูนิตเทสต์ C++20 บนโฮสต์ (35/35 เคอร์เนล + Nanbeige looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. ตรวจสอบไวยากรณ์ C-ABI ของ Apple Silicon, บริดจ์ Bluetooth TKBT และการทดสอบตนเองของ Tarkh Desktop Rust แท้
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. รันการวิเคราะห์สถิตของ Flutter (0 ปัญหา), ชุดทดสอบ (75/75 ผ่าน) และสร้าง APK ARM64 ขนาดเล็ก <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
