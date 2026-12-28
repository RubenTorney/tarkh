<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="ไอคอนแอป Tarkh โมโนโครม" />
</p>

<h1 align="center">Tarkh v2.4.3: เอนจิน AI บนเครื่องแบบเนทีฟสำหรับมือถือ เดสก์ท็อป และ Raspberry Pi 5</h1>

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
  <strong>ไทย</strong> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="ดาวน์โหลด Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS เบต้า"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-To%20Be%20Announced%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — ประกาศเปิดตัวภายหลัง (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="โปรโตคอลทดสอบประสิทธิภาพแบบโปร่งใส v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face ยอดดาวน์โหลดกว่า 104K+"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"นำปัญญาประดิษฐ์ระดับแนวหน้ามาทำงานบนเครื่องในสมาร์ตโฟนในกระเป๋าและโต๊ะทำงานตรงหน้าคุณ — ไม่ต้องพึ่ง GPU แยก ไม่ต้องพึ่งคลาวด์ และไม่ต้องใช้ DGX B200"***

**Tarkh v2.0** คือเอนจินประมวลผล AI บนเครื่องแบบโอเพนซอร์สที่เขียนด้วย C++20 โดยไร้ไลบรารีพึ่งพาภายนอก (`quanta_core`) พร้อมระบบนิเวศหลายอุปกรณ์ที่พัฒนาขึ้นบนฟอร์แมตน้ำหนักเบ็ดเสร็จในไฟล์เดียว **`.tarkh` (`TARKH001`)** ที่จัดเรียงข้อมูลพร้อมสำหรับฮาร์ดแวร์ (`TVQ + PV-Tuning`) — รองรับการรันโมเดล **35B MoE, โมเดลให้เหตุผลแบบวนซ้ำ 26.1B, 15B MoE และ 4.17B แบบ Dense ที่ไม่ตัดทอน Expert (0% pruning)** แบบออฟไลน์เนทีฟบน **Android**, **iPhone (iOS เบต้า)**, **Raspberry Pi 5 (8 GB & 16 GB)** และ **Tarkh Desktop (Linux / macOS / Windows / Pi 5)** *(สำหรับ **Tarkh CLI** แบบโต้ตอบ — **ประกาศเปิดตัวภายหลัง (TBA)** ในรุ่นถัดไป)*

<p align="center">
  <img src="../../../reports/v2/i18n/th/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="ระบบนิเวศประมวลผล AI บนเครื่องแบบครบวงจร Tarkh v2.0 (Tarkh CLI — เร็วๆ นี้)" /><br/>
  <sub><i>หมายเหตุ: อินเทอร์เฟซเทอร์มินัล <b>Tarkh CLI</b> ในแผนภาพระบบนิเวศมีสถานะ <b>ประกาศเปิดตัวภายหลัง (TBA)</b> — โดยเลื่อนออกจากรุ่น v2.0 เพื่อกลับมาเปิดตัวในการอัปเดตถัดไป</i></sub>
</p>

---

## มีอะไรใหม่ใน Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 และแก้ไข Markdown)

- **เปิดใช้งาน `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` อัตโนมัติ**: ลดการใช้ KV RAM **`-28.1%` ถึง `-28.3%`** (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) พร้อมความแม่นยำ **`3/3` Needle และ SHA-256 ตรงกัน 100%** บน Galaxy S24 Ultra และ Raspberry Pi 5
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** สูงสุด **`256K` ที่ `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`CoPrune-12`: `86.49`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (ค่าเริ่มต้น Exact 3-pass)
- **Raspberry Pi 5 (`16 GB`, Stock OS และ [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON ที่ `256K` (`+32.3%` จาก v0.1, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**
- **แก้ไข Markdown UI และภาพหน้าจอ 16 ภาษา**: แก้ไขลำดับรายการ (`1, 2, 3, 4`), บล็อกโค้ด `LTR` ในภาษาอาหรับ `RTL` พร้อมภาพหน้าจอใหม่ครบทั้ง 16 ภาษา

---

## มีอะไรใหม่ใน Tarkh v2.0

- **ฟอร์แมตเนทีฟแบบเบ็ดเสร็จในไฟล์เดียว `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: รวมน้ำหนักควอนไทซ์เวกเตอร์ที่จัดเรียงพร้อมฮาร์ดแวร์ (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), เอมเบ็ดดิง `INT8`, ค่า Norm และ Router ความแม่นยำแท้ `BF16/FP32`, Tokenizer และไฟล์กำหนดค่าไว้ในไฟล์เดียว พร้อมเคอร์เนลเนทีฟ `NEON / SDOT / i8mm` (ARM64), **พรีฟิลไฮบริด Adreno 750 Vulkan 1.1 DP4A** (สลับ CPU/GPU อัตโนมัติตาม RAM) และ `AVX2` (x86-64) ที่ยืนยันความเที่ยงตรงระดับ `0-ULP` แชมเปียนทั้ง 4 รุ่นมาพร้อม **การไม่ตัดทอน Expert (0% expert pruning)** และ **โลจิตเต็มคลังคำศัพท์ 100%** ดูรายละเอียดที่ [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)
- **ระบบ `TARKH-MFlashKV-Edge v2` อัตโนมัติ (`Block-16 BinKV-Q4` + การพักข้อมูลดิสก์แบบ Unlinked `4 KiB` บน `f2fs` / `APFS`) — ไม่ต้องตั้งค่าใดๆ รองรับสูงสุด `256K`**: เปิดใช้งาน **อัตโนมัติ 100%** บนแชมเปียนทั้ง 4 รุ่นและทุกแพลตฟอร์มทั้ง Android, iOS, Raspberry Pi 5 และ Tarkh Desktop — พิสูจน์ความตรงระดับบิต **`0-ULP` (`0.000000e+00`)** ทั้งการรันใหม่ `MFlashKV`, การบันทึก/กู้คืน `.kvcache`, การตัดตอน/กู้คืนบางส่วน และบริบท `128K` พร้อมผ่านการทดสอบ **Vault-7 Needle-in-a-Haystack `6,146` โทเคน** (`67%` พักบนดิสก์) ค้นคืนรหัส `AMBER-FALCON-9421` ได้แม่นยำโดย **ลดปริมาณการอ่านดิสก์ลง `95.6×`** (`1,559.23 → 16.30 MiB`) ลดการใช้ KV RAM ที่ `128K–256K` ลง **`-84.1%` ถึง `-90.3%`** — ปลดล็อก **MoE 35B ที่บริบท `256K` ครั้งแรกบนสมาร์ตโฟน 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, ใช้ KV `260.9 MiB` เทียบ `2,260 MiB`, **ประหยัด RAM `-2.0 GiB`**), `Qwen4-35B` ที่ `128K` ทำได้ **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) และ **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) บน **Raspberry Pi 5 16 GB** รวมถึง `Nanbeige4.3-3B` ที่ `128K` (**ลด RAM `-8.84 GiB`**, `978.1` เทียบ `10,032 MiB`) ผสานกับ **Lazy Geometric KV**, ไฟล์แคชถาวร `.kvcache` (`159 ms` บน S24 Ultra, `34.9 ms` บน Pi 5) และ **Auto-Compact (`80%` + `/compact`)**
- **Quanta Hot-Expert RAM Pool อัตโนมัติ & บูสต์รันไทม์ Qwen4 v2.0 (ไม่ต้องใส่แฟล็ก CLI, คุณภาพไม่ลดลง)**: บนอุปกรณ์ที่หน่วยความจำจำกัด (`8–12 GB` Android/iPhone, Raspberry Pi 5 `8 GB`), `quanta_core` จะปักหมุด MoE Expert ที่ใช้งานบ่อยไว้ใน RAM (`RssAnon`) โดยอัตโนมัติ และสตรีม Expert ที่ใช้น้อยผ่านช่องทาง `::pread()` แบบไม่รบกวน Page Cache (`POSIX_FADV_DONTNEED` บน Linux/Android, `F_NOCACHE` + เพดานความปลอดภัย Jetsam `os_proc_available_memory()` บน iOS) ผสานกับ **ThreadPool แบบ work-stealing 20/80**, **แคช PLE ใน RAM แบบเนทีฟ `.tarkh` พร้อม `::pread()` ขนาน `QD=6`** และการสเกล Router **`token_alpha` ตามงานวิจัย EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` ที่ `K=6`) ส่วนบนอุปกรณ์ `>=16 GB` โมเดลจะอยู่ใน RAM เต็ม 100% โดยไม่มีโอเวอร์เฮด **ไม่ต้องตั้งค่า CLI ใดๆ**
- **ชุดบันเดิลพร้อมใช้ในคลิกเดียว + Lazy Vision (`0 ms` / `0 MiB` ตอนเปิดแอป)**: ติดตั้งชุดโมเดลครบเซตได้ในแตะเดียวจาก **Tarkh Mobile** หรือ **Tarkh Desktop / สะพาน USB-C** — **บันเดิลคลิกเดียวของ `Qwen4-35B-A3B`** ประกอบด้วย Base (`8.79 GiB`) + `pread` PLE (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, ViT 27 ชั้น)** โดย **ไม่เพิ่มเวลาเปิดเครื่อง (`0 ms`) และไม่กิน RAM (`0 MiB`)** จนกว่าจะแนบภาพแรก! บันเดิลทั้ง 4 รุ่นมาพร้อมตัวคาดการณ์ไร้การสูญเสีย (`DFLASH-2` / `EAGLE-3`) และ **Lossless Prompt-Lookup** อัตโนมัติ (`+38.0%` บน S24 Ultra, `+87.5%` บน Pi 5, ตรงระดับบิต `100%`)
- **ระบบค้นหาเว็บและ Deep Research Harness V2 (ไม่ใช้ API Key, ป้องกัน SSRF)**: ค้นหาแบบรวมศูนย์หลายแหล่ง (`8` แหล่งสำหรับค้นหาด่วน / `12–16` แหล่งสำหรับ Deep Research) พร้อมระบบทำความสะอาดคำค้นโดยคงเอนทิตีสำคัญ คัดกรองแหล่งนักพัฒนาและงานวิจัยเฉพาะหัวข้อที่เกี่ยวข้อง (GitHub, Hacker News, arXiv) จัดอันดับเนื้อหาเต็มหน้าด้วย Readability และส่งการแจ้งเตือนแบบเนทีฟเมื่อวิจัยเสร็จสิ้นทั้งบน Android และ Tarkh Desktop
- **Tarkh Desktop (`1.7 MiB` Rust ล้วน) และแอปมือถือโฉมใหม่ (16 ภาษา)**: ไคลเอนต์เดสก์ท็อปเขียนด้วย Rust ล้วนไร้ Crate ภายนอกสำหรับ **Linux, macOS, Windows และ Raspberry Pi 5 (8 GB & 16 GB)** พร้อม **เชื่อมต่อ USB-C แตะเดียว**, **ปิดแอปสะอาดหมดจด** (ไม่ทิ้งโปรเซสค้าง), **รองรับบริบทระยะไกล `256K`**, แดชบอร์ดวินิจฉัยสด, ตัวดาวน์โหลด Android **`ForegroundService`** ที่โหลดต่อได้, iOS `QuantaCore.xcframework` เบต้า, โปรไฟล์พลังงานเรียบง่าย **`Eco / Balanced / Max`** และ **ระบบส่งผลเบนช์มาร์กฮาร์ดแวร์ชุมชนแบบสมัครใจ (`hardware-bench.yml`)** *(สำหรับ **Tarkh CLI** — **ประกาศเปิดตัวภายหลัง (TBA)**)*

---

## แกลเลอรีภาพหน้าจอการใช้งานจริง (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-th-live.png" width="100%" alt="Tarkh v2.0 พื้นที่ทำงาน Android จริง (ไทย)" /><br/>
      <sub><b>มือถือจริง (ไทย)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 พื้นที่ทำงาน Android จริง (Français)" /><br/>
      <sub><b>มือถือจริง (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 พื้นที่ทำงาน Android จริง (简体中文)" /><br/>
      <sub><b>มือถือจริง (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-th-live.png" width="92%" alt="Tarkh Desktop v2.4.3 พื้นที่ทำงานจริงและแดชบอร์ดวินิจฉัย (ภาษาไทย)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Rust ล้วน · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: ประกาศเปิดตัวภายหลัง (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. โมเดลแชมเปียน Tarkh v2.0 ทั้ง 4 รุ่น

แชมเปียนทั้ง 4 รุ่นใช้ **การไม่ตัดทอน Expert (0% expert pruning)**, **โลจิตเต็มคลังคำศัพท์ 100%** (ไม่มีการตัดทอนคำศัพท์ที่ทำให้เสียความแม่นยำ) และไฟล์น้ำหนักมาตรฐานเดียวกัน **`TARKH001` (`TVQ + PV-Tuning`)**:

| โมเดลเรือธง | สถาปัตยกรรม | บันเดิลพร้อมใช้คลิกเดียว | bpw เฉลี่ย | ตัวคาดการณ์คู่กัน | ความเที่ยงตรง 6 โดเมนเทียบ BF16 | **Tool-Calling จริง (16 งาน)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, ไม่ตัด 0%) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(เท่า `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (Exact `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(เทียบ `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, ไม่ตัด 0%) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(เท่า `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Dense | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(เทียบ `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **เหตุใด Tarkh v2.0 จึงปล่อยเฉพาะรุ่น `Qwen4-35B-A3B` เต็มรูปแบบ `8.79 GiB` (และไม่ปล่อยรุ่นย่อย `S` แบบ 1 บิต):** จากการตรวจสอบคุณภาพของเรา การทดลองบีบอัด Expert ที่ใช้น้อยเป็น 1 บิตใน `Qwen4-S` (`7.52 GiB`) ทำให้คะแนน `GSM8K` ร่วงจาก `73.0%` เหลือเพียง `10.0%` เราจึงคัดออกจากการปล่อย v2.0 แทนที่จะยอมลดคุณภาพ Tarkh v2.0 จึงเลือกรุ่น **`8.79 GiB` `TVQ2 + PV-Tuning`** เต็มประสิทธิภาพควบคู่กับระบบ **Quanta Hot-Expert RAM Pool** อัตโนมัติ (สูญเสียคุณภาพ `0%`) สำหรับสมาร์ตโฟน 12 GB และ Pi 5 ขนาด 8–16 GB ขณะที่แนะนำ **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** สำหรับสมาร์ตโฟน 8 GB ส่วนรุ่นขนาดเล็ก `S` ที่ผ่านเกณฑ์คุณภาพ (`>=1.5 bpw` `TVQ1.5` ที่ปกป้อง Expert ด้านโค้ดและคณิตศาสตร์) ตั้งเป้าไว้สำหรับ v2.1 ดูรายละเอียดที่ [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)

### โครงสร้างการควอนไทซ์ความแม่นยำผสมตามบทบาทเทนเซอร์

เนื่องจากเทนเซอร์แต่ละบทบาทมีความอ่อนไหวต่อการบีบอัดต่างกัน Tarkh v2.0 จึงจัดสรรบิตความแม่นยำอย่างชัดเจนตามบทบาท — เปิดเผยครบถ้วนโดยตรงจากส่วนหัว `TARKH001` ของแต่ละไฟล์:

<p align="center">
  <img src="../../../reports/v2/i18n/th/tarkh_v2_quantization_anatomy.svg" width="100%" alt="โครงสร้างการควอนไทซ์ความแม่นยำผสมตามบทบาทของ Tarkh v2.0" />
</p>

---

## 2. คุณภาพหลายเกณฑ์มาตรฐาน แนวพาเรโต และ Tool-Calling เทียบเป้าหมายอ้างอิง

> **ปรัชญาการประเมินผล:** เป้าหมายของเรา**ไม่ใช่**การ "เอาชนะ" Unsloth, Bartowski หรือ llama.cpp แต่เราใช้โมเดลความแม่นยำเต็ม **BF16 / Q8_0** และไฟล์ GGUF จากชุมชนที่ได้รับความเชื่อถือ (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, และรุ่นทางการ **`Q4_K_M` / `Q3_K_M`**) เป็น **เกณฑ์อ้างอิงคุณภาพที่เชื่อถือได้** บนชุดทดสอบคงที่ชุดเดียวกัน (`seed=42`, `sha256=e5a5ec12...`) เพื่อให้ทุกคนเห็นภาพอย่างตรงไปตรงมาและตรวจสอบได้ว่า Tarkh v2.0 รักษาคุณภาพไว้ได้มากเพียงใดภายในกรอบ RAM ของสมาร์ตโฟนและ Raspberry Pi อ่านรายงานฉบับเต็มและตาราง `± SE` ได้ที่ **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · ชุดทดสอบทำซ้ำแบบเปิด: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**

<p align="center">
  <img src="../../../reports/v2/i18n/th/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="แนวพาเรโตบนมือถือ Tarkh v2.0: คุณภาพเฉลี่ย 4 เกณฑ์เทียบขนาด RAM" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/th/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="คุณภาพหลายเกณฑ์ของ Tarkh v2.0 เทียบ BF16 และ GGUF ชุมชน" />
</p>

### ตารางสรุปคุณภาพหลัก (`ชุดทดสอบคงที่ seed=42`, `temp=0.0`, คำศัพท์เต็มแม่นยำ)

การทดสอบเชิงสร้างข้อความ (`GSM8K`, `HumanEval`, `16-Task Tool-Calling`) สำหรับ Tarkh v2.0 รันโดยตรงบนเอนจิน C++20 **`quanta_core`** จริงจากไฟล์ `.tarkh` ที่แช่แข็งไว้:

| ตระกูลโมเดล | รุ่นย่อย | ขนาดใช้งานจริง | MMLU (`1,140`) | เฉลี่ย 4 เกณฑ์ | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Call 16 งาน** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(เพดาน)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(อ้างอิง)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(อ้างอิงเล็ก)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(เพดาน)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(อ้างอิง)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(อ้างอิงเล็ก)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Official `BF16` *(เพดาน)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Official `Q4_K_M` *(อ้างอิง)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(อ้างอิงเล็ก)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Official `BF16` *(เพดาน)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Official `Q4_K_M` *(อ้างอิง)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(อ้างอิงเล็ก)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *รายละเอียดเต็มของ `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, ขอบเขต `± SE`, อัตราความสอดคล้องของตัวเลือก และหมายเหตุเชิงระเบียบวิธี (`†` การคมชัดของ WikiText-2 จาก imatrix, `‡` การจัดแนว BOS รายบล็อก) เผยแพร่ใน [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) และ [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md)*

<p align="center">
  <img src="../../../reports/v2/i18n/th/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 การเรียกใช้เครื่องมือหลายภาษาและขนาดเทียบฐานอ้างอิง" />
</p>

<!-- KL_TABLE_START -->
### ความเที่ยงตรงของการแจกแจง (`KL Divergence` เทียบเป้าหมายอ้างอิง `BF16` / `Q8_0`)

เพื่อวัดความเที่ยงตรงของการบีบอัดน้ำหนักอย่างโปร่งใสโดยไม่เลือกแสดงเฉพาะจุดดี เรารายงานค่า **KL Divergence** (`KL(P_ref || P_quant)`) และ **Top-1 Agreement** บนชุดข้อความแยกทดสอบควบคู่กับฐานอ้างอิง GGUF ของชุมชน (`llama-perplexity --kl-divergence` บนชุดทดสอบ `wikitext-2-raw-v1`):

| ตระกูลโมเดล | รุ่นย่อย | ขนาด | ฐานอ้างอิง | KL Divergence (`↓` ยิ่งต่ำยิ่งใกล้เคียง) | Top-1 Match | Tool-Calling 16 งาน |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6 โดเมน)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(เป้าอ้างอิง)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(เป้าเล็ก)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6 โดเมน)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(เป้าอ้างอิง)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(เป้าเล็ก)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6 โดเมน)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Official `Q4_K_M` *(เป้าอ้างอิง)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(เป้าเล็ก)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6 โดเมน)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Official `Q4_K_M` *(เป้าอ้างอิง)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Community `Q3_K_M` *(เป้าเล็ก)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *หมายเหตุ: ค่า KL `6-dom` วัดเทียบกับ `BF16` เต็มรูปแบบครอบคลุม 6 โดเมนทดสอบ (ร้อยแก้ว โค้ด คณิตศาสตร์ JSON เครื่องมือ หลายภาษา) พร้อมจำลองแอ็กทิเวชัน `INT8` (`a8=True`) ค่า KL `WT2` วัดบนชุดทดสอบ `wikitext-2-raw-v1` (บล็อกละ `512` โทเคน ให้คะแนนครึ่งหลัง ตรงตาม `llama-perplexity --kl-divergence`) `*` น้ำหนักใน RAM ของ Qwen4-35B คือ `8.79 GiB` + ตาราง PLE แบบ `::pread()` ไม่ทำ readahead ขนาด `5.07 GiB`*
<!-- KL_TABLE_END -->

---

## 3. เบนช์มาร์กฮาร์ดแวร์ที่ทำซ้ำได้ (`โปรโตคอลโปร่งใส v2.0` และเซสชันใช้งานจริง)

เบนช์มาร์กทุกตัวด้านล่างแยกค่าพรีฟิล (`pp`) ออกจากค่าถอดรหัส (`tg`) อย่างเคร่งครัด ไม่นับโทเคนคาดการณ์ที่ถูกปฏิเสธ เปิดเผย SHA256 ของไบนารีและโมเดล การใช้ RAM/swap อุณหภูมิ เปรียบเทียบโหมดปกติ `B=1` กับโหมดคาดการณ์ไร้สูญเสีย และ **การทดสอบสเกลหลายระดับบริบทแบบข้อความไม่ซ้ำพร้อมเกณฑ์ค้นคืนข้อเท็จจริง Needle-in-a-Haystack 3 ฟิลด์**

<p align="center">
  <img src="../../../reports/v2/i18n/th/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="เบนช์มาร์กหลายระดับบริบทแบบโปร่งใส Tarkh v2.0 บน Galaxy S24 Ultra และ Raspberry Pi 5" />
</p>

<!-- HW_TABLE_START -->
### A. ตารางรวม 4 โมเดลบน Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (อัตโนมัติไม่ต้องตั้งค่า)

วัดจริงบน **Galaxy S24 Ultra ระบายความร้อนด้วยพัดลม (`12 GB`, พัดลมแอ็กทีฟ 2×, ด่านคุมอุณหภูมิ 4 เซนเซอร์ `batt 27.0–31.4 °C`)** โดย **ไม่ใส่แฟล็กเสริมใดๆ**: ระบบ `TARKH-MFlashKV-Edge v2` อัตโนมัติ (`Block-16 BinKV-Q4` + พักข้อมูลดิสก์แบบ Unlinked `4 KiB` บน `f2fs`/`APFS`), พิสูจน์ **ความตรงระดับบิต `0-ULP` (`0.000000e+00`)** ครบทั้ง 4 โมเดล `.tarkh` และผ่าน **Vault-7 Needle-in-a-Haystack `6,146` โทเคน (`67%` พักบนดิสก์)** ค้นคืน `AMBER-FALCON-9421` แม่นยำพร้อม **ลดปริมาณการอ่านลง `95.6×`** (`1,559.23 → 16.30 MiB`):

| แชมเปียน (ไม่ตัด `0%`, บันเดิลคลิกเดียว) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV RAM) | `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — MoE 35B 256K แรกบนมือถือ 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, Exact `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — เดิมเป็นไปไม่ได้บน 12 GB!) | — |

- **ความเร็วสูงสุดตามโดเมนบน Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** สำหรับ JSON แบบมีโครงสร้าง / **`22.7 t/s`** สำหรับโค้ด; **`GSM8K-50 = 94.0%`** และ **`26/26 (100% TC16 + Math10)`** เมื่อใช้ `K=6 + EMNLP 2026 Eq. 4`
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` อัตโนมัติ)**: **`Qwen4-35B-A3B`** คงระดับ **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, KV `170.5–260.9 MiB`, `0` swap); **`MiniCPM5-15B`** ทำได้ **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** คงระดับ **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, KV `384.6 MiB`)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), ฐานอ้างอิง `B=1` ปกติ และเซสชันสนทนาจริง

| แชมเปียน (ไม่ตัด `0%`, คำศัพท์เต็ม) | อุปกรณ์ | ถอดรหัส / พรีฟิลปกติ `B=1` (t/s) | ไฮไลต์คาดการณ์ไร้สูญเสีย / ใช้งานจริง | บริบทหลายระดับที่ยืนยัน + Needle `3/3` | รายงาน |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON จริง / **`22.7`** โค้ด (`41.76` สูงสุดโปรโตคอล) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** โค้ด / **`10.58`** สรุปจริงบน Desktop | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` นิ่ง, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** เทิร์น 1 แอปจริง | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** ต่อเนื่อง (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(สูงสุด `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` JSON สูงสุด, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(สูงสุด `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** โค้ด (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **การยืนยันผล `K=6` ตาม EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) สำหรับ `Qwen4-35B-A3B`:** ยืนยันคะแนน **`94.0%` บน `GSM8K-50`** และ **`26/26 (100% TC16 + Math10)`** เทียบ `25/26` แบบปกติ — ลดการอ่าน UFS ลง `-27%` พร้อมคงความเร็ว **`pp 59.9 / tg 17.0 t/s` ที่ `128K`** และ **`pp 49.9 / tg 11.2 t/s` ที่ `256K`** บน **Galaxy S24 Ultra** รวมถึง **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` `B=1` ล้วน / `7.96 t/s` JSON ที่ `128K`** บน **Raspberry Pi 5 (`16 GB`)**

### ทดสอบทำซ้ำบนอุปกรณ์ของคุณเอง (1 คำสั่ง)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# สมาร์ตโฟน Android ผ่านสาย USB-C (เช่น Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### เบนช์มาร์กฮาร์ดแวร์ชุมชนแบบสมัครใจและโปรไฟล์อุปกรณ์อัตโนมัติ

รัน `./quanta_core --model <model.tarkh> --bench-report` (หรือแตะ **Share my benchmark (GitHub)** ใน Tarkh Mobile / Desktop) เพื่อส่งรายงาน JSON แบบนิรนาม (`tarkh-bench-report-v2` — ข้อมูลอุปกรณ์/SoC เซนเซอร์ความร้อน เพดานความถี่ CPU ระดับแบตเตอรี่ โปรไฟล์แคช KV/MFlashKV และเวลาประมวลผล โดยไม่มีพรอมต์และไม่มีข้อมูลส่วนบุคคล) ผ่าน [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) ข้อมูลโทรมาตรจากชุมชนจะนำไปสร้างโปรไฟล์ปรับจูนอัตโนมัติรายอุปกรณ์ครอบคลุมเรือธง Android, iPhone, Pixel, Raspberry Pi 5 และ Chromebook โดยคงการควบคุมผู้ใช้ให้เรียบง่าย (**`Eco / Balanced / Max`**)

---

## 4. อินเทอร์เฟซและการเริ่มต้นใช้งานด่วน

### A. Tarkh Desktop v2.4.3 (Rust ล้วน · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

ไฟล์ไบนารี Rust ล้วนขนาด **`1.7 MiB`** ไร้ไลบรารีพึ่งพา เชื่อมต่อผ่าน USB-C (จับคู่แตะเดียว) ไปยังสมาร์ตโฟน เชื่อม LAN ไปยัง Raspberry Pi 5 (`8 GB` & `16 GB`) หรือรัน `quanta_core` บนเครื่องโดยตรง — มาพร้อมพื้นที่ทำงานแยก `~/TarkhWorkspace`, **บันเดิลคลิกเดียว** (รวมถึงการดาวน์โหลดระยะไกลลงมือถือผ่าน USB-C), **รองรับบริบทระยะไกล `256K`**, **ปิดโปรเซสสะอาดหมดจด**, **Web Search & Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, รายงานเบนช์มาร์กและบั๊ก GitHub ในคลิกเดียว, แดชบอร์ดวินิจฉัยสด (กราฟความเร็วถอดรหัส ความถี่ MHz รายคอร์ KV RAM วัตต์/°C), **Lazy Vision (`mmproj`, เปิดเครื่อง `0 ms`/`0 MiB`)** และ UI 16 ภาษาพร้อมตัวเลือก STT:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

คู่มือ Desktop ฉบับเต็ม (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**

### B. แอป Android, iPhone / iOS เบต้า และ Raspberry Pi 5

- **Android (`quanta_app/`)**: ดาวน์โหลด **`Tarkh-v2.0-arm64.apk`** จาก [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) เปิดเมนู **Models → Tarkh v2 Champions** แล้วแตะ **Download Bundle** เพื่อติดตั้ง **บันเดิลคลิกเดียว** (รองรับการดาวน์โหลดต่อเนื่องผ่าน `ForegroundService` — บันเดิลของ Qwen4 รวม Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** ที่ใช้เวลาและ RAM `0 ms`/`0 MiB` ขณะไม่ได้ใช้งาน) ดู [docs/APP-GUIDE.md](../../APP-GUIDE.md) และ [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md)
- **iPhone / iOS (เบต้า)**: บิลด์ `QuantaCore.xcframework` แบบเนทีฟผ่าน `bin/build-ios-experimental.sh` — รองรับเอนจิน `.tarkh` เต็มรูปแบบพร้อม Quanta Hot-Expert RAM Pool อัตโนมัติ (ด่านคุม Jetsam `os_proc_available_memory()`) และ **`TARKH-MFlashKV-Edge v2`** อัตโนมัติ (`APFS` unlinked spill จัดแนว `4 KiB`) ดู [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md)
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: ติดตั้งด้วยคำสั่งเดียว `bash bin/install-raspberry-pi.sh` หรือรัน `quanta_core --serve` + `tarkh-desktop` บนเครื่อง (พร้อม `TARKH-MFlashKV-Edge v2` อัตโนมัติ — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap บน Pi 5 16 GB) ดู [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md)

### C. Tarkh CLI — ประกาศเปิดตัวภายหลัง (TBA)

อินเทอร์เฟซแชตเทอร์มินัลแบบโต้ตอบ (**Tarkh CLI**) ถูกเลื่อนออกจาก Tarkh v2.0 และจะกลับมาเปิดตัวในรุ่นถัดไป (**To Be Announced**) ในรุ่น v2.0 สามารถใช้งาน **Tarkh Mobile**, **Tarkh Desktop** หรือเซิร์ฟเวอร์เอนจินบนเครื่องที่รองรับ OpenAI API (`quanta_core --serve`) ดูรายละเอียดที่ [docs/ROADMAP.md](../../ROADMAP.md)

---

## ดัชนีเอกสารประกอบ

| คู่มือ | คำอธิบาย |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **รายงานคุณภาพหลายเกณฑ์มาตรฐานและแนวพาเรโตบนมือถือ** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | โปรโตคอลประเมินคุณภาพแบบกำหนดผลได้เปิดเผย (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | ฟอร์แมต `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool และสถาปัตยกรรม KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | โปรโตคอลฉบับสมบูรณ์ด้านคุณภาพ, KL Divergence, Tool-Calling 16 งาน และการวัดความเร็วอย่างโปร่งใส |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | คู่มือ Tarkh Desktop v2.4.3 (Linux, macOS, Windows และ Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | คู่มือแอปมือถือ Android (16 ภาษา, Deep Research V2, Auto-Compact, Vision แตะเดียว, โปรไฟล์พลังงาน) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | เปลี่ยนสมาร์ตโฟนของคุณเป็นเซิร์ฟเวอร์ AI ผ่าน USB-C / LAN / Bluetooth แตะเดียว |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | การติดตั้งเนทีฟบน Raspberry Pi 5 (8 GB & 16 GB), ตัวเลขจริง และการปรับจูน Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | คู่มือบิลด์ `QuantaCore.xcframework` เนทีฟ `.tarkh` และการป้องกัน Jetsam บน iPhone / iOS |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | คู่มือการระบายความร้อนสมาร์ตโฟนแบบพาสซีฟ/แอ็กทีฟสำหรับการประมวลผลต่อเนื่อง |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | ข้อกำหนด Tarkh Transparent Benchmark Protocol v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | แผนงาน Tarkh v2.x (`Tarkh CLI` TBA, การเพิ่มความเร็ว v2.1, รุ่นขนาดเล็กผ่านเกณฑ์คุณภาพ และโปรไฟล์อัตโนมัติ) |

---

## สัญญาอนุญาต

Tarkh v2.0 ใช้สัญญาอนุญาตคู่แบบโปร่งใส **โอเพนซอร์ส + เชิงพาณิชย์** (สงวนลิขสิทธิ์ © 2026 [Ruben Torney](https://rubentorney.com)):

- **เอนจิน แอปมือถือ และเดสก์ท็อป (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: อนุญาตคู่ภายใต้ **[GNU AGPL-3.0-or-later](../../../LICENSE)** (ฟรีและโอเพนซอร์ส 100% สำหรับบุคคลทั่วไป นักวิจัย และโครงการโอเพนซอร์สที่เข้ากันได้กับ AGPL) **หรือ** **[สัญญาอนุญาตเชิงพาณิชย์และ OEM ของ Tarkh](../../../COMMERCIAL-LICENSE.md)** (สำหรับแอปแบบปิดซอร์ส การเผยแพร่บน iOS/Android App Store การติดตั้งล่วงหน้าโดย OEM/SoC หรือการผสานรวม SDK เชิงพาณิชย์)
- **โปรโตคอลเบนช์มาร์กโปร่งใส เอกสาร และข้อกำหนด `TARKH001` (`benchmarks/`, `docs/`)**: อนุญาตอย่างเสรีภายใต้ **[Apache-2.0](../../../benchmarks/LICENSE)** เพื่อให้ทุกคนตรวจสอบ ทำซ้ำ และพัฒนาเครื่องมือที่เข้ากันได้โดยอิสระ
- **ไฟล์น้ำหนักโมเดล (`RTorney/*` บน Hugging Face)**: น้ำหนักที่ควอนไทซ์แล้วยังคงอยู่ภายใต้สัญญาอนุญาตของโมเดลต้นทางแต่ละรุ่น (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`)
- **การร่วมพัฒนาและการระบุแหล่งที่มา**: ดู [CLA.md](../../../CLA.md) และ [NOTICE](../../../NOTICE)

---

## ใหม่ใน v2.2.1: สตูดิโอเอกสาร, เบราว์เซอร์ในแอป, พิมพ์ด้วยเสียงต่อเนื่อง และล็อก 16 ภาษา

- **สตูดิโอเอกสาร (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: ดูตัวอย่างเอกสาร ตาราง Excel และสไลด์ 16:9 แบบเรียลไทม์ก่อนส่งออก และเปิดไฟล์แนบได้โดยตรงใน Tarkh
- **ลิงก์แหล่งข้อมูลและเบราว์เซอร์ในแอป**: คลิกการอ้างอิง `[1]` ลิงก์ Markdown หรือแถบแหล่งข้อมูลจาก Web Search และ Deep Research เพื่อเปิดอ่านในแอปและปิดได้ทันที
- **พิมพ์ด้วยเสียงต่อเนื่องแบบหยุดเอง**: ไม่ตัดอัตโนมัติระหว่างหยุดพักหายใจ จะหยุดเมื่อแตะปุ่มไมโครโฟนอีกครั้ง
- **ล็อกภาษาคำตอบ (16 ภาษา)**: ตอบกลับเป็นภาษาที่เลือกในแอปเสมอแม้แหล่งข้อมูลเว็บจะเป็นภาษาอังกฤษ
- **ระบบคุมความร้อนและความถี่แล็ปท็อปแบบไม่ต้องใช้ root (Desktop)**: ตรวจจับแล็ปท็อปอัตโนมัติเพื่อลดความร้อนขณะใช้งานต่อเนื่อง
