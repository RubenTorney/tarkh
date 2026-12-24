# คู่มือ Tarkh สำหรับ macOS (Apple Silicon M1-M4 และ Mac Intel x86_64 รุ่นเก่า 8 GB / 16 GB+)

**ภาษา (16 ภาษา):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | **ไทย** | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **รุ่นเบต้าสำหรับชุมชน macOS (`v2.4.1-macos-beta.1` บนสาขา `feat/macos-intel-universal`)**
> รันโมเดล MoE `.tarkh` ขนาด 15B ถึง 35B แบบไม่ตัดทอน (0%) ออฟไลน์ 100% บน **Apple Silicon (M1-M4)**, **Mac Intel รุ่นเก่าปี 2013-2020 (8 GB / 16 GB+)** และ **Mac Intel ก่อนปี 2013** ไม่ต้องใช้ Python ไม่ต้องใช้ Docker ไม่ต้องใช้คีย์คลาวด์ พร้อม **UI ครบทั้ง 16 ภาษา** ในทั้ง **Tarkh Desktop** และ **Tarkh.app**

- **ดาวน์โหลดไฟล์เบต้าสำหรับ macOS:** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **แชร์ผลทดสอบและข้อเสนอแนะ:** [Hardware Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [แจ้งบั๊ก / ความคิดเห็น](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. ภาพหน้าจอจริงของอินเทอร์เฟซบน macOS

Tarkh บน macOS มอบอินเทอร์เฟซสไตล์สวิสโมโนโครม ค็อกพิทวินิจฉัยแบบเรียลไทม์ แกลเลอรีโมเดลคลิกเดียว เกตเวย์ IDE เซิร์ฟเวอร์ Wi-Fi LAN และ 16 ภาษาเหมือนบน Linux, Windows, Android และ Raspberry Pi 5 ทุกประการ

### พื้นที่ทำงานโหมดสว่าง (Paper Light) และค็อกพิทวินิจฉัยแบบเรียลไทม์ (macOS)
![Tarkh Desktop บน macOS - พื้นที่ทำงานและค็อกพิท](../../assets/screenshots/macos-desktop-cockpit.png)

### เอนจินท้องถิ่น `quanta_core`, ขีดจำกัดหน่วยความจำปลอดภัย และโปรไฟล์ Eco / Balanced / Max
![Tarkh Desktop บน macOS - เอนจิน quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### แกลเลอรีโมเดลคลิกเดียว (Tarkh v2 Champions)
![Tarkh Desktop บน macOS - แกลเลอรีโมเดล](../../assets/screenshots/macos-desktop-gallery.png)

### เกตเวย์ IDE และแชร์เซิร์ฟเวอร์ Wi-Fi ในบ้าน (LAN)
![Tarkh Desktop บน macOS - เกตเวย์ IDE และ LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### โหมดมืด Obsidian และตัวสลับ 16 ภาษาแบบสด
![Tarkh Desktop บน macOS - โหมดมืด Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop บน macOS - อินเทอร์เฟซหลายภาษา](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. เลือกไฟล์ให้ตรงกับรุ่น Mac

| รุ่นของ Mac | สถาปัตยกรรม CPU / ISA | macOS ขั้นต่ำ | ไฟล์ที่แนะนำ |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (หรือ Universal) |
| **Mac Intel รุ่นเก่า (2013-2020: Haswell ถึง Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (หรือ Universal) |
| **Mac Intel ก่อนปี 2013 (2011-2012)** | `x86_64` (SSE4.2 ไม่มี AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **แพ็กเกจ Universal Mac (Intel 2013+ และ Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. โมเดลแนะนำตามขนาด RAM ของ Mac (8 GB / 16 GB / 24+ GB)

| RAM ของ Mac | โมเดลหลักที่เหมาะที่สุด | โมเดล MoE ขนาดใหญ่กว่า | หมายเหตุ |
|---|---|---|---|
| **Mac 8 GB** | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) หรือ **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB` พร้อม Hot-Expert Pool อัตโนมัติ) | แนะนำบริบท 8K-32K |
| **Mac 16 GB** | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` ใน RAM 100%) และ **`Inkling-2-Mini`** (`6.63 GiB` ใน RAM 100%) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE พร้อม Hot-Expert Pool อัตโนมัติ) | ไม่มีอาการ swap หน่วงด้วย `F_NOCACHE` และ `vm_statistics64` |
| **Mac 24 GB - 64+ GB** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | ทั้ง 3 โมเดลอยู่ใน RAM 100% | รองรับบริบทสูงสุด `128K` / `256K` ด้วย `BinKV-Q4` |

---

## 4. ติดตั้งอย่างรวดเร็ว (2 วิธี)

### วิธี A: สคริปต์ติดตั้งบรรทัดเดียว (`tarkh-desktop` + `quanta_core`, แนะนำ)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

เปิดใช้งาน Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### วิธี B: แอปเนทีฟ Universal (`Tarkh.app`)

1. ดาวน์โหลด **`Tarkh-macOS-universal.app.zip`** จาก [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
2. แตกไฟล์และย้าย **`Tarkh.app`** ไปยัง `/Applications/`
3. ล้างค่า Gatekeeper ครั้งเดียวใน Terminal:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. เปลี่ยน Mac 16 GB รุ่นเก่าให้เป็นเซิร์ฟเวอร์ AI ผ่าน Wi-Fi ในบ้าน

```bash
tarkh --lan --no-open
```

เชื่อมต่อจากโทรศัพท์ โน้ตบุ๊ก และเอเจนต์เขียนโค้ด (OpenCode, Claude Code, Cline, Roo) ผ่าน Wi-Fi ภายในบ้านพร้อมโทเค็น Bearer อัตโนมัติ

---

## 6. คอมไพล์จากซอร์สโค้ดบน macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac ก่อนปี 2013 (SSE4.2 ไม่มี AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. ร่วมทดสอบและส่งผลตอบรับ

รัน `quanta_core --doctor` แล้วแชร์รุ่น Mac, เวอร์ชัน macOS, ไฟล์ที่ใช้ และความเร็ว `pp` / `tg` (`tok/s`) บน GitHub Issues

ผู้เขียน: Ruben Torney ([rubentorney.com](https://rubentorney.com))
