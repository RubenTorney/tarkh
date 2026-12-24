# Hướng dẫn Tarkh cho macOS (Apple Silicon M1-M4 & Mac Intel x86_64 cũ, 8 GB / 16 GB+)

**Ngôn ngữ (16):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | **Tiếng Việt**

> **Bản Beta cộng đồng cho macOS (`v2.4.1-macos-beta.1` trên nhánh `feat/macos-intel-universal`)**
> Chạy các mô hình MoE Tarkh `.tarkh` từ 15B đến 35B (0% cắt tỉa) hoàn toàn ngoại tuyến 100% trên **Apple Silicon (M1-M4)**, **Mac Intel cũ đời 2013-2020 (8 GB / 16 GB+)** và **Mac Intel trước 2013**. Không Python, không Docker, không khóa API đám mây, cùng **đầy đủ 16 ngôn ngữ giao diện** tích hợp sẵn trong cả **Tarkh Desktop** lẫn **Tarkh.app**.

- **Tải bản dựng macOS Beta:** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Chia sẻ benchmark và phản hồi:** [Hardware Benchmark Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Báo lỗi / Góp ý](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Ảnh chụp màn hình giao diện thực tế trên macOS

Tarkh trên macOS mang đến giao diện đơn sắc Thụy Sĩ giống hệt Linux, Windows, Android và Raspberry Pi 5, đầy đủ Buồng lái chẩn đoán trực tiếp, Thư viện mô hình 1 chạm, Cổng IDE, Máy chủ Wi-Fi LAN và 16 ngôn ngữ.

### Không gian làm việc Paper Light & Buồng lái chẩn đoán (macOS)
![Tarkh Desktop trên macOS - Không gian làm việc và Cockpit](../../assets/screenshots/macos-desktop-cockpit.png)

### Động cơ cục bộ `quanta_core`, giới hạn bộ nhớ an toàn & chế độ Eco / Balanced / Max
![Tarkh Desktop trên macOS - Động cơ cục bộ quanta_core](../../assets/screenshots/macos-desktop-engine.png)

### Thư viện mô hình 1 chạm (Nhà vô địch Tarkh v2)
![Tarkh Desktop trên macOS - Thư viện mô hình](../../assets/screenshots/macos-desktop-gallery.png)

### Cổng IDE & Chia sẻ máy chủ Wi-Fi nội bộ (LAN)
![Tarkh Desktop trên macOS - Cổng IDE và chia sẻ LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### Chế độ tối Obsidian & chuyển đổi 16 ngôn ngữ trực tiếp
![Tarkh Desktop trên macOS - Chế độ tối Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop trên macOS - Giao diện đa ngôn ngữ](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Chọn đúng bản dựng cho máy Mac của bạn

| Thế hệ Mac | Kiến trúc CPU & ISA | macOS tối thiểu | Bản dựng khuyên dùng |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (hoặc Universal) |
| **Mac Intel cũ (2013-2020: Haswell đến Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (hoặc Universal) |
| **Mac Intel trước 2013 (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, không AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Gói Universal Mac (Intel 2013+ & Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Mô hình đề xuất theo dung lượng RAM Mac (8 GB / 16 GB / 24+ GB)

| RAM của Mac | Mô hình tốt nhất hằng ngày | Mô hình MoE lớn hơn | Ghi chú |
|---|---|---|---|
| **Mac 8 GB** | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) hoặc **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, tự động Hot-Expert Pool) | Nên giữ ngữ cảnh ở mức 8K-32K. |
| **Mac 16 GB** | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% trong RAM) & **`Inkling-2-Mini`** (`6.63 GiB`, 100% trong RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE, tự động Hot-Expert Pool) | Không giật lag swap nhờ `F_NOCACHE` và `vm_statistics64`. |
| **Mac 24 GB - 64+ GB** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Cả 3 mô hình nằm trọn trong RAM | Hỗ trợ ngữ cảnh tới `128K` / `256K` với `BinKV-Q4`. |

---

## 4. Cài đặt nhanh (2 lựa chọn)

### Lựa chọn A: Trình cài đặt 1 dòng (`tarkh-desktop` + `quanta_core`, khuyên dùng)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Khởi chạy Tarkh Desktop:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Lựa chọn B: Ứng dụng macOS Universal gốc (`Tarkh.app`)

1. Tải **`Tarkh-macOS-universal.app.zip`** từ [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Giải nén và kéo **`Tarkh.app`** vào `/Applications/`.
3. Gỡ bỏ cờ kiểm dịch Gatekeeper một lần trong Terminal:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. Biến Mac 16 GB cũ thành máy chủ AI Wi-Fi gia đình yên tĩnh

```bash
tarkh --lan --no-open
```

Chia sẻ Tarkh qua Wi-Fi nội bộ cho điện thoại, laptop và các tác tử lập trình (OpenCode, Claude Code, Cline, Roo) với mã Bearer tự động.

---

## 6. Tự biên dịch từ mã nguồn trên macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac trước 2013 (SSE4.2, không AVX2, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Chung tay thử nghiệm

Chạy `quanta_core --doctor` rồi chia sẻ đời máy Mac, phiên bản macOS, bản dựng đã thử và tốc độ `pp` / `tg` (`tok/s`) trên GitHub Issues.

Tác giả: Ruben Torney ([rubentorney.com](https://rubentorney.com))
