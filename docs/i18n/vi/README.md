<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Biểu tượng đơn sắc ứng dụng Tarkh" />
</p>

<h1 align="center">Tarkh v2.4.3: Engine AI Cục Bộ Bản Địa, Di Động, Máy Tính Để Bàn &amp; Raspberry Pi 5</h1>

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
  <strong>Tiếng Việt</strong> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Tải xuống Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-To%20Be%20Announced%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — Sắp công bố (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="Giao thức Kiểm chuẩn Minh bạch v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Lượt tải"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Mang trí tuệ cục bộ đẳng cấp tiên phong vào chiếc điện thoại trong túi và bàn làm việc trước mặt bạn — không cần GPU rời, không cần đám mây, không cần DGX B200."***

**Tarkh v2.0** là engine suy luận AI cục bộ C++20 mã nguồn mở không phụ thuộc thư viện ngoài (`quanta_core`) cùng hệ sinh thái đa thiết bị được xây dựng quanh định dạng trọng số tự chứa đóng gói sẵn cho phần cứng **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — chạy ngoại tuyến bản địa các mô hình **35B MoE, 26.1B suy luận lặp, 15B MoE và 4.17B dense với 0% cắt tỉa** trên **Android**, **iPhone (iOS Beta)**, **Raspberry Pi 5 (`8 GB` & `16 GB`)** và **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(**Tarkh CLI** tương tác — **Sắp công bố (TBA)** trong phiên bản tương lai.)*

<p align="center">
  <img src="../../../reports/v2/i18n/vi/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 Hệ sinh thái AI cục bộ thống nhất (Tarkh CLI — Sắp công bố)" /><br/>
  <sub><i>Lưu ý: Giao diện dòng lệnh tương tác <b>Tarkh CLI</b> trong sơ đồ hệ sinh thái đang ở trạng thái <b>Sắp công bố (TBA)</b> — được dời lại sau bản phát hành v2.0 để ra mắt ở bản cập nhật tiếp theo.</i></sub>
</p>

---

## Tính năng mới trong Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 & Sửa lỗi Markdown)

- **Tự động bật `K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic`**: Giảm **`-28.1%` đến `-28.3%`** RAM KV (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) với **`3/3` needle chính xác và SHA-256 giống hệt 100%** trên Galaxy S24 Ultra và Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** đạt **`256K` ở `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (3-pass chính xác mặc định).
- **Raspberry Pi 5 (`16 GB`, Stock OS & [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON ở `256K` (`+32.3%` so với v0.1, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Sửa giao diện Markdown & 16 ngôn ngữ**: Sửa danh sách đánh số (`1, 2, 3, 4`), khối mã `LTR` trong tiếng Ả Rập `RTL` và cập nhật ảnh chụp màn hình bản địa cho cả 16 ngôn ngữ.

---

## Điểm Mới Trong Tarkh v2.0

- **Định dạng bản địa tự chứa `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: Gói một tệp duy nhất tích hợp trọng số lượng tử hóa vector đóng gói sẵn cho phần cứng (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), embedding `INT8`, norm và router chuẩn `BF16/FP32`, tokenizer cùng cấu hình mô hình. Kernel bản địa `NEON / SDOT / i8mm` (ARM64), **Prefill Lai Adreno 750 Vulkan 1.1 DP4A** (tự động chuyển CPU/GPU nhận biết RAM) và `AVX2` (x86-64) được kiểm chứng tương đương `0-ULP`. Cả bốn mô hình chủ lực đều có **0% cắt tỉa expert** và **logit đủ từ vựng chính xác 100%**. Xem [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **`TARKH-MFlashKV-Edge v2` tự động (`Block-16 BinKV-Q4` + tràn đĩa ẩn căn chỉnh `4 KiB` bản địa `f2fs` / `APFS`) — Tự động 100% tới `256K`**: Bật **tự động 100%** trên cả 4 mô hình chủ lực và Android, iOS, Raspberry Pi 5, Tarkh Desktop — đã chứng minh **chính xác từng bit `0-ULP` (`0.000000e+00`)** trên `MFlashKV` mới, tương thích lưu/khôi phục `.kvcache`, cắt ngắn/khôi phục một phần và `128K`, với bài kiểm tra **Vault-7 Needle-in-a-Haystack `6,146` token** (`67%` tràn ra đĩa) truy hồi chính xác `AMBER-FALCON-9421` ở mức **giảm `95.6×` khuếch đại đọc** (`1,559.23 → 16.30 MiB`). Giảm RAM KV `128K–256K` từ **`-84.1%` đến `-90.3%`** — mở khóa **mô hình 35B MoE `256K` đầu tiên trên điện thoại 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` so với `2,260 MiB`, **`-2.0 GiB` RAM**), `128K` `Qwen4-35B` đạt **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) và **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) trên **Raspberry Pi 5 16 GB**, và `128K` `Nanbeige4.3-3B` tiết kiệm **`-8.84 GiB` RAM** (`978.1 vs 10,032 MiB`). Kết hợp cùng **Lazy Geometric KV**, `.kvcache` bền vững (`159 ms` S24 Ultra, `34.9 ms` Pi 5) và **Auto-Compact (`80%` + `/compact`)**.
- **Quanta Hot-Expert RAM Pool tự động & Tăng tốc Runtime Qwen4 v2.0 (không cờ bật, không giảm chất lượng)**: Trên thiết bị giới hạn bộ nhớ (`8–12 GB` Android/iPhone, Raspberry Pi 5 `8 GB`), `quanta_core` tự động ghim các expert MoE nóng trong RAM ẩn danh (`RssAnon`) và đọc luồng các expert lạnh qua nhánh `::pread()` không làm bẩn bộ đệm (`POSIX_FADV_DONTNEED` trên Linux/Android, `F_NOCACHE` + ngưỡng an toàn Jetsam chặt `os_proc_available_memory()` trên iOS). Kết hợp với **`ThreadPool` work-stealing 20/80**, **bộ đệm RAM PLE `.tarkh` bản địa với `::pread()` song song `QD=6`** và **chuẩn hóa router `token_alpha` EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` tại `K=6`). Trên thiết bị `>=16 GB`, mô hình nằm hoàn toàn trong RAM mà không tốn chi phí phụ. **Không cần cờ CLI.**
- **Gói Mô Hình Trọn Bộ 1-Chạm + Vision Tải Lười (`0 ms` / `0 MiB` khi khởi động)**: Cài đặt gói sẵn sàng chạy chỉ với một chạm từ **Tarkh Mobile** hoặc **Tarkh Desktop / Cầu nối USB-C từ xa** — **Gói 1-Chạm `Qwen4-35B-A3B`** gồm Bản chính (`8.79 GiB`) + PLE `pread` (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, ViT 27 tầng)** với **`0 ms` độ trễ khởi động và `0 MiB` RAM nhàn rỗi** cho tới khi bạn đính kèm ảnh đầu tiên. Cả 4 gói đều kèm bộ dự đoán không suy hao tương ứng (`DFLASH-2` / `EAGLE-3`) và **Prompt-Lookup không suy hao** tự động (`+38.0%` S24 Ultra, `+87.5%` Pi 5, chính xác từng bit `100%`).
- **Tìm Kiếm Web & Deep Research Harness V2 (không cần API key, chống SSRF)**: Tìm kiếm liên hợp đa nguồn (`8` nguồn Nhanh / `12–16` nguồn Deep Research) với làm sạch truy vấn giữ nguyên thực thể, lọc nguồn lập trình/nghiên cứu theo chủ đề nghiêm ngặt (chỉ gọi GitHub, Hacker News, arXiv khi phù hợp), xếp hạng lại đoạn trích toàn trang Readability bám sát câu hỏi và thông báo hoàn tất Deep Research gốc trên Android lẫn Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` Thuần Rust) & Nâng cấp Di động (16 ngôn ngữ)**: Ứng dụng desktop thuần Rust không dùng crate ngoài cho **Linux, macOS, Windows & Raspberry Pi 5 (`8 GB` & `16 GB`)** với **Ghép đôi USB-C 1 chạm**, **dọn dẹp tiến trình Desktop sạch sẽ** (không để lại tiến trình mồ côi), **hỗ trợ ngữ cảnh từ xa `256K`**, bảng điều khiển chẩn đoán trực tiếp, trình tải Android **`ForegroundService`** hỗ trợ tiếp tục, iOS `QuantaCore.xcframework` Beta, cấu hình năng lượng gọn gàng **`Eco / Balanced / Max`**, và **Đo kiểm Phần cứng Cộng đồng tự nguyện (`hardware-bench.yml`)**. *(**Tarkh CLI** tương tác — **Sắp công bố (TBA)**.)*

---

## Thư Viện Ảnh Chụp Thực Tế (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-vi-live.png" width="100%" alt="Tarkh v2.0 Android Giao Diện Trực Tiếp (Tiếng Việt)" /><br/>
      <sub><b>Di động trực tiếp (Tiếng Việt)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android Giao Diện Trực Tiếp (Français)" /><br/>
      <sub><b>Di động trực tiếp (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android Giao Diện Trực Tiếp (简体中文)" /><br/>
      <sub><b>Di động trực tiếp (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-vi-live.png" width="92%" alt="Tarkh Desktop v2.4.3 Không Gian Làm Việc Trực Tiếp &amp; Bảng Chẩn Đoán (Tiếng Việt)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Thuần Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: Sắp công bố (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Bốn Mô Hình Chủ Lực Tarkh v2.0 Cố Định

Cả bốn mô hình chủ lực đều dùng **0% cắt tỉa expert**, **logit đủ từ vựng chính xác 100%** (không cắt bớt từ vựng gây suy hao) và trọng số thống nhất **`TARKH001` (`TVQ + PV-Tuning`)**:

| Mô Hình Chủ Lực | Kiến Trúc | Gói Trọn Bộ 1-Chạm | bpw hiệu dụng | Drafter đi kèm | Độ trung thực 6-Miền vs BF16 | **Gọi Công Cụ Trực Tiếp (16 Tác Vụ)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% cắt tỉa) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(ngang `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (`K=8` chuẩn) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(so với `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% cắt tỉa) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(ngang `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` từ chối)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Dense | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(so với `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Vì sao Tarkh v2.0 chỉ phát hành bản full-TVQ `8.79 GiB` cho `Qwen4-35B-A3B` (không phát hành bản `S` 1-bit gây suy hao):** Trong đợt kiểm định chất lượng, thử nghiệm `Qwen4-S` (`7.52 GiB`) nén expert lạnh xuống 1-bit đã làm `GSM8K` sụt từ `73.0%` xuống `10.0%` và bị loại khỏi v2.0. Thay vì đánh đổi chất lượng, Tarkh v2.0 cung cấp duy nhất bản Qwen4 **`8.79 GiB` `TVQ2 + PV-Tuning`** không thỏa hiệp kết hợp **Quanta Hot-Expert RAM Pool** tự động (`0%` suy hao chất lượng) cho điện thoại 12 GB và Pi 5 8–16 GB, đồng thời khuyến nghị **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** cho điện thoại 8 GB. Một biến thể gọn `S` qua cổng kiểm chất lượng (`>=1.5 bpw` `TVQ1.5`, bảo vệ expert lập trình & toán học) được nhắm cho v2.1; xem [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Cấu trúc lượng tử hóa hỗn hợp chính xác theo vai trò

Vì mỗi vai trò tensor có độ nhạy khác nhau, Tarkh v2.0 phân bổ độ chính xác tường minh theo vai trò — công bố đầy đủ trực tiếp từ phần header `TARKH001` của từng tệp:

<p align="center">
  <img src="../../../reports/v2/i18n/vi/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 Cấu trúc lượng tử hóa hỗn hợp chính xác theo vai trò" />
</p>

---

## 2. Chất Lượng Đa Kiểm Chuẩn, Đường Biên Pareto & Gọi Công Cụ So Với Mốc Tham Chiếu Tin Cậy

> **Triết lý đánh giá:** Mục tiêu của chúng tôi **không phải** là "đánh bại" Unsloth, Bartowski hay llama.cpp. Chúng tôi sử dụng các bản gốc độ chính xác cao **BF16 / Q8_0** cùng các bản GGUF cộng đồng uy tín (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, bản chính thức **`Q4_K_M` / `Q3_K_M`**) làm **mốc tham chiếu chất lượng tin cậy** trên cùng một bộ kiểm chuẩn cố định tất định (`seed=42`, `sha256=e5a5ec12...`) — mang lại thước đo trung thực, dễ kiểm chứng về mức độ trung thực mà Tarkh v2.0 giữ lại trong giới hạn RAM của smartphone và Raspberry Pi. Báo cáo đa kiểm chuẩn đầy đủ & bảng `± SE` chi tiết: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Bộ công cụ tái lập mở: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/vi/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 Đường biên Pareto Di động: Chất lượng 4-Bench vs Dung lượng RAM hoạt động" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/vi/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 Chất lượng Đa Kiểm Chuẩn vs BF16 và GGUF Cộng đồng" />
</p>

### Bảng Tổng Hợp Chất Lượng (`Bộ cố định seed=42`, `temp=0.0`, Đủ từ vựng chuẩn)

Các tác vụ sinh (`GSM8K`, `HumanEval`, `Gọi Công Cụ 16 Tác Vụ`) cho Tarkh v2.0 được chạy trực tiếp trên runtime C++20 **`quanta_core`** thực tế đọc các tệp `.tarkh` cố định:

| Họ Mô Hình | Biến Thể | Dung Lượng Hoạt Động | MMLU (`1,140`) | TB 4-Bench | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Call 16 Tác Vụ** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(trần)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(mốc)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(mốc gọn)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(trần)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(mốc)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(mốc gọn)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Chính thức `BF16` *(trần)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Chính thức `Q4_K_M` *(mốc)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(mốc gọn)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Chính thức `BF16` *(trần)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Chính thức `Q4_K_M` *(mốc)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Cộng đồng `Q3_K_M` *(mốc gọn)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Đầy đủ các tập `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, sai số `± SE`, tỷ lệ trùng khớp phương án và ghi chú phương pháp (`†` sắc nét hóa imatrix trên WikiText-2, `‡` căn chỉnh BOS theo khối) được công bố tại [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) và [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/vi/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 Gọi Công Cụ Đa Ngôn Ngữ Trực Tiếp và Dung Lượng vs Các Mốc Tham Chiếu" />
</p>

<!-- KL_TABLE_START -->
### Độ Trung Thực Phân Phối (`KL Divergence` vs Mốc `BF16` / `Q8_0`)

Để đo lường độ trung thực của nén trọng số một cách minh bạch không chọn lọc kết quả có lợi, chúng tôi công bố **KL Divergence** (`KL(P_ref || P_quant)`) và **Top-1 Match** trên văn bản kiểm thử cùng các mốc GGUF cộng đồng uy tín (`llama-perplexity --kl-divergence` trên tập kiểm thử `wikitext-2-raw-v1`):

| Họ Mô Hình | Biến Thể | Dung Lượng | Mốc So Sánh | KL Divergence (`↓` nhỏ hơn là sát hơn) | Top-1 Match | Gọi Công Cụ 16 Tác Vụ |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(mốc)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(mốc gọn)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(mốc)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(mốc gọn)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Chính thức `Q4_K_M` *(mốc)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(mốc gọn)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Chính thức `Q4_K_M` *(mốc)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Cộng đồng `Q3_K_M` *(mốc gọn)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Ghi chú: KL `6-dom` được đo so với `BF16` đầy đủ trên 6 miền kiểm thử độc lập (văn xuôi, mã nguồn, toán học, JSON, gọi công cụ, đa ngôn ngữ) có mô phỏng kích hoạt `INT8` khi chạy (`a8=True`). KL `WT2` được đo trên tập test `wikitext-2-raw-v1` (khối `512` token, tính điểm nửa sau, khớp với `llama-perplexity --kl-divergence`). `*` Trọng số thường trú của Qwen4-35B là `8.79 GiB` + `5.07 GiB` bảng PLE `::pread()` không đọc trước.*
<!-- KL_TABLE_END -->

---

## 3. Kiểm Chuẩn Phần Cứng Tái Lập Được (`Giao thức Minh bạch v2.0` & Phiên Chạy Thực Tế)

Mọi kết quả đo dưới đây đều tách bạch nghiêm ngặt prefill (`pp`) khỏi giải mã (`tg`), tuyệt đối không đếm token nháp bị từ chối, công bố chính xác SHA256 của nhị phân/mô hình, RAM/swap, thông số nhiệt, so sánh Plain `B=1` vs Giải mã suy đoán không suy hao, và **mở rộng đa ngữ cảnh không lặp kèm cổng kiểm tra truy hồi sự kiện Needle-in-a-Haystack 3 trường**.

<p align="center">
  <img src="../../../reports/v2/i18n/vi/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Kiểm chuẩn Đa Ngữ Cảnh Minh Bạch Tarkh v2.0 trên Galaxy S24 Ultra và Raspberry Pi 5" />
</p>

<!-- HW_TABLE_START -->
### A. Bảng Tổng Hợp 4 Mô Hình Trên Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (Tự Động Không Cần Cờ)

Đo trên **Galaxy S24 Ultra làm mát quạt (`12 GB`, 2× Quạt chủ động, Cổng nhiệt nguội 4 cảm biến `batt 27.0–31.4 °C`)** với **không cần cờ opt-in**: tự động `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + tràn đĩa ẩn căn chỉnh `4 KiB` bản địa `f2fs`/`APFS`), **tương đương chính xác từng bit `0-ULP` (`0.000000e+00`)** đã kiểm chứng trên cả 4 mô hình `.tarkh`, và **Vault-7 Needle-in-a-Haystack `6,146` token (`67%` tràn ra đĩa)** truy hồi chính xác `AMBER-FALCON-9421` với **khuếch đại đọc giảm `95.6×`** (`1,559.23 → 16.30 MiB`):

| Mô Hình Chủ Lực (`0%` cắt tỉa, Gói 1-Chạm) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · RAM KV) | `256K` (`pp \| tg` · RAM KV) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` tràn) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — 35B MoE 256K đầu tiên trên ĐT 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` tràn) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, `K=8` chuẩn) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` tràn) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` tràn) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — trước đây bất khả thi trên 12 GB!) | — |

- **Đỉnh Tốc Độ Thực Tế Theo Miền Trên Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** JSON cấu trúc / **`22.7 t/s`** Mã nguồn; **`GSM8K-50 = 94.0%`** & **`26/26 (100% TC16 + Math10)`** với `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Tự động)**: **`Qwen4-35B-A3B`** duy trì **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** đạt **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** giữ vững **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), Mốc Cơ Sở Plain `B=1` & Phiên Đa Lượt Thực Tế

| Mô Hình Chủ Lực (`0%` cắt tỉa, đủ từ vựng chuẩn) | Thiết Bị | Giải mã / Prefill Plain `B=1` (t/s) | Suy đoán Không Suy Hao / Điểm Nổi Bật | Đa Ngữ Cảnh Kiểm Chứng + Needle `3/3` | Báo Cáo |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON thực tế / **`22.7`** Mã nguồn (`41.76` đỉnh giao thức) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Mã nguồn / **`10.58`** tóm tắt Desktop trực tiếp | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` phẳng, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Lượt 1 ứng dụng thực tế | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** ổn định (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(đỉnh `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` đỉnh JSON, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(đỉnh `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Mã nguồn (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
<!-- HW_TABLE_END -->

> **Kiểm chứng EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` (`Qwen4-35B-A3B`):** Đạt **`94.0%` trên `GSM8K-50`** và **`26/26 (100% TC16 + Math10)`** so với `25/26` thông thường — giảm `-27%` lượng đọc UFS trong khi duy trì **`pp 59.9 / tg 17.0 t/s` ở `128K`** và **`pp 49.9 / tg 11.2 t/s` ở `256K`** trên **Galaxy S24 Ultra**, cùng **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` thuần `B=1` / `7.96 t/s` JSON `128K`** trên **Raspberry Pi 5 (`16 GB`)**.

### Tái Lập Trên Thiết Bị Của Bạn (1 Lệnh)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Điện thoại Android qua USB-C (ví dụ Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Đo Kiểm Phần Cứng Cộng Đồng Tự Nguyện & Hồ Sơ Thiết Bị Tự Động

Chạy `./quanta_core --model <model.tarkh> --bench-report` (hoặc chạm **Chia sẻ benchmark của tôi (GitHub)** trong Tarkh Mobile / Desktop) để gửi báo cáo JSON ẩn danh (`tarkh-bench-report-v2` — thiết bị/SoC chính xác, cảm biến nhiệt, giới hạn xung nhịp CPU, mức pin, hồ sơ đệm KV/MFlashKV & thời gian đo; không chứa prompt, không chứa dữ liệu cá nhân) qua [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). Dữ liệu đo cộng đồng giúp tự động tinh chỉnh hồ sơ mặc định cho từng dòng máy Android cao cấp, iPhone, Pixel, Raspberry Pi 5 và Chromebook — giữ giao diện điều khiển tinh gọn (**`Eco / Balanced / Max`**) mà không rối rắm cờ CLI.

---

## 4. Giao Diện & Khởi Chạy Nhanh

### A. Tarkh Desktop v2.4.3 (Thuần Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Tệp nhị phân thuần Rust **`1.7 MiB`** không phụ thuộc ngoài, kết nối qua USB-C (Ghép đôi 1 chạm) tới điện thoại, qua LAN tới Raspberry Pi 5 (`8 GB` & `16 GB`), hoặc trực tiếp tới `quanta_core` cục bộ — kèm `~/TarkhWorkspace` cô lập, **Gói Mô Hình Trọn Bộ 1-Chạm** (bao gồm tải từ xa lên điện thoại qua USB-C), **hỗ trợ ngữ cảnh từ xa `256K`**, **tắt Desktop sạch sẽ** (không tiến trình con mồ côi), **Web Search & Deep Research Harness V2**, **Auto-Compact (`80%` + `/compact`)**, gửi benchmark & báo lỗi GitHub 1 chạm, bảng điều khiển chẩn đoán trực tiếp (biểu đồ decode, MHz từng nhân, RAM KV, Watt/°C), **Lazy Vision (`mmproj`, khởi động `0 ms`/`0 MiB`)**, và giao diện 16 ngôn ngữ + STT tùy chọn:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Hướng dẫn Desktop đầy đủ (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. Ứng Dụng Android, iPhone / iOS Beta & Raspberry Pi 5

- **Android (`quanta_app/`)**: Tải xuống **`Tarkh-v2.0-arm64.apk`** từ [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), mở **Mô hình → Chủ lực Tarkh v2**, rồi chạm **Tải Gói** để cài **Gói Mô Hình Trọn Bộ 1-Chạm** (tải nền tiếp tục được bằng `ForegroundService` — gói Qwen4 tự động gồm Bản chính + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** với `0 ms`/`0 MiB` nhàn rỗi). Xem [docs/APP-GUIDE.md](../../APP-GUIDE.md) và [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Beta)**: Biên dịch `QuantaCore.xcframework` bản địa qua `bin/build-ios-experimental.sh` — hỗ trợ đầy đủ engine `.tarkh` với Quanta Hot-Expert RAM Pool tự động (ngưỡng an toàn Jetsam chặt `os_proc_available_memory()`) và **`TARKH-MFlashKV-Edge v2`** tự động (tràn đĩa ẩn căn chỉnh `4 KiB` trên `APFS`). Xem [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: Trình cài đặt 1 lệnh `bash bin/install-raspberry-pi.sh` hoặc chạy cục bộ `quanta_core --serve` + `tarkh-desktop` (tự động bật `TARKH-MFlashKV-Edge v2` — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap trên Pi 5 16 GB). Xem [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md).

### C. Tarkh CLI — Sắp Công Bố (TBA)

Giao diện trò chuyện dòng lệnh tương tác (**Tarkh CLI**) được dời lại khỏi Tarkh v2.0 và sẽ trở lại trong phiên bản tương lai (**Sắp công bố / TBA**). Ở bản v2.0, hãy dùng **Tarkh Mobile**, **Tarkh Desktop**, hoặc máy chủ cục bộ tương thích OpenAI (`quanta_core --serve`). Xem [docs/ROADMAP.md](../../ROADMAP.md).

---

## Mục Lục Tài Liệu

| Tài Liệu | Mô Tả |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Báo Cáo Chất Lượng Đa Kiểm Chuẩn & Pareto Di Động** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Giao thức đánh giá chất lượng tất định mở (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | Định dạng `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool & kiến trúc KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Giao thức đầy đủ về chất lượng, phân kỳ KL, gọi công cụ 16 tác vụ & kiểm chuẩn tốc độ minh bạch |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Hướng dẫn Tarkh Desktop v2.4.3 (Linux, macOS, Windows & Raspberry Pi 5 8 GB / 16 GB) |
| [docs/APP-GUIDE.md](../../APP-GUIDE.md) | Hướng dẫn ứng dụng di động Android (16 ngôn ngữ, Deep Research V2, Auto-Compact, Vision 1-chạm, cấu hình) |
| [docs/USB-COMPUTE-SERVER.md](../../USB-COMPUTE-SERVER.md) | Biến điện thoại thành máy chủ AI ghép nối 1 chạm qua USB-C / LAN / Bluetooth |
| [docs/RASPBERRY-PI.md](../../RASPBERRY-PI.md) | Cài đặt bản địa Raspberry Pi 5 (8 GB & 16 GB), số liệu thực tế & tinh chỉnh Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | Hướng dẫn biên dịch `QuantaCore.xcframework` `.tarkh` bản địa cho iPhone / iOS & an toàn Jetsam |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Hướng dẫn tản nhiệt thụ động/chủ động thực tế trên bàn cho suy luận dài trên smartphone |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Đặc tả Giao thức Kiểm chuẩn Minh bạch Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Lộ trình Tarkh v2.x (`Tarkh CLI` TBA, tăng tốc v2.1 & biến thể gọn đạt chuẩn chất lượng, hồ sơ tự động) |

---

## Giấy Phép

Tarkh v2.0 sử dụng mô hình **Giấy phép Kép Mã Nguồn Mở + Thương Mại** minh bạch (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Engine, Di Động & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Cấp phép kép theo **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% miễn phí và mã nguồn mở cho cá nhân, nhà nghiên cứu và các dự án mã nguồn mở tương thích AGPL) **HOẶC** **[Giấy phép Thương mại & OEM Tarkh](../../../COMMERCIAL-LICENSE.md)** (dành cho ứng dụng mã nguồn đóng, nhúng lên iOS/Android App Store, cài đặt sẵn OEM/SoC hoặc tích hợp SDK thương mại).
- **Giao Thức Kiểm Chuẩn Minh Bạch, Tài Liệu & Đặc Tả `TARKH001` (`benchmarks/`, `docs/`)**: Cấp phép thoáng theo **[Apache-2.0](../../../benchmarks/LICENSE)** để bất kỳ ai cũng có thể tự do kiểm toán, tái lập và xây dựng công cụ tương thích.
- **Trọng Số Mô Hình (`RTorney/*` trên Hugging Face)**: Các trọng số lượng tử hóa phái sinh giữ nguyên giấy phép gốc từ nhà phát hành mô hình thượng nguồn (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Đóng Góp & Ghi Công**: Xem [CLA.md](../../../CLA.md) và [NOTICE](../../../NOTICE).

---

## Mới trong v2.2.1: Trình tài liệu, Trình duyệt tích hợp, Nhập giọng nói liên tục và Khóa 16 ngôn ngữ

- **Trình tài liệu (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: xem trước trực tiếp tài liệu, bảng Excel và slide 16:9 ngay trong ứng dụng trước khi xuất, đồng thời mở tệp đính kèm không cần rời Tarkh.
- **Nguồn bấm được và trình duyệt web trong ứng dụng**: trích dẫn `[1]`, liên kết Markdown và thanh nguồn từ Tìm kiếm Web / Deep Research mở ngay trong Tarkh và đóng dễ dàng bằng một chạm.
- **Nhập giọng nói liên tục dừng thủ công**: không tự ngắt khi ngừng nghỉ tự nhiên, chỉ dừng khi bạn nhấn lại nút micro.
- **Khóa ngôn ngữ phản hồi (16 ngôn ngữ)**: giữ câu trả lời đúng ngôn ngữ giao diện ngay cả khi nguồn web chủ yếu bằng tiếng Anh.
- **Bảo vệ nhiệt và xung nhịp laptop không cần root (Desktop)**: tự động nhận diện laptop để giữ máy mát và êm.
