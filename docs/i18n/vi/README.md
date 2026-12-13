<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Biểu tượng đơn sắc ứng dụng Tarkh" />
</p>

<h1 align="center">Tarkh — Engine AI Riêng Tư Trên Thiết Bị, Ứng Dụng Di Động, Máy Tính Để Bàn &amp; Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <b>Tiếng Việt</b> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.1 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.1`** là hệ sinh thái AI riêng tư hoàn chỉnh, chạy hoàn toàn độc lập dựa trên engine suy luận C++20 ARM64 không phụ thuộc thư viện ngoài (`quanta_core/`, `2.2 MiB`), ứng dụng Android đơn sắc phong cách Thụy Sĩ (`quanta_app/`, APK ARM64 tinh gọn `19.68 MB`), **giao diện web USB-C** nhúng không cần cài đặt, **ứng dụng desktop thuần Rust `tarkh-desktop` (file nhị phân tĩnh `700–747 KB`)**, cùng tăng tốc **thuần bản địa trên Raspberry Pi 5 (16 GB)** — với **bốn kiến trúc C++20 bản địa**, **kho mô hình di động (Mobile Model Gallery) được tuyển chọn vượt qua Unsloth Dynamic 2.0**, **khóa RAM UMA không tráo đổi qua Vulkan KGSL (`0.0 MiB` swap)**, **tính năng Continuity qua USB-C / Bluetooth**, **không gọi đám mây và không cần API key**:

1. **`Nanbeige4.3-3B` (MỚI: Engine Looped 44L bản địa + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): Mô hình không cắt tỉa `2.46 GiB` `Mobile-GSQ-Q4_0` + drafter block-8 DFlash2 đóng gói sẵn `469 MiB` (khởi động `0.01 s`, không suy hao `0-ULP`) đạt điểm **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), tốc độ **`19.9 tok/s`** trên Galaxy S24 Ultra và **`6.61 tok/s`** trên Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` 0% cắt tỉa + Vision bản địa + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): Chất lượng thực tế **`8.9 / 10`** trên **Galaxy S24 Ultra 12 GB** nguyên bản (khóa Vulkan KGSL `6.06 GiB` + MTP Dec-7 `SymQ2` `246 MiB` → **`10.91 tok/s`** Python / **`15.08 tok/s`** chỉnh sửa mã `2.21×`), **`15.20 tok/s` CLI / `14.41 tok/s` SSE trực tiếp bản địa trên Raspberry Pi 5 (16 GB)** (`+95%` so với `v4`, `0` swap), kèm công tắc **Qwen4 Vision** bản địa qua `quanta_core --mmproj` (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` 0% cắt tỉa)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): Khóa 100% `5.74 GiB` trong RAM Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**) đạt **`24.13 tok/s`** ngữ cảnh ngắn · **`15.69 tok/s` @ `16K`** (`3.23×`) · **`12.84 tok/s` @ `32K`** nhờ MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (KV Cache `Q4_0` `128K` thường trú trong RAM)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): Mô hình MoE dạng lặp nhỏ gọn `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` @ `128K`** với `0 MiB` tràn ra đĩa) + các gói LoRA Self-Speculative 1-pass tùy chọn (tỷ lệ chấp nhận chính xác `89.5%–92.6%`).
5. **Tarkh Mobile Agent Gallery (10+ mô hình dưới 5B đã huấn luyện)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): Các GGUF di động được chưng cất & huấn luyện QAT (`0.40–5.03 GB`) thuộc các dòng Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 và `Tarkh-Slides-0.8B` (tạo PPTX ngoại tuyến), vượt qua Unsloth Dynamic 2.0 chính thức **`+11.6` đến `+35.6` điểm TPAI** ở dung lượng bằng hoặc nhỏ hơn.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 Release Highlights" />
</p>

---

## Có Gì Mới Trong `v1.3.0`

- **Engine `Nanbeige4.3-3B` Looped 44L bản địa (`quanta_core/nanbeige.hpp`) + Tarkh Boost**: Kiến trúc Transformer lặp 22×2 đầy đủ (`44` tầng logic) với kernel `148× TileQ4_0_4r` NEON SDOT / `i8mm` + giải mã suy đoán DFlash2 block-8 đóng gói sẵn `DF2P` (khởi động `0.01 s`, không suy hao `0-ULP`) — đạt **`19.9 tok/s`** trên Galaxy S24 Ultra (`3.67×` so với `B=1`) và **`6.61 tok/s`** trên Raspberry Pi 5 (`3.46×`).
- **Hỗ trợ bản địa Raspberry Pi 5 (16 GB) & Engine Turbo `v6.3`**: `Qwen4-35B-A3B 256E-Unpruned` (cắt tỉa `0%`) đạt đỉnh **`15.20 tok/s`** trên CLI và **`14.41 tok/s`** qua HTTP SSE trực tiếp (`0.32 s` TTFT, tỷ lệ chấp nhận MTP `77.5%–87.5%`, `0` swap) trên CPU ARM Cortex-A76 tiêu chuẩn của Pi 5 (`2.4 GHz`) nhờ kernel DOTPROD xen kẽ theo khối, định tuyến Flat-6 MoE, `lm_head` lười 3 giai đoạn và đồng bộ KV toàn bộ prompt cho MTP phía server. Bao gồm trình cài đặt 1 lệnh [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) và file nhị phân tĩnh musl biên dịch sẵn cho `aarch64` (`684 KB`) & `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.1` thuần Rust (file nhị phân Linux tĩnh `700 KB`, không dùng crate ngoài)**: Không gian làm việc desktop 3 khung đơn sắc phong cách Thụy Sĩ & cổng OpenAI tích hợp **đo lường `⚡ KV Cache %` theo thời gian thực**, tắt Think mặc định, ghim ngữ cảnh `@file`, cô lập thư mục làm việc tạm thời sạch sẽ, và kết nối 1 lần bấm tới điện thoại (USB-C / Bluetooth), Raspberry Pi 5 hoặc `quanta_core` cục bộ.
- **Giao diện Web USB-C nhúng nâng cấp + Kho mô hình tích hợp**: Cắm điện thoại vào bất kỳ máy tính nào qua USB-C và mở `http://127.0.0.1:8080/` — không cần cài đặt, biểu ngữ bo tròn nổi đơn sắc phong cách Thụy Sĩ, chuyển đổi đầy đủ chế độ sáng/tối và **kho 11 mô hình** nhúng để xem/chuyển mô hình trực tiếp từ trình duyệt.
- **Tarkh Continuity 2 chế độ tinh gọn (`[ Host | Client ]`)**: Kết nối hai thiết bị Android (ví dụ Galaxy S24 Ultra → Galaxy Tab) qua **Bluetooth Classic SPP / BLE** — tiết kiệm pin, không hao pin phát hotspot Wi-Fi, hoạt động ngay cả ở chế độ Máy bay.
- **Qwen4-35B Vision bản địa (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: Tích hợp sẵn hỗ trợ ViT 27L `mmproj-Qwen4-35B-A3B-Q8_0.gguf` trực tiếp bên trong `quanta_core` (`2.93 s` mã hóa ảnh trên Pi 5) với nút bật/tắt Vision một chạm trong khung soạn thảo.
- **Khóa RAM UMA không tráo đổi qua Vulkan KGSL (`--vk-lock`)**: Khóa `4.5–6.06 GiB` vào bộ nhớ UMA `HOST_CACHED` của trình điều khiển GPU trên Android chưa root (`VmSwap = 0.0 MiB`, thông lượng tăng `+31.5%` đến `+53.4%`, TTFT nhanh hơn `2.8×–4.5×`).
- **Bảo toàn ngữ cảnh đa lượt & kết quả tìm kiếm web**: Giữ nguyên thông tin tìm kiếm web, điểm kiểm tra tiền tố KV và các lượt bị dừng xuyên suốt các câu hỏi tiếp nối mà không phải tìm kiếm lại thừa thãi.
- **Apple Silicon (macOS / iOS — *Bản dựng thử nghiệm · sẵn sàng kiểm thử*)**: C-ABI chạy nội tiến trình (`QuantaCore.xcframework`) đã được biên dịch và xác minh trên CI `macos-15` cho cả bốn engine (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). Xem [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Giao Diện Mới & Bản Ghi Thời Gian Thực `1.0×`

### 1. Raspberry Pi 5 (16 GB) bản địa — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` cắt tỉa) ở `15.20 tok/s` CLI / `14.41 tok/s` SSE trực tiếp

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB phát trực tiếp Qwen4-35B-A3B không cắt tỉa ở 14.41 tok/s (thời gian thực 1.0x, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE Trực Tiếp Thời Gian Thực 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> phát trực tiếp từ server ở tốc độ <code>14.41 tok/s</code> (<code>0.32 s</code> TTFT, <code>77.5%</code> chấp nhận MTP, đỉnh CLI <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Xem MP4 Telemetry 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Xem Trọn Bộ Video Ra Mắt v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Tăng tốc Qwen4-35B-A3B 0% Pruned từ quanta_core v4 lên v6.3 trên Raspberry Pi 5" />
</p>

### 2. Giao Diện Web USB-C Không Cần Cài Đặt & Kho Mô Hình Nhúng (Phục Vụ Trực Tiếp Từ Điện Thoại)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Giao diện Web USB-C Tarkh v1.3.1 Chế độ Sáng với các biểu ngữ bo tròn nổi" /></a><br/>
      <sub><b>Giao Diện Web USB-C (Chế Độ Sáng)</b> — Không gian làm việc trên trình duyệt không cần cài đặt qua USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Xem MP4 Trực Tiếp 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Kho Mô Hình Tích Hợp trong Giao Diện Web USB-C Tarkh v1.3.1" /><br/>
      <sub><b>Kho Mô Hình Web Tích Hợp</b> — Duyệt &amp; chuyển đổi các mô hình di động Tarkh trực tiếp từ trình duyệt PC (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Chế Độ Tối</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.1` Thuần Rust (File Nhị Phân Tĩnh `700 KB`, Đo Lường `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Chế độ Sáng với đo lường KV Cache" /></a><br/>
      <sub><b>Tarkh Desktop (Chế Độ Sáng)</b> — Không gian làm việc 3 khung + <code>⚡ KV Cache %</code> thời gian thực · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Xem MP4 Trực Tiếp 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Chế độ Tối Obsidian" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Thuần Rust std, <code>700 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Tài liệu Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. Giao Diện Ứng Dụng Android Tarkh Mới (APK ARM64 Tinh Gọn `19.68 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Trung tâm Mô hình Android Tarkh v1.3.1 và Kho nhận biết RAM" /><br/>
      <sub><b>Models Hub Nhận Biết RAM</b> — Tự động khớp thiết bị 6–24 GB với huy hiệu năng lực trực quan</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Chia sẻ sức mạnh tính toán qua USB-C và Bluetooth trên Tarkh v1.3.1" /><br/>
      <sub><b>Chia Sẻ Compute (USB-C &amp; BT)</b> — Kết nối 1 chạm tới OpenCode, Cline, Claude Code &amp; Web UI</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Giao diện trò chuyện Obsidian Dark trên Tarkh v1.3.1" /><br/>
      <sub><b>Không Gian Obsidian Dark</b> — Trò chuyện ngoại tuyến, bật/tắt Vision, xuất PDF/PPTX &amp; Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Đánh Giá Chất Lượng & Tốc Độ

Tích hợp sẵn trong `quanta_core/nanbeige.hpp` (`22×2 = 44` tầng lặp, `TileQ4_0_4r` + drafter `DF2P` DFlash2 block-8, cắt tỉa `0%`, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost so với bản gốc chính thức trên 5 bộ kiểm chuẩn" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Tốc độ Nanbeige4.3-3B Tarkh Boost trên Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Tốc độ Nanbeige4.3-3B Tarkh Boost trên Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh Mobile Agent Gallery so với Unsloth Dynamic 2.0 Chính Thức

Mỗi mô hình tác tử nhỏ gọn trong [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) đều được huấn luyện bằng quy trình chưng cất nhận biết lượng tử hóa (QAT distillation) & model-soup của Tarkh và đo kiểm đối đầu trực tiếp với các bản GGUF Unsloth Dynamic 2.0 chính thức (xem thêm [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Đường biên Pareto của Tarkh Mobile Agent Gallery so với Unsloth Dynamic 2.0 chính thức" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Điểm kiểm chuẩn đối đầu trực tiếp với Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="Kiểm chứng đa kiến trúc trên 10 họ mô hình" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Kiểm chuẩn mô hình PPTX doanh nghiệp ngoại tuyến Tarkh-Slides" />
</p>

---

## Danh Sách Mô Hình (Đồng Bộ 100% Với Hugging Face)

### 1. `Nanbeige4.3-3B` (Looped 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Mới trong `v1.3.0`)*

| Tệp phát hành (Trực tiếp trên HF) | Dung lượng | Cắt tỉa | Chất lượng 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` không suy hao** | Khởi động `0.01 s` · `acc 66–77%` | Khởi động `0.01 s` · xác minh `520 ms` |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B Hybrid MoE + Gated DeltaNet + PLE truyền luồng Flash (`0 MiB` RAM cho bảng n-gram 160 triệu dòng) + Dec-7 MTP bản địa / DFlash2 / Vision bản địa (`quanta_core/qwen4_vision.hpp`):

| Mô hình / Tệp đi kèm (Trực tiếp trên HF) | Đĩa / RAM hoạt động | Cắt tỉa | Chất lượng (`Thực tế` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(cắt tỉa 0%)* | **`10.91`** Python · **`15.08`** Edit (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE trực tiếp (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | Phù hợp ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, RAM `3.53 GiB`) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Điện thoại 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` trên RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% chính xác từng bit** | **`10.91`** Python · **`15.08`** Edit (`-218 MiB`) | MTP Drafter khuyên dùng cho di động |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% chính xác từng bit** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · nháp `23.6 ms`) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Vision bản địa / DF2 | Vision 1 chạm (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** mã hóa ViT 256×256 trên Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Mô hình / Tệp đi kèm (Trực tiếp trên HF) | Dung lượng / RAM hoạt động | Cắt tỉa / `K` | Blind KLD | S24 Ultra Ngắn / `16K` / `32K` (`0` swap) | Chất lượng thực tế | Thiết bị mục tiêu |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Flagship 12 GB — Vô địch Lập trình & `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Điện thoại 12 GB — Tốc độ thô tối đa** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | Bộ nạp trước expert 2 tầng | Không suy hao | Bộ nạp trước truyền luồng tùy chọn |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Mô hình / Tệp đi kèm (Trực tiếp trên HF) | Dung lượng | Cắt tỉa / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` tràn) | Thiết bị mục tiêu |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(trống `5.18 GiB`)* | **Điện thoại 6–12 GB (Tốc độ `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(trống `4.97 GiB`)* | **Điện thoại 8–12 GB (Chất lượng gọn nhẹ)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` trên RTX 3090 | *Chỉ 16 GB+* | **Điện thoại 16 GB+, Pi 5, GPU Desktop** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% không suy hao** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Khôi phục SWA KV chính xác từng bit | Tùy chọn `--self-spec-lora` |

---

### 5. Kho Tác Tử Di Động Dưới 5B Tuyển Chọn — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Mới trong `v1.3.0`)*

| Mô hình (1-chạm trong Tarkh Models Hub &amp; Kho Web USB-C) | Dung lượng | Điểm nổi bật so với Unsloth Dynamic 2.0 | Mức RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` so với Unsloth 0.6B — vượt cả Unsloth 2B!) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · tác tử lai nhỏ gọn | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` đến `+26.2` so với Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` so với Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Kiến Trúc Continuity & Compute (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Kiến trúc Continuity Tarkh v1.3.1 — Giao diện Web USB-C, ghép đôi máy tính bảng Bluetooth, Tarkh Desktop và Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Mở rộng ngữ cảnh dài MSA-2 và QSA của Tarkh v1.3.1 trên Samsung Galaxy S24 Ultra" />
</p>

- **Hướng Dẫn Sử Dụng Ứng Dụng Đầy Đủ**: [docs/APP-GUIDE.md](../../../docs/APP-GUIDE.md)
- **Compute Server (Giao diện Web USB-C, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](../../../docs/USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 `15.20 tok/s` + Nanbeige `6.61 tok/s` bản địa + Gateway)**: [docs/RASPBERRY-PI.md](../../../docs/RASPBERRY-PI.md)
- **Client Nặng Thuần Rust (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Bản dựng thử nghiệm · sẵn sàng kiểm thử*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Cài Đặt & Chạy Trong 60 Giây

1. **Ứng Dụng Android (APK ARM64 Tinh Gọn `19.68 MB`)**: Tải xuống `Tarkh-v1.3.1-arm64.apk` từ [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (tự động điều phối Dual-ISA `i8mm` + ARM64 phổ thông).
2. **Thêm Mô Hình (Kho Tải Hoặc Thư Mục Kéo Thả Zero-Copy)**: Duyệt **Tarkh → Models** để tải từ kho nhận biết RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), hoặc thả trực tiếp file `.gguf` vào `/Android/media/dev.quanta.quanta_app/models/` và chạm **Rescan**.
3. **Kết Nối PC, Máy Tính Bảng Hoặc Raspberry Pi 5**:
   - **Giao Diện Web USB-C (Không Cần Cài Đặt)**: Cắm điện thoại qua USB-C, chạy `adb forward tcp:8080 tcp:8080` và mở `http://127.0.0.1:8080/` trên bất kỳ trình duyệt máy tính nào.
   - **Tarkh Desktop (File nhị phân Linux tĩnh `700 KB`)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (Điện thoại ↔ Máy tính bảng / PC)**: Mở **Tarkh Continuity (`Host | Client`)** hoặc chạy `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)**: Chạy `./bin/install-raspberry-pi.sh` hoặc khởi chạy `quanta_core` trực tiếp (`15.20 tok/s` CLI / `14.41 tok/s` SSE trực tiếp Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Biên Dịch Từ Mã Nguồn & Các Cổng Kiểm Chứng

```bash
# 1. Biên dịch engine Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Chạy unit test C++20 trên máy chủ (35/35 kernel + Nanbeige looped 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Kiểm tra cú pháp C-ABI Apple Silicon, cầu nối Bluetooth TKBT & tự kiểm thử Tarkh Desktop thuần Rust
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Chạy phân tích tĩnh Flutter (0 lỗi), bộ kiểm thử (75/75 ĐẠT) và biên dịch APK ARM64 tinh gọn <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
