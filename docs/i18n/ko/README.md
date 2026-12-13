<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh 모노크롬 앱 아이콘" />
</p>

<h1 align="center">Tarkh — 프라이빗 온디바이스 AI 추론 엔진, 모바일 앱, 데스크톱 및 Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <b>한국어</b> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh v1.3.1 Android APK 다운로드"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B 모바일 모델"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B 모바일 모델"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini 모바일 모델"/></a>
</p>

**Tarkh `v1.3.1`**은 무의존성 C++20 ARM64 추론 엔진(`quanta_core/`, `2.2 MiB`), 스위스 모노크롬 스타일의 Android 앱(`quanta_app/`, `19.68 MB` 슬림 ARM64 APK), 무설치 내장 **USB-C Web UI**, **순수 Rust 기반 `tarkh-desktop`(`700–747 KB` 정적 바이너리)**, 그리고 **네이티브 Raspberry Pi 5(16 GB)** 가속을 하나로 통합한 완전 독립형 프라이빗 AI 생태계입니다. **4가지 네이티브 C++20 아키텍처**, 공식 Unsloth Dynamic 2.0을 앞서는 엄선된 **모바일 모델 갤러리**, **Vulkan KGSL 스왑 불가 UMA RAM 고정(`0.0 MiB` 스왑)**, **USB-C / Bluetooth Continuity**를 제공하며, **클라우드 호출도 API 키도 전혀 필요하지 않습니다**:

1. **`Nanbeige4.3-3B` (신규 네이티브 44레이어 루프 엔진 + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF): 프루닝 없는 `2.46 GiB` `Mobile-GSQ-Q4_0` + `469 MiB` 프리팩 DFlash2 block-8 드래프터(`0.01 s` 부팅, `0-ULP` 무손실)로 **매크로 평균 `80.42%`**(**Tool-Call `100%`**, **MBPP+ `84.2%`**, **GSM8K `87.3%`**)를 달성하며, Galaxy S24 Ultra에서 **`19.9 tok/s`**, Raspberry Pi 5에서 **`6.61 tok/s`**의 속도를 발휘합니다.
2. **`Qwen4-35B-A3B` (0% 프루닝 `256E-Unpruned-v2` + 네이티브 Vision + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF): 순정 **12 GB Galaxy S24 Ultra**에서 라이브 품질 **`8.9 / 10`**(`6.06 GiB` Vulkan KGSL 고정 + `246 MiB` Dec-7 `SymQ2` MTP → Python **`10.91 tok/s`** / 코드 편집 **`15.08 tok/s`** `2.21×`)을 달성하고, **Raspberry Pi 5(16 GB)** 네이티브 환경에서는 **`15.20 tok/s` CLI / `14.41 tok/s` 실시간 SSE**(`v4` 대비 `+95%`, 스왑 `0`)를 기록하며, 네이티브 `quanta_core --mmproj` **Qwen4 Vision** 토글(`Fixes #6`)도 지원합니다.
3. **`MiniCPM5-15B-A2.5B` (0% 프루닝 `160E-Hybrid8L-1KChat-v13PV`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF): `5.74 GiB` 가중치를 Vulkan KGSL RAM에 100% 고정(KLD `-31.0%`, **`8.8 / 10`**)하여 MSA-2 + `K8V4`를 통해 단문 **`24.13 tok/s`** · **`16K` 구간 `15.69 tok/s`**(`3.23×`) · **`32K` 구간 `12.84 tok/s`**를 달성합니다.
4. **`Inkling-2-Mini` (`128K` RAM 상주 `Q4_0` KV)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile): 컴팩트한 `3.17–3.27 GiB` 루프 MoE 모델(`B=1` 기준 `28.5 tok/s`, **`128K`에서도 디스크 스필 `0 MiB`로 `19.3 tok/s`**)과 선택형 1-pass LoRA Self-Speculative 팩(`89.5%–92.6%` 정확 수락률)을 제공합니다.
5. **Tarkh 모바일 에이전트 갤러리 (학습된 5B 미만 모델 10종 이상)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF): Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 및 `Tarkh-Slides-0.8B`(오프라인 PPTX) 전반에 걸친 증류 및 QAT 학습 모바일 GGUF(`0.40–5.03 GB`)로, 동일하거나 더 작은 용량에서 공식 Unsloth Dynamic 2.0 대비 **`+11.6` ~ `+35.6` TPAI 점수**를 앞섭니다.

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 릴리스 주요 하이라이트" />
</p>

---

## `v1.3.0`의 새로운 기능

- **네이티브 `Nanbeige4.3-3B` 44레이어 루프 엔진(`quanta_core/nanbeige.hpp`) + Tarkh Boost**: `148× TileQ4_0_4r` NEON SDOT / `i8mm` 커널과 프리팩된 `DF2P` DFlash2 block-8 투기적 디코딩(`0.01 s` 부팅, `0-ULP` 무손실)을 탑재한 22×2 루프 Transformer(`44` 논리 레이어)를 네이티브 구현하여 Galaxy S24 Ultra에서 **`19.9 tok/s`**(`B=1` 대비 `3.67×`), Raspberry Pi 5에서 **`6.61 tok/s`**(`3.46×`)를 기록합니다.
- **네이티브 Raspberry Pi 5(16 GB) 지원 및 `v6.3` Turbo 엔진**: 순정 Pi 5 ARM Cortex-A76(`2.4 GHz`)에서 블록 인터리브 DOTPROD 커널, Flat-6 MoE 라우팅, 3단계 지연 `lm_head`, 전체 서버 MTP 프롬프트 KV 동기화를 통해 `Qwen4-35B-A3B 256E-Unpruned`(`0%` 프루닝)가 CLI 최고 **`15.20 tok/s`** 및 실시간 HTTP SSE **`14.41 tok/s`**(`0.32 s` TTFT, MTP 수락률 `77.5%–87.5%`, 스왑 `0`)를 달성합니다. 원커맨드 설치 스크립트 [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) 및 프리빌드 정적 musl `aarch64`(`684 KB`)·`armv7`(`659 KB`) 바이너리가 포함되어 있습니다.
- **순수 Rust `tarkh-desktop v1.3.1`(`700 KB` 정적 Linux 바이너리, 외부 크레이트 제로)**: **실시간 `⚡ KV Cache %` 텔레메트리**, Think OFF 기본값, `@file` 컨텍스트 고정, 깔끔한 임시 폴더 워크스페이스 격리를 갖춘 3분할 스위스 모노크롬 데스크톱 워크스페이스 및 OpenAI 게이트웨이로, 스마트폰(USB-C / Bluetooth), Raspberry Pi 5 또는 로컬 `quanta_core`에 원클릭으로 연결됩니다.
- **업그레이드된 내장 USB-C Web UI + 내장 모델 갤러리**: USB-C로 스마트폰을 PC에 연결하고 `http://127.0.0.1:8080/`을 열기만 하면 됩니다. 별도 설치 없이 둥근 플로팅 스위스 모노크롬 배너, 다크/라이트 전체 테마 전환, 브라우저에서 바로 모델을 확인·전환할 수 있는 **11개 모델 내장 갤러리**를 즉시 사용할 수 있습니다.
- **간소화된 2모드 Tarkh Continuity(`[ Host | Client ]`)**: 두 대의 Android 기기(예: Galaxy S24 Ultra → Galaxy Tab)를 **Bluetooth Classic SPP / BLE**로 연결합니다. 배터리 소모가 적고 Wi-Fi 핫스팟 전력 낭비가 없으며, 비행기 탑승 모드에서도 동작합니다.
- **`Qwen4-35B` 네이티브 Vision(`quanta_core/qwen4_vision.hpp`, `Fixes #6`)**: 27레이어 ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf`를 `quanta_core` 내부에 직접 내장했으며(Pi 5 이미지 인코딩 `2.93 s`), 입력창에서 원탭 Vision 눈 아이콘 토글을 제공합니다.
- **Vulkan KGSL 스왑 불가 UMA RAM 고정(`--vk-lock`)**: 루팅되지 않은 Android 기기에서도 GPU 드라이버의 `HOST_CACHED` UMA 메모리에 `4.5–6.06 GiB`를 고정합니다(`VmSwap = 0.0 MiB`, 처리량 `+31.5%` ~ `+53.4%` 향상, TTFT `2.8×–4.5×` 단축).
- **멀티턴 컨텍스트 및 웹 검색 기억 보존**: 후속 프롬프트에서도 불필요한 재검색 없이 웹 검색 사실, KV 프리픽스 체크포인트, 중단된 응답 턴을 그대로 유지합니다.
- **Apple Silicon(macOS / iOS — *실험적 빌드 · 테스트 준비 완료*)**: 인프로세스 C-ABI(`QuantaCore.xcframework`)가 `macos-15` CI에서 4개 엔진(`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`) 모두에 대해 컴파일 및 검증되었습니다. 자세한 내용은 [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)를 참조하세요.

---

## 새로운 인터페이스 및 `1.0×` 실시간 구동 캡처

### 1. 네이티브 Raspberry Pi 5(16 GB) — `Qwen4-35B-A3B`(`256E-Unpruned`, `0%` 프루닝) CLI `15.20 tok/s` / 실시간 SSE `14.41 tok/s`

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB에서 0% 프루닝 Qwen4-35B-A3B를 14.41 tok/s로 실시간 스트리밍하는 화면 (1.0x 등배속, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · 1.0× 실시간 라이브 SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> 서버 실시간 <code>14.41 tok/s</code> 스트리밍(TTFT <code>0.32 s</code>, MTP 수락률 <code>77.5%</code>, CLI 최고 <code>15.20 tok/s</code>, 스왑 <code>0</code>, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">1.0× 텔레메트리 MP4 보기</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">v1.3.0 전체 런칭 영상 보기</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Raspberry Pi 5에서 0% 프루닝 Qwen4-35B-A3B의 quanta_core v4 대비 v6.3 속도 향상" />
</p>

### 2. 무설치 USB-C Web UI 및 내장 모델 갤러리 (스마트폰에서 직접 서빙)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="둥근 플로팅 배너가 적용된 Tarkh v1.3.1 USB-C Web UI 라이트 모드" /></a><br/>
      <sub><b>USB-C Web UI (라이트 모드)</b> — USB-C로 제공되는 무설치 브라우저 워크스페이스 · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">1.0× 라이브 MP4 보기</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 내장 모델 갤러리" /><br/>
      <sub><b>내장 Web 모델 갤러리</b> — PC 브라우저에서 Tarkh 모바일 모델을 바로 탐색하고 전환 (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">다크 모드 보기</a>)</sub>
    </td>
  </tr>
</table>

### 3. 순수 Rust `tarkh-desktop v1.3.1` (`700 KB` 정적 바이너리, `⚡ KV Cache %` 텔레메트리)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="KV Cache 텔레메트리가 표시된 Tarkh Desktop v1.3.0 라이트 모드" /></a><br/>
      <sub><b>Tarkh Desktop (라이트 모드)</b> — 3분할 워크스페이스 + 실시간 <code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">1.0× 라이브 MP4 보기</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 다크 모드" /><br/>
      <sub><b>Tarkh Desktop (옵시디언 다크)</b> — 순수 Rust std, x86_64 <code>700 KB</code> / Pi 5 aarch64 <code>684 KB</code> (<a href="../../../tarkh_desktop/README.md">데스크톱 문서</a>)</sub>
    </td>
  </tr>
</table>

### 4. 신규 Tarkh Android 앱 UI (`19.68 MB` 슬림 ARM64 APK)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android 모델 허브 및 RAM 인식 갤러리" /><br/>
      <sub><b>RAM 인식 모델 허브</b> — 6–24 GB 기기에 자동 맞춤 필터링 및 실시간 기능 배지 표시</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="USB-C 및 Bluetooth를 통한 Tarkh v1.3.1 연산 공유" /><br/>
      <sub><b>연산 공유 (USB-C &amp; BT)</b> — 원탭 OpenCode, Cline, Claude Code 및 Web UI 연결</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 옵시디언 다크 채팅 UI" /><br/>
      <sub><b>옵시디언 다크 워크스페이스</b> — 오프라인 채팅, Vision 토글, PDF/PPTX 내보내기 및 Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — 품질 및 속도 벤치마크

`quanta_core/nanbeige.hpp`에 네이티브 내장(`22×2 = 44` 루프 레이어, `TileQ4_0_4r` + `DF2P` DFlash2 block-8 드래프터, 프루닝 `0%`, `2.46 GiB`):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="5개 벤치마크에서 Nanbeige4.3-3B Tarkh Boost와 공식 베이스 모델 비교" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Samsung Galaxy S24 Ultra에서 Nanbeige4.3-3B Tarkh Boost 속도 (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Raspberry Pi 5에서 Nanbeige4.3-3B Tarkh Boost 속도 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Tarkh 모바일 에이전트 갤러리 vs. 공식 Unsloth Dynamic 2.0

[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF)의 모든 경량 에이전트 모델은 Tarkh의 양자화 인식 증류 및 모델 수프(model-soup) 파이프라인으로 학습되었으며, 공식 Unsloth Dynamic 2.0 GGUF와 정면 비교 벤치마크되었습니다([`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4) 영상도 함께 확인해 보세요):

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh 모바일 에이전트 갤러리와 공식 Unsloth Dynamic 2.0 파레토 프론티어 비교" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Unsloth Dynamic 2.0 대비 일대일 벤치마크 점수 막대 그래프" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="10개 모델 패밀리 전반에 걸친 크로스 아키텍처 검증" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides 오프라인 엔터프라이즈 PPTX 모델 벤치마크" />
</p>

---

## 모델 라인업 (Hugging Face와 100% 일치)

### 1. `Nanbeige4.3-3B` (루프 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(`v1.3.0` 신규)*

| 아티팩트 (HF 배포 중) | 용량 | 프루닝 | 5종 벤치 품질 (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` 무손실** | `0.01 s` 부팅 · `acc 66–77%` | `0.01 s` 부팅 · `520 ms` 검증 |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B 하이브리드 MoE + Gated DeltaNet + Flash 스트리밍 PLE(1억 6천만 행 n-gram 테이블이 RAM `0 MiB` 점유) + 네이티브 Dec-7 MTP / DFlash2 / 네이티브 Vision(`quanta_core/qwen4_vision.hpp`):

| 모델 / 동반 파일 (HF 배포 중) | 디스크 / 활성 RAM | 프루닝 | 품질 (`Live` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%`** (`256E`) | **`8.9 / 10`** *(0% 프루닝)* | **`10.91`** Python · **`15.08`** 편집 (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** 라이브 SSE (`0` 스왑) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | 8–16 GB ARM64 지원 |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16 GB 스마트폰 / GPU / Apple Silicon | RTX 3090에서 `132.6–168.0 tok/s` |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% 비트 일치** | **`10.91`** Python · **`15.08`** 편집 (`-218 MiB`) | 권장 모바일 MTP 드래프터 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% 비트 일치** | `1.92×` CPU | Pi 5 **`15.20 tok/s`** (`87.5%` 수락 · `23.6 ms` 드래프트) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | 네이티브 Vision / DF2 | 원탭 Vision (`Fixes #6`) · `2.02×` DF2 | Pi 5 256×256 ViT 인코딩 **`2.93 s`** |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| 모델 / 동반 파일 (HF 배포 중) | 용량 / 활성 RAM | 프루닝 / `K` | 블라인드 KLD | S24 Ultra 단문 / `16K` / `32K` (`0` 스왑) | 라이브 품질 | 대상 기기 |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB 플래그십 — 코딩 & `32K` 챔피언** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12 GB 스마트폰 — 순수 최고 속도** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | 룩어헤드 | 2레이어 엑스퍼트 프리페처 | 무손실 | 선택형 스트리밍 프리페처 |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| 모델 / 동반 파일 (HF 배포 중) | 용량 | 프루닝 / `K` | 블라인드 KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` 스필) | 대상 기기 |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(여유 `5.18 GiB`)* | **6–12 GB 스마트폰 (`128K` 최고 속도)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(여유 `4.97 GiB`)* | **8–12 GB 스마트폰 (컴팩트 고품질)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | RTX 3090에서 `61.7 tok/s` | *16 GB+ 전용* | **16 GB+ 스마트폰, Pi 5, 데스크톱 GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% 무손실** (`@tarat_211`) | CPU **`89.5%–92.6%`** 수락 · S24U **`83.5%`** | 비트 정밀 SWA KV 롤백 | 선택형 `--self-spec-lora` |

---

### 5. 엄선된 5B 미만 모바일 에이전트 갤러리 — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(`v1.3.0` 신규)*

| 모델 (Tarkh 모델 허브 및 USB-C Web 갤러리 내 원탭 설치) | 용량 | Unsloth Dynamic 2.0 대비 주요 점수 | RAM 등급 |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (Unsloth 0.6B 대비 `+35.6` — Unsloth 2B까지 능가!) · S24U `62 tok/s` | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · S24U `47.9 tok/s` | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · S24U `37 tok/s` | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · S24U `22 tok/s` | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · 컴팩트 하이브리드 에이전트 | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (Unsloth 대비 `+11.6` ~ `+26.2`) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (Unsloth 대비 `+13.4`) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · HumanEval `90%` (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Continuity 및 연산 아키텍처 (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity 아키텍처 — USB-C Web UI, Bluetooth 태블릿 페어링, Tarkh Desktop 및 Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Samsung Galaxy S24 Ultra에서 Tarkh v1.3.1 MSA-2 및 QSA 장문 컨텍스트 확장성" />
</p>

- **전체 앱 사용자 가이드**: [docs/APP-GUIDE.md](./APP-GUIDE.md)
- **컴퓨트 서버 (USB-C Web UI, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)**: [docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (네이티브 `15.20 tok/s` Qwen4 + `6.61 tok/s` Nanbeige + 게이트웨이)**: [docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **순수 Rust 헤비 클라이언트 (`tarkh-desktop`)**: [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *실험적 빌드 · 테스트 준비 완료*)**: [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## 60초 만에 설치 및 실행하기

1. **Android 앱 (`19.68 MB` 슬림 ARM64 APK)**: [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest)에서 `Tarkh-v1.3.1-arm64.apk`를 다운로드합니다(Dual-ISA `i8mm` + 포터블 ARM64 자동 디스패치).
2. **모델 추가 (갤러리 또는 제로 카피 드롭 폴더)**: **Tarkh → Models**에서 RAM 인식 갤러리(`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`)를 통해 다운로드하거나, `.gguf` 파일을 `/Android/media/dev.quanta.quanta_app/models/`에 바로 복사한 뒤 **Rescan(다시 스캔)**을 탭합니다.
3. **PC, 태블릿 또는 Raspberry Pi 5 연결**:
   - **USB-C Web UI (무설치)**: USB-C로 스마트폰을 연결하고 `adb forward tcp:8080 tcp:8080`을 실행한 다음, 데스크톱 브라우저에서 `http://127.0.0.1:8080/`을 엽니다.
   - **Tarkh Desktop (`700 KB` 정적 Linux 바이너리)**: `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity (스마트폰 ↔ 태블릿 / PC)**: **Tarkh Continuity (`Host | Client`)**를 열거나 `python3 bin/tarkh-bridge.py --bt auto --port 8080`을 실행합니다.
   - **Raspberry Pi 5 (16 GB)**: `./bin/install-raspberry-pi.sh`를 실행하거나 `quanta_core`를 네이티브로 구동합니다(Qwen4-35B `15.20 tok/s` CLI / `14.41 tok/s` 라이브 SSE, Nanbeige4.3-3B `6.61 tok/s`).

---

## 소스에서 빌드 및 검증 게이트

```bash
# 1. Dual-ISA ARM64 Android 엔진 빌드 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. 호스트 C++20 유닛 테스트 실행 (35/35 커널 + Nanbeige 루프 44L + BPE + Qwen4 Vision + Inkling 셀프 스펙)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Apple Silicon C-ABI 문법, Bluetooth TKBT 브리지 및 순수 Rust Tarkh Desktop 자가 테스트 검증
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Flutter 정적 분석 (이슈 0건), 테스트 스위트 (75/75 PASS) 및 <20 MB 슬림 ARM64 APK 빌드 실행
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
