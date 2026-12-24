# Tarkh macOS 가이드 (Apple Silicon M1-M4 및 구형 Intel x86_64 Mac, 8 GB / 16 GB+)

**언어 (16개):** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | **한국어** | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **macOS 커뮤니티 베타 (`feat/macos-intel-universal` 브랜치, 프리릴리스 `v2.4.1-macos-beta.1`)**
> **Apple Silicon (M1-M4)**, **2013-2020 구형 Intel Mac (8 GB / 16 GB+)** 및 **2013년 이전 Intel Mac**에서 0% 가지치기 15B~35B Tarkh `.tarkh` MoE 모델을 100% 오프라인으로 실행합니다. Python 없음, Docker 없음, 클라우드 API 키 없음, 그리고 **Tarkh Desktop**과 **Tarkh.app** 모두에 **16개 UI 언어**가 기본 내장되어 있습니다.

- **macOS 베타 바이너리 다운로드:** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **벤치마크 및 피드백 공유:** [하드웨어 벤치마크 Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [버그 제보 / 피드백](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. 실제 macOS 인터페이스 스크린샷

macOS용 Tarkh는 Linux, Windows, Android, Raspberry Pi 5와 완전히 동일한 스위스 모노크롬 UI, 실시간 진단 콕핏, 원클릭 모델 갤러리, IDE 게이트웨이, LAN Wi-Fi 서버, 16개 언어 전환 기능을 제공합니다.

### 라이트 작업 공간 (Paper Light) & 실시간 진단 콕핏 (macOS)
![macOS용 Tarkh Desktop - 워크스페이스 및 진단 콕핏](../../assets/screenshots/macos-desktop-cockpit.png)

### 로컬 `quanta_core` 엔진, 안전 메모리 제한 및 Eco / Balanced / Max 프로필
![macOS용 Tarkh Desktop - 로컬 quanta_core 엔진](../../assets/screenshots/macos-desktop-engine.png)

### 원클릭 모델 갤러리 (Tarkh v2 챔피언)
![macOS용 Tarkh Desktop - 모델 갤러리](../../assets/screenshots/macos-desktop-gallery.png)

### IDE 게이트웨이 및 홈 Wi-Fi 서버 공유 (LAN)
![macOS용 Tarkh Desktop - IDE 게이트웨이 및 LAN 공유](../../assets/screenshots/macos-desktop-ide-lan.png)

### Obsidian 다크 모드 및 실시간 16개 언어 전환
![macOS용 Tarkh Desktop - 다크 모드](../../assets/screenshots/macos-desktop-dark.png)
![macOS용 Tarkh Desktop - 다국어 UI](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Mac 기종별 권장 바이너리

| Mac 세대 | CPU 아키텍처 및 ISA | 최소 macOS | 권장 바이너리 |
|---|---|---|---|
| **Apple Silicon (2020-2026: M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (또는 Universal) |
| **구형 Intel Mac (2013-2020: Haswell~Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (또는 Universal) |
| **2013년 이전 Intel Mac (2011-2012: Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, AVX2/FMA 없음) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Universal Mac 번들 (Intel 2013+ 및 Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Mac RAM 용량별 추천 모델 (8 GB / 16 GB / 24+ GB)

| Mac RAM | 일상용 최적 모델 | 대형 MoE 모델 | 비고 |
|---|---|---|---|
| **8 GB Mac** (Intel 또는 M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) 또는 **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, 자동 Hot-Expert 풀) | 컨텍스트 8K-32K 권장. |
| **16 GB Mac** (구형 Intel MacBook Pro / iMac / Mac mini 또는 Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% RAM 상주) 및 **`Inkling-2-Mini`** (`6.63 GiB`, 100% RAM 상주) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE, 자동 Hot-Expert 풀) | `F_NOCACHE` 우회 및 `vm_statistics64`로 스왑 스래싱 방지. |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | 3대 모델 모두 100% RAM 상주 | `BinKV-Q4`로 최대 `128K` / `256K` 컨텍스트 지원. |

---

## 4. 빠른 설치 (2가지 방법)

### 방법 A: 한 줄 설치 (`tarkh-desktop` + `quanta_core`, 권장)

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

실행:

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### 방법 B: 네이티브 Universal 앱 (`Tarkh.app`)

1. [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)에서 **`Tarkh-macOS-universal.app.zip`** 다운로드.
2. 압축 해제 후 **`Tarkh.app`**을 `/Applications/`로 이동.
3. 공증되지 않은 커뮤니티 베타이므로 최초 1회 터미널에서 Gatekeeper 격리 속성 제거:

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. 구형 16 GB Mac을 조용한 홈 Wi-Fi AI 서버로 활용

```bash
tarkh --lan --no-open
```

자동 Bearer 토큰 보안으로 가정 내 Wi-Fi의 스마트폰, 노트북, 코딩 에이전트(OpenCode, Claude Code, Cline, Roo)와 공유합니다.

---

## 6. macOS 소스 빌드

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# 2013년 이전 Intel Mac (SSE4.2, AVX2 없음, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. 테스트 피드백 참여

`quanta_core --doctor`를 실행한 뒤 Mac 모델, macOS 버전, 테스트한 바이너리 및 `pp` / `tg` (`tok/s`) 결과를 GitHub Issues에 공유해 주세요.

작성자: Ruben Torney ([rubentorney.com](https://rubentorney.com))
