<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Tarkh 모노크롬 앱 아이콘" />
</p>

<h1 align="center">Tarkh v2.4.3: 네이티브 온디바이스 AI 엔진, 모바일, 데스크톱 &amp; Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <strong>한국어</strong> ·
  <a href="../es/README.md">Español</a> ·
  <a href="../pt/README.md">Português</a> ·
  <a href="../ru/README.md">Русский</a> ·
  <a href="../de/README.md">Deutsch</a> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh v2.0 Android APK 다운로드"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS 베타"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-%EC%B6%94%ED%9B%84%20%EA%B3%B5%EA%B0%9C%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — 추후 공개 (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Transparent%20Protocol%20v2.0-2D6A4F?style=for-the-badge" alt="투명 벤치마크 프로토콜 v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ 다운로드"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"주머니 속 스마트폰과 책상 위 컴퓨터에 프론티어급 로컬 지능을 — 외장 GPU도, 클라우드도, DGX B200도 필요 없습니다."***

**Tarkh v2.0**은 외부 의존성이 전혀 없는 오픈소스 C++20 로컬 AI 추론 엔진(`quanta_core`)과 하드웨어 사전 패킹 단일 가중치 포맷 **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** 기반 멀티 디바이스 생태계입니다. **전문가 프루닝 `0%`, 전체 어휘 정밀 로짓**을 유지하는 **35B MoE, 26.1B 루프 추론, 15B MoE, 4.17B 밀집 모델**을 **Android**, **iPhone (iOS 베타)**, **Raspberry Pi 5 (`8 GB` & `16 GB`)**, **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**에서 100% 오프라인으로 네이티브 실행합니다. *(대화형 **Tarkh CLI**는 향후 릴리스에서 **추후 공개 예정(TBA)**입니다.)*

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 통합 로컬 추론 생태계 (Tarkh CLI — 추후 공개 예정)" /><br/>
  <sub><i>참고: 생태계 개요에 표시된 대화형 <b>Tarkh CLI</b>는 <b>추후 공개 예정(TBA)</b>이며 v2.0 초기 릴리스 이후 업데이트로 제공됩니다.</i></sub>
</p>

---

## Tarkh v2.4.3 새로운 기능 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2, Markdown 수정)

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` 자동 기본 적용**: Galaxy S24 Ultra 및 Raspberry Pi 5에서 **SHA-256 100% 비트 일치 (`3/3` Needle)** 를 유지하며 KV RAM을 **`-28.1%`~`-28.3%`** 절감 (`50.6 MiB` Qwen4 / `71.8 MiB` MiniCPM5).
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** **`256K` `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`CoPrune-12`: `86.49`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (Exact 3-pass 기본).
- **Raspberry Pi 5 (`16 GB`, Stock OS & [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: TarkhOS v0.2에서 **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON (`256K`, v0.1 대비 `+32.3%`, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Markdown UI 및 16개 언어 스크린샷**: 번호 목록 (`1, 2, 3, 4`) 및 아랍어 RTL 코드 블록 수정, 16개 언어 스크린샷 전면 갱신.

---

## Tarkh v2.0의 주요 신기능

- **단일 독립 네이티브 포맷 `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: 하드웨어 사전 패킹 벡터 양자화 가중치(`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), `INT8` 임베딩, `BF16/FP32` 정밀 정규화 및 라우터, 토크나이저, 모델 설정을 단일 파일에 통합했습니다. 네이티브 `NEON / SDOT / i8mm` (ARM64), **Adreno 750 Vulkan 1.1 DP4A 하이브리드 프리필**(RAM 인식 자동 CPU/GPU 전환), `AVX2` (x86-64) 커널 모두 `0-ULP` 동등성 검증을 통과했습니다. 4개 챔피언 모두 **전문가 프루닝 `0%`** 및 **100% 전체 어휘 정밀 로짓**을 제공합니다. 자세한 내용은 [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)를 참고하세요.
- **자동 `TARKH-MFlashKV-Edge v2` (`Block-16 BinKV-Q4` + `4 KiB` 정렬 네이티브 `f2fs` / `APFS` 비연결 스필) — `256K`까지 설정 불필요**: 4개 챔피언과 Android, iOS, Raspberry Pi 5, Tarkh Desktop 전체에서 **100% 자동 활성화**됩니다. 신규 `MFlashKV`, `.kvcache` 저장/복원 상호운용, 절단/부분 복원 및 `128K` 전반에서 **`0-ULP` (`0.000000e+00`) 비트 정밀 동등성**을 입증했으며, **Vault-7 `6,146`토큰 Needle-in-a-Haystack**(`67%` 디스크 스필)에서 **`95.6×` 낮은 읽기 증폭**(`1,559.23 → 16.30 MiB`)으로 `AMBER-FALCON-9421`을 정확히 재현했습니다. `128K–256K` KV RAM을 **`-84.1%`~`-90.3%`** 절감하여 **12 GB 스마트폰 최초의 `256K` 35B MoE**(`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs `2,260 MiB`, **`-2.0 GiB` RAM**), **Galaxy S24 Ultra** `128K` `Qwen4-35B` **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`), **Raspberry Pi 5 16 GB** **`7.96 t/s` JSON** (`70.6 MiB`, 스왑 `0`), `128K` `Nanbeige4.3-3B` **`-8.84 GiB` RAM**(`978.1 vs 10,032 MiB`)을 구현합니다. **Lazy Geometric KV**, 영구 `.kvcache`(`159 ms` S24 Ultra, `34.9 ms` Pi 5), **자동 압축(`80%` + `/compact`)**과 결합됩니다.
- **자동 Quanta Hot-Expert RAM Pool & Qwen4 v2.0 런타임 부스트 (옵션 불필요, 품질 손실 0%)**: 메모리 제약 기기(`8–12 GB` Android/iPhone, `8 GB` Raspberry Pi 5)에서 `quanta_core`가 핫 MoE 전문가를 익명 RAM(`RssAnon`)에 자동 고정하고, 콜드 전문가는 페이지 캐시 오염 없는 `::pread()` 경로(Linux/Android `POSIX_FADV_DONTNEED`, iOS `F_NOCACHE` + `os_proc_available_memory()` 엄격한 Jetsam 안전 하한)로 스트리밍합니다. **20/80 work-stealing `ThreadPool`**, **병렬 `QD=6` `::pread()` 네이티브 `.tarkh` PLE RAM 캐시**, **EMNLP 2026 *"Watch Your Norms"* (Eq. 4) `token_alpha` 라우터 스케일링**(`GSM8K-50 = 94.0%`, `K=6`에서 `26/26` `100%` `TC16 + Math10`)과 결합되며, `>=16 GB` 기기에서는 오버헤드 없이 100% 전체 RAM 상주로 동작합니다. **CLI 플래그가 필요 없습니다.**
- **원클릭 턴키 갤러리 번들 + Lazy Vision (부팅 `0 ms` / `0 MiB`)**: **Tarkh Mobile** 또는 **Tarkh Desktop / USB-C 원격 브리지**에서 원탭으로 완전한 번들을 설치합니다. **`Qwen4-35B-A3B` 원클릭 턴키 번들**은 본체(`8.79 GiB`) + `pread` PLE(`5.07 GiB`) + `DFLASH-2` ML-24K(`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`, 27계층 ViT)**를 포함하며 첫 이미지를 첨부하기 전까지 **부팅 지연 `0 ms`, 유휴 RAM `0 MiB`**를 유지합니다. 모든 4종 번들은 무손실 드래프터(`DFLASH-2` / `EAGLE-3`) 및 자동 **무손실 Prompt-Lookup**(`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` 비트 동일)을 기본 제공합니다.
- **웹 검색 & Deep Research Harness V2 (API 키 불필요, SSRF 강화)**: **개체 보존 쿼리 정제**, **엄격한 주제 기반 개발자/연구 소스 게이팅**(GitHub, Hacker News, arXiv는 관련 질의에만 호출), **질의 중심 Readability 전체 페이지 발췌 재순위화**, Android 및 Tarkh Desktop **네이티브 Deep Research 완료 알림**을 지원하는 연합 다중 검색(빠른 검색 `8`개 소스 / Deep Research `12–16`개 소스)을 제공합니다.
- **Tarkh Desktop (`1.7 MiB` 순수 Rust) & 모바일 전면 개편 (16개 언어)**: **Linux, macOS, Windows, Raspberry Pi 5 (`8 GB` & `16 GB`)**용 무의존 순수 Rust 클라이언트, **원탭 USB-C 페어링**, **깔끔한 Desktop 종료**(고아 프로세스 0), **`256K` 원격 컨텍스트**, 실시간 진단 콕핏, Android **`ForegroundService`** 이어받기 다운로더, 네이티브 iOS `QuantaCore.xcframework` 베타, 간편한 **`에코 / 균형 / 최대`** 전력 프로필 및 **선택 참여형 커뮤니티 하드웨어 벤치마크(`hardware-bench.yml`)**를 지원합니다. *(대화형 **Tarkh CLI** — **추후 공개 예정(TBA)**.)*

---

## 라이브 스크린샷 갤러리 (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ko-live.png" width="100%" alt="Tarkh v2.0 Android 라이브 워크스페이스 (한국어)" /><br/>
      <sub><b>모바일 라이브 (한국어)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android 라이브 워크스페이스 (简体中文)" /><br/>
      <sub><b>모바일 라이브 (简体中文)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.0 Android 라이브 워크스페이스 (日本語)" /><br/>
      <sub><b>모바일 라이브 (日本語)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-ko-live.png" width="92%" alt="Tarkh Desktop v2.4.3 라이브 워크스페이스 및 진단 콕핏 (한국어)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (순수 Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: 추후 공개 예정 (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. 동결된 Tarkh v2.0 챔피언 모델 4종

4개 챔피언 모두 **전문가 프루닝 `0%`**, **100% 전체 어휘 정밀 로짓**(손실형 어휘 절삭 없음), 통합 **`TARKH001` (`TVQ + PV-Tuning`)** 가중치를 사용합니다:

| 플래그십 모델 | 아키텍처 | 원클릭 턴키 번들 | 유효 bpw | 동반 드래프터 | BF16 대비 6-도메인 충실도 | **라이브 도구 호출 (16종)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 프루닝 0%) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(`UD-IQ2_XXS` 21.79 GiB와 동등)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (정밀 `K=8`) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(`UD-IQ2_XXS` 7.90 GiB 12/16 상회)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 프루닝 0%) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(`IQ2_M` 5.41 GiB와 동등; `92.3%` JSON, `100%` 기권)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L 밀집 | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(`BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Tarkh v2.0이 손실형 1비트 `S` 변형 대신 풀-TVQ `8.79 GiB` `Qwen4-35B-A3B`를 제공하는 이유:** 내부 품질 감사에서 콜드 전문가를 1비트로 압축한 `Qwen4-S`(`7.52 GiB`) 실험은 `GSM8K`가 `73.0%`에서 `10.0%`로 급락하여 v2.0에서 즉시 제외되었습니다. 품질 타협 없이 Tarkh v2.0은 12 GB 스마트폰과 8–16 GB Pi 5에 자동 **Quanta Hot-Expert RAM Pool**(품질 손실 `0%`)과 결합된 단일 **`8.79 GiB` `TVQ2 + PV-Tuning`** Qwen4 빌드를 제공하며, 8 GB 스마트폰에는 **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**를 권장합니다. 코드/수학 전문가를 보호하는 품질 게이트 통과형 경량 `S` 변형(`>=1.5 bpw` `TVQ1.5`)은 v2.1 목표입니다. 자세한 내용은 [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)를 참고하세요.

### 역할별 혼합 정밀도 양자화 구조

텐서 역할마다 민감도가 다르므로 Tarkh v2.0은 각 역할에 정밀도를 명시적으로 배분하며, 모든 수치는 `TARKH001` 파일 헤더에서 직접 공개됩니다:

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 역할별 혼합 정밀도 양자화 구조" />
</p>

---

## 2. 신뢰 기준 대비 다중 벤치마크 품질, 파레토 프론티어 & 도구 호출

> **평가 철학:** 목표는 Unsloth, Bartowski 또는 llama.cpp를 "이기는" 것이 아닙니다. 완전 정밀 **BF16 / Q8_0** 체크포인트와 검증된 커뮤니티 GGUF(**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, 공식 **`Q4_K_M` / `Q3_K_M`**)를 동일한 고정 결정론 팩(`seed=42`, `sha256=e5a5ec12...`)의 **신뢰 품질 기준**으로 삼아, 스마트폰과 Raspberry Pi RAM 한계 내에서 Tarkh v2.0이 얼마나 충실도를 보존하는지 투명하게 공개합니다. 전체 논문 및 `± SE` 표: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · 오픈 재현 하네스: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 모바일 파레토 프론티어: 활성 메모리 대비 4종 벤치마크 품질" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 BF16 및 커뮤니티 GGUF 대비 다중 벤치마크 품질" />
</p>

### 종합 품질 요약 (`고정 팩 seed=42`, `temp=0.0`, 전체 어휘 정밀)

Tarkh v2.0의 생성형 과제(`GSM8K`, `HumanEval`, `16종 도구 호출`)는 동결된 `.tarkh` 파일을 읽는 실제 C++20 **`quanta_core`** 런타임에서 직접 실행되었습니다:

| 모델군 | 변형 | 활성 크기 | MMLU (`1,140`) | 4-Bench 평균 | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16종 도구 호출** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(상한)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(기준)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(소형 기준)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(BF16의 96.7%)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(상한)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(기준)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(소형 기준)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(BF16의 92.8%)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | 공식 `BF16` *(상한)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | 공식 `Q4_K_M` *(기준)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(소형 기준)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(BF16의 92.5%)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | 공식 `BF16` *(상한)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 공식 `Q4_K_M` *(기준)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 커뮤니티 `Q3_K_M` *(소형 기준)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(BF16의 86.0%)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *전체 `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, `± SE` 신뢰구간, 선택지 일치율 및 방법론 주석(`†` imatrix WikiText-2, `‡` 청크별 BOS 정렬)은 [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)와 [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md)에 공개되어 있습니다.*

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 라이브 다국어 도구 호출 및 기준 대비 크기" />
</p>

### 분포 충실도 (`BF16` / `Q8_0` 기준 대비 `KL Divergence`)

선별 편향 없이 가중치 압축 충실도를 투명하게 측정하기 위해 보류 테스트셋의 **KL 발산(`KL(P_ref || P_quant)`)**과 **Top-1 일치율**을 커뮤니티 GGUF 기준(`llama-perplexity --kl-divergence`, `wikitext-2-raw-v1` test)과 나란히 보고합니다:

| 모델군 | 변형 | 크기 | 기준 베이스 | KL 발산 (`↓` 낮을수록 근접) | Top-1 일치율 | 16종 도구 호출 |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(기준)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(소형 기준)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(기준)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(소형 기준)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | 공식 `Q4_K_M` *(기준)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(소형 기준)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | 공식 `Q4_K_M` *(기준)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 커뮤니티 `Q3_K_M` *(소형 기준)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *참고: `6-dom` KL은 6개 보류 도메인(산문, 코드, 수학, JSON, 도구, 다국어)에서 런타임 `INT8` 활성화 시뮬레이션(`a8=True`)으로 전체 `BF16` 대비 측정되었습니다. `WT2` KL은 `wikitext-2-raw-v1` test(`512`토큰 청크, 후반부 채점)에서 측정되었습니다. `*` Qwen4-35B 상주 가중치는 `8.79 GiB` + `5.07 GiB` 제로 리드어헤드 `::pread()` PLE 테이블입니다.*

---

## 3. 재현 가능한 하드웨어 벤치마크 (`투명 프로토콜 v2.0` & 실제 라이브 세션)

아래 모든 벤치마크는 프리필(`pp`)과 디코드(`tg`)를 엄격히 분리하고, 거부된 드래프트 토큰은 절대 합산하지 않으며, 바이너리/모델 SHA256, RAM/스왑, 온도 측정값, 기본 `B=1` 대 무손실 추측 디코딩, 그리고 **3개 필드 Needle-in-a-Haystack 사실 회상 검증이 포함된 비반복 멀티 컨텍스트 확장성**을 투명하게 공개합니다.

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Galaxy S24 Ultra 및 Raspberry Pi 5 투명 멀티 컨텍스트 벤치마크" />
</p>

### A. Galaxy S24 Ultra (`12 GB`) 4개 모델 통합 확장성 — `TARKH-MFlashKV-Edge v2` (자동·무설정)

**팬 쿨링 Galaxy S24 Ultra (`12 GB`, 능동 팬 2×, 4센서 콜드 게이트 `배터리 27.0–31.4 °C`)**에서 **옵션 플래그 없이** 측정: 자동 `TARKH-MFlashKV-Edge v2`(`Block-16 BinKV-Q4` + `4 KiB` 정렬 네이티브 `f2fs`/`APFS` 비연결 스필), 4개 `.tarkh` 모델 전체 **`0-ULP` (`0.000000e+00`) 비트 정밀 동등성** 입증, **Vault-7 `6,146`토큰 Needle-in-a-Haystack (`67%` 스필)**에서 **`95.6×` 낮은 읽기 증폭**(`1,559.23 → 16.30 MiB`)으로 `AMBER-FALCON-9421` 정확 재현:

| 챔피언 (`0%` 프루닝, 원클릭 번들) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · KV RAM) | `256K` (`pp \| tg` · KV RAM) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, 스필 `0`) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — 12 GB 폰 최초 256K 35B MoE!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, 스필 `0`) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, 정밀 `K=8`) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, 스필 `0`) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, 스필 `0`) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — 기존 12 GB 폰 구동 불가 영역!) | — |

- **Galaxy S24 Ultra 라이브 도메인 피크 (`Qwen4-35B`)**: 구조화 JSON **`28.4 t/s`** / 코드 **`22.7 t/s`** · `K=6 + EMNLP 2026 Eq. 4`로 **`GSM8K-50 = 94.0%`** 및 **`26/26 (100% TC16 + Math10)`** 검증.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` 자동)**: **`Qwen4-35B-A3B`**는 **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`**(`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, 스왑 `0`) 유지 · **`MiniCPM5-15B`**는 **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`**(`pp 32.9 → 19.8 → 14.0`) 달성 · **`Inkling-2-Mini`**는 **`5.2 → 3.8 t/s @ 128K`**(`pp 21.1 → 15.5`, `384.6 MiB` KV) 유지!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), 기본 `B=1` 기준 및 라이브 멀티턴 세션

| 챔피언 (`0%` 프루닝, 전체 어휘) | 기기 | 기본 `B=1` Decode / Prefill (t/s) | 무손실 추측 / 라이브 하이라이트 | 검증된 멀티 컨텍스트 + Needle `3/3` | 보고서 |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** 라이브 JSON / **`22.7`** 코드 (`41.76` 프로토콜 피크) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** 코드 / **`10.58`** 라이브 Desktop 요약 | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` 평탄, 스왑 `0`) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Turn 1 라이브 앱 | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** 지속 (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(peak `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` JSON 피크, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(peak `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** 코드 (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Needle) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) `K=6` 검증 (`Qwen4-35B-A3B`):** **`GSM8K-50 = 94.0%`** 및 **`26/26 (100% TC16 + Math10)`**(기본 `25/26` 대비) 검증을 통과하며 UFS 읽기를 `-27%` 절감했습니다. **Galaxy S24 Ultra**에서 `128K` **`pp 59.9 / tg 17.0 t/s`**, `256K` **`pp 49.9 / tg 11.2 t/s`**, **Raspberry Pi 5 (`16 GB`)**에서 Q1 `pp` **`24.00 t/s` (`+48%`)** / 순수 `B=1` **`7.19 t/s`** / `128K` JSON **`7.96 t/s`**를 유지합니다.

### 직접 기기에서 재현하기 (명령 1줄)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# USB-C 연결 Android 스마트폰 (예: Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### 선택 참여형 커뮤니티 하드웨어 벤치마크 & 자동 기기 프로필

`./quanta_core --model <model.tarkh> --bench-report`를 실행하거나 Tarkh 모바일/데스크톱에서 **내 벤치마크 공유 (GitHub)**를 눌러 익명화된 JSON 보고서(`tarkh-bench-report-v2` — 기기/SoC, 온도 센서, CPU 클럭 상한, 배터리, KV/MFlashKV 프로필 및 타이밍; 프롬프트·개인정보 없음)를 [GitHub 벤치마크 보고서 이슈](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)로 제출할 수 있습니다. 커뮤니티 데이터는 Android 플래그십, iPhone, Pixel, Raspberry Pi 5, Chromebook별 자동 기본 튜닝 프로필 개선에 활용됩니다.

---

## 4. 인터페이스 & 빠른 시작

### A. Tarkh Desktop v2.4.3 (순수 Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

USB-C(원탭 페어링)로 스마트폰에, LAN으로 Raspberry Pi 5(`8 GB` & `16 GB`)에, 또는 로컬 `quanta_core`에 직접 연결되는 무의존 **`1.7 MiB`** 순수 Rust 바이너리입니다. 격리된 `~/TarkhWorkspace`, **원클릭 턴키 갤러리 번들**(USB-C 스마트폰 원격 다운로드 포함), **`256K` 원격 컨텍스트**, **깔끔한 Desktop 종료**(고아 프로세스 0), **웹 검색 & Deep Research Harness V2**, **자동 압축(`80%` + `/compact`)**, 실시간 진단 콕핏, **Lazy Vision (`mmproj`, 부팅 `0 ms`/`0 MiB`)**, 16개 언어 UI 및 선택형 STT를 제공합니다:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

전체 Desktop 가이드 (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. Android 앱, iPhone / iOS 베타 & Raspberry Pi 5

- **Android (`quanta_app/`)**: [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest)에서 **`Tarkh-v2.0-arm64.apk`**를 다운로드하고 **모델 → Tarkh v2 챔피언**에서 **번들 다운로드**를 누르세요(`ForegroundService` 이어받기 지원 — Qwen4 턴키 번들은 본체 + PLE + `DFLASH-2` + **Lazy Vision `mmproj`**를 자동 포함). 상세 안내: [모바일 앱 가이드 (KO)](./APP-GUIDE.md) · [USB-C 컴퓨트 서버 가이드 (KO)](./USB-COMPUTE-SERVER.md).
- **iPhone / iOS (베타)**: `bin/build-ios-experimental.sh`로 `QuantaCore.xcframework`를 네이티브 빌드하세요. 자동 Quanta Hot-Expert RAM Pool(`os_proc_available_memory()` 엄격한 Jetsam 가드) 및 자동 **`TARKH-MFlashKV-Edge v2`**(`APFS` `4 KiB` 정렬 비연결 스필)를 지원합니다. [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) 참고.
- **Raspberry Pi 5 (`8 GB` & `16 GB`)**: 1줄 설치 `bash bin/install-raspberry-pi.sh` 또는 로컬 `quanta_core --serve` + `tarkh-desktop`(자동 `TARKH-MFlashKV-Edge v2` 포함 — Pi 5 16 GB에서 **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, 스왑 `0`). [Raspberry Pi 5 가이드 (KO)](./RASPBERRY-PI.md) 참고.

### C. Tarkh CLI — 추후 공개 예정 (TBA)

대화형 터미널 채팅(**Tarkh CLI**)은 Tarkh v2.0에서는 제외되었으며 향후 업데이트로 출시될 예정(**추후 공개 / TBA**)입니다. v2.0에서는 **Tarkh Mobile**, **Tarkh Desktop**, 또는 로컬 OpenAI 호환 서버(`quanta_core --serve`)를 사용해 주세요. [docs/ROADMAP.md](../../ROADMAP.md) 참고.

---

## 문서 색인

| 가이드 | 설명 |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **다중 벤치마크 품질 & 모바일 파레토 보고서** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | 오픈 결정론 품질 평가 프로토콜 (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | `TARKH001` (`TVQ + PV-Tuning`) 포맷, Quanta Hot-Expert RAM Pool & 256K KV 아키텍처 |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | 전체 품질, KL 발산, 16종 도구 호출 & 투명 속도 평가 프로토콜 |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Tarkh Desktop v2.4.3 가이드 (Linux, macOS, Windows & Raspberry Pi 5 8 GB / 16 GB) |
| [APP-GUIDE.md](./APP-GUIDE.md) | Android 모바일 앱 가이드 (16개 언어, Deep Research V2, 자동 압축, Lazy Vision, 프로필) |
| [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) | 스마트폰을 원탭 USB-C / LAN / 블루투스 AI 서버로 활용하기 |
| [RASPBERRY-PI.md](./RASPBERRY-PI.md) | Raspberry Pi 5 (8 GB & 16 GB) 네이티브 설치, 실측 성능 & Cortex-A76 튜닝 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` 네이티브 `.tarkh` 빌드 & Jetsam 안전 가이드 |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | 장시간 스마트폰 추론을 위한 패시브/액티브 데스크 쿨링 가이드 |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Tarkh 투명 벤치마크 프로토콜 v2.0 명세 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Tarkh v2.x 로드맵 (`Tarkh CLI` TBA, v2.1 속도 및 품질 게이트 경량 변형, 자동 프로필) |

---

## 라이선스

Tarkh v2.0은 투명한 **오픈소스 + 상업용 듀얼 라이선스**를 채택합니다 (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **엔진, 모바일 & 데스크톱 (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: **[GNU AGPL-3.0-or-later](../../../LICENSE)**(개인, 연구자 및 AGPL 호환 오픈소스 프로젝트에 100% 무료 오픈소스) **또는** **[Tarkh 상업용 & OEM 라이선스](../../../COMMERCIAL-LICENSE.md)**(비공개 소스 앱, App Store/Play Store 임베딩, OEM/SoC 프리인스톨, 상업용 SDK 통합).
- **투명 벤치마크 프로토콜, 문서 & `TARKH001` 명세 (`benchmarks/`, `docs/`)**: 누구나 자유롭게 감사, 재현 및 호환 도구를 개발할 수 있도록 **[Apache-2.0](../../../benchmarks/LICENSE)**로 제공됩니다.
- **모델 가중치 (Hugging Face `RTorney/*`)**: 파생 양자화 가중치는 각 원본 업스트림 모델 라이선스(`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`)를 따릅니다.
- **기여 및 고지**: [CLA.md](../../../CLA.md) 및 [NOTICE](../../../NOTICE)를 참고하세요.
