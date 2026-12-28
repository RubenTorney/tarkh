# Tarkh 모바일 앱 가이드: 설치, 설정 및 일상 활용 (`v2.4.3`)

**Tarkh v2.0**은 100% 프라이빗·오프라인 우선 모바일 AI 워크스페이스(`quanta_app/`, **16개 언어** 네이티브 지원 및 상단 바 즉시 전환)로, 무의존 C++20 ARM64 추론 엔진(`quanta_core` + 독립형 **`.tarkh` (`TARKH001`)** 네이티브 포맷)으로 구동됩니다. 전문가 프루닝 `0%`인 Tarkh v2.0 동결 챔피언 4종 — **`Qwen4-35B-A3B` (`8.79 GiB`)**, **`Inkling-2-Mini` (`6.63 GiB`)**, **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**, **`Nanbeige4.3-3B` (`1.65 GiB`)** — 을 클라우드 계정, 텔레메트리, API 키 없이 전적으로 기기 내에서 실행합니다.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ko-live.png" width="100%" alt="Tarkh v2.0 Android 라이브 워크스페이스 (English)" /><br/>
      <sub><b>모바일 라이브 워크스페이스 (EN)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android 라이브 워크스페이스 (简体中文)" /><br/>
      <sub><b>모바일 워크스페이스 (简体中文)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.0 Android 라이브 워크스페이스 (日本語)" /><br/>
      <sub><b>모바일 워크스페이스 (日本語)</b></sub>
    </td>
  </tr>
</table>

---

## Tarkh Mobile v2.4.3 주요 변경 사항

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` 자동 기본 적용**: `Qwen4-35B-A3B` 및 `MiniCPM5-15B-A2.5B`에 기본 활성화되어 **SHA-256 100% 비트 동일성** (`4.6K` 3-Needle `3/3`)을 유지하면서 KV RAM을 **`-28.1%`~`-28.3%`** 절감 (`70.6 -> 50.6 MiB` / `99.8 -> 71.8 MiB`).
- **Galaxy S24 Ultra 실측 멀티 컨텍스트 벤치마크 (`12 GB`, `batt <= 35.0 C`, `temp=0.0`)**:
  - **`Qwen4-35B-A3B` (`7.96 GiB`)**: `0.5K` `pp 89.79 / tg 32.36` (`pk 56.35`) · `32K` **`79.17 / 31.32 t/s`** · `64K` **`78.76 / 30.70 t/s`** · `128K` **`69.05 / 25.12 t/s`** · **`256K` `56.64 / 21.39 t/s`** (`hot 61.0 MiB`, SHA 일치).
  - **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**: `0.5K` **`190.44 / 77.88 t/s`** (`CoPrune-12` 옵션 시 `86.49`) · `4.6K` **`150.81 / 19.71 t/s`** (`3/3`) · `16K` **`134.38 / 30.97 t/s`** · `32K` **`115.05 / 34.36 t/s`**.
  - **`Inkling-2-Mini` (`6.63 GiB`, Exact 3-pass 기본)**: `0.5K` **`53.04 / 23.05 t/s`** (`+11.5%` prefill) · `16K` **`39.98 / 19.20 t/s`**.
- **Markdown 번호 목록 (`1, 2, 3, 4`) 및 아랍어 RTL 코드 블록 수정**: 빈 줄이 포함된 번호 목록이 `1, 1, 1, 1`로 초기화되는 버그와 RTL 채팅의 코드 블록 정렬 문제를 해결했습니다.

---

## 1. RAM별 모델 선택 가이드 & 자동 기기 튜닝

Tarkh v2.0은 **옵션 플래그가 필요 없는 UX**를 제공합니다. **`TARKH-MFlashKV-Edge v2`**(`Block-16 BinKV-Q4` + `4 KiB` 정렬 네이티브 `f2fs` / `APFS` 비연결 스필, `0-ULP` 비트 정밀), **Lazy Geometric KV**, **Lazy Vision (부팅·유휴 `0 ms` / `0 MiB`)**, **Quanta Hot-Expert RAM Pool**, 무손실 **Prompt-Lookup**, **영구 `.kvcache` 프리픽스 캐싱**, **Adreno 750 Vulkan 하이브리드 프리필**, **적응형 추측 가드**가 깔끔한 **`에코 / 균형 / 최대`** 전력 프로필 아래 **100% 기본 자동 활성화**됩니다.

| 기기 RAM 등급 | 권장 Tarkh v2.0 원클릭 턴키 번들 | 번들 구성 & 아키텍처 | 검증된 팬 쿨링 S24 Ultra (`12 GB`, 팬 2×, `배터리 27.0–31.4 °C`, 무설정) |
|---|---|---|---|
| **4–6 GB Android & 6 GB iPhone** | **`Nanbeige4.3-3B · Tarkh v2.0`** *(+ 선택형 소형 GGUF 에이전트 `0.40–1.29 GB`)* | **`1.65 GiB`** `.tarkh` (`3.40 bpw`, 4.17B 2×22L 밀집) + `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** 도구 호출 · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`** (`kv 72.5 MiB`) · `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`**) |
| **8 GB Android & 8 GB iPhone** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4.04 GiB`** `.tarkh` (`2.31 bpw`, 15B MoE `160E`, 프루닝 0%) + `0.03 GiB` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136.8 (peak) / 79.0 \| tg 41.5 (39.9) t/s`** · `16K`: **`87.8 \| 49.3 t/s`** (`acc 89.0%`) · `64K`: **`63.5 \| 32.8 t/s`** (`-77%` KV) · `128K`: **`46.8 \| 11.7 t/s`** (`-84.1%` KV, `+13.9×` Block-16) · `256K`: **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%`**) |
| **12 GB 플래그십** *(Galaxy S24/S25 Ultra, SD8 Gen 2/3/Elite, Pixel 9 Pro)* | **`Qwen4-35B-A3B · Tarkh v2.0`** *(또는 **`Inkling-2-Mini · Tarkh v2.0`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`)* | **`8.79 GiB`** `.tarkh` (`2.15 bpw`, 35B MoE `256E`, 프루닝 0%) + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`pp 69.8 \| tg 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`** (`-35%`) · `32K`: **`65.4 \| 19.6`** (`-64%`) · `64K`: **`60.6 \| 17.4`** (`-78%`, `2.0×`) · `128K`: **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%`**) · **`256K`: `49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`**) · 라이브 JSON **`28.4`** / 코드 **`22.7 t/s`** · `K=6+Eq.4` **`GSM8K-50 94.0%`** · **Inkling-2**: `0.5K` **`22.9 \| 23.1`**, `64K` **`22.7 \| 14.9`**, `128K` **`31.9 \| 9.9 t/s`** (`-84.4%` KV) |
| **16 GB+ 폰 / 태블릿** | **`Qwen4-35B-A3B · Tarkh v2.0`** *(Lazy Vision 포함 턴키 번들)* | **`8.79 GiB`** 전체 RAM 상주 + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision | 페이지 폴트 `0` · `TARKH-MFlashKV-Edge v2`로 전체 `256K` 컨텍스트 + 즉시 `.kvcache` 복원 (`159 ms`, TTFT `46.7×` 단축) |

- **자동 `TARKH-MFlashKV-Edge v2` (무설정)**: `Block-16 BinKV-Q4`, `4 KiB` 정렬 네이티브 `f2fs` (Android) / `APFS` (iOS) 비연결 스필, **Lazy Geometric KV**를 결합하여 4개 `.tarkh` 모델 전체에서 **`0-ULP` (`0.000000e+00`) 비트 정밀**을 입증하고, Vault-7 (`6,146`토큰, `67%` 스필)에서 **`95.6×` 적은 읽기 증폭**(`1,559.23 → 16.30 MiB`)으로 `AMBER-FALCON-9421`을 정확히 회상합니다.
- **자동 Quanta Hot-Expert RAM Pool**: 8–12 GB Android 및 iPhone에서 핫 MoE 전문가를 익명 RAM(`RssAnon`)에 고정하고 콜드 전문가는 오염 없는 `::pread()`(Android `POSIX_FADV_DONTNEED`, iOS `F_NOCACHE` + `os_proc_available_memory()` 엄격한 Jetsam 안전 하한)로 읽어 `kswapd` 스래싱과 OOM 강제 종료를 `0-ULP` 동등성으로 방지합니다.
- **자동 듀얼 ISA 디스패치**: `libquanta_core.so`(ARMv8.2-A `dotprod+fp16`)와 `libquanta_core_i8mm.so`(ARMv8.6-A `i8mm SMMLA`)를 모두 내장하여 가장 빠른 안전 엔진을 자동 선택합니다.
- **전력 프로필 (`에코` / `균형` / `최대`) & 발열 보호**: 기본값은 **`균형`**입니다. 기기가 따뜻해지면 채팅 상단에 발열 배너가 표시되며 원탭 **`에코로 전환`** 버튼으로 클럭과 배터리 온도를 안정화할 수 있습니다. *(대화형 **Tarkh CLI**는 향후 릴리스에서 **추후 공개 예정(TBA)**입니다.)*

---

## 2. 단계별 설치 가이드 (60초)

### 1단계 — Android APK (또는 iOS 베타) 설치
1. [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest)에서 **`Tarkh-v2.0-arm64.apk`**를 다운로드합니다(또는 `adb install -r Tarkh-v2.0-arm64.apk`).
2. 요청 시 **출처를 알 수 없는 앱 설치**를 허용하고 **Tarkh**를 실행합니다. **16개 완전 현지화 언어** 중 시스템 언어가 자동 감지되며, 상단 바 언어 배지를 눌러 언제든 전환할 수 있습니다.
3. *iPhone 사용자라면?* 네이티브 `QuantaCore.xcframework` iOS 베타 빌드는 [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md)를 참고하세요.

### 2단계 — 원클릭 턴키 갤러리 번들 (백그라운드 이어받기 또는 제로카피 드롭 폴더)
**모델 → 카탈로그**를 열거나(또는 빈 채팅 화면에서 **최적 모델 설치** 탭) 기기의 실제 RAM에 맞춰 필터링된 **원클릭 턴키 갤러리 번들**을 설치하세요(USB-C를 통해 **Tarkh Desktop**에서 원격 다운로드도 가능):
- **완전한 원클릭 번들**: 각 챔피언은 필요한 모든 파일을 원탭으로 원자적 설치합니다 — **`Qwen4-35B-A3B`**는 본체(`8.79 GiB`) + `pread` PLE(`5.07 GiB`) + `DFLASH-2` ML-24K(`0.14 GiB`) + **Lazy Vision `mmproj` (`0.57 GiB`)** 자동 포함; **`MiniCPM5-15B`**는 본체(`4.04 GiB`) + `EAGLE-3` Tree-5(`0.03 GiB`); **`Inkling-2-Mini`**는 본체(`6.63 GiB`) + `DFLASH-2` 16K(`0.21 GiB`); **`Nanbeige4.3-3B`**는 본체(`1.65 GiB`) + `DFLASH-2` 16K(`0.26 GiB`).
- **Android `ForegroundService` & WakeLock**: 수 GB 파일도 `ModelDownloadService`(`dataSync` 포그라운드 서비스 + 부분 WakeLock + Wi-Fi 잠금 + `%`, `MB/s`, `ETA`, `취소` 실시간 알림)로 화면을 꺼둔 상태에서도 안정적으로 다운로드됩니다.
- **이어받기 & `ETag` 검증 (`If-Range`)**: 중단된 전송을 자동 재개하고, HTTP `416`을 재다운로드 없이 처리하며, 일시적 끊김을 백오프(`2s → 5s → 10s`)로 재시도하고 취소 시 `.part` 임시 파일을 즉시 정리합니다.
- **로컬 특화 경량 드래프터**: 각 모델에 무손실 `DFLASH-2` / `EAGLE-3` 드래프터를 자동 매칭합니다.

**제로카피 드롭 폴더 (로컬 USB 전송용 선택 옵션):** `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` 파일을 아래 경로에 직접 복사한 뒤 **모델 → 설치됨 → 다시 스캔**을 누르세요(추가 저장소 권한이나 파일 복제 없음):
```text
/Android/media/dev.quanta.quanta_app/models/
```

---

## 3. Tarkh v2.0 핵심 기능 및 활용법

### 웹 검색 & Deep Research Harness V2 (API 키 불필요)
100% 비행기 모드 오프라인 프라이버시를 원하면 **웹**을 **OFF**로 두고, 최신 정보가 필요할 때 입력창에서 **웹** / **Deep Research**를 켜세요:
- **빠른 웹 검색 (`8`개 소스)** & **Deep Research (`12–16`개 소스, 2라운드 쿼리 확장)** — API 키 없이 완전 무료.
- **Harness V2 지능**: **개체 보존 쿼리 정제**, **엄격한 주제 기반 개발자/연구 소스 게이팅**(기술·코딩·연구 질의에만 GitHub, Hacker News, arXiv 호출), **질의 중심 Readability 전체 페이지 발췌 재순위화**를 적용합니다.
- **네이티브 Deep Research 완료 알림**: 다중 소스 리서치를 시작한 뒤 화면을 잠그거나 다른 앱으로 전환해도 보고서 생성이 끝나면 Android 네이티브 **`Deep Research 완료`** 알림이 울립니다.

### `TARKH-MFlashKV-Edge v2` 기반 초장문 컨텍스트 (`256K`), `.kvcache` & 자동 압축
- **자동 `TARKH-MFlashKV-Edge v2` (`0.5K → 256K`)**: `Block-16 BinKV-Q4` + `4 KiB` 정렬 `f2fs`/`APFS` 비연결 스필 + **Lazy Geometric KV**로 `128K–256K` KV RAM을 **`-84.1%`~`-90.3%`** 절감(4개 모델 전체 `0-ULP` 비트 정밀, Vault-7 `pread` **`95.6×`** 감소) — 12 GB 폰에서 `256K`(`Qwen4-35B` `260.9 MiB`, `MiniCPM5-15B` `394.5 MiB`)와 `Nanbeige4.3-3B` `128K`(`-8.84 GiB` RAM)를 설정 없이 자동 지원합니다.
- **영구 `.kvcache` 프리픽스 캐싱**: 앱 전환이나 재시작 후에도 Galaxy S24 Ultra 기준 **`159 ms`** 만에 대화를 복원(TTFT `46.7×` 단축)하며 `MFlashKV-Edge v2`와 `0-ULP` 상호운용이 검증되었습니다.
- **자동 압축 (`80%` 임계값)**: 긴 대화가 컨텍스트 예산의 `80%`에 도달하면 **최근 2턴을 원문 그대로 보존**하면서 이전 대화를 간결한 메모리 블록으로 자동 압축합니다.

### Lazy Vision (`--mmproj`, 부팅 및 유휴 `0 ms` / `0 MiB`)
- **`Qwen4-35B-A3B` 원클릭 턴키 번들**에 직접 포함(`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB` / `586 MiB`)된 27계층 ViT 인코더는 첫 사진·스크린샷·차트·문서를 첨부하기 전까지 시작 시에도 텍스트 대화 중에도 전혀 매핑되지 않습니다(**부팅 오버헤드 `0 ms`, RAM `0 MiB`**).
- 100% 오프라인 이미지 분석이 필요할 때 입력창의 이미지 첨부 버튼만 누르세요.

### PC 연결 (USB-C) & 원탭 페어링 (엄격한 Bearer 인증)
상단 바 또는 **모델 → PC 연결 (USB-C)**에서 실행합니다:
- **무인증 접근 차단**: 루프백을 포함한 모든 `/v1/*` 및 `/tarkh/*` 엔드포인트에 유효한 `Authorization: Bearer <token>` 헤더가 필수입니다.
- **원탭 USB-C 페어링**: USB-C로 PC를 연결하고 **`tarkh-desktop`**을 실행하면 스마트폰에 6자리 코드 확인창(**`<client>의 연결을 허용할까요? 코드: 123-456`** `[허용]` `[거부]`)이 나타나며 PC별 전용 256비트 토큰을 발급합니다. 개별 또는 전체 철회가 언제든 가능합니다.
- **블루투스 연속성 (`Host | Client`)**: Wi-Fi 핫스팟 배터리 소모 없이 암호화된 블루투스 RFCOMM/BLE로 태블릿이나 노트북에 연산력을 공급합니다.
- **원탭 IDE 프리셋**: **OpenCode**, **Claude Code**, **Cline / Roo**, **`curl`**용 설정을 원탭 복사합니다. [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) 및 [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) 참고.

### 듀얼 모드 인앱 벤치마크 & 원클릭 선택 참여 보고
**모델 → 벤치마크**에서 실사용 **Real Session KV (`2K→256K`)** 또는 **Cold Lab Stress** 테스트를 실행하고, 원할 경우 **내 벤치마크 공유 (GitHub)**를 눌러 익명화된 `tarkh-bench-report-v1` JSON을 [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)에 제출해 해당 칩셋의 자동 프로필 보정에 기여할 수 있습니다.

### 일상 워크스페이스 완성도
- **심플 / 전문가 모드 (상태 유지)**: 심플 모드는 깔끔한 UI를, 전문가 모드는 실시간 `tok/s`, `TTFT`, KV 캐시 적중률, ZRAM/RAM 게이지와 수동 보정 옵션을 표시합니다.
- **메모리 안전 시작**: 마지막 모델 자동 재로드 전 실제 가용 RAM을 확인하여 여유가 부족하면 안전한 원탭 **`탭하여 <model> 불러오기`** 배너를 표시합니다.
- **매끄러운 이어쓰기 & 새 채팅 실행 취소**: **계속**은 가짜 사용자 프롬프트 없이 잘린 답변을 이어 쓰고, **새 채팅**은 **실행 취소** 스낵바를 제공합니다.
- **오프라인 첨부 & 내보내기**: PDF / `.docx` / `.pptx` / CSV / 소스 코드를 첨부하고, 응답을 **Obsidian Dark** 또는 **Apple Frost Light** 테마의 **A4 PDF**, **16:9 PPTX**, **Markdown**, **소스 코드**로 오프라인 내보내기할 수 있습니다.

---

## 4. 문제 해결 & 실전 팁

- **12 GB 스마트폰에서 `Qwen4-35B-A3B` 최대 가용 RAM 확보**: 모델 로드 전 **모델 → 고급 → 휴대폰 메모리**에서 **백그라운드 RAM 정리**(및 선택적으로 **비행기 모드**)를 누르세요.
- **장시간 데스크 코딩 세션을 실행하나요?** [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)(케이스 분리, 80% USB-C 바이패스 충전, 다크 OLED 최소 밝기 + **화면 켜짐 유지(최대 속도)** 켜짐, 소형 데스크 스탠드/팬)를 따라 배터리 온도를 `39.5 °C` 미만으로 안정 유지하세요.
- **대화 중 기기가 따뜻해졌나요?** 채팅 상단 발열 배너에서 **에코로 전환**을 누르면 엔진 재시작 없이 즉시 에코 페이싱이 적용됩니다.

---

## v2.2.1 주요 기능: 문서 스튜디오, 인앱 웹 브라우저, 연속 음성 입력, 16개 언어 고정

- **문서 스튜디오 (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: 내보내기 전 앱 내에서 A4 문서, 스크롤 가능한 Excel 표, 16:9 슬라이드를 실시간 미리보기하고 첨부 파일도 바로 열어볼 수 있습니다.
- **클릭 가능한 출처 및 인앱 웹 뷰어**: 웹 검색 및 Deep Research 답변의 `[1]` 인용 배지, Markdown 링크, 하단 출처 바를 앱을 벗어나지 않고 바로 열고 한 번에 닫을 수 있습니다.
- **수동 정지 연속 음성 받아쓰기**: 말하는 도중 잠시 멈춰도 끊기지 않으며, 마이크 버튼을 다시 누를 때 종료됩니다.
- **16개 언어 응답 고정**: 영어 웹 출처가 많아도 선택한 앱 언어로 일관되게 응답합니다.
- **노트북 무권한(Zero-Root) 발열 및 클럭 가드 (Desktop)**: 노트북을 자동 감지해 지속 생성 시 온도를 안정적으로 유지합니다.
