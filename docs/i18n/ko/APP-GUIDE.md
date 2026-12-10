# Tarkh 모바일 앱 가이드 — 설치, 설정 및 일상 활용 (`v1.3.0`)

**Tarkh**는 무의존성 C++20 ARM64 추론 엔진(`quanta_core`, `2.2 MB`)으로 구동되는 100% 프라이빗 오프라인 우선 Android 워크스페이스 앱(`quanta_app/`, **`19.94 MB` 슬림 ARM64 APK**)입니다. **4가지 네이티브 C++20 아키텍처** — **`Nanbeige4.3-3B` (루프 44L)**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`** — 와 엄선된 **Tarkh 모바일 에이전트 갤러리**를 클라우드 계정, 텔레메트리, API 키 없이 전적으로 온디바이스에서 실행합니다.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 모바일 모델 허브" /><br/>
      <sub><b>RAM 인식 모델 허브</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="USB-C 및 Bluetooth를 통한 Tarkh v1.3.0 연산 공유" /><br/>
      <sub><b>연산 공유 (USB-C &amp; BT)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 옵시디언 다크 채팅" /><br/>
      <sub><b>옵시디언 다크 워크스페이스</b></sub>
    </td>
  </tr>
</table>

---

## 1. 시스템 요구 사항 및 하드웨어 디스패치

| 등급 | 권장 RAM | 최적의 `v1.3.0` 모델 | 실측 속도 (Galaxy S24 Ultra, `--vk-lock`) |
|---|---:|---|---:|
| **4–6 GB 스마트폰** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`), **`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX), **`LFM2.5-1.2B`** (`0.70 GB`), **`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **8 GB 스마트폰** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`, **`Ministral-3-3B`** (`94.0 TPAI`), **`Qwen3-4B Apex`** (`95.5 TPAI`), **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`), **`28.5 tok/s`** (`Inkling`) |
| **12 GB 플래그십** *(S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% 프루닝), **`Qwen4-35B 96E`** (`4.54 GiB` 고정), 또는 **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% 프루닝, `6.06 GiB` Vulkan 고정!) | **`24.1–29.5 tok/s`** (`MiniCPM5`), **`15.9–20.9 tok/s`** (`Qwen4-96E`), **`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **16 GB+ 스마트폰 / 태블릿 / Pi 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% 프루닝) | Pi 5 **`15.20 tok/s`** CLI (`14.41` 라이브) · 모바일 `15–30+ tok/s` |

- **Vulkan KGSL 스왑 불가 UMA RAM 고정(`--vk-lock`)**: 루팅 없이 Android GPU 드라이버의 `HOST_CACHED | HOST_COHERENT` (`DEVICE_LOCAL | HOST_VISIBLE`) 영역에 핫 모델 슬랩(`4.5–6.1 GiB`)을 할당하여 `RssAnon`을 약 95% 줄이고 **`VmSwap = 0.0 MiB`**를 유지하며, 멀티턴 처리량을 **`+31.5%` ~ `+53.4%`** 끌어올리고 TTFT를 **`2.8×–4.5×`** 단축합니다.
- **자동 Dual-ISA 디스패치**: `libquanta_core.so`(범용 ARMv8.2-A `dotprod+fp16`)와 `libquanta_core_i8mm.so`(ARMv8.6-A `i8mm SMMLA`)를 모두 내장하여 기기에서 안전하게 동작하는 가장 빠른 바이너리를 자동 선택합니다.
- **ADPF PowerHAL 부스트**: 고성능 코어 워커 스레드를 Android `ADynamicPerformanceHintManager`(`target=10 ms`)에 등록해 최고 클럭을 안정적으로 유지합니다.

---

## 2. 단계별 설치 가이드 (60초)

### 1단계 — Android APK 설치
1. [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest)에서 **`Tarkh-v1.3.0-arm64.apk`**(`19.94 MB`)를 다운로드합니다(또는 `adb install -r Tarkh-v1.3.0-arm64.apk`로 설치합니다).
2. 안내가 표시되면 **출처를 알 수 없는 앱 설치**를 허용한 뒤 **Tarkh**를 실행합니다.

### 2단계 — RAM 인식 갤러리에서 모델 선택 (또는 드롭 폴더 사용)
**Models → Gallery(모델 → 갤러리)**를 열면 내 스마트폰의 실제 RAM 용량에 맞춰 자동 필터링된 사전 검증 모델을 살펴볼 수 있습니다:
- **최고의 컴팩트 올라운더 (0% 프루닝, 8 GB+ 스마트폰)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`(`2.46 GiB`, `80.42%` macro, `100%` Tool-Call) + 선택형 `nanbeige43-dflash2-q4.pack`(`469 MiB`, S24 Ultra **`19.9 tok/s`**).
- **초고속 5B 미만 에이전트 (4–12 GB 스마트폰)**: [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid`(`62 tok/s`), `Tarkh-Slides-0.8B`(오프라인 PowerPoint), `Ministral-3-3B`, `Qwen3-4B Apex`(`95.5 TPAI`), `Phi-4-mini`, `Llama-3.2`, `Gemma-3`, `Granite-4.0-Micro`.
- **플래그십 35B 멀티모달 MoE (12 GB+ 스마트폰)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2`(`0%` 프루닝, `8.9/10`) + `246 MiB` Dec-7 `SymQ2` MTP + 선택형 `mmproj-Qwen4-35B-A3B-Q8_0.gguf`(`586 MiB`, 네이티브 Vision `Fixes #6`).
- **플래그십 15B 코딩 & 32K 장문 컨텍스트 (12 GB 스마트폰)**: [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV`(`5.74 GiB`, 스왑 `0`, `24.13 tok/s`).
- **컴팩트 `128K` 컨텍스트 (6–12 GB 스마트폰)**: [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo`(`3.17 GiB`, `128K`에서 `19.3 tok/s`).

**제로 카피 드롭 폴더 (`5–16 GiB` 대용량 GGUF 권장)**: `.gguf` / `.pack` / `mmproj-*.gguf` 파일을 아래 경로로 직접 복사합니다:
```text
/Android/media/dev.quanta.quanta_app/models/
```
이후 **Models → Installed(모델 → 설치됨)**에서 **Rescan(다시 스캔)**을 탭합니다. 저장소 권한 요청도, 불필요한 파일 중복 복사도 없습니다!

### 3단계 — 자동 보정 (최초 1회)
**Models → Engine(모델 → 엔진)**을 열고 **Auto-Calibrate(자동 보정)**를 탭하면 Tarkh가 기기의 실제 코어 토폴로지, LPDDR 대역폭, Vulkan UMA 고정 여유 공간을 측정합니다.

---

## 3. 핵심 기능 및 사용 방법

### 전용 모드 및 원탭 RAM 정리
**Models → Engine → Phone memory(모델 → 엔진 → 휴대전화 메모리)** 메뉴에서:
- **실시간 RAM / ZRAM 미터 & Vulkan 고정 배지**: 모델 가중치가 스왑 불가 KGSL 메모리에 고정되었는지(`VmSwap = 0`) 즉시 확인할 수 있습니다.
- **원탭 `Purge background RAM`(백그라운드 RAM 정리)**: `Qwen4-256E` 또는 `MiniCPM5-Hybrid8L` 로드 전에 캐시된 백그라운드 메모리 `1.0–2.5 GiB`를 확보합니다.
- **원탭 `Airplane mode`(비행기 탑승 모드) 바로가기**: 백그라운드 무선 통신 및 동기화 데몬을 비활성화하여 지속적인 발열 억제와 최대 RAM 여유 공간을 확보합니다.

### 원탭 네이티브 Qwen4 Vision (`mmproj`, `Fixes #6`)
- `mmproj-Qwen4-35B-A3B-Q8_0.gguf`(`586 MiB`)를 `Qwen4-35B-A3B` GGUF와 함께 `/Android/media/dev.quanta.quanta_app/models/`에 넣습니다(또는 앱에서 가져옵니다).
- 입력창 도구 모음에 **Vision 눈 아이콘**이 나타납니다. 텍스트 전용 코딩 작업 시에는 Vision을 **OFF**로 두어 약 600 MiB RAM을 절약하고, 사진·문서·차트·스크린샷을 분석할 때만 **ON**으로 전환해 `quanta_core` 내부에서 100% 오프라인으로 처리하세요!

### 간소화된 2모드 Tarkh Continuity (`[ Host | Client ]`)
상단 바의 **Continuity(`⇄`)** 아이콘을 탭합니다:
- **`Host`**: 스마트폰의 로컬 연산 엔진을 **Bluetooth / BLE**(저전력, Wi-Fi 핫스팟 배터리 소모 없음) 또는 **USB-C**를 통해 PC와 공유합니다. 언제든 **Stop sharing(공유 중지)**을 탭해 깔끔하게 연결을 종료할 수 있습니다.
- **`Client`**: 두 번째 Android 기기(예: Galaxy Tab)를 Bluetooth로 스마트폰에 연결합니다. 스마트폰은 주머니에 둔 채 태블릿의 넓은 화면에서 채팅을 이용하고, 언제든 **Use local(로컬 사용)**을 탭해 태블릿 자체 실행으로 전환할 수 있습니다.

### 멀티턴 컨텍스트 보존, 전체 텍스트 검색 및 오프라인 내보내기
- **멀티턴 컨텍스트 및 웹 검색 기억 보존**: 웹 검색 결과, KV 프리픽스 체크포인트, 중지된 응답 턴이 대화 컨텍스트에 그대로 유지되어 후속 질문 시 불필요한 재검색을 방지합니다.
- **옵시디언 다크 / Apple Frost 라이트 테마**, **대화 기록 전체 텍스트 검색**, **스와이프/다중 선택 삭제**, **접이식 `<think>` 카드**, **PDF / `.docx` / `.pptx` / CSV / 소스 코드 첨부**, **A4 PDF · 16:9 PPTX · Markdown · 소스 코드 오프라인 내보내기**를 지원합니다.
- **선택형 무키(Zero-Key) 웹 검색**: 최신 정보가 필요할 때만 입력창에서 **Web**을 켜고, **OFF**로 유지하면 100% 비행기 탑승 모드 수준의 프라이버시를 유지합니다.

### 컴퓨트 서버 공유 (USB-C Web UI · Bluetooth · `tarkh-desktop`)
**Models → Share(모델 → 공유)**를 열어 다음을 제공할 수 있습니다:
- **무설치 USB-C Web UI + 모델 갤러리** (`adb forward tcp:8080 tcp:8080` 실행 후 `http://127.0.0.1:8080/`).
- **순수 Rust `tarkh-desktop` 헤비 클라이언트** (`637 KB`, `⚡ KV Cache %` 텔레메트리 지원).
- **Bluetooth RFCOMM 브리지** (`python3 bin/tarkh-bridge.py --bt auto --port 8080`) — 노트북 및 Raspberry Pi용.
- **원탭 클라이언트 프리셋**: **OpenCode**, **Claude Code**, **Cline / Roo**, **`curl`** 지원.
- 자세한 내용은 [docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) 및 [docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)를 확인하세요.

---

## 4. 문제 해결 및 활용 팁

- **12 GB 스마트폰에서 `Qwen4-256E-Unpruned`(`15.42 GiB`)를 위한 최대 여유 RAM 확보**: **Purge background RAM(백그라운드 RAM 정리)**(필요 시 **Airplane mode** 병행)을 탭하세요. Tarkh가 Vulkan KGSL 메모리에 최대 `6.06 GiB`를 고정하고, 콜드 엑스퍼트 가중치는 UFS 4.0에서 `0.0 MiB` 스왑으로 매끄럽게 스트리밍합니다.
- **`Qwen4` `0.06 s` 초고속 콜드 부팅**: `./quanta_core --repack-q4-inplace <model.gguf>`로 `Q4_0` 밀집 텐서를 한 번 프리팩하면 됩니다(`--unpack-q4-inplace`로 원복 가능).
- **이미지 생성 및 Browser-Use 안내**: 두 실험적 모듈은 모바일 엔진의 추가 최적화가 진행되는 동안 `v1.3.0` UI에서 의도적으로 비활성화되어 있습니다.
