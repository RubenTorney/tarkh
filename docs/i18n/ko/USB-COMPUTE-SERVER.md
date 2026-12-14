# 스마트폰을 AI 컴퓨트 서버로 사용하기 — 원탭 USB-C 페어링, Tarkh Desktop & 블루투스 연속성 (`v2.0`)

**Tarkh v2.0**은 최신 Android 스마트폰을 **100% 프라이빗, 무클라우드, OpenAI 호환 모바일 연산 및 에이전트 서버**(루프백 `:8080`, **원탭 USB-C 페어링** 기반 PC별 엄격한 Bearer 인증, 네이티브 OpenAI `tools`/`tool_calls`, **Lazy Vision `--mmproj` (부팅 `0 ms`/`0 MiB`)**, 자동 **Quanta Hot-Expert RAM Pool**, 최대 **`256K` 원격 컨텍스트** 자동 **`TARKH-MFlashKV-Edge v2`**, USB-C 원격 브리지로 Tarkh Desktop에서 바로 관리 가능한 **원클릭 턴키 갤러리 번들**)로 전환하여 전문가 프루닝 `0%`인 동결 **`.tarkh` (`TARKH001`)** 챔피언 4종(**`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`**, **`Inkling-2-Mini`**, **`Nanbeige4.3-3B`**)을 실행합니다.

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 통합 컴퓨트 서버 및 멀티 디바이스 연속성 아키텍처 (Tarkh CLI — 추후 공개 예정)" /><br/>
  <sub><i>참고: 개요에 표시된 대화형 <b>Tarkh CLI</b>는 향후 릴리스에서 <b>추후 공개 예정(TBA)</b>입니다.</i></sub>
</p>

---

## 1. 연결 모드 선택 (모델 재로드 없음)

Tarkh v2.0에서 `quanta_core`는 **항상 `127.0.0.1:8080`에만 엄격히 바인딩**되며 루프백을 포함한 모든 `/v1/*` 및 `/tarkh/*` 엔드포인트에 `Authorization: Bearer <token>`을 강제하므로, 명시적 승인 없이는 스마트폰 내 다른 어떤 앱도 로컬 엔진에 접근할 수 없습니다.

| 모드 | 접속 위치 | 지연 / 배터리 | 최적 용도 |
|---|---|---|---|
| **모드 1 · `tarkh-desktop v2.0` (원탭 USB-C 페어링)** | `./tarkh-desktop` (`1.7 MiB` 순수 Rust; Linux / macOS / Windows / Pi 5) | `< 0.3 ms` · 라이브 콕핏 + 웹 검색 V2 | 다중 파일 로컬 코드 편집, Deep Research V2, 자동 압축, `@file` 컨텍스트 & IDE 게이트웨이 |
| **모드 2 · 무설치 USB-C 웹 UI** | `adb forward` 후 데스크톱 브라우저에서 `http://127.0.0.1:8080/` | `< 0.3 ms` · 설치 불필요 | 즉시 브라우저 채팅 및 스마트폰 모델 전환 |
| **모드 3 · 블루투스 연속성 (폰 ↔ 태블릿 / PC)** | **Tarkh Continuity (`Host \| Client`)** 또는 `bin/tarkh-bridge.py --bt` | `~15 ms` · 저전력, **Wi-Fi 소모 없음** | 주머니 속 스마트폰으로 태블릿·노트북을 100% 오프라인 구동 |

---

## 2. 빠른 시작 (30초)

### 1단계 — 스마트폰(또는 Tarkh Desktop 원격)에서 원클릭 턴키 Tarkh v2.0 번들 불러오기
1. *(12 GB 스마트폰 선택 권장)* **모델 → 고급 → 휴대폰 메모리 → 백그라운드 RAM 정리**를 누르거나 USB 연결 상태에서 아래 명령을 실행합니다:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. 스마트폰의 **모델 → 카탈로그** 또는 **Tarkh Desktop** 내 **USB-C 원격 브리지**에서 원하는 **원클릭 턴키 Tarkh v2.0 번들**을 설치·로드하세요(`TARKH-MFlashKV-Edge v2`가 `256K`까지 `0-ULP` 동등성과 `-84.1%`~`-90.3%` KV RAM 절감으로 **100% 자동 활성화**됩니다):
   - **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**, 첫 이미지 전 `0 ms`/`0 MiB` 유휴) — 팬 쿨링 S24 Ultra: `0.5K` **`69.8 | 22.0 t/s`**, `16K` **`66.6 | 19.5`**, `64K` **`60.6 | 17.4`**, `128K` **`59.9 | 17.0 t/s`** (`-85.0%` KV), **`256K` `49.9 | 11.2 t/s`** (`-88.5%` / `-2.0 GiB` KV), 라이브 JSON **`28.4 t/s`** / 코드 **`22.7 t/s`**, `15/16 (93.8%)` 도구 호출, `GSM8K-50 94.0%`.
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5) — `0.5K` **`136.8(pk) / 79.0 | 41.5 (39.9) t/s`**, `16K` **`87.8 | 49.3 t/s`**, `64K` **`63.5 | 32.8 t/s`**, `128K` **`46.8 | 11.7 t/s`** (`-84.1%` KV), **`256K` `28.6 | 8.2 t/s`** (`-87.6%` / `-2.73 GiB` KV).
   - **`Inkling-2-Mini-Tarkh-v2`** (`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K, 정밀 `K=8`) — `KL 0.135`, `14/16 (87.5%)` 도구 호출, `0.5K` **`22.9 | 23.1 t/s`**, `64K` **`22.7 | 14.9`**, `128K` **`31.9 | 9.9 t/s`** (`-84.4%` KV).
   - **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K) — `16/16 (100%)` 도구 호출, `0.5K` **`72.3 | 16.0 t/s`**, `128K` **`19.1 | 1.5 t/s`** (`-90.3%` / `-8.84 GiB` KV), 4–6 GB 스마트폰 적합.

### 2단계 — 원탭 USB-C 페어링으로 PC 연결 (권장)
1. **USB 디버깅**을 한 번 활성화한 Android 스마트폰을 USB-C로 PC에 연결하고 **`tarkh-desktop`**을 실행합니다:
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. Tarkh Desktop에서 **폰 페어링**을 클릭합니다 (`POST /tarkh/pair/request`).
3. 스마트폰 화면에 6자리 확인 코드가 표시됩니다:
   **`<PC name>의 연결을 허용할까요? 코드: 123-456` `[허용]` `[거부]`**
4. **허용**을 누르면 PC 전용 256비트 Bearer 토큰이 발급되어 데스크톱 클라이언트에 1회 전달됩니다. **모델 → PC 연결 (USB-C)**에서 개별 PC를 철회하거나 **`모두 철회`**를 언제든 실행할 수 있습니다.

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-ko-live.png" width="90%" alt="실시간 진단 콕핏이 포함된 USB-C 연결 Tarkh Desktop v2.0 (한국어)" />
</p>

### 수동 USB-C 터널 (브라우저 웹 UI 또는 직접 `curl`)
```bash
# USB-C로 8080 포트 포워딩 (자동 재연결은 ./bin/tarkh-usb-connect.sh 8080 사용)
adb -d forward tcp:8080 tcp:8080

# 브라우저에서 무설치 웹 UI 열기:
#   http://127.0.0.1:8080/

# Bearer 토큰으로 OpenAI API 직접 검증:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. 블루투스 Classic SPP / RFCOMM (`TKBT` v1) — 폰 ↔ 태블릿 & 폰 ↔ PC

열차, 비행기, 제한된 Wi-Fi 환경에서도 최소 배터리 소모로 100% 오프라인 동작합니다:

- **폰 ↔ Android 태블릿 (Tarkh Continuity)**: Android 블루투스 설정에서 1회 페어링 → 폰에서 **연속성 (`⇄`) → `Host`** → 태블릿에서 **연속성 (`⇄`) → `Client`**를 눌러 폰을 선택(또는 페어링 QR 스캔)합니다. 언제든 **로컬 사용**으로 전환할 수 있습니다.
- **폰 ↔ PC / 노트북 / Raspberry Pi (`bin/tarkh-bridge.py`)**: OS 블루투스 설정에서 1회 페어링 → 폰에서 **블루투스 RFCOMM 브리지 ON** → PC에서 실행(순수 Python 3 표준 라이브러리):
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. 코딩 에이전트 연결 (`OpenCode`, `Claude Code`, `Cline / Roo`)

> **최대 속도 팁:** **PC 연결 (USB-C)** 에서 **화면 켜짐 유지 (최대 속도)** 를 켜고 최소 밝기 + 80% 바이패스 충전([docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md))을 사용하면 화면 꺼짐 시 Android가 고성능 CPU 코어를 제한하는 것을 방지합니다.

### Pi Coding Agent 원커맨드 자동 페어링 (모바일 최속 · `~1.3K` 프롬프트)
```bash
npm install -g @earendil-works/pi-coding-agent
python3 bin/tarkh-bridge.py --usb --pair-pi
pi --offline --no-skills --no-mcp
```
*(핵심 4개 도구 `read`·`write`·`edit`·`bash`만 사용하여 초경량이며, KV 캐시를 비우는 숨은 제목 생성 요청이 없습니다.)*

### OpenCode 원커맨드 자동 페어링
```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```
*(`adb forward` 연결 후 휴대폰에 6자리 승인 코드를 띄우고 `~/.config/opencode/opencode.json` (`chmod 600`)을 자동 작성합니다.)*

### OpenCode (`~/.config/opencode/opencode.json`)
```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "small_model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PAIRING_TOKEN>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh v2.0 On-Device Engine (MFlashKV-Edge v2)",
          "tool_call": true,
          "limit": { "context": 262144, "output": 4096 }
        }
      }
    }
  }
}
```

### Claude Code / Cline / Roo Code / Aider
```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PAIRING_TOKEN>"
export OPENAI_MODEL="quanta-local"

# 로컬 LiteLLM 브리지를 통한 Claude Code 연결:
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. 보안 아키텍처

- **루프백 전용 엔진 + 필수 Bearer 인증**: `quanta_core`는 오직 `127.0.0.1:8080`에만 바인딩되며 모든 요청에 `Authorization: Bearer <token>`을 요구합니다.
- **PC별 철회 가능한 페어링 토큰**: 페어링된 각 데스크톱은 스마트폰 화면의 6자리 명시적 승인 후 전용 256비트 토큰을 받으며, PC 철회 시 즉시 무효화됩니다.
- **암호화 블루투스 브리지**: 명시적 활성화(opt-in) 전용이며 OS 수준 블루투스 페어링(`BLUETOOTH_CONNECT`)과 종단간 Bearer 인증을 강제합니다.
- **깔끔한 종료 & Desktop 정리**: **공유 중지**, 모델 언로드 또는 Tarkh Desktop 종료 시 모든 USB-C/블루투스 브리지와 관리 하위 프로세스가 고아 프로세스나 잔여 잠금 없이 깔끔하게 종료됩니다. *(참고: 대화형 **Tarkh CLI**는 향후 릴리스에서 **추후 공개 예정(TBA)**입니다.)*
