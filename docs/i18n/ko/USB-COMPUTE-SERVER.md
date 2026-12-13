# 스마트폰을 컴퓨트 서버로 활용하기 — USB-C Web UI, Tarkh Desktop 및 Bluetooth Continuity (`v1.3.1`)

**Tarkh `v1.3.1`**은 최신 Android 스마트폰을 **100% 프라이빗 · 제로 클라우드 · OpenAI 호환 모바일 컴퓨트 및 에이전트 서버**로 탈바꿈시킵니다(고정 포트 `:8080`, 영구 및 교체 가능한 Bearer API 키, **네이티브 OpenAI `tools`/`tool_calls`**, 내장 **무설치 Web UI + 모델 갤러리**, **루팅 없이 최대 `6.06 GiB` Vulkan KGSL 스왑 불가 RAM 고정**). **4가지 네이티브 모바일 엔진(`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`)**과 전체 **Tarkh 모바일 에이전트 갤러리**를 지원합니다.

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity 및 컴퓨트 서버 아키텍처 — USB-C Web UI, Tarkh Desktop, Bluetooth 태블릿 페어링, Raspberry Pi 5" />
</p>

---

## 모드 선택 (모델 재로드 없이 전환!)

Tarkh `v1.3.1`에서 `quanta_core`는 **항상 `127.0.0.1:8080`에만 엄격히 바인딩**되며, 모든 `/v1/*` 호출에 대해 Bearer API 키 인증을 적용합니다.

| 모드 | 접속 위치 | 지연 시간 / 배터리 | 추천 용도 |
|---|---|---|---|
| **모드 1 · USB-C Web UI + 갤러리** | `adb forward` 후 PC 브라우저에서 `http://127.0.0.1:8080/` | `<0.3 ms` · 무설치 | 즉시 브라우저 채팅 + PC에서 스마트폰 모델 전환 |
| **모드 2 · `tarkh-desktop` 헤비 클라이언트** | `./tarkh-desktop-linux-x86_64` (`700 KB` 정적 Rust) | `<0.3 ms` · `⚡ KV Cache %` | 멀티 파일 로컬 코드 에디터 + `@file` 컨텍스트 고정 + LAN 게이트웨이 |
| **모드 3 · Bluetooth Continuity (스마트폰 ↔ 태블릿 / PC)** | **Tarkh Continuity (`Host \| Client`)** 또는 `bin/tarkh-bridge.py --bt` | `~15 ms` · 저전력, **Wi-Fi 소모 없음** | 스마트폰을 주머니에 두거나 45W PD 충전 중 삼성 태블릿/노트북 구동 |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 라이트 모드" /></a><br/>
      <sub><b>USB-C Web UI (무설치)</b> — 둥근 플로팅 배너 + 실시간 스트리밍 채팅 · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">1.0× MP4 보기</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 모델 갤러리" /><br/>
      <sub><b>내장 Web 모델 갤러리</b> — PC 브라우저에서 로드된 모델을 바로 전환</sub>
    </td>
  </tr>
</table>

---

## 빠른 시작 (30초)

### 1단계 — 스마트폰에 모델 로드하기
1. *(선택 사항 — +1.5 ~ +2.5 GiB 추가 RAM 확보!)* **Models → Engine → Purge background RAM**을 탭하거나, USB로 다음 명령을 실행합니다:
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. 원하는 `v1.3.0` 모델을 로드합니다(**Models → Gallery**에서 다운로드하거나 `/Android/media/dev.quanta.quanta_app/models/`에 제로 카피로 복사):
   - **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `0%` 프루닝, `80.4%` macro, `nanbeige43-dflash2-q4.pack` 적용 시 S24U에서 **`19.9 tok/s`**).
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`** (`15.42 GiB` / `--vk-lock` 고정 `6.06 GiB`, `8.9/10`, `246 MiB` Dec-7 `SymQ2` MTP 적용 시 **`10.91–15.08 tok/s`**).
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`** (`5.74 GiB`, 스왑 `0`, 단문 **`24.13 tok/s`** / **`16K` 구간 `15.69 tok/s`**).
   - **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, **`4K` 구간 `28.5 tok/s`** / **`128K` 구간 `19.3 tok/s`**).
3. 스마트폰에서 **Models → Share(모델 → 공유)**를 열어 영구 API 키를 복사하고 **USB-C** 또는 **Bluetooth**를 선택합니다.

---

### 모드 1 — USB-C (Web UI + OpenAI API + 모델 갤러리)

```bash
# 일회성 USB 터널 연결 (자동 재연결이 필요하면 ./bin/tarkh-usb-connect.sh 8080 사용)
adb -d forward tcp:8080 tcp:8080

# 아무 브라우저에서 무설치 Web UI 및 모델 갤러리 열기:
#   http://127.0.0.1:8080/

# OpenAI API 직접 확인:
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### 모드 2 — `tarkh-desktop v1.3.1` (순수 Rust 헤비 클라이언트, `700 KB`)

스마트폰에 직접 연결되는 초경량 스위스 모노크롬 데스크톱 워크스페이스를 실행합니다(실시간 **`⚡ KV Cache %`** 텔레메트리, `@file` 컨텍스트 고정, Think OFF 기본값 및 라이트/다크 테마 지원):

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="USB-C로 연결된 Tarkh Desktop v1.3.0 옵시디언 다크 모드 및 실시간 KV Cache 텔레메트리" /></a><br/>
  <sub><b>USB-C로 연결된 Tarkh Desktop `v1.3.0`</b> — 실시간 <code>⚡ KV Cache %</code> 텔레메트리 + 코드 워크스페이스 · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">1.0× MP4 보기</a></sub>
</p>

---

### 모드 3 — Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — 스마트폰 ↔ 태블릿 및 스마트폰 ↔ PC

기차, 비행기 또는 네트워크가 제한된 환경에서도 완전 오프라인으로 작동하며, 스마트폰을 USB-PD로 고속 충전하면서 **배터리 소모를 최소화**합니다:

#### 스마트폰 ↔ Android 태블릿 (Tarkh Continuity)
1. Android Bluetooth 설정에서 스마트폰과 태블릿을 한 번만 페어링합니다.
2. **스마트폰**(연산 호스트)에서: **Continuity(`⇄`)** 아이콘 → **`Host`** → **Bluetooth / BLE 켜기**.
3. **태블릿**(클라이언트)에서: **Continuity(`⇄`)** → **`Client`** → 내 스마트폰 선택(또는 페어링 QR 스캔). 이제 태블릿에서 보내는 모든 채팅 메시지가 스마트폰의 로컬 엔진에서 실행되어 암호화된 Bluetooth를 통해 실시간 스트리밍됩니다! 언제든 **Use local(로컬 사용)**을 탭하면 태블릿 자체 실행으로 전환됩니다.

#### 스마트폰 ↔ PC / 노트북 / Raspberry Pi (`bin/tarkh-bridge.py`)
1. OS Bluetooth 설정에서 스마트폰과 컴퓨터를 한 번만 페어링합니다.
2. 스마트폰에서: **Models → Share → Bluetooth**를 열고 **Bluetooth RFCOMM Bridge**를 켭니다(필요시 **Make visible (Pair PC)** 탭).
3. PC에서 실행합니다(서드파티 의존성 제로 — 순수 Python 3.9+ 표준 라이브러리 사용, Linux에서는 최신 BlueZ 5 D-Bus `ProfileManager1` 사용):
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # 또는 스마트폰의 Bluetooth MAC 주소를 직접 지정:
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. **Web UI (`http://127.0.0.1:8080/`)**와 **OpenAI API (`http://127.0.0.1:8080/v1`)** 모두 다중화된 `TKBT` v1 프레임 스트림 위에서 동일하게 동작합니다(`python3 bin/tarkh-bridge.py --self-test`).

---

## OpenCode 연결하기 (VS Code 통합 터미널 또는 CLI)

> **모바일 속도 향상 팁 (`v1.3.0` 네이티브 Tool Calling):** `"tool_call": true`와 핵심 도구(`shell`, `write`, `read`, `edit`, `webfetch`)만 활성화한 경량 `"tarkh-builder"` 에이전트를 정의하면, 완전한 자율 도구 실행 기능을 유지하면서도 프롬프트 오버헤드를 **약 `7×` 줄일 수 있습니다**! (또는 **Models → Share** 내부에서 **OpenCode**를 탭해 미리 채워진 JSON을 바로 복사할 수 있습니다.)

`~/.config/opencode/opencode.json`에 `tarkh-phone`을 추가하세요:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "tarkh-phone/quanta-local",
  "provider": {
    "tarkh-phone": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Tarkh Phone Compute",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "<PERSISTENT_API_KEY>"
      },
      "models": {
        "quanta-local": {
          "name": "Tarkh On-Device Engine",
          "tool_call": true,
          "limit": { "context": 16384, "output": 4096 }
        }
      }
    }
  },
  "agent": {
    "tarkh-builder": {
      "description": "Lean autonomous coding agent powered by Tarkh (USB-C / Bluetooth)",
      "mode": "primary",
      "model": "tarkh-phone/quanta-local",
      "prompt": "You are Tarkh, an expert coding agent running locally on a smartphone. Use tools concisely and write clean, complete code.",
      "tools": {
        "*": false,
        "shell": true,
        "bash": true,
        "read": true,
        "write": true,
        "edit": true,
        "webfetch": true
      }
    }
  }
}
```

```bash
opencode --agent tarkh-builder
```

---

## Claude Code, Cline, Roo Code, Aider 또는 Continue.dev 연결하기

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

**Claude Code** 연결 (로컬 LiteLLM 브리지 사용):
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 보안 아키텍처

- **`quanta_core`는 외부 공개 소켓을 절대 열지 않습니다**: 항상 `127.0.0.1:8080`에만 바인딩되며, 모든 `/v1/*` 요청에서 `Authorization: Bearer <tk-...>` 헤더를 필수 검증합니다.
- **Bluetooth RFCOMM 브리지는 선택형(opt-in)입니다**: OS 수준의 암호화된 Bluetooth 페어링(Android 12+에서 `BLUETOOTH_CONNECT` 권한 필요)을 요구하며, 종단 간 Bearer API 키를 일관되게 강제 검증합니다.
- **Stop sharing(공유 중지)**을 탭하거나, 모델을 언로드하거나, Tarkh를 종료하면 모든 원격 브리지가 자동으로 즉시 종료됩니다.
