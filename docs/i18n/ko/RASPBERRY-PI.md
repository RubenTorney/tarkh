# Raspberry Pi에서 Tarkh 실행하기 (Pi 5 네이티브 16 GB + Pi 4 / Pi 3 / Pi 2 / Zero 2 W 클라이언트)

**16 GB Raspberry Pi 5**에서 **`Qwen4-35B-A3B`(`0%` 프루닝 `256E-Unpruned`)를 최대 `15.20 tok/s`**, **`Nanbeige4.3-3B Tarkh Boost`(`44L` 루프 + DFlash2)를 `6.61 tok/s`**로 네이티브 구동하거나 — 어떤 Raspberry Pi(`512 MB` Pi Zero 2 W 포함)든 **USB-C** 또는 **Bluetooth Classic SPP**를 통해 Tarkh 스마트폰의 연산을 받아 동작하는 **24/7 헤드리스 LAN AI 워크스페이스 및 OpenAI 게이트웨이**로 전환할 수 있습니다.

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB에서 0% 프루닝 Qwen4-35B-A3B를 14.41 tok/s로 실시간 스트리밍하는 화면 (quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · 1.0× 실시간 SSE 캡처</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + 네이티브 MTP 실시간 HTTP SSE 스트리밍 <code>14.41 tok/s</code>(TTFT <code>0.32 s</code>, MTP 수락률 <code>77.5%</code>, CLI 최고 <code>15.20 tok/s</code>, 스왑 <code>0</code>, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">1.0× 텔레메트리 MP4 보기</a></sub>
</p>

---

## 지원 보드 및 프리빌드 정적 바이너리 (`v1.3.1`)

`tarkh-desktop v1.3.1`은 순수 Rust `std`(외부 크레이트 제로)로 작성되어 실시간 **`⚡ KV Cache %`** 텔레메트리를 제공하고 glibc 버전 종속성이 전혀 없는 **100% 정적 musl `<700 KB` 바이너리(약 `6 MiB RSS`)**로 컴파일됩니다:

| Raspberry Pi OS | 아키텍처 | 프리빌드 바이너리 | 용량 |
|---|---|---|---:|
| **64비트** (Pi 5, Pi 4, Pi 3, Zero 2 W) | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32비트** (Pi 2, Pi 3, Pi 4, Zero 2 W) | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **브리지 (모든 Pi 지원)** | 순수 Python 3 | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## 옵션 A — Raspberry Pi 5 (16 GB)에서 `Qwen4-35B-A3B` & `Nanbeige4.3-3B` 네이티브 로컬 추론

**16 GB Raspberry Pi 5**(4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` @ `2.4 GHz`, `performance` 거버너)에서 **`quanta_core`**와 `tarkh-desktop v1.3.1`을 직접 컴파일해 실행합니다 — **스마트폰도 Bluetooth도 필요하지 않습니다**:

```bash
# 1. Pi 5에서 네이티브 ARMv8.2+DOTPROD quanta_core (v6.3 엔진) 컴파일
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. 최고 속도 챔피언: 0% 프루닝 Qwen4-35B-A3B-256E + 네이티브 MTP (CLI 최고 15.20 tok/s · v6.3)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. 또는 Tier-1 0-ULP 무손실 Qwen4-35B-A3B-256E (전체 K=8, 최대 11.69 tok/s)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. 또는 Nanbeige4.3-3B Tarkh Boost (44레이어 루프, 0% 프루닝, 2.46 GiB) + DFlash2 (6.61 tok/s, 0-ULP) 실행
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Tarkh Desktop v1.3.0 UI + LAN OpenAI 게이트웨이 실행 (684 KB 정적 musl 바이너리)
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Hugging Face에서 Pi 5용 모델을 바로 다운로드하세요:
- **`Qwen4-35B-A3B` (`256E-Unpruned-v2` + `Dec-7 Q40All` MTP)**: [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost` (`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`)**: [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Raspberry Pi 5 실측 검증 벤치마크 (16 GB, `2.4 GHz`, 페이지 폴트 `0`, `throttled=0x0`)

#### 1. `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` 프루닝) — 최고 성능 대결 및 `v6.3` Turbo 향상

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Raspberry Pi 5에서 0% 프루닝 Qwen4-35B-A3B의 quanta_core v4 대비 v6.3 속도 그래프" />
</p>

`v6.3`은 `v5`(`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT, 2-sweep DeltaNet WY 커밋, 제로 RAM 융합 `HC=4` 믹스)를 기반으로 344개 `Q4_0` 밀집 행렬 전체에 적용되는 **연속 블록 인터리브 ARMv8.2 DOTPROD 커널**, **민감도 가중 Flat-6 MoE 라우팅(`--moe-layer-k 6,6,6`)**, **3단계 지연 `lm_head`(`16K → 64K → 248K`)**, 그리고 **완전한 HTTP 서버 MTP 프롬프트 KV 동기화 + 활성 스레드 풀 스피닝**을 추가했습니다:

| 구성 (Pi 5 16 GB에서의 `Qwen4-35B-A3B`) | 프루닝 | 프리필 | 디코드 (`tok/s`) | 투기적 디코딩 / 수락률 | RAM (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP (`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`)** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(CLI 최고 · `v4` 대비 `+95%`)* · **`14.41 tok/s`** *(라이브 SSE)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` 스왑) |
| **`256E-Unpruned` + `v5` MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(라이브 데스크톱)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (`P3_JSON`, 전체 `K=8`)** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`v4` 대비 `+18.1%`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (영어 4개 프롬프트 평균, 전체 `K=8`)** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`v4` `7.78` 대비 `+20.2%`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **네이티브 Vision `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, 27L ViT) | — | — | **`2.93 s`** *(`4.64 s`에서 단축, `1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B` (`22×2=44L` 루프, `0%` 프루닝) — `v4.1` Mobile-GSQ-Q4_0 + DFlash2 (`0-ULP` 무손실)

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Raspberry Pi 5에서 Nanbeige4.3-3B Tarkh Boost 실측 속도" />
</p>

| 모델 / 모드 (Pi 5 16 GB에서의 `Nanbeige4.3-3B`) | 프롬프트 프리필 | 디코드 (`tok/s`) | 검증 시간 / 라운드 | RAM (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Code, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(웜 상태, `acc=66.4%`, `v1 B=1` 대비 **`3.46×`**)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` df2 부팅) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, 고난도 산문, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(웜 `acc=40.0%`, 고정 `k=7` 대비 **`+66%`**)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (`v4.1` `B=1` 베이스라인, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`v1` 대비 `+29.8%`)* | — | `2.46 GiB` (`0` majflt) |

---

## 옵션 B — 원커맨드 클라이언트 및 LAN 게이트웨이 설치 (Pi 2 / 3 / 4 / 5 / Zero 2 W)

어떤 Raspberry Pi든 **USB-C**(Pi에서 Bluetooth를 비활성화 상태로 유지하려는 경우 권장) 또는 **Bluetooth Classic SPP**를 통해 Tarkh 스마트폰의 연산 능력을 공급받는 **헤드리스 LAN OpenAI 게이트웨이 + `tarkh-desktop` 워크스페이스**로 구성할 수 있습니다:

```bash
# USB-C 플러그 앤 플레이 (스마트폰을 꽂을 때마다 자동 재연결; Bluetooth 불필요)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# 또는 Bluetooth Classic SPP (BlueZ를 의도적으로 활성화한 Pi에서만 사용)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

설치 후 즉시 동작을 검증하세요:

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### USB-C 유선 모드 (최저 지연 시간 및 무선 오버헤드 제로)

Android 스마트폰을 Raspberry Pi의 USB 포트에 연결합니다(최초 1회 스마트폰에서 **USB 디버깅**을 활성화하고 RSA 인증 팝업을 허용하세요):

```bash
# 내장 제로 버퍼링 SSE TCP 릴레이를 통해 스마트폰 연산을 LAN 전체에 노출:
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Tarkh Desktop UI + LAN OpenAI 게이트웨이 실행:
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **워크스페이스 UI**: `http://raspberrypi.local:4173/`
- **OpenAI API**: `http://raspberrypi.local:8080/v1` (직접 브리지) 또는 `http://raspberrypi.local:8081/v1` (게이트웨이)
- **OpenCode, Claude Code, Cline, Home Assistant Extended OpenAI Conversation, curl** 및 모든 OpenAI SDK와 호환됩니다.

### 일반 Linux PC에서 프리빌드 정적 Pi 바이너리 빌드하기

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

`rustup`(`rustc` + 기본 내장 `rust-lld`)만 있으면 외부 C 크로스 컴파일 툴체인 없이도 `x86_64`(`700 KB`), `aarch64`(`684 KB`), `armv7`(`659 KB`) 정적 musl 바이너리를 생성합니다.
