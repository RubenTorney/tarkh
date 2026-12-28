# Raspberry Pi 5에서 Tarkh v2.4.3 실행하기 (`8 GB` & `16 GB` 네이티브 + Pi 4 / 3 / Zero 2 W 게이트웨이)

**Raspberry Pi 5 (`8 GB` 또는 `16 GB`, 4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`)**에서 네이티브 `.tarkh` 포맷(**`TARKH001`, 전문가 프루닝 `0%`, 전체 어휘 정밀, 무설정 자동 `TARKH-MFlashKV-Edge v2`**)으로 **Tarkh v2.0**을 로컬 실행하세요. **Qwen4-35B-A3B (256E 무프루닝)**은 **`128K` 컨텍스트에서 단 `70.6 MiB` KV RAM(스왑 `0`)으로 `7.96 t/s` JSON**과 **`pp 21.6 t/s`, 라이브 Desktop 요약 `10.58 t/s`**를 달성하며, **MiniCPM5-15B-A2.5B**는 지속 **`17.84 tok/s`**(라이브 Desktop 평탄 `9.32 t/s`)를 기록합니다. 또한 구형 Raspberry Pi(`512 MB` Pi Zero 2 W 포함)를 **USB-C** 또는 **블루투스**로 Tarkh 스마트폰에 연결해 **`256K` 원격 컨텍스트**와 **깔끔한 Desktop 종료**를 지원하는 **24/7 헤드리스 LAN AI 워크스페이스 & OpenAI 게이트웨이**로 활용할 수도 있습니다.

<p align="center">
  <img src="../../../reports/v2/i18n/ko/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Raspberry Pi 5 및 Galaxy S24 Ultra 멀티 컨텍스트 속도 벤치마크" />
</p>

---

## Tarkh v2.4.3 & TarkhOS v0.2 업데이트 (Raspberry Pi 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos) 실측: `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` vs v0.1, `Throt=0x0`)**. Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**.
- **`MiniCPM5-15B-S` (`3.66 GiB`) & `Inkling-2-Mini-S` (`5.79 GiB`)**: TarkhOS v0.2 실측: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**.

---

## 1. Raspberry Pi 5 `8 GB` vs `16 GB` 호환성 가이드

Tarkh v2.0은 **Quanta Hot-Expert RAM Pool**과 **`TARKH-MFlashKV-Edge v2`**(`Block-16 BinKV-Q4` + `4 KiB` 정렬 비연결 스필 + **Lazy Geometric KV**, `0-ULP` 비트 정밀)를 통해 보드의 실제 `MemAvailable`에 자동 적응합니다 — **CLI 플래그 불필요**:

| 보드 | 권장 Tarkh v2.0 `.tarkh` 챔피언 | 메모리 동작 | 주요 성능 |
|---|---|---|---|
| **Raspberry Pi 5 (`8 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) · **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) | MiniCPM5 & Nanbeige **100% 전체 RAM 상주**(스왑 `0`); 자동 **Quanta Hot-Expert RAM Pool** + **`TARKH-MFlashKV-Edge v2`**(KV RAM `-84%`~`-90.3%`)로 `Inkling-2-Mini`(`6.63 GiB`)와 `Qwen4-35B`(`8.79 GiB`)도 OOM 스래싱 없이 안전 구동 | **`12.04–17.84 t/s`** (`MiniCPM5`) · 라이브 Desktop 평탄 **`9.32 t/s`** · **`16/16`** 도구 호출 (`Nanbeige`) |
| **Raspberry Pi 5 (`16 GB`)** | **동결 챔피언 4종 전체**: **`Qwen4-35B-A3B`** (`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`), **`Inkling-2-Mini`** (`6.63 GiB`), **`MiniCPM5-15B`** (`4.04 GiB`), **`Nanbeige4.3-3B`** (`1.65 GiB`) | **100% 전체 RAM 상주**(스왑 `0`, Quanta Pool 자동 바이패스) + 자동 **`TARKH-MFlashKV-Edge v2`** + NVMe/SD `.kvcache` 프리픽스 캐싱(**`34.9 ms` 복원**, TTFT `49.2×` 단축) | **`Qwen4-35B`**: **`7.96 t/s` JSON @ `128K` (`kv 70.6 MiB`, 스왑 `0`)** · `pp 21.6 t/s`, 라이브 요약 **`10.58 t/s`** · `128K`까지 `pp 20.9` 평탄 · Prompt-Lookup **`19.93 t/s`** (`+87.5%`) |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | 헤드리스 **`tarkh-desktop v2.0`** + `tarkh-bridge` (USB-C / 블루투스로 Tarkh 폰 연결) | `< 6 MiB` RSS (`1.7 MiB` 정적 musl Rust 바이너리) · 깔끔한 Desktop 종료 | 스마트폰 구동 풀 Web UI + `256K` 원격 컨텍스트 + LAN OpenAI 게이트웨이 (`:4173` / `:8081`) |

---

## 2. 검증된 Raspberry Pi 5 벤치마크 (`Tarkh v2.0`, `Cortex-A76 2.4 GHz`, `4T DOTPROD`)

### A. 실제 라이브 Tarkh Desktop 스트리밍 & `MFlashKV-Edge v2` (`128K`)

| 모델 (`0%` 프루닝 `.tarkh`) | 검증된 라이브 & `MFlashKV-Edge v2` 처리량 | 비고 |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) | **`128K` `MFlashKV-Edge v2`: `7.96 t/s` JSON (`kv 70.6 MiB`, 스왑 `0`)** · 라이브 Desktop **`pp 21.6 t/s`** / 요약 **`10.58 t/s`** | 256E 무프루닝 · `0-ULP` 동등성 · Vault-7 `pread` `95.6×` 절감 · Lazy Vision 부팅 `0 ms`/`0 MiB` |
| **`Qwen4-35B-A3B-Tarkh-v2`** (`K=6 + EMNLP 2026 Eq. 4`) | **`24.00 t/s`** Q1 `pp` (`+48%`) · **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** 순수 `B=1` 디코드 | **`GSM8K-50 = 94.0%`** 및 **`26/26 (100% TC16 + Math10)`** 검증 (기본 `25/26` 대비) |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | **`9.32 t/s` 평탄** | 매끄러운 지속 라이브 Desktop 스트리밍 (**8 GB** & **16 GB** Pi 5 모두 쾌적!) |

### B. 투명 벤치마크 프로토콜 v2.0 스위트 (`temp=0.0`, 전체 어휘 정밀, `3/3` Needle)

| 챔피언 (`.tarkh`, `0%` 프루닝) | 기본 `B=1` Decode / Prefill | 무손실 추측 피크 / 지속 | 멀티 컨텍스트 확장 (`3/3` Needle) | 보고서 |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** 지속 (`EAGLE-3 Tree-5`, `0 majflt`) | **`4K` tok** @ **`17.84 t/s`** (`pp 31.9`, `3/3` PASS) | — |
| **`Qwen4-35B-A3B`** (`8.79 GiB*`) | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** 코드 / **`9.17 t/s`** JSON (`DF2` / `E3`) | **`128K` tok** @ **`7.96 t/s` JSON** (`kv 70.6 MiB`, 스왑 `0`; MFlashKV 이전 `4.87 t/s`; **`pp 20.9` 100% 평탄**) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`** (`6.63 GiB`) | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`** (`acc 72%`, `0 majflt`) | `216` tok @ `5.76 t/s` (`3/3` PASS) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB`) | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` PASS) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **무손실 Prompt-Lookup 접미사 매처 (코드 편집 & 리팩터링)**: Raspberry Pi 5에서 **`10.63 → 19.93 tok/s` (`+87.5%`, `100%` 비트 동일)**!
- **영구 `.kvcache` 프리픽스 복원 (`TKVC0001`)**: NVMe/SD에서 **`34.9 ms`** 만에 멀티턴 컨텍스트 복원(**TTFT `49.2×` 단축**), `TARKH-MFlashKV-Edge v2`와 `0-ULP` 상호운용 검증.
- **네이티브 Qwen4 Lazy Vision (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB`, 27L ViT)**: 첫 이미지 전송 전까지 **부팅·유휴 `0 ms` / `0 MiB`** (Pi 5에서 `256×256` 인코드 `2.93 s`).

---

## 3. 옵션 A — Raspberry Pi 5 (`8 GB` & `16 GB`) 네이티브 로컬 추론

### 1단계 — `quanta_core` 네이티브 컴파일 (`Cortex-A76 DOTPROD`)
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*(팁: `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor`로 CPU 거버너를 `performance`로 설정하고 공식 Raspberry Pi Active Cooler를 사용하세요.)*

### 2단계 — Hugging Face에서 Tarkh v2.0 `.tarkh` 챔피언 다운로드
- **Qwen4-35B-A3B** (`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + 선택형 `586 MiB` `mmproj`): [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B** (`4.04 GiB` + `29 MiB` `EAGLE-3`, **8 GB & 16 GB** Pi 5 최적): [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini** (`6.63 GiB` + `210 MiB` `DFLASH-2`): [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B** (`1.65 GiB` + `264 MiB` `DFLASH-2`, `16/16` 도구 호출): [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### 3단계 — `quanta_core --serve` + `tarkh-desktop v2.0` 실행
*(`TARKH-MFlashKV-Edge v2`와 Quanta Hot-Expert RAM Pool은 **100% 자동 활성화**되며 KV 스필 플래그가 필요 없습니다! 대화형 **Tarkh CLI**는 향후 릴리스에서 **추후 공개 예정(TBA)**이므로 v2.0에서는 `quanta_core --serve`와 `tarkh-desktop` 또는 OpenAI 호환 클라이언트를 사용하세요.)*
```bash
# 예시 1: MiniCPM5-15B-A2.5B (Pi 5 8 GB 및 16 GB 모두 100% RAM 상주)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# 예시 2: Qwen4-35B-A3B (16 GB Pi 5 전체 RAM, 8 GB Pi 5는 자동 Quanta Pool + MFlashKV-Edge v2)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Tarkh Desktop v2.0 실행 (1.7 MiB 순수 Rust UI + 원클릭 번들 + 웹 검색 V2 + LAN OpenAI 게이트웨이):
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-ko-live.png" width="90%" alt="Raspberry Pi 5에서 실행 중인 Tarkh Desktop v2.0 (한국어)" />
</p>

- **워크스페이스 UI**: `http://raspberrypi.local:4173/` (LAN 바인딩 시 자동 생성 `--server-token`으로 보호)
- **OpenAI 게이트웨이**: `http://raspberrypi.local:8081/v1` — **OpenCode, Claude Code, Cline / Roo, Home Assistant** 및 모든 OpenAI SDK와 호환.

---

## 4. 옵션 B — 명령 1줄 헤드리스 클라이언트 & LAN 게이트웨이 (Pi 2 / 3 / 4 / 5 / Zero 2 W)

모든 Raspberry Pi를 **USB-C**(권장) 또는 **블루투스 Classic SPP**로 Tarkh 스마트폰과 연결된 **24/7 LAN AI 게이트웨이 & `tarkh-desktop` 워크스페이스**로 전환하세요:

```bash
# USB-C 플러그 앤 플레이 (폰 연결 시 자동 재연결, 블루투스 불필요)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# 또는 블루투스 Classic SPP (BlueZ 활성화 시)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# 설치 검증
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Linux PC에서 정적 Raspberry Pi 바이너리 크로스 빌드
```bash
./bin/build-desktop-release.sh dist/desktop-v2.0
```
`rustup`(`rustc` + 내장 `rust-lld`)만으로 `x86_64`, `aarch64`(Pi 5/4/3 64비트), `armv7`(Pi 2/3/Zero 2 W 32비트)용 순수 Rust 정적 musl 바이너리(`~1.7 MiB`, 외부 크레이트 0)를 생성합니다.

---

## 5. Raspberry Pi 벤치마크 공유하기

다양한 Pi 5 쿨링 구성, NVMe HAT, 8 GB / 16 GB 보드의 Tarkh v2.0 자동 프로필 보정에 동참해 주세요:
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
출력된 익명 JSON을 [하드웨어 벤치마크 보고서](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml)로 제출해 주세요.
