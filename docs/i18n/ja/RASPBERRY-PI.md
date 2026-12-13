# Raspberry Pi 上での Tarkh（Pi 5 ネイティブ 16 GB + Pi 4 / Pi 3 / Pi 2 / Zero 2 W クライアント）

**16 GB Raspberry Pi 5** 上で **`Qwen4-35B-A3B`（`0%` プルーニング `256E-Unpruned`）を最大 `15.20 tok/s`**、**`Nanbeige4.3-3B Tarkh Boost`（`44L` ループ + DFlash2）を `6.61 tok/s`** でネイティブ実行できます。あるいは、あらゆる Raspberry Pi（`512 MB` の Pi Zero 2 W まで対応）を、**USB-C** または **Bluetooth Classic SPP** 経由で Tarkh スマートフォンから計算資源の供給を受ける **24/7 ヘッドレス LAN AI ワークスペース＆ OpenAI ゲートウェイ** として活用できます。

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB で 0% プルーニング Qwen4-35B-A3B を 14.41 tok/s でライブストリーミングする様子（quanta_core v6.3）" />
  </a><br/>
  <sub><b>Raspberry Pi 5（16 GB）· 1.0× ライブ SSE キャプチャ</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + ネイティブ MTP がライブ HTTP SSE で <code>14.41 tok/s</code> ストリーミング（TTFT <code>0.32 s</code>、MTP 受容率 <code>77.5%</code>、CLI ピーク <code>15.20 tok/s</code>、スワップ <code>0</code>、<code>2400 MHz</code>） · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">1.0× テレメトリ MP4 を再生</a></sub>
</p>

---

## 対応ボードとプリビルド済み静的バイナリ（`v1.3.0`）

`tarkh-desktop v1.3.1` は Pure Rust `std`（外部クレートゼロ）で記述されており、ライブ **`⚡ KV Cache %`** テレメトリを備えつつ glibc バージョン依存のない **100% 静的 musl `<700 KB` バイナリ（約 `6 MiB RSS`）** にコンパイルされます：

| Raspberry Pi OS | アーキテクチャ | プリビルドバイナリ | サイズ |
|---|---|---|---:|
| **64-bit**（Pi 5、Pi 4、Pi 3、Zero 2 W） | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32-bit**（Pi 2、Pi 3、Pi 4、Zero 2 W） | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **ブリッジ（全 Pi 対応）** | Pure Python 3 | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## オプション A — Raspberry Pi 5（16 GB）での `Qwen4-35B-A3B` & `Nanbeige4.3-3B` ネイティブローカル推論

**16 GB Raspberry Pi 5**（4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` @ `2.4 GHz`、`performance` ガバナー）上で、**`quanta_core`** と `tarkh-desktop v1.3.1` を直接コンパイルして実行します — **スマートフォンも Bluetooth も不要です**：

```bash
# 1. Pi 5 上でネイティブ ARMv8.2+DOTPROD quanta_core（v6.3 エンジン）をコンパイル
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. ピーク速度重視：0% プルーニング Qwen4-35B-A3B-256E + ネイティブ MTP（CLI ピーク 15.20 tok/s · v6.3）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. または Tier-1 0-ULP ロスレス Qwen4-35B-A3B-256E（フル K=8、最大 11.69 tok/s）
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. または Nanbeige4.3-3B Tarkh Boost（44 層ループ、0% プルーニング、2.46 GiB）+ DFlash2（6.61 tok/s、0-ULP）を起動
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Tarkh Desktop v1.3.0 UI + LAN OpenAI ゲートウェイを起動（684 KB 静的 musl バイナリ）
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Hugging Face から Pi 5 用モデルを直接ダウンロード：
- **`Qwen4-35B-A3B`（`256E-Unpruned-v2` + `Dec-7 Q40All` MTP）**：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost`（`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`）**：[`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Raspberry Pi 5 実測ベンチマーク（16 GB、`2.4 GHz`、ページフォルト `0`、`throttled=0x0`）

#### 1. `Qwen4-35B-A3B`（`256E-Unpruned`、`0%` プルーニング）— ピーク対決＆ `v6.3` Turbo の高速化

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Raspberry Pi 5 における 0% プルーニング Qwen4-35B-A3B の quanta_core v4 から v6.3 への速度推移" />
</p>

`v6.3` は `v5`（`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT、2 スイープ DeltaNet WY コミット、ゼロ RAM 融合 `HC=4` ミックス）をベースに、全 344 個の `Q4_0` 密行列にわたる **連続ブロックインターリーブ ARMv8.2 DOTPROD カーネル**、**感度重み付け Flat-6 MoE ルーティング（`--moe-layer-k 6,6,6`）**、**3 段階遅延 `lm_head`（`16K → 64K → 248K`）**、および **完全な HTTP サーバー MTP プロンプト KV 同期 + アクティブスレッドプールスピニング** を追加しています：

| 構成（Pi 5 16 GB 上の `Qwen4-35B-A3B`） | プルーニング | プリフィル | デコード (`tok/s`) | 投機 / 受容率 | RAM (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP（`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`）** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(CLI ピーク · `v4` 比 `+95%`)* · **`14.41 tok/s`** *(ライブ SSE)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` スワップ) |
| **`256E-Unpruned` + `v5` MTP Tier-2（`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`）** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(ライブデスクトップ)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2（`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`）** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP`（`P3_JSON`、フル `K=8`）** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`v4` 比 `+18.1%`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP`（英語 4 プロンプト平均、フル `K=8`）** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`v4` `7.78` 比 `+20.2%`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **ネイティブ Vision `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, 27L ViT) | — | — | **`2.93 s`** *(`4.64 s` から短縮、`1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B`（`22×2=44L` ループ、`0%` プルーニング）— `v4.1` Mobile-GSQ-Q4_0 + DFlash2（`0-ULP` ロスレス）

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Raspberry Pi 5 における Nanbeige4.3-3B Tarkh Boost の実測速度" />
</p>

| モデル / モード（Pi 5 16 GB 上の `Nanbeige4.3-3B`） | プロンプトプリフィル | デコード (`tok/s`) | 検証時間 / ラウンド | RAM (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Code, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(ウォーム, `acc=66.4%`, `v1 B=1` 比 **`3.46×`**)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` df2 起動) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, 高難度散文, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(ウォーム `acc=40.0%`, 固定 `k=7` 比 **`+66%`**)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (`v4.1` `B=1` ベースライン, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`v1` 比 `+29.8%`)* | — | `2.46 GiB` (`0` majflt) |

---

## オプション B — 1 コマンドでのクライアント＆ LAN ゲートウェイ導入（Pi 2 / 3 / 4 / 5 / Zero 2 W）

**USB-C**（Pi 上で Bluetooth を無効のままにしたい場合に推奨）または **Bluetooth Classic SPP** を介して Tarkh スマートフォンと接続し、任意の Raspberry Pi を **ヘッドレス LAN OpenAI ゲートウェイ + `tarkh-desktop` ワークスペース** に変えます：

```bash
# USB-C プラグ＆プレイ（スマホを挿すたびに自動再接続；Bluetooth 不要）
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# または Bluetooth Classic SPP（BlueZ を明示的に有効化している Pi のみ）
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

インストール後すぐに動作検証を行います：

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### USB-C 有線モード（最小レイテンシ＆無線オーバーヘッドゼロ）

Android スマートフォンを Raspberry Pi の任意の USB ポートに接続します（初回のみスマートフォン側で **USB デバッグ** を有効にし、RSA 許可プロンプトを承認してください）：

```bash
# 組み込みのゼロバッファリング SSE TCP リレー経由でスマートフォンの計算力を LAN 全体に公開：
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Tarkh Desktop UI + LAN OpenAI ゲートウェイを起動：
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **ワークスペース UI**：`http://raspberrypi.local:4173/`
- **OpenAI API**：`http://raspberrypi.local:8080/v1`（直接ブリッジ）または `http://raspberrypi.local:8081/v1`（ゲートウェイ）
- **OpenCode、Claude Code、Cline、Home Assistant Extended OpenAI Conversation、curl**、およびあらゆる OpenAI SDK と互換性があります。

### 任意の Linux PC からプリビルド済み静的 Pi バイナリをビルドする

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

必要なのは `rustup`（`rustc` + 同梱 `rust-lld`）のみで、外部の C クロスコンパイルツールチェーンなしに `x86_64`（`700 KB`）、`aarch64`（`684 KB`）、`armv7`（`659 KB`）向けの静的 musl バイナリを生成できます。
