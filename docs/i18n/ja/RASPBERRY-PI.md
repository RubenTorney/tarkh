# Raspberry Pi 5 で動かす Tarkh v2.4.3（`8 GB` & `16 GB` ネイティブ実行 + Pi 4 / 3 / Zero 2 W ゲートウェイ）

**Raspberry Pi 5（`8 GB` または `16 GB`、4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`）** 上で、**Tarkh v2.0** ネイティブ `.tarkh`（`TARKH001`、エキスパート剪定 `0%`、厳密全語彙、**設定不要の自動 `TARKH-MFlashKV-Edge v2`**）をローカル実行できます。**Qwen4-35B-A3B（256E 剪定なし）** は **`128K` コンテキストで KV RAM わずか `70.6 MiB`（スワップ `0`）のまま `7.96 t/s` JSON** を叩き出し、ライブ Desktop では **`pp 21.6 t/s`・`10.58 t/s` 要約** を記録。**MiniCPM5-15B-A2.5B** は持続 **`17.84 tok/s`**（ライブ Desktop **`9.32 t/s` フラット**）を達成します。さらに旧型 Raspberry Pi（`512 MB` の Pi Zero 2 W まで対応）を、Tarkh スマホから **USB-C** または **Bluetooth** で駆動する **24 時間稼働ヘッドレス LAN AI ワークスペース & OpenAI ゲートウェイ**（**`256K` リモートコンテキスト**・**クリーン終了処理**対応）に変えることもできます。

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Raspberry Pi 5 および Galaxy S24 Ultra マルチコンテキスト速度ベンチマーク" />
</p>

---

## Tarkh v2.4.3 & TarkhOS v0.2 アップデート (Raspberry Pi 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos) 実測: `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` vs v0.1, `Throt=0x0`)**。Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**。
- **`MiniCPM5-15B-S` (`3.66 GiB`) & `Inkling-2-Mini-S` (`5.79 GiB`)**: TarkhOS v0.2 実測: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**。

---

## 1. Raspberry Pi 5 `8 GB` 対 `16 GB` 互換性ガイド

Tarkh v2.0 は **Quanta ホットエキスパート RAM プール** と **`TARKH-MFlashKV-Edge v2`**（`Block-16 BinKV-Q4` + `4 KiB` アライン非リンク退避 + **Lazy Geometric KV**、`0-ULP` ビット厳密）によりボードの実 `MemAvailable` へ自動適応します——**CLI フラグは一切不要です**：

| ボード | 推奨 Tarkh v2.0 `.tarkh` 主力モデル | メモリ動作 | ハイライト |
|---|---|---|---|
| **Raspberry Pi 5（`8 GB`）** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB`）· **`Nanbeige4.3-3B-Tarkh-v2`**（`1.65 GiB`） | MiniCPM5 と Nanbeige は **100% RAM 常駐**（スワップ `0`）；自動 **Quanta ホットエキスパート RAM プール** + **`TARKH-MFlashKV-Edge v2`**（KV RAM `-84%` 〜 `-90.3%`）により `Inkling-2-Mini`（`6.63 GiB`）や `Qwen4-35B`（`8.79 GiB`）も OOM スラッシングなしで安全稼働 | **`12.04–17.84 t/s`**（`MiniCPM5`）· **`9.32 t/s`** フラット実機 Desktop · **`16/16`** ツール呼出（`Nanbeige`） |
| **Raspberry Pi 5（`16 GB`）** | **全 4 凍結主力モデル対応**：**`Qwen4-35B-A3B`**（`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`）、**`Inkling-2-Mini`**（`6.63 GiB`）、**`MiniCPM5-15B`**（`4.04 GiB`）、**`Nanbeige4.3-3B`**（`1.65 GiB`） | **100% RAM 常駐**（スワップ `0`、Quanta プール自動バイパス）+ 自動 **`TARKH-MFlashKV-Edge v2`** + NVMe/SD `.kvcache` プレフィックスキャッシュ（**`34.9 ms` 復元**、TTFT `49.2×` 高速化） | **`Qwen4-35B`**：**`7.96 t/s` JSON @ `128K`（`kv 70.6 MiB`、スワップ `0`）** · `pp 21.6 t/s`、**`10.58 t/s`** ライブ要約 · `128K` まで `pp 20.9` フラット · Prompt-Lookup **`19.93 t/s`**（`+87.5%`） |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | ヘッドレス **`tarkh-desktop v2.0`** + `tarkh-bridge` クライアント（Tarkh スマホと USB-C / Bluetooth 接続） | `< 6 MiB` RSS（`1.7 MiB` 静的 musl Rust バイナリ）· クリーン終了処理 | スマホ駆動のフル Web UI + `256K` リモートコンテキスト + LAN OpenAI ゲートウェイ（`:4173` / `:8081`） |

---

## 2. 検証済み Raspberry Pi 5 ベンチマーク（`Tarkh v2.0`、`Cortex-A76 2.4 GHz`、`4T DOTPROD`）

### A. 実機 Tarkh Desktop ストリーミング & `MFlashKV-Edge v2`（`128K`）

| モデル（剪定 `0%` `.tarkh`） | 検証済みライブ & `MFlashKV-Edge v2` スループット | 備考 |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`**（`8.79 GiB*`） | **`128K` `MFlashKV-Edge v2`：`7.96 t/s` JSON（`kv 70.6 MiB`、スワップ `0`）** · ライブ Desktop **`pp 21.6 t/s`** / **`10.58 t/s`** 要約 | 剪定 0% 256E · `0-ULP` 一致 · Vault-7 `pread` `95.6×` 削減 · Lazy Vision 起動 `0 ms`/`0 MiB` |
| **`Qwen4-35B-A3B-Tarkh-v2`**（`K=6 + EMNLP 2026 Eq. 4`） | **`24.00 t/s`** Q1 `pp`（`+48%`）· **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** 純 `B=1` デコード | **`GSM8K-50 = 94.0%`** & **`26/26（100% TC16 + Math10）`** を検証（ナイーブ版 `25/26`） |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB`） | **`9.32 t/s` フラット** | 滑らかなライブ Desktop UI ストリーミング（**8 GB** & **16 GB** Pi 5 の両方に適合！） |

### B. 透明ベンチマーク規約 v2.0 スイート（`temp=0.0`、厳密全語彙、`3/3` Needle）

| 主力モデル（`.tarkh`、剪定 `0%`） | 通常 `B=1` デコード / プリフィル | ロスレス投機ピーク / 持続 | マルチコンテキスト拡張（`3/3` Needle） | レポート |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`**（`4.04 GiB`） | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** 持続（`EAGLE-3 Tree-5`、`0 majflt`） | **`4K` tok** @ **`17.84 t/s`**（`pp 31.9`、`3/3` PASS） | — |
| **`Qwen4-35B-A3B`**（`8.79 GiB*`） | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** コード / **`9.17 t/s`** JSON（`DF2` / `E3`） | **`128K` tok** @ **`7.96 t/s` JSON**（`kv 70.6 MiB`、スワップ `0`；MFlashKV 前 `4.87 t/s`；**`pp 20.9` 100% フラット**） | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`**（`6.63 GiB`） | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`**（`acc 72%`、`0 majflt`） | `216` tok @ `5.76 t/s`（`3/3` PASS） | — |
| **`Nanbeige4.3-3B`**（`1.65 GiB`） | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON（`0 majflt`） | **`2,468` tok** @ `2.46 t/s`（`3/3` PASS） | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **ロスレス Prompt-Lookup サフィックス照合（コード編集・リファクタリング）**：Raspberry Pi 5 上で **`10.63 → 19.93 tok/s`（`+87.5%`、`100%` ビット厳密）**！
- **永続 `.kvcache` プレフィックス復元（`TKVC0001`）**：NVMe/SD から **`34.9 ms`** でマルチターン文脈を復元（**TTFT `49.2×` 高速化**、`TARKH-MFlashKV-Edge v2` との `0-ULP` 相互運用を検証済み）。
- **ネイティブ Qwen4 Lazy Vision（`mmproj-Qwen4-35B-A3B-Q8_0.gguf`、`0.57 GiB`、27L ViT）**：初回画像送信まで **起動・待機 `0 ms` / `0 MiB`**（Pi 5 での `256×256` 画像エンコードは `2.93 s`）。

---

## 3. 方式 A — Raspberry Pi 5（`8 GB` & `16 GB`）ネイティブローカル推論

### ステップ 1 — `quanta_core` をネイティブコンパイル（`Cortex-A76 DOTPROD`）
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*（ヒント：`echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` で CPU ガバナを `performance` に設定し、公式 Raspberry Pi Active Cooler の装着を推奨します。）*

### ステップ 2 — Hugging Face から Tarkh v2.0 `.tarkh` 主力モデルを取得
- **Qwen4-35B-A3B**（`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + 任意 `586 MiB` `mmproj`）：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B**（`4.04 GiB` + `29 MiB` `EAGLE-3`、**8 GB & 16 GB** Pi 5 に最適）：[`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini**（`6.63 GiB` + `210 MiB` `DFLASH-2`）：[`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B**（`1.65 GiB` + `264 MiB` `DFLASH-2`、`16/16` ツール呼出）：[`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### ステップ 3 — `quanta_core --serve` + `tarkh-desktop v2.0` を起動
*（`TARKH-MFlashKV-Edge v2` と Quanta ホットエキスパート RAM プールは **100% 自動有効化**されます——KV 退避フラグは不要です！対話型 **Tarkh CLI** は **近日公開 (TBA)** のため、v2.0 では `quanta_core --serve` と `tarkh-desktop` または任意の OpenAI クライアントを組み合わせてご利用ください。）*
```bash
# 例 1：MiniCPM5-15B-A2.5B（Pi 5 8 GB・16 GB の両方で 100% RAM 常駐）
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# 例 2：Qwen4-35B-A3B（Pi 5 16 GB で全 RAM 常駐、8 GB では自動 Quanta Pool + MFlashKV-Edge v2）
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Tarkh Desktop v2.0 を起動（1.7 MiB Pure Rust UI + 1 クリックバンドル + Web 検索 V2 + LAN OpenAI ゲートウェイ）：
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-ja-live.png" width="90%" alt="Raspberry Pi 5 上で動作する Tarkh Desktop v2.0" />
</p>

- **ワークスペース UI**：`http://raspberrypi.local:4173/`（LAN バインド時は自動生成された `--server-token` で保護）
- **OpenAI ゲートウェイ**：`http://raspberrypi.local:8081/v1` — **OpenCode、Claude Code、Cline / Roo、Home Assistant** およびあらゆる OpenAI SDK に対応。

---

## 4. 方式 B — 1 コマンド導入ヘッドレスクライアント & LAN ゲートウェイ（Pi 2 / 3 / 4 / 5 / Zero 2 W）

任意の Raspberry Pi を、Tarkh スマホから **USB-C**（推奨）または **Bluetooth Classic SPP** で駆動する **24 時間 LAN AI ゲートウェイ & `tarkh-desktop` ワークスペース** に変えます：

```bash
# USB-C プラグ＆プレイ（スマホ接続時に自動再接続・Bluetooth 不要）
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# または Bluetooth Classic SPP（BlueZ 有効時）
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# インストール確認
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### 任意の Linux PC から Raspberry Pi 用静的バイナリをクロスビルド
```bash
./bin/build-desktop-release.sh dist/desktop-v2.0
```
`rustup`（`rustc` + 同梱 `rust-lld`）のみで `x86_64`、`aarch64`（Pi 5/4/3 64-bit）、`armv7`（Pi 2/3/Zero 2 W 32-bit）向けの Pure Rust 静的 musl バイナリ（`~1.7 MiB`、外部クレートゼロ）を生成します。

---

## 5. Raspberry Pi ベンチマークを共有する

各種 Pi 5 冷却構成・NVMe HAT・8 GB / 16 GB ボード向けの Tarkh v2.0 自動プロファイル較正にご協力ください：
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
出力された匿名化 JSON を [ハードウェアベンチマーク報告フォーム](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) へ送信してください。
