<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh モノクロームアプリアイコン" />
</p>

<h1 align="center">Tarkh — プライベート・オンデバイス AI 推論エンジン、モバイルアプリ、デスクトップ &amp; Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <b>日本語</b> · <a href="../ko/README.md">한국어</a> · <a href="../fr/README.md">Français</a> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh v1.3.1 Android APK をダウンロード"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B モバイルモデル"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B モバイルモデル"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini モバイルモデル"/></a>
</p>

**Tarkh `v1.3.1`** は、ゼロ依存の C++20 ARM64 推論エンジン（`quanta_core/`、`2.2 MiB`）、スイス・モノクロームデザインの Android アプリ（`quanta_app/`、`19.68 MB` スリム ARM64 APK）、インストール不要の組み込み **USB-C Web UI**、**Pure-Rust 製 `tarkh-desktop`（`700–747 KB` 静的バイナリ）**、および **Raspberry Pi 5（16 GB）ネイティブアクセラレーション**で構成される自己完結型のプライベート AI エコシステムです。**4 つのネイティブ C++20 アーキテクチャ**、公式 Unsloth Dynamic 2.0 を上回る厳選された**モバイルモデルギャラリー**、**Vulkan KGSL スワップ不可 UMA RAM ロック（`0.0 MiB` スワップ）**、**USB-C / Bluetooth Continuity** を備え、**クラウド通信も API キーも一切不要**です：

1. **`Nanbeige4.3-3B`（新開発ネイティブ 44 層ループエンジン + Tarkh Boost）** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)：プルーニングなしの `2.46 GiB` `Mobile-GSQ-Q4_0` + `469 MiB` プリパック済み DFlash2 block-8 ドラフター（`0.01 s` 起動、`0-ULP` ロスレス）により、**マクロ平均 `80.42%`**（**Tool-Call `100%`**、**MBPP+ `84.2%`**、**GSM8K `87.3%`**）を達成。Galaxy S24 Ultra で **`19.9 tok/s`**、Raspberry Pi 5 で **`6.61 tok/s`** を記録しています。
2. **`Qwen4-35B-A3B`（0% プルーニング `256E-Unpruned-v2` + ネイティブ Vision + Raspberry Pi 5 `v6.3` Turbo）** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)：標準の **12 GB Galaxy S24 Ultra** 上でライブ品質 **`8.9 / 10`** を達成（`6.06 GiB` Vulkan KGSL ロック + `246 MiB` Dec-7 `SymQ2` MTP → Python **`10.91 tok/s`** / コード編集 **`15.08 tok/s`** `2.21×`）。**Raspberry Pi 5（16 GB）** ネイティブ実行では **`15.20 tok/s` CLI / `14.41 tok/s` ライブ SSE**（`v4` 比 `+95%`、スワップ `0`）を実現し、ネイティブ `quanta_core --mmproj` による **Qwen4 Vision** トグル（`Fixes #6`）も搭載しています。
3. **`MiniCPM5-15B-A2.5B`（0% プルーニング `160E-Hybrid8L-1KChat-v13PV`）** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)：`5.74 GiB` を 100% Vulkan KGSL RAM 内にロック（KLD `-31.0%`、**`8.8 / 10`**）。MSA-2 + `K8V4` により短文 **`24.13 tok/s`** · **`16K` 時 `15.69 tok/s`**（`3.23×`） · **`32K` 時 `12.84 tok/s`** を達成します。
4. **`Inkling-2-Mini`（`128K` RAM 常駐 `Q4_0` KV）** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)：コンパクトな `3.17–3.27 GiB` ループ MoE モデル（`B=1` で `28.5 tok/s`、**`128K` でもディスクスピル `0 MiB` で `19.3 tok/s`**）に加え、オプションの 1 パス LoRA Self-Speculative パック（厳密受容率 `89.5%–92.6%`）を利用できます。
5. **Tarkh モバイルエージェントギャラリー（10 種類以上の学習済み 5B 未満モデル）** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF)：Qwen3、Qwen3.5、Ministral-3、Granite-4.0、Phi-4-mini、Llama-3.2、Gemma-3、SmolLM3、LFM2.5 および `Tarkh-Slides-0.8B`（オフライン PPTX 生成）にわたる蒸留・QAT 学習済みモバイル GGUF（`0.40–5.03 GB`）を収録。同等以下のサイズで公式 Unsloth Dynamic 2.0 を **`+11.6` 〜 `+35.6` TPAI ポイント**上回ります。

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.1 リリースハイライト" />
</p>

---

## `v1.3.0` の新機能

- **ネイティブ `Nanbeige4.3-3B` 44 層ループエンジン（`quanta_core/nanbeige.hpp`）+ Tarkh Boost**：`148× TileQ4_0_4r` NEON SDOT / `i8mm` カーネルとプリパック済み `DF2P` DFlash2 block-8 投機的デコーディング（`0.01 s` 起動、`0-ULP` ロスレス）を備えた 22×2 ループ Transformer（論理 `44` 層）を実装。Galaxy S24 Ultra で **`19.9 tok/s`**（`B=1` 比 `3.67×`）、Raspberry Pi 5 で **`6.61 tok/s`**（`3.46×`）を達成しました。
- **ネイティブ Raspberry Pi 5（16 GB）対応 & `v6.3` Turbo エンジン**：ブロックインターリーブ DOTPROD カーネル、Flat-6 MoE ルーティング、3 段階遅延 `lm_head`、および完全なサーバー側 MTP プロンプト KV 同期により、標準 Pi 5 ARM Cortex-A76（`2.4 GHz`）上で `Qwen4-35B-A3B 256E-Unpruned`（プルーニング `0%`）が CLI ピーク **`15.20 tok/s`**・ライブ HTTP SSE **`14.41 tok/s`**（`0.32 s` TTFT、MTP 受容率 `77.5%–87.5%`、スワップ `0`）に到達。1 コマンドインストーラー [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) と、静的 musl ビルド済み `aarch64`（`684 KB`）および `armv7`（`659 KB`）バイナリを同梱しています。
- **Pure-Rust 製 `tarkh-desktop v1.3.1`（`700 KB` 静的 Linux バイナリ、外部クレートゼロ）**：**リアルタイム `⚡ KV Cache %` テレメトリ**、Think デフォルト OFF、`@file` コンテキスト固定、クリーンな一時フォルダワークスペース分離を備えた 3 ペイン・スイスモノクロームのデスクトップワークスペース＆ OpenAI ゲートウェイ。スマートフォン（USB-C / Bluetooth）、Raspberry Pi 5、またはローカル `quanta_core` にワンクリックで接続できます。
- **強化された組み込み USB-C Web UI + 内蔵モデルギャラリー**：USB-C ケーブルでスマートフォンを PC に接続して `http://127.0.0.1:8080/` を開くだけで利用可能。インストール不要で、丸みを帯びたフローティング・スイスモノクロームバナー、完全なダーク/ライトテーマ切り替え、ブラウザから直接モデルを確認・切り替えできる **11 モデル収録のギャラリー**を備えています。
- **シンプルな 2 モード Tarkh Continuity（`[ Host | Client ]`）**：2 台の Android デバイス（例：Galaxy S24 Ultra → Galaxy Tab）を **Bluetooth Classic SPP / BLE** で接続します。省電力で Wi-Fi テザリングによるバッテリー消費がなく、機内モードでも動作します。
- **`Qwen4-35B` ネイティブ Vision（`quanta_core/qwen4_vision.hpp`、`Fixes #6`）**：27 層 ViT `mmproj-Qwen4-35B-A3B-Q8_0.gguf` を `quanta_core` 内に直接組み込み（Pi 5 での画像エンコードは `2.93 s`）、入力欄にワンタップの Vision アイ・トグルを備えています。
- **Vulkan KGSL スワップ不可 UMA RAM ロック（`--vk-lock`）**：root 化不要の Android 端末上で GPU ドライバの `HOST_CACHED` UMA メモリに `4.5–6.06 GiB` をロックします（`VmSwap = 0.0 MiB`、スループット `+31.5%` 〜 `+53.4%` 向上、TTFT `2.8×–4.5×` 高速化）。
- **マルチターンコンテキスト＆ Web 検索記憶の保持**：Web 検索で得た事実、KV プレフィックスチェックポイント、中断した生成ターンを後続のプロンプトでもそのまま保持し、無駄な再検索を防ぎます。
- **Apple Silicon（macOS / iOS — *実験的ビルド · テスト可能*）**：インプロセス C-ABI（`QuantaCore.xcframework`）を `macos-15` CI 上で全 4 エンジン（`Qwen4`、`MiniCPM5`、`Inkling-2`、`Nanbeige4.3`）についてコンパイル・検証済みです。[docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md) をご覧ください。

---

## 新インターフェース & `1.0×` リアルタイム実測キャプチャ

### 1. ネイティブ Raspberry Pi 5（16 GB）— `Qwen4-35B-A3B`（`256E-Unpruned`、`0%` プルーニング）で CLI `15.20 tok/s` / ライブ SSE `14.41 tok/s`

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB 上で 0% プルーニング Qwen4-35B-A3B を 14.41 tok/s でライブストリーミングする様子（1.0x 等倍速、quanta_core v6.3）" />
  </a><br/>
  <sub><b>Raspberry Pi 5（16 GB）· 1.0× 等倍速ライブ SSE</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> をサーバーライブ <code>14.41 tok/s</code> でストリーミング（TTFT <code>0.32 s</code>、MTP 受容率 <code>77.5%</code>、CLI ピーク <code>15.20 tok/s</code>、スワップ <code>0</code>、<code>2400 MHz</code>） · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">1.0× テレメトリ MP4 を再生</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">v1.3.0 ローンチ動画全編を再生</a></sub>
</p>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Raspberry Pi 5 における 0% プルーニング Qwen4-35B-A3B の quanta_core v4 から v6.3 への高速化" />
</p>

### 2. インストール不要 USB-C Web UI & 組み込みモデルギャラリー（スマートフォンから直接配信）

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI ライトモードと角丸フローティングバナー" /></a><br/>
      <sub><b>USB-C Web UI（ライトモード）</b> — USB-C 経由で提供されるインストール不要のブラウザワークスペース · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">1.0× ライブ MP4 を再生</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI 内蔵モデルギャラリー" /><br/>
      <sub><b>内蔵 Web モデルギャラリー</b> — PC ブラウザから直接 Tarkh モバイルモデルを閲覧・切り替え（<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">ダークモード</a>）</sub>
    </td>
  </tr>
</table>

### 3. Pure-Rust 製 `tarkh-desktop v1.3.1`（`700 KB` 静的バイナリ、`⚡ KV Cache %` テレメトリ搭載）

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 ライトモードと KV Cache テレメトリ" /></a><br/>
      <sub><b>Tarkh Desktop（ライトモード）</b> — 3 ペインワークスペース + ライブ <code>⚡ KV Cache %</code> · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">1.0× ライブ MP4 を再生</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 ダークモード" /><br/>
      <sub><b>Tarkh Desktop（オブシディアン・ダーク）</b> — Pure Rust std、x86_64 <code>700 KB</code> / Pi 5 aarch64 <code>684 KB</code>（<a href="../../../tarkh_desktop/README.md">デスクトップ版ドキュメント</a>）</sub>
    </td>
  </tr>
</table>

### 4. 新 Tarkh Android アプリ UI（`19.68 MB` スリム ARM64 APK）

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 Android モデルハブと RAM 対応ギャラリー" /><br/>
      <sub><b>RAM 対応モデルハブ</b> — 6–24 GB 端末に自動適合し、ライブ機能バッジを表示</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 USB-C および Bluetooth 経由でのコンピュート共有" /><br/>
      <sub><b>コンピュート共有（USB-C &amp; BT）</b> — OpenCode、Cline、Claude Code、Web UI をワンタップ起動</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 オブシディアン・ダークチャット UI" /><br/>
      <sub><b>オブシディアン・ダークワークスペース</b> — オフラインチャット、Vision トグル、PDF/PPTX 書き出し、Continuity</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — 品質・速度ベンチマーク

`quanta_core/nanbeige.hpp` にネイティブ実装（`22×2 = 44` ループ層、`TileQ4_0_4r` + `DF2P` DFlash2 block-8 ドラフター、プルーニング `0%`、`2.46 GiB`）：

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost と公式ベースモデルの 5 ベンチマーク比較" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Samsung Galaxy S24 Ultra における Nanbeige4.3-3B Tarkh Boost の速度（19.9 tok/s）" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Raspberry Pi 5 における Nanbeige4.3-3B Tarkh Boost の速度（6.61 tok/s）" />
    </td>
  </tr>
</table>

---

## Tarkh モバイルエージェントギャラリー vs. 公式 Unsloth Dynamic 2.0

[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) に収録された各コンパクトエージェントは、Tarkh 独自の量子化認識蒸留＆モデルスープパイプラインで学習され、公式 Unsloth Dynamic 2.0 GGUF と直接ベンチマーク比較されています（[`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4) もあわせてご覧ください）：

<p align="center">
  <img src="../../archive/v1/reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh モバイルエージェントギャラリーと公式 Unsloth Dynamic 2.0 のパレートフロンティア比較" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Unsloth Dynamic 2.0 との直接対決ベンチマークスコア" />
    </td>
    <td width="50%">
      <img src="../../archive/v1/reports/tarkh_cross_architecture_proof.svg" width="100%" alt="10 モデルファミリー横断でのクロスアーキテクチャ検証" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../archive/v1/reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides オフライン・エンタープライズ PPTX モデルベンチマーク" />
</p>

---

## モデルラインナップ（Hugging Face と 100% 同期）

### 1. `Nanbeige4.3-3B`（44 層ループ）— [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *（`v1.3.0` 新登場）*

| アーティファクト（HF で公開中） | サイズ | プルーニング | 5 種ベンチ品質（`Macro` / `Tool-Call` / `MBPP+`） | Galaxy S24 Ultra（`--vk-lock`） | Raspberry Pi 5（16 GB） |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% `0-ULP` ロスレス** | `0.01 s` 起動 · `acc 66–77%` | `0.01 s` 起動 · `520 ms` 検証 |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

35B ハイブリッド MoE + Gated DeltaNet + Flash ストリーミング PLE（1.6 億行の n-gram テーブルが RAM `0 MiB`）+ ネイティブ Dec-7 MTP / DFlash2 / ネイティブ Vision（`quanta_core/qwen4_vision.hpp`）：

| モデル / コンパニオン（HF で公開中） | ディスク / 使用 RAM | プルーニング | 品質（`Live` / `Blind PPL`） | S24 Ultra（`quanta_core v1.3.0`） | Raspberry Pi 5（`v6.3` Turbo） |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%`** (`256E`) | **`8.9 / 10`** *(0% プルーニング)* | **`10.91`** Python · **`15.08`** 編集 (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** ライブ SSE (`0` スワップ) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` @ `64K`** | 8–16 GB ARM64 に対応 |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | 16 GB スマホ / GPU / Apple Silicon | RTX 3090 で `132.6–168.0 tok/s` |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% ビット完全一致** | **`10.91`** Python · **`15.08`** 編集 (`-218 MiB`) | 推奨モバイル MTP ドラフター |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% ビット完全一致** | `1.92×` CPU | Pi 5 **`15.20 tok/s`** (`87.5%` 受容 · `23.6 ms` ドラフト) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | ネイティブ Vision / DF2 | ワンタップ Vision (`Fixes #6`) · `2.02×` DF2 | Pi 5 256×256 ViT エンコード **`2.93 s`** |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| モデル / コンパニオン（HF で公開中） | サイズ / 使用 RAM | プルーニング / `K` | ブラインド KLD | S24 Ultra 短文 / `16K` / `32K`（`0` スワップ） | ライブ品質 | 対象デバイス |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **12 GB フラッグシップ — コーディング & `32K` 王者** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **12 GB スマホ — 純粋ピーク速度重視** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | 先読み予測 | 2 層エキスパートプリフェッチャー | ロスレス | オプションのストリーミングプリフェッチャー |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| モデル / コンパニオン（HF で公開中） | サイズ | プルーニング / `K` | ブラインド KLD / Top-1 | S24 Ultra `4K`（`B=1` / `pp256`） | S24 Ultra `128K`（`0` スピル） | 対象デバイス |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(空き `5.18 GiB`)* | **6–12 GB スマホ（`128K` 最速）** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(空き `4.97 GiB`)* | **8–12 GB スマホ（コンパクト高品質）** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | RTX 3090 で `61.7 tok/s` | *16 GB+ 専用* | **16 GB+ スマホ、Pi 5、デスクトップ GPU** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% ロスレス** (`@tarat_211`) | CPU **`89.5%–92.6%`** 受容 · S24U **`83.5%`** | ビット厳密 SWA KV ロールバック | オプション `--self-spec-lora` |

---

### 5. 厳選 5B 未満モバイルエージェントギャラリー — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *（`v1.3.0` 新登場）*

| モデル（Tarkh モデルハブ＆ USB-C Web ギャラリー内でワンタップ導入） | サイズ | Unsloth Dynamic 2.0 との比較スコア | RAM ティア |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`**（Unsloth 0.6B 比 `+35.6` — Unsloth 2B も凌駕！）· S24U `62 tok/s` | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20（`98.5` FR）· S24U `47.9 tok/s` | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · S24U `37 tok/s` | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · S24U `22 tok/s` | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · コンパクト・ハイブリッドエージェント | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`**（Unsloth 比 `+11.6` 〜 `+26.2`） | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`**（Unsloth 比 `+13.4`） | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · HumanEval `90%`（`Phi-4-mini`） | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Continuity & コンピュートアーキテクチャ（USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop）

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity アーキテクチャ — USB-C Web UI、Bluetooth タブレットペアリング、Tarkh Desktop、Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../archive/v1/reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Samsung Galaxy S24 Ultra における Tarkh v1.3.1 MSA-2 および QSA 長コンテキストスケーリング" />
</p>

- **アプリ総合ユーザーガイド**：[docs/APP-GUIDE.md](./APP-GUIDE.md)
- **コンピュートサーバー（USB-C Web UI、Bluetooth RFCOMM、OpenCode / Claude Code / Cline）**：[docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64（ネイティブ `15.20 tok/s` Qwen4 + `6.61 tok/s` Nanbeige + ゲートウェイ）**：[docs/RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **Pure-Rust ヘビークライアント（`tarkh-desktop`）**：[tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon（iOS / iPadOS / macOS — *実験的ビルド · テスト可能*）**：[docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## 60 秒でインストール＆実行

1. **Android アプリ（`19.68 MB` スリム ARM64 APK）**：[GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) から `Tarkh-v1.3.1-arm64.apk` をダウンロードします（Dual-ISA `i8mm` + ポータブル ARM64 自動ディスパッチ対応）。
2. **モデルの追加（ギャラリーまたはゼロコピードロップフォルダ）**：**Tarkh → Models** を開いて RAM 対応ギャラリーからダウンロードする（`Nanbeige4.3-3B Tarkh Boost`、`Tarkh-Agent-Mobile-GGUF`、`Qwen4-35B`、`MiniCPM5-15B`、`Inkling-2-Mini`）か、`.gguf` ファイルを `/Android/media/dev.quanta.quanta_app/models/` へ直接コピーして **Rescan（再スキャン）** をタップします。
3. **PC・タブレット・Raspberry Pi 5 との接続**：
   - **USB-C Web UI（インストール不要）**：USB-C ケーブルでスマートフォンを接続し、`adb forward tcp:8080 tcp:8080` を実行して任意のデスクトップブラウザで `http://127.0.0.1:8080/` を開きます。
   - **Tarkh Desktop（`700 KB` 静的 Linux バイナリ）**：`./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Bluetooth Continuity（スマホ ↔ タブレット / PC）**：**Tarkh Continuity (`Host | Client`)** を開くか、`python3 bin/tarkh-bridge.py --bt auto --port 8080` を実行します。
   - **Raspberry Pi 5（16 GB）**：`./bin/install-raspberry-pi.sh` を実行するか、`quanta_core` をネイティブ起動します（Qwen4-35B で `15.20 tok/s` CLI / `14.41 tok/s` ライブ SSE、Nanbeige4.3-3B で `6.61 tok/s`）。

---

## ソースからのビルドと検証ゲート

```bash
# 1. Dual-ISA ARM64 Android エンジンをビルド（libquanta_core.so + libquanta_core_i8mm.so、NDK 28）
./bin/build-quanta-core.sh

# 2. ホスト側 C++20 ユニットテストを実行（35/35 カーネル + Nanbeige 44 層ループ + BPE + Qwen4 Vision + Inkling 自己投機）
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Apple Silicon C-ABI 構文チェック、Bluetooth TKBT ブリッジおよび Pure-Rust Tarkh Desktop セルフテストを検証
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.1 && ./dist/desktop-v1.3.1/tarkh-desktop-linux-x86_64 --self-test

# 4. Flutter 静的解析（問題 0 件）、テストスイート（75/75 PASS）、および <20 MB スリム ARM64 APK ビルドを実行
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
