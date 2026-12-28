<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Tarkh モノクロームアプリアイコン" />
</p>

<h1 align="center">Tarkh v2.4.3: ネイティブ・オンデバイス AI 推論エンジン、モバイル、デスクトップ &amp; Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <strong>日本語</strong> ·
  <a href="../ko/README.md">한국어</a> ·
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
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Tarkh v2.0 Android APK をダウンロード"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-%E8%BF%91%E6%97%A5%E5%85%AC%E9%96%8B%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — 近日公開 (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-%E9%80%8F%E6%98%8E%E3%83%99%E3%83%B3%E3%83%81%E3%83%9E%E3%83%BC%E3%82%AF%E8%A6%8F%E7%B4%84%20v2.0-2D6A4F?style=for-the-badge" alt="透明ベンチマーク規約 v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20DL-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ ダウンロード"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***「フロンティアクラスのローカル知能を、ポケットの中のスマートフォンと目の前のデスクへ——外付け GPU も、クラウドも、DGX B200 も不要。」***

**Tarkh v2.0** は、単一自己完結型のハードウェア最適化重みフォーマット **`.tarkh`（`TARKH001`、`TVQ + PV-Tuning`）** を中核に据えた、オープンソースかつ外部依存ゼロの C++20 ローカル AI 推論エンジン（`quanta_core`）およびマルチデバイス・エコシステムです。**エキスパート剪定 0% の 35B MoE、26.1B ループ推論モデル、15B MoE、4.17B 密モデル**を **Android**、**iPhone（iOS Beta）**、**Raspberry Pi 5（8 GB & 16 GB）**、および **Tarkh Desktop（Linux / macOS / Windows / Pi 5）** 上で完全オフラインかつネイティブに動作させます。*（対話型 **Tarkh CLI** は **近日公開 (TBA)** として今後のアップデートで提供予定です。）*

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 統合ローカル推論エコシステム（Tarkh CLI — 近日公開）" /><br/>
  <sub><i>注：エコシステム図中の対話型 <b>Tarkh CLI</b> は <b>近日公開 (TBA)</b> であり、v2.0 リリースには含まれず今後のアップデートで提供されます。</i></sub>
</p>

---

## Tarkh v2.4.3 の新機能 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2, Markdown 修正)

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` を自動標準化**: Galaxy S24 Ultra と Raspberry Pi 5 の双方で **SHA-256 100% 完全一致 (`3/3` Needle)** を維持したまま KV RAM を **`-28.1%`~`-28.3%`** 削減 (`50.6 MiB` Qwen4 / `71.8 MiB` MiniCPM5)。
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** **`256K` `pp 56.64 / tg 21.39 t/s`** (`32K`: `31.32 t/s`, `128K`: `25.12 t/s`, `hot 61.0 MiB`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`CoPrune-12`: `86.49`, `32K`: `34.36`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (Exact 3-pass デフォルト)。
- **Raspberry Pi 5 (`16 GB`, Stock OS & [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: TarkhOS v0.2 で **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON (`256K`, v0.1 比 `+32.3%`, `Throt=0x0`)**, **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`32K`: `12.94 t/s`), **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**。
- **Markdown UI 修正 & 16 言語スクリーンショット**: 番号付きリスト (`1, 2, 3, 4`) およびアラビア語 RTL コードブロックを修正し、16 言語すべてを更新。

---

## Tarkh v2.0 の主な新機能

- **単一自己完結 `.tarkh`（`TARKH001`、`TVQ + PV-Tuning`）ネイティブ形式**：ハードウェア最適化ベクトル量子化重み（`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`）、`INT8` 埋め込み、`BF16/FP32` 厳密正規化・ルータ、トークナイザ、モデル設定を 1 ファイルに内包。ネイティブ `NEON / SDOT / i8mm`（ARM64）、**Adreno 750 Vulkan 1.1 DP4A ハイブリッド Prefill**（RAM に応じた自動 CPU/GPU 切替）、および `AVX2`（x86-64）カーネルはすべて `0-ULP` 一致を検証済み。全 4 主力モデルで **エキスパート剪定 0%** と **100% 厳密な全語彙ロジット**を維持します。詳細は [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) を参照してください。
- **完全自動 `TARKH-MFlashKV-Edge v2`（`Block-16 BinKV-Q4` + `4 KiB` アラインネイティブ `f2fs` / `APFS` 非リンク退避）— 設定不要で最大 `256K`**：全 4 主力モデルおよび Android、iOS、Raspberry Pi 5、Tarkh Desktop で **100% デフォルト自動有効**。新規 `MFlashKV`、`.kvcache` 保存／復元相互運用、切り詰め／部分復元、`128K` にわたり **`0-ULP`（`0.000000e+00`）ビット厳密一致**を実証済み。**Vault-7 `6,146` トークン Needle-in-a-Haystack**（`67%` ディスク退避）では **`95.6×` 低減した読み込み増幅**（`1,559.23 → 16.30 MiB`）で `AMBER-FALCON-9421` を完全再現します。`128K–256K` の KV RAM を **`-84.1%` 〜 `-90.3%`** 削減し、**12 GB スマホ史上初の `256K` 35B MoE**（`Qwen4-35B`：`pp 49.9 / tg 11.2 t/s`、`260.9 MiB` 対 `2,260 MiB`、**`-2.0 GiB` RAM 削減**）、`128K` `Qwen4-35B` の **`pp 59.9 / tg 17.0 t/s`**（`170.5 MiB`）、**Raspberry Pi 5 16 GB** での **`7.96 t/s` JSON**（`70.6 MiB`、スワップ `0`）、さらに `128K` `Nanbeige4.3-3B` の **`-8.84 GiB` RAM 削減**（`978.1 vs 10,032 MiB`）を実現。**Lazy Geometric KV**、永続 `.kvcache`（S24 Ultra `159 ms`、Pi 5 `34.9 ms`）、**Auto-Compact（`80%` + `/compact`）** と連携します。
- **完全自動 Quanta ホットエキスパート RAM プール & Qwen4 v2.0 ランタイム高速化（設定不要・品質劣化ゼロ）**：メモリ制約のある端末（`8–12 GB` Android/iPhone、`8 GB` Raspberry Pi 5）では、`quanta_core` がホット MoE エキスパートを匿名 RAM（`RssAnon`）に自動固定しつつ、コールドエキスパートをキャッシュ汚染ゼロの `::pread()` バイパスで読み込みます（Linux/Android は `POSIX_FADV_DONTNEED`、iOS は `F_NOCACHE` + `os_proc_available_memory()` 厳格 Jetsam 下限）。**20/80 ワークスティーリング `ThreadPool`**、**ネイティブ `.tarkh` PLE RAM キャッシュ + 並列 `QD=6` `::pread()`**、**EMNLP 2026 *"Watch Your Norms"*（式 4）`token_alpha` ルータスケーリング**（`K=6` で `GSM8K-50 = 94.0%`、`26/26` `100%` `TC16 + Math10`）を統合。`>=16 GB` 端末ではオーバーヘッドゼロで 100% RAM 常駐します。**CLI フラグは一切不要です。**
- **1 クリック完全バンドル + Lazy Vision（起動 `0 ms` / 待機 `0 MiB`）**：**Tarkh モバイル** または **Tarkh Desktop / USB-C リモートブリッジ** からワンタップで一式を導入可能。**`Qwen4-35B-A3B` 1 クリックバンドル**は本体（`8.79 GiB`）+ `pread` PLE（`5.07 GiB`）+ `DFLASH-2` ML-24K（`0.14 GiB`）+ **Lazy Vision `mmproj`（`0.57 GiB`、27 層 ViT）** を同梱し、最初の画像を添付するまで**起動遅延 `0 ms`・待機 RAM `0 MiB`** を維持します。全 4 バンドルに整合済みロスレスドラフター（`DFLASH-2` / `EAGLE-3`）と自動 **ロスレス Prompt-Lookup**（S24 Ultra `+38.0%`、Pi 5 `+87.5%`、`100%` ビット厳密）を備えます。
- **Web 検索 & Deep Research ハーネス V2（API キー不要・SSRF 強化）**：連合マルチソース検索（クイック `8` ソース／Deep Research `12–16` ソース）に加え、**エンティティ保持型クエリ整形**、**トピック厳密ゲート付き開発・研究ソース**（GitHub、Hacker News、arXiv は関連質問時のみ照会）、**クエリ特化 Readability 全文抜粋リランク**、および Android / Tarkh Desktop 双方での **ネイティブ Deep Research 完了通知**を搭載。
- **Tarkh Desktop（`1.7 MiB` Pure Rust）& モバイル全面刷新（16 言語対応）**：外部クレートゼロの Pure Rust デスクトップクライアント（**Linux / macOS / Windows / Raspberry Pi 5 8 GB & 16 GB** 対応）。**USB-C 1 タップペアリング**、**クリーン終了処理**（孤児プロセスゼロ）、**`256K` リモートコンテキスト対応**、ライブ診断コックピット、Android **`ForegroundService`** レジューム対応ダウンローダ、ネイティブ iOS `QuantaCore.xcframework` Beta、シンプルな **`エコ / バランス / マックス`（`Eco / Balanced / Max`）** 電力プロファイル、**オプトイン型コミュニティハードウェアベンチマーク（`hardware-bench.yml`）** を提供します。*（対話型 **Tarkh CLI** は **近日公開 (TBA)**。）*

---

## ライブスクリーンショットギャラリー（v2.0）

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.0 Android ライブワークスペース（日本語）" /><br/>
      <sub><b>モバイル実機（日本語）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.0 Android ライブワークスペース（English）" /><br/>
      <sub><b>Mobile Live (English)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android ライブワークスペース（简体中文）" /><br/>
      <sub><b>モバイル実機（简体中文）</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-ja-live.png" width="92%" alt="Tarkh Desktop v2.4.3 日本語ライブワークスペース＆診断コックピット" /><br/>
      <sub><b>Tarkh Desktop v2.4.3（Pure Rust · 1.7 MiB · Linux / macOS / Windows / Pi 5）</b> · <i>Tarkh CLI: 近日公開 (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. 4 つの凍結版 Tarkh v2.0 主力モデル

全 4 主力モデルは **エキスパート剪定 0%**、**100% 厳密な全語彙ロジット**（語彙切り捨てなし）、および統一された **`TARKH001`（`TVQ + PV-Tuning`）** 重み形式を採用しています：

| 主力モデル | アーキテクチャ | 1 クリック完全バンドル | 実効 bpw | 同梱ロスレスドラフター | BF16 比 6 領域忠実度 | **実機ツール呼出（16 課題）** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE（`256E`、剪定 0%） | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K（`0.14 GiB`） | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *（21.79 GiB `UD-IQ2_XXS` と同等）* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3 ループ 48L（厳密 `K=8`） | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K（`0.21 GiB`） | `KL 0.1353` · `Top-1 88.1%` · `0% JSON 反転` | **`14/16 (87.5%)`** *（7.90 GiB `UD-IQ2_XXS` の 12/16 を上回る）* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE（`160E`、top-16、剪定 0%） | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5（`0.03 GiB`） | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *（5.41 GiB `IQ2_M` と同等；`92.3%` JSON、`100%` 棄権）* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2 ループ 44L 密モデル | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K（`0.26 GiB`） | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *（`BF16` & `Q4_K_M` の 15/16 を上回る）* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Tarkh v2.0 がフル TVQ の `8.79 GiB` `Qwen4-35B-A3B` を標準採用し、劣化のある 1-bit `S` 版を除外した理由：** 品質監査において、コールドエキスパートを 1-bit 化した `Qwen4-S`（`7.52 GiB`）実験版は `GSM8K` が `73.0%` から `10.0%` へ急落したため v2.0 から隔離しました。品質を妥協しない方針に基づき、Tarkh v2.0 は妥協なき **`8.79 GiB` `TVQ2 + PV-Tuning`** 版 Qwen4 と自動 **Quanta ホットエキスパート RAM プール**（品質劣化 `0%`）を 12 GB スマホ・8–16 GB Pi 5 向けに提供し、8 GB スマホには **`MiniCPM5-15B-A2.5B`（`4.04 GiB`）** を推奨します。コード・数学エキスパートを保護する品質ゲート付き小型 `S` 版（`>=1.5 bpw` `TVQ1.5`）は v2.1 での提供を予定しています（詳細は [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md)）。

### 役割別・混合精度量子化の完全内訳

各テンソル役割ごとに量子化感度が異なるため、Tarkh v2.0 は役割別に精度を明示配分し、各ファイルの `TARKH001` ヘッダから直接抽出した構成を完全公開しています：

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 役割別・混合精度量子化の完全内訳" />
</p>

---

## 2. 多項目品質評価・パレート最前線・ツール呼出（信頼参照モデル比較）

> **評価方針：** 私たちの目的は Unsloth、Bartowski、`llama.cpp` に「勝つ」ことでは**ありません**。フル精度の **BF16 / Q8_0** や広く信頼されるコミュニティ GGUF（**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**、**Bartowski `IQ2_M`**、公式 **`Q4_K_M` / `Q3_K_M`**）を**信頼できる品質参照基準**として同一の固定決定論パック（`seed=42`、`sha256=e5a5ec12...`）で測定し、スマートフォンや Raspberry Pi の RAM 枠内で Tarkh v2.0 がどれだけ忠実度を維持できるかを率直かつ検証可能に示します。完全な品質レポートと `± SE` 表は **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)**、再現ハーネスは **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)** を参照してください。

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 モバイルパレート最前線：4 ベンチマーク品質対稼働 RAM" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 多項目品質評価（BF16・コミュニティ GGUF 比較）" />
</p>

### 総合品質サマリー（`固定パック seed=42`、`temp=0.0`、厳密全語彙）

Tarkh v2.0 の生成評価タスク（`GSM8K`、`HumanEval`、`16 課題ツール呼出`）は、凍結 `.tarkh` ファイルを読み込んだ実機 C++20 **`quanta_core`** ランタイム上で直接実行しました：

| モデル系統 | バリアント | 稼働サイズ | MMLU (`1,140`) | 4 項目平均 | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **16 課題ツール呼出** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *（上限）* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *（基準）* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *（小型基準）* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(BF16 比 96.7%)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *（上限）* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *（基準）* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *（小型基準）* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(BF16 比 92.8%)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | 公式 `BF16` *（上限）* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | 公式 `Q4_K_M` *（基準）* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *（小型基準）* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(BF16 比 92.5%)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | 公式 `BF16` *（上限）* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | 公式 `Q4_K_M` *（基準）* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | コミュニティ `Q3_K_M` *（小型基準）* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(BF16 比 86.0%)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *`ARC-Challenge (1,172)`、`HellaSwag (1,000)`、`WinoGrande (1,267)` の全内訳、`± SE` 誤差範囲、選択肢一致率、手法注記（`†` imatrix WikiText-2 先鋭化、`‡` チャンク別 BOS 整合）は [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) および [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) に公開しています。*

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 多言語 16 課題ツール呼出とサイズ（参照ベースライン比較）" />
</p>

### 分布忠実度（`BF16` / `Q8_0` 参照基準に対する `KL Divergence`）

恣意的な抜粋を排し重み圧縮の忠実度を透明に示すため、ホールドアウトテキスト上の **KL ダイバージェンス**（`KL(P_ref || P_quant)`）と **Top-1 一致率**を既存のコミュニティ GGUF 基準（`wikitext-2-raw-v1` test 上の `llama-perplexity --kl-divergence`）と並べて報告します：

| モデル系統 | バリアント | サイズ | 参照ベース | KL Divergence（`↓` 低いほど近接） | Top-1 一致率 | 16 課題ツール呼出 |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *（参照基準）* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *（小型基準）* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *（参照基準）* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *（小型基準）* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`、Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | 公式 `Q4_K_M` *（参照基準）* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *（小型基準）* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | 公式 `Q4_K_M` *（参照基準）* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | コミュニティ `Q3_K_M` *（小型基準）* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *注：`6-dom` KL は 6 つのホールドアウト領域（散文・コード・数学・JSON・ツール・多言語）で実行時 `INT8` 活性化シミュレーション（`a8=True`）を用いてフル `BF16` と比較計測しています。`WT2` KL は `wikitext-2-raw-v1` test（`512` トークンチャンク後半トークン評価、`llama-perplexity --kl-divergence` 準拠）で計測しています。`*` Qwen4-35B の常駐重みは `8.79 GiB` + ゼロ先読み `::pread()` PLE テーブル `5.07 GiB` です。*

---

## 3. 再現可能なハードウェアベンチマーク（`透明ベンチマーク規約 v2.0` & 実機ライブセッション）

以下の全ベンチマークはプリフィル（`pp`）とデコード（`tg`）を厳密に分離し、棄却されたドラフトトークンを一切計上せず、バイナリ／モデルの SHA256、RAM/スワップ、温度センサ、通常 `B=1` 対ロスレス投機デコード、および **非反復マルチコンテキスト性能と 3 項目 Needle-in-a-Haystack 事実再現ゲート**を公開しています。

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 Galaxy S24 Ultra および Raspberry Pi 5 透明マルチコンテキストベンチマーク" />
</p>

### A. Galaxy S24 Ultra（`12 GB`）4 モデル統合スケーリング — `TARKH-MFlashKV-Edge v2`（設定不要・自動）

**ファン冷却 Galaxy S24 Ultra（`12 GB`、アクティブファン 2 基、4 センサ冷機ゲート `batt 27.0–31.4 °C`）** にて **オプション指定なし**で計測：自動 `TARKH-MFlashKV-Edge v2`（`Block-16 BinKV-Q4` + `4 KiB` アラインネイティブ `f2fs`/`APFS` 非リンク退避）は全 4 `.tarkh` モデルで **`0-ULP`（`0.000000e+00`）ビット厳密一致**を実証し、**Vault-7 `6,146` トークン Needle-in-a-Haystack（`67%` 退避）** にて **`95.6×` 低減した読み込み増幅**（`1,559.23 → 16.30 MiB`）で `AMBER-FALCON-9421` を完全再現しました：

| 主力モデル（剪定 `0%`、1 クリックバンドル） | `0.5K`（`pp \| tg`） | `16K`（`pp \| tg`） | `64K`（`pp \| tg`） | `128K`（`pp \| tg` · KV RAM） | `256K`（`pp \| tg` · KV RAM） |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`**（`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision、Adreno 750 Vulkan + `K=6+Eq.4`） | **`69.8 \| 22.0 t/s`**（`kv 6.1 MiB`、退避 `0`）· `4K`: **`67.1 \| 20.1`**（`41.1 MiB`） | **`66.6 \| 19.5 t/s`**（`kv 91.8 MiB`、`-35%`）· `32K`: **`65.4 \| 19.6`**（`103.0 MiB`、`-64%`） | **`60.6 \| 17.4 t/s`**（`kv 125.5 MiB`、`-78%`、`2.0×`） | **`59.9 \| 17.0 t/s`**（`170.5 vs 1,130 MiB`、**`-85.0%` / `-960 MiB`**） | **`49.9 \| 11.2 t/s`**（`260.9 vs 2,260 MiB`、**`-88.5%` / `-2.0 GiB`** — 12 GB スマホ初の 256K 35B MoE！） |
| **`MiniCPM5-15B-A2.5B`**（`4.04 GiB` + `EAGLE-3` Tree-5） | **`136.8 (peak) / 79.0 \| 41.5 (39.9) t/s`**（`kv 13.2 MiB`、退避 `0`） | **`87.8 \| 49.3 t/s`**（`acc 89.0%`、`kv 130.9 MiB`） | **`63.5 \| 32.8 t/s`**（`acc 88.0%`、`kv 183.4 MiB`、`-77%`） | **`46.8 \| 11.7 t/s`**（`253.4 vs 1,597 MiB`、**`-84.1%` / `-1.31 GiB`**、`+13.9×` Block-16） | **`28.6 \| 8.2 t/s`**（`394.5 vs 3,194 MiB`、**`-87.6%` / `-2.73 GiB`**） |
| **`Inkling-2-Mini`**（`6.63 GiB` + `DFLASH-2` 16K、厳密 `K=8`） | **`22.9 \| 23.1 t/s`**（`acc 68.8%`、`kv 56.3 MiB`、退避 `0`） | **`36.0 \| 13.9 t/s`**（`kv 244.6 MiB`） | **`22.7 \| 14.9 t/s`**（`kv 304.6 MiB`、`-77%`） | **`31.9 \| 9.9 t/s`**（`384.6 vs 2,464 MiB`、**`-84.4%` / `-2.03 GiB`**） | — |
| **`Nanbeige4.3-3B`**（`1.65 GiB` + `DFLASH-2` 16K、Adreno 750 Vulkan） | **`72.3 \| 16.0 t/s`**（`kv 72.5 MiB`、退避 `0`） | **`43.1 \| 7.1 t/s`**（`kv 208.1 MiB`） | **`27.8 \| 2.8 t/s`**（`kv 538.1 MiB`） | **`19.1 \| 1.5 t/s`**（`978.1 vs 10,032 MiB`、**`-90.3%` / `-8.84 GiB`** — 従来 12 GB では実行不可！） | — |

- **Galaxy S24 Ultra 実機ドメイン別ピーク（`Qwen4-35B`）**：構造化 JSON **`28.4 t/s`** ／ コード **`22.7 t/s`**；`K=6 + EMNLP 2026 Eq. 4` で **`GSM8K-50 = 94.0%`** & **`26/26（100% TC16 + Math10）`** を達成。
- **Raspberry Pi 5（`16 GB`、`0.5K → 256K` `MFlashKV-Edge v2` 自動）**：**`Qwen4-35B-A3B`** は **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`**（`pp 22.8 → 22.2 → 19.5`、`170.5–260.9 MiB` KV、スワップ `0`）を維持；**`MiniCPM5-15B`** は **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`**（`pp 32.9 → 19.8 → 14.0`）；**`Inkling-2-Mini`** は **`5.2 → 3.8 t/s @ 128K`**（`pp 21.1 → 15.5`、`384.6 MiB` KV）を維持します！

### B. Raspberry Pi 5（`16 GB` / `8 GB`）、通常 `B=1` ベースライン & ライブ多ターンセッション

| 主力モデル（剪定 `0%`、厳密全語彙） | デバイス | 通常 `B=1` デコード / プリフィル (t/s) | ロスレス投機 / ライブ実測ハイライト | 検証済みマルチコンテキスト + Needle `3/3` | レポート |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B**（`8.79 GiB*`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`19.43`** · `pp 77.2` | **`28.4`** 実機 JSON / **`22.7`** コード（規約ピーク `41.76`） | **`256K` tok** @ **`11.2 t/s`**（`128K` @ **`17.0 t/s`**、`kv 170.5 MiB`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B**（`8.79 GiB*`） | **Raspberry Pi 5**（`4T`） | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** コード / **`10.58`** ライブ Desktop 要約 | **`256K` tok** @ **`6.3 t/s`**（`128K` @ **`7.4 t/s`**、`pp 22.2` フラット、スワップ `0`） | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B**（`4.04 GiB`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K`（`acc 89%`）· **`31.20`** 実機アプリ 1 ターン目 | **`256K` tok** @ **`8.2 t/s`**（`128K` @ `11.7`、`64K` @ **`32.8 t/s`**） | — |
| **MiniCPM5-15B-A2.5B**（`4.04 GiB`） | **Raspberry Pi 5**（`4T`） | **`12.04`** · **`pp 45.6`** | **`17.84`** 持続（`EAGLE-3`）· **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`**（`128K` @ **`10.3 t/s`**、`kv 253.4 MiB`） | — |
| **Inkling-2-Mini**（`6.63 GiB`） | **Galaxy S24 Ultra**（`6T`） | **`14.62`** *(peak `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K`（`27.16` JSON ピーク、`acc 69%`） | **`128K` tok** @ **`9.8 t/s`**（`kv 384.6 MiB`、`-84.4%`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini**（`6.63 GiB`） | **Raspberry Pi 5**（`4T`） | **`5.18`** · `pp 20.4` | **`5.76`**（`acc 72%`、`0 majflt`） | **`128K` tok** @ **`3.8 t/s`**（`pp 15.5`、`kv 384.6 MiB`） | — |
| **Nanbeige4.3-3B**（`1.65 GiB`） | **Galaxy S24 Ultra**（`6T+Vk`） | **`9.95`** *(peak `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** コード（`16.0` @ `0.5K`） | **`128K` tok** @ **`1.5 t/s`**（`kv 978.1 MiB`、`-90.3%` / `-8.84 GiB`） | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B**（`1.65 GiB`） | **Raspberry Pi 5**（`4T`） | **`4.61`** · `pp 19.3` | **`6.21`** JSON（`0 majflt`） | **`2,468` tok** @ `2.46 t/s`（`3/3` Needle） | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **EMNLP 2026 *"Watch Your Norms"*（式 4 `token_alpha`）`K=6` 検証（`Qwen4-35B-A3B`）：** ナイーブ版 `25/26` に対し **`GSM8K-50 = 94.0%`**・**`26/26（100% TC16 + Math10）`** を達成。UFS 読み込み量を `-27%` 削減しつつ **Galaxy S24 Ultra** で `128K` **`pp 59.9 / tg 17.0 t/s`**・`256K` **`pp 49.9 / tg 11.2 t/s`** を維持し、**Raspberry Pi 5（`16 GB`）** で **`24.00 t/s` Q1 `pp`（`+48%`）／`7.19 t/s` 純 `B=1`／`7.96 t/s` `128K` JSON** を達成しています。

### お手元のデバイスで 1 コマンド再現

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# USB-C 接続 Android スマートフォン（例：Galaxy S24 Ultra）
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### オプトイン型コミュニティハードウェアベンチマーク & 自動端末プロファイル

`./quanta_core --model <model.tarkh> --bench-report` を実行する（または Tarkh モバイル／デスクトップで **ベンチマークを共有（GitHub）** をタップ）ことで、匿名化 JSON レポート（`tarkh-bench-report-v2` — デバイス／SoC、温度センサ、CPU クロック上限、バッテリー残量、KV/MFlashKV プロファイルおよび計測値のみ；プロンプト・個人情報は一切なし）を [GitHub ハードウェアベンチマーク報告フォーム](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) へ送信できます。提供されたデータは Android フラッグシップ機、iPhone、Pixel、Raspberry Pi 5、Chromebook 向けの自動デフォルト最適化に還元され、CLI フラグを増やさずシンプルな **`エコ / バランス / マックス`** UI を維持します。

---

## 4. インターフェース & クイックスタート

### A. Tarkh Desktop v2.4.3（Pure Rust · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5）

外部依存ゼロの **`1.7 MiB`** Pure Rust バイナリ。USB-C（1 タップペアリング）でスマホへ、LAN 経由で Raspberry Pi 5（`8 GB` & `16 GB`）へ、あるいはローカル `quanta_core` へ直接接続できます。分離された `~/TarkhWorkspace`、**1 クリック完全バンドル**（USB-C 経由のリモートスマホ DL 対応）、**`256K` リモートコンテキスト対応**、**クリーン終了処理**（孤児子プロセスゼロ）、**Web 検索 & Deep Research ハーネス V2**、**Auto-Compact（`80%` + `/compact`）**、1 クリック GitHub ベンチマーク・バグ報告、ライブ診断コックピット（デコード波形、コア別 MHz、KV RAM、W/°C）、**Lazy Vision（`mmproj`、起動 `0 ms`/`0 MiB`）**、16 言語 UI + オプション STT を搭載：

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

デスクトップ完全ガイド（Linux / macOS / Windows / Pi 5）：**[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**。

### B. Android アプリ、iPhone / iOS Beta & Raspberry Pi 5

- **Android（`quanta_app/`）**：[GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) から **`Tarkh-v2.0-arm64.apk`** をダウンロードし、**モデル → Tarkh v2 主力モデル** から **バンドルをダウンロード** をタップして **1 クリック完全バンドル** を導入します（`ForegroundService` レジューム対応——Qwen4 バンドルには Base + PLE + `DFLASH-2` + **Lazy Vision `mmproj`** が自動同梱され、テキスト専用時は `0 ms`/`0 MiB`）。詳細は **[モバイルアプリガイド](./APP-GUIDE.md)** および **[USB-C / Bluetooth コンピュートサーバーガイド](./USB-COMPUTE-SERVER.md)** を参照してください。
- **iPhone / iOS（Beta）**：`bin/build-ios-experimental.sh` で `QuantaCore.xcframework` をネイティブビルド可能。自動 Quanta ホットエキスパート RAM プール（`os_proc_available_memory()` 厳格 Jetsam 保護）と自動 **`TARKH-MFlashKV-Edge v2`**（`APFS` `4 KiB` アライン非リンク退避）を備えたフル `.tarkh` エンジンに対応します。詳細は [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md)。
- **Raspberry Pi 5（`8 GB` & `16 GB`）**：1 コマンド導入 `bash bin/install-raspberry-pi.sh`、またはローカル `quanta_core --serve` + `tarkh-desktop`（自動 `TARKH-MFlashKV-Edge v2` 搭載 — Pi 5 16 GB で `128K` 時 **`7.96 t/s` JSON**、`kv 70.6 MiB`、スワップ `0`）。詳細は **[Raspberry Pi 5 ガイド](./RASPBERRY-PI.md)**。

### C. Tarkh CLI — 近日公開 (TBA)

対話型ターミナルチャット（**Tarkh CLI**）は Tarkh v2.0 からは見送りとなり、今後のリリースでの提供を予定しています（**近日公開 (TBA)**）。v2.0 では **Tarkh モバイル**、**Tarkh Desktop**、またはローカル OpenAI 互換エンジンサーバー（`quanta_core --serve`）をご利用ください。詳細は [docs/ROADMAP.md](../../ROADMAP.md)。

---

## ドキュメント一覧

| ガイド | 内容 |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **多項目品質 & モバイルパレートレポート**（`MMLU`、`ARC-C`、`HellaSwag`、`WinoGrande`、`GSM8K`、`HumanEval`、`WT2 KLD/PPL`） |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | オープン決定論的品質評価規約（`seed=42`、`run_quality_eval_v2.py`） |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | `TARKH001`（`TVQ + PV-Tuning`）仕様、Quanta ホットエキスパート RAM プール & 256K KV 構造 |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | 品質・KL ダイバージェンス・16 課題ツール呼出・透明速度ベンチマーク完全規約 |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Tarkh Desktop v2.4.3 ガイド（Linux / macOS / Windows / Raspberry Pi 5 8 GB & 16 GB） |
| [APP-GUIDE.md](./APP-GUIDE.md) | Android モバイルアプリガイド（16 言語、Deep Research V2、Auto-Compact、1 タップ Vision、プロファイル） |
| [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) | スマートフォンを 1 タップペアリング USB-C / LAN / Bluetooth AI サーバーとして活用 |
| [RASPBERRY-PI.md](./RASPBERRY-PI.md) | Raspberry Pi 5（8 GB & 16 GB）ネイティブ構築、実測数値 & Cortex-A76 チューニング |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | iPhone / iOS `QuantaCore.xcframework` ネイティブ `.tarkh` ビルド & Jetsam 安全ガイド |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | 長時間スマホ推論のための実践的パッシブ／アクティブ冷却ガイド |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Tarkh 透明ベンチマーク規約 v2.0 仕様書 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Tarkh v2.x ロードマップ（`Tarkh CLI` TBA、v2.1 高速化 & 品質ゲート付き小型版、自動プロファイル） |

---

## ライセンス

Tarkh v2.0 は透明な **オープンソース + 商用デュアルライセンス** を採用しています（Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)）：

- **エンジン・モバイル・デスクトップ（`quanta_core/`、`quanta_app/`、`tarkh_desktop/`）**：**[GNU AGPL-3.0-or-later](../../../LICENSE)**（個人・研究者・AGPL 互換 OSS プロジェクトは完全無料オープンソース）**または** **[Tarkh 商用 & OEM ライセンス](../../../COMMERCIAL-LICENSE.md)**（クローズドソースアプリ、iOS/Android ストア組み込み、OEM/SoC プリインストール、商用 SDK 統合向け）。
- **透明ベンチマーク規約・ドキュメント・`TARKH001` 仕様（`benchmarks/`、`docs/`）**：誰でも自由に監査・再現・互換ツール開発を行えるよう寛容な **[Apache-2.0](../../../benchmarks/LICENSE)** ライセンスで提供します。
- **モデル重み（Hugging Face `RTorney/*`）**：派生量子化重みは各アップストリームモデル本来のライセンス（`Qwen4`、`Inkling-2`、`MiniCPM5`、`Nanbeige4.3`）を継承します。
- **コントリビューション・謝辞**：[CLA.md](../../../CLA.md) および [NOTICE](../../../NOTICE) を参照してください。
