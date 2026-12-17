# Tarkh モバイルアプリガイド — インストール、初期設定 & 日常活用（`v2.0`）

**Tarkh v2.0** は、外部依存ゼロの C++20 ARM64 推論エンジン（`quanta_core` + 単一自己完結 **`.tarkh`（`TARKH001`）** ネイティブ形式）を搭載した、完全プライベート・オフライン優先のモバイル AI ワークスペース（`quanta_app/`、**日本語・English・Français・简体中文**など **16 言語の完全ネイティブ対応**＆上部バーから即時切替）です。エキスパート剪定 0% の Tarkh v2.0 主力 4 モデル——**`Qwen4-35B-A3B`（`8.79 GiB`）**、**`Inkling-2-Mini`（`6.63 GiB`）**、**`MiniCPM5-15B-A2.5B`（`4.04 GiB`）**、**`Nanbeige4.3-3B`（`1.65 GiB`）**——をクラウドアカウント不要・テレメトリゼロ・API キー不要で端末単体にて動作させます。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-ja-live.png" width="100%" alt="Tarkh v2.0 Android ライブワークスペース（日本語）" /><br/>
      <sub><b>モバイルワークスペース（日本語）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.0 Android ライブワークスペース（English）" /><br/>
      <sub><b>Live Mobile Workspace (EN)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android ライブワークスペース（简体中文）" /><br/>
      <sub><b>移动端工作区（简体中文）</b></sub>
    </td>
  </tr>
</table>

---

## 1. RAM 容量別モデル選び & 自動デバイス最適化

Tarkh v2.0 は **オプトインフラグ不要の UX** を徹底しています。**`TARKH-MFlashKV-Edge v2`**（`Block-16 BinKV-Q4` + `4 KiB` アラインネイティブ `f2fs` / `APFS` 非リンク退避、`0-ULP` ビット厳密）、**Lazy Geometric KV**、**Lazy Vision（起動・待機 `0 ms` / `0 MiB`）**、**Quanta ホットエキスパート RAM プール**、ロスレス **Prompt-Lookup**、**永続 `.kvcache` プレフィックスキャッシュ**、**Adreno 750 Vulkan ハイブリッド Prefill**、および **適応型投機ガード**はすべてデフォルトで **100% 自動稼働**し、UI はシンプルな **`エコ / バランス / マックス`（`Eco / Balanced / Max`）** 電力プロファイルのみに整理されています。

| 端末 RAM 帯 | 推奨 Tarkh v2.0 1 クリック完全バンドル | バンドル構成 & アーキテクチャ | ファン冷却 Galaxy S24 Ultra 実測（`12 GB`、ファン 2 基、`batt 27.0–31.4 °C`、設定不要） |
|---|---|---|---|
| **4–6 GB スマホ & 6 GB iPhone** | **`Nanbeige4.3-3B · Tarkh v2.0`** *（+ 任意の小型エージェント GGUF `0.40–1.29 GB`）* | **`1.65 GiB`** `.tarkh`（`3.40 bpw`、4.17B 2×22L 密モデル）+ `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** ツール呼出 · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`**（`kv 72.5 MiB`）· `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`**（`978.1 vs 10,032 MiB`、**`-90.3%` / `-8.84 GiB`**） |
| **8 GB スマホ & 8 GB iPhone** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4.04 GiB`** `.tarkh`（`2.31 bpw`、15B MoE `160E`、剪定 0%）+ `0.03 GiB` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136.8 (peak) / 79.0 \| tg 41.5 (39.9) t/s`** · `16K`: **`87.8 \| 49.3 t/s`**（`acc 89.0%`）· `64K`: **`63.5 \| 32.8 t/s`**（KV `-77%`）· `128K`: **`46.8 \| 11.7 t/s`**（KV `-84.1%`、`+13.9×` Block-16）· `256K`: **`28.6 \| 8.2 t/s`**（`394.5 vs 3,194 MiB`、**`-87.6%`**） |
| **12 GB フラッグシップ機** *（Galaxy S24/S25 Ultra、SD8 Gen 2/3/Elite、Pixel 9 Pro）* | **`Qwen4-35B-A3B · Tarkh v2.0`** *（または **`Inkling-2-Mini · Tarkh v2.0`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`）* | **`8.79 GiB`** `.tarkh`（`2.15 bpw`、35B MoE `256E`、剪定 0%）+ `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`pp 69.8 \| tg 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`**（`-35%`）· `32K`: **`65.4 \| 19.6`**（`-64%`）· `64K`: **`60.6 \| 17.4`**（`-78%`、`2.0×`）· `128K`: **`59.9 \| 17.0 t/s`**（`170.5 vs 1,130 MiB`、**`-85.0%`**）· **`256K`: `49.9 \| 11.2 t/s`**（`260.9 vs 2,260 MiB`、**`-88.5%` / `-2.0 GiB`**）· 実機 JSON **`28.4`** / コード **`22.7 t/s`** · `K=6+Eq.4` **`GSM8K-50 94.0%`** · **Inkling-2**：`0.5K` **`22.9 \| 23.1`**、`64K` **`22.7 \| 14.9`**、`128K` **`31.9 \| 9.9 t/s`**（KV `-84.4%`） |
| **16 GB+ スマホ / タブレット** | **`Qwen4-35B-A3B · Tarkh v2.0`** *（Lazy Vision 同梱バンドル）* | **`8.79 GiB`** 全 RAM 常駐 + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision | ページフォールト `0` · `TARKH-MFlashKV-Edge v2` によるフル `256K` コンテキスト + 高速 `.kvcache` 復元（`159 ms`、TTFT `46.7×` 高速化） |

- **自動 `TARKH-MFlashKV-Edge v2`（設定不要）**：`Block-16 BinKV-Q4`、`4 KiB` アラインネイティブ `f2fs`（Android）／`APFS`（iOS）非リンク退避、**Lazy Geometric KV** を統合。全 4 `.tarkh` モデルで **`0-ULP`（`0.000000e+00`）ビット厳密一致**を実証し、Vault-7（`6,146` トークン、`67%` 退避）にて **`95.6×` 低減した読み込み増幅**（`1,559.23 → 16.30 MiB`）で `AMBER-FALCON-9421` を完全再現します。
- **自動 Quanta ホットエキスパート RAM プール**：8–12 GB の Android スマホや iPhone では、ホット MoE エキスパートを匿名 RAM（`RssAnon`）に固定し、コールドエキスパートをキャッシュ汚染ゼロの `::pread()`（Android は `POSIX_FADV_DONTNEED`、iOS は `F_NOCACHE` + `os_proc_available_memory()` 厳格 Jetsam 下限）で読み込み、`kswapd` スラッシングや OOM 強制終了を `0-ULP` 精度で防ぎます。
- **自動 Dual-ISA ディスパッチ**：`libquanta_core.so`（ARMv8.2-A `dotprod+fp16`）と `libquanta_core_i8mm.so`（ARMv8.6-A `i8mm SMMLA`）を両方同梱し、端末に最適な安全・最速エンジンを自動選択します。
- **電力プロファイル（`エコ / バランス / マックス`）& 熱保護**：初期設定は電力効率に優れた **`バランス`**。端末温度が上がるとチャット内にサーマルバナーが表示され、ワンタップで **`エコに切替`** してクロックとバッテリー温度を安定化できます。*（対話型 **Tarkh CLI** は **近日公開 (TBA)** です。）*

---

## 2. ステップ別インストール手順（60 秒）

### ステップ 1 — Android APK（または iOS Beta）をインストール
1. [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) から **`Tarkh-v2.0-arm64.apk`** をダウンロードします（または `adb install -r Tarkh-v2.0-arm64.apk` で導入）。
2. 確認が表示されたら **提供元不明のアプリのインストール** を許可し、**Tarkh** を起動します。システム言語が **16 言語**から自動検出されます（上部バーの言語バッジからいつでも日本語・English・简体中文などに切替可能）。
3. *iPhone をご利用の場合：* ネイティブ `QuantaCore.xcframework` iOS Beta ビルドは [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) を参照してください。

### ステップ 2 — 1 クリック完全バンドル（堅牢なバックグラウンド DL またはゼロコピー配置フォルダ）
**モデル → カタログ**（または空チャット画面の **最適モデルをインストール**）を開き、端末の実 RAM に適合した **1 クリック完全バンドル** を導入します（USB-C 経由で **Tarkh Desktop** からリモート開始することも可能です！）：
- **完全 1 クリックバンドル**：各主力モデルに必要な全ファイルを一括取得します。**`Qwen4-35B-A3B`** は本体（`8.79 GiB`）+ `pread` PLE（`5.07 GiB`）+ `DFLASH-2` ML-24K（`0.14 GiB`）+ **Lazy Vision `mmproj`（`0.57 GiB`）** を自動取得；**`MiniCPM5-15B`** は本体（`4.04 GiB`）+ `EAGLE-3` Tree-5（`0.03 GiB`）；**`Inkling-2-Mini`** は本体（`6.63 GiB`）+ `DFLASH-2` 16K（`0.21 GiB`）；**`Nanbeige4.3-3B`** は本体（`1.65 GiB`）+ `DFLASH-2` 16K（`0.26 GiB`）。
- **Android `ForegroundService` & WakeLock**：数 GB のモデルも `ModelDownloadService`（`dataSync` フォアグラウンドサービス＋部分 WakeLock・Wi-Fi ロック・`%` / `MB/s` / `ETA` / `キャンセル` 付きライブ通知）で画面オフのまま安定取得できます。
- **レジューム & `ETag` 検証（`If-Range`）**：中断された転送を自動再開し、HTTP `416` を再 DL なしで処理、一時切断はバックオフ再試行（`2s → 5s → 10s`）、キャンセル時は `.part` 容量を即時解放します。
- **ロケール整合コンパクトドラフター**：各モデルにロスレス `DFLASH-2` / `EAGLE-3` ドラフターを自動ペアリングします（使用言語向けの軽量 8K ロケール特化ドラフターがある場合は自動適用）。

**ゼロコピー配置フォルダ（USB ローカル転送向けオプション）：** `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` を直接以下へコピーします：
```text
/Android/media/dev.quanta.quanta_app/models/
```
その後 **モデル → インストール済み** で **再スキャン（Rescan）** をタップするだけで、追加のストレージ権限やファイル複製なしに認識されます。

---

## 3. Tarkh v2.0 の主要機能と使い方

### Web 検索 & Deep Research ハーネス V2（API キー不要）
**Web** を **OFF** のままにすれば機内モード水準の完全オフラインプライバシーを保てます。最新情報が必要なときだけ入力欄で **Web** または **Deep Research** をオンにしてください：
- **クイック Web 検索（`8` ソース）** および **Deep Research（`12–16` ソース、2 ラウンドクエリ拡張）** — API キー不要で完全無料。
- **ハーネス V2 の検索最適化**：**エンティティ保持型クエリ整形**、**トピック厳密ゲート付き開発・研究プロバイダ**（技術・コード・研究質問時のみ GitHub、Hacker News、arXiv を参照し一般検索を汚染しない）、および上位ページに対する **クエリ特化 Readability 全文抜粋リランク**を備えます。
- **ネイティブ Deep Research 完了通知**：複数ソースの Deep Research 統合を開始して画面をロックしたり別アプリへ切り替えても、引用付きレポート生成完了と同時に Android ネイティブの **`Deep Research 完了`** 通知が届きます。

### `TARKH-MFlashKV-Edge v2` による `256K` 長文コンテキスト、`.kvcache` & 自動圧縮
- **自動 `TARKH-MFlashKV-Edge v2`（`0.5K → 256K`）**：`Block-16 BinKV-Q4` + `4 KiB` アラインネイティブ `f2fs`/`APFS` 非リンク退避 + **Lazy Geometric KV** により、`128K–256K` の KV RAM を **`-84.1%` 〜 `-90.3%`** 削減（全 4 モデル `0-ULP` ビット厳密、Vault-7 `pread` **`95.6×`** 削減）。設定不要で 12 GB スマホ上の `256K`（`Qwen4-35B` `260.9 MiB`、`MiniCPM5-15B` `394.5 MiB`）と `Nanbeige4.3-3B` の `128K`（`-8.84 GiB` RAM）を解放します。
- **永続 `.kvcache` プレフィックスキャッシュ**：アプリ切替や再起動後も、Galaxy S24 Ultra なら **`159 ms`** で複数ターン会話を再開可能（TTFT **`46.7×`** 高速化、`MFlashKV-Edge v2` との `0-ULP` 相互運用検証済み）。
- **Auto-Compact（`80%` しきい値）**：長い会話がコンテキスト上限の `80%` に達すると、古いターンを簡潔なメモリブロックへ自動要約しつつ **直近 2 ターンを原文のまま保持**し、セッション途中のコンテキスト枯渇を防ぎます。

### Lazy Vision（`--mmproj`、起動・待機 `0 ms` / `0 MiB`）
- **`Qwen4-35B-A3B` 1 クリック完全バンドル** に直接同梱（`mmproj-Qwen4-35B-A3B-Q8_0.gguf`、`0.57 GiB` / `586 MiB`）。27 層 ViT エンコーダは起動時およびテキスト専用チャット中は一切メモリマップされず（**起動オーバーヘッド `0 ms`・RAM `0 MiB`**）、最初に写真・スクリーンショット・グラフ・文書を添付した瞬間にオンデマンド読み込みされます。
- オフライン画像解析を行いたいときに入力欄の画像添付ボタンを押すだけ——手動トグルも無駄な RAM 消費もありません。

### PC 接続（USB-C）& 1 タップペアリング（厳格 Bearer 認証）
上部バーまたは **モデル → PC に接続（USB-C）** をタップ：
- **未認証アクセス完全遮断**：ループバックを含め、すべての `/v1/*`・`/tarkh/*` エンドポイントで有効な `Authorization: Bearer <token>` ヘッダを必須化しています。
- **USB-C 1 タップペアリング**：PC と USB-C 接続して **`tarkh-desktop`** を起動すると、スマホ側に 6 桁コードの確認ダイアログ（**`<client> の接続を許可しますか？ コード：123-456`** `[許可]` `[拒否]`）が表示され、PC ごとに独立した 256-bit トークンを発行します。個別・一括の失効もいつでも可能です。
- **Bluetooth Continuity（`ホスト | クライアント`）**：Wi-Fi テザリングによる電力消費ゼロで、暗号化 Bluetooth RFCOMM/BLE 経由にてタブレットやノート PC へ推論を提供できます。
- **1 タップ IDE プリセット**：**OpenCode**、**Claude Code**、**Cline / Roo**、**`curl`** 用設定を内蔵。詳細は **[USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)** および **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**。

### デュアルモード内蔵ベンチマーク & 1 クリック匿名コミュニティ報告
**モデル → ベンチマーク** から実践的な **実セッション KV（`2K→256K`）** または **冷機ラボ負荷テスト** を端末単体で実行可能。任意で **ベンチマークを共有（GitHub）** をタップし、匿名化 `tarkh-bench-report-v1` JSON を [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) へ送信できます（プロンプト・シリアル・個人情報ゼロ）。

### 日常の使い勝手と細部の仕上げ
- **シンプル／エキスパートモード（永続保存）**：シンプルモードでは画面をすっきりと保ち、エキスパートモードではリアルタイム `tok/s`、`TTFT`、KV ヒット率、ZRAM/RAM ゲージ、手動キャリブレーションを表示します。
- **メモリ安全起動**：前回モデルの自動再ロード前に実空き RAM を確認し、他アプリで逼迫している場合は安全なワンタップ **`タップして <model> を読込`** バナーを表示します。
- **自然な続き生成 & 新規チャット取り消し**：**続ける** はダミー入力を挟まず途切れた応答をシームレスに追記し、**新規チャット** には **元に戻す（Undo）** スナックバーを備えます。
- **オフライン添付 & エクスポート**：PDF / `.docx` / `.pptx` / CSV / ソースコードを添付でき、応答を **A4 PDF**、**16:9 PPTX**、**Markdown**、または **ソースコード** としてオフライン出力可能（**Obsidian Dark** / **Apple Frost Light** 対応）。

---

## 4. トラブルシューティング & 実践ヒント

- **12 GB スマホで `Qwen4-35B-A3B` 用の空き RAM を最大化する**：モデル読込前に **モデル → 詳細 → 端末メモリ** を開き、**バックグラウンド RAM を解放**（必要に応じて **機内モード** も併用）をタップします。
- **デスク上で長時間のコーディングセッションを行う場合**：[docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)（ケースを外す、80% USB-C バイパス充電、ダーク OLED 最小輝度＋**画面をオンのまま維持（フル速度）**オン、小型スタンド／ファン）を参考に、バッテリー温度を `39.5 °C` 未満に保ってください。
- **チャット中に端末が温まってきた場合**：チャット内のサーマルバナーから **エコに切替** をタップするだけで、エンジンを再起動せずに Eco ペーシングへ移行できます。

---

## v2.2.1 新機能：ドキュメントスタジオ、アプリ内ブラウザ、連続音声入力、16言語ロック

- **ドキュメントスタジオ（Word `.docx` / Excel `.xlsx` / PowerPoint `.pptx` / PDF `.pdf` / Markdown `.md`）**：エクスポート前にアプリ内でリアルタイムプレビュー（A4文書、表計算グリッド、16:9スライド）を表示し、添付ファイルも直接閲覧できます。
- **クリック可能な出典とアプリ内Webビューア**：Web検索・Deep Researchの `[1]` 引用バッジ、Markdownリンク、下部の出典バーをアプリから離れずに閲覧し、1タップで閉じられます。
- **手動停止の連続音声入力**：会話の間で途切れず、マイクボタンをもう一度押すまで録音を継続します。
- **16言語の応答言語ロック**：英語のWeb出典を参照した場合でも、選択中のアプリ言語で安定して回答します。
- **ノートPC向けゼロRoot温度・周波数ガード（Desktop）**：ノートPCを自動検出し、長時間の生成時も静かに冷却します。
