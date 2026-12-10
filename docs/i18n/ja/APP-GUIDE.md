# Tarkh モバイルアプリガイド — インストール・設定・日常活用（`v1.3.0`）

**Tarkh** は、ゼロ依存の C++20 ARM64 推論エンジン（`quanta_core`、`2.2 MB`）で駆動する、100% プライベートかつオフラインファーストの Android ワークスペースアプリ（`quanta_app/`、**`19.68 MB` スリム ARM64 APK**）です。**4 つのネイティブ C++20 アーキテクチャ** — **`Nanbeige4.3-3B`（44 層ループ）**、**`Qwen4-35B-A3B`**、**`MiniCPM5-15B-A2.5B`**、**`Inkling-2-Mini`** — に加え、厳選された **Tarkh モバイルエージェントギャラリー** を、クラウドアカウント・テレメトリ・API キー一切なしで完全オンデバイス実行します。

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.1 モバイルモデルハブ" /><br/>
      <sub><b>RAM 対応モデルハブ</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.1 USB-C および Bluetooth 経由のコンピュート共有" /><br/>
      <sub><b>コンピュート共有（USB-C &amp; BT）</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.1 オブシディアン・ダークチャット" /><br/>
      <sub><b>オブシディアン・ダークワークスペース</b></sub>
    </td>
  </tr>
</table>

---

## 1. システム要件とハードウェアディスパッチ

| ティア | 推奨 RAM | `v1.3.0` 最適モデル | 実測速度（Galaxy S24 Ultra、`--vk-lock`） |
|---|---:|---|---:|
| **4–6 GB 端末** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`)、**`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX)、**`LFM2.5-1.2B`** (`0.70 GB`)、**`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **8 GB 端末** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`、**`Ministral-3-3B`** (`94.0 TPAI`)、**`Qwen3-4B Apex`** (`95.5 TPAI`)、**`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`)、**`28.5 tok/s`** (`Inkling`) |
| **12 GB フラッグシップ** *（S24 Ultra、SD8 Gen 2/3/Elite）* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% プルーニング)、**`Qwen4-35B 96E`** (`4.54 GiB` ロック)、または **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% プルーニング, `6.06 GiB` Vulkan ロック！) | **`24.1–29.5 tok/s`** (`MiniCPM5`)、**`15.9–20.9 tok/s`** (`Qwen4-96E`)、**`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **16 GB+ 端末 / タブレット / Pi 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**、**`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% プルーニング) | Pi 5 で **`15.20 tok/s`** CLI（ライブ `14.41`）· モバイル `15–30+ tok/s` |

- **Vulkan KGSL スワップ不可 UMA RAM ロック（`--vk-lock`）**：root 化不要の Android で、ホットなモデルスラブ（`4.5–6.1 GiB`）を `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` GPU ドライバメモリ上に確保します。これにより `RssAnon` を約 95% 削減し、**`VmSwap = 0.0 MiB`** を維持したまま、マルチターンスループットを **`+31.5%` 〜 `+53.4%`** 向上させ、TTFT を **`2.8×–4.5×`** 高速化します。
- **自動 Dual-ISA ディスパッチ**：`libquanta_core.so`（ポータブル ARMv8.2-A `dotprod+fp16`）と `libquanta_core_i8mm.so`（ARMv8.6-A `i8mm SMMLA`）の両方を同梱し、安全に動作する最速バイナリを自動選択します。
- **ADPF PowerHAL ブースト**：パフォーマンスコアのワーカースレッドを Android の `ADynamicPerformanceHintManager`（`target=10 ms`）に登録し、高い動作クロックを持続させます。

---

## 2. ステップバイステップ・インストール（60 秒）

### ステップ 1 — Android APK をインストール
1. [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) から **`Tarkh-v1.3.1-arm64.apk`**（`19.68 MB`）をダウンロードします（または `adb install -r Tarkh-v1.3.1-arm64.apk` で転送します）。
2. プロンプトが表示された場合は **不明なアプリのインストール** を許可し、**Tarkh** を起動します。

### ステップ 2 — RAM 対応ギャラリーからモデルを選択（またはドロップフォルダを使用）
**Models → Gallery（モデル → ギャラリー）** を開くと、端末の実 RAM 容量に合わせて自動フィルタリングされた検証済みモデルを閲覧できます：
- **万能コンパクトモデルの決定版（0% プルーニング、8 GB+ 端末）**：[`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`（`2.46 GiB`、マクロ `80.42%`、Tool-Call `100%`）+ オプションの `nanbeige43-dflash2-q4.pack`（`469 MiB`、S24 Ultra で **`19.9 tok/s`**）。
- **超高速 5B 未満エージェント（4–12 GB 端末）**：[`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid`（`62 tok/s`）、`Tarkh-Slides-0.8B`（オフライン PowerPoint）、`Ministral-3-3B`、`Qwen3-4B Apex`（`95.5 TPAI`）、`Phi-4-mini`、`Llama-3.2`、`Gemma-3`、`Granite-4.0-Micro`。
- **フラッグシップ 35B マルチモーダル MoE（12 GB+ 端末）**：[`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2`（プルーニング `0%`、`8.9/10`）+ `246 MiB` Dec-7 `SymQ2` MTP + オプションの `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`586 MiB`、ネイティブ Vision `Fixes #6`）。
- **フラッグシップ 15B コーディング＆ 32K 長コンテキスト（12 GB 端末）**：[`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV`（`5.74 GiB`、スワップ `0`、`24.13 tok/s`）。
- **コンパクト `128K` コンテキスト（6–12 GB 端末）**：[`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo`（`3.17 GiB`、`128K` で `19.3 tok/s`）。

**ゼロコピードロップフォルダ（`5–16 GiB` の GGUF に推奨）**：`.gguf` / `.pack` / `mmproj-*.gguf` ファイルを次のパスへ直接コピーします：
```text
/Android/media/dev.quanta.quanta_app/models/
```
その後 **Models → Installed（モデル → インストール済み）** で **Rescan（再スキャン）** をタップしてください。追加のストレージ権限もファイルの重複コピーも一切不要です！

### ステップ 3 — 自動キャリブレーション（初回のみ）
**Models → Engine（モデル → エンジン）** を開き、**Auto-Calibrate（自動キャリブレーション）** をタップすると、端末の実際のコア構成、LPDDR メモリ帯域幅、Vulkan UMA ロックの空き容量を計測します。

---

## 3. 主な機能と使い方

### 専用モードとワンタップ RAM パージ
**Models → Engine → Phone memory（モデル → エンジン → 端末メモリ）** の画面から：
- **ライブ RAM / ZRAM メーター＆ Vulkan ロック表示**：モデルの重みがスワップ不可の KGSL メモリにピン留めされていること（`VmSwap = 0`）を確認できます。
- **ワンタップ `Purge background RAM`（バックグラウンド RAM 解放）**：`Qwen4-256E` や `MiniCPM5-Hybrid8L` を読み込む前に、`1.0–2.5 GiB` のキャッシュ済みバックグラウンドメモリを解放します。
- **ワンタップ `Airplane mode`（機内モード）ショートカット**：バックグラウンドの無線通信や同期デーモンを停止し、持続的なサーマル性能と RAM 余裕を最大化します。

### ワンタップ・ネイティブ Qwen4 Vision（`mmproj`、`Fixes #6`）
- `mmproj-Qwen4-35B-A3B-Q8_0.gguf`（`586 MiB`）を、`Qwen4-35B-A3B` の GGUF と同じ `/Android/media/dev.quanta.quanta_app/models/` に配置します（またはアプリからインポートします）。
- コンポーザーツールバーに **Vision の目アイコン** が表示されます。テキストのみのコーディング時は Vision を **OFF** にして約 600 MiB の RAM を節約し、写真・書類・図表・スクリーンショットを解析したいときだけ **ON** に切り替えて `quanta_core` 内で 100% オフライン処理できます！

### シンプルな 2 モード Tarkh Continuity（`[ Host | Client ]`）
トップバーの **Continuity（`⇄`）** アイコンをタップします：
- **`Host`**：スマートフォンのローカル計算エンジンを **Bluetooth / BLE**（低消費電力・Wi-Fi テザリングのバッテリー消費ゼロ）または **USB-C** 経由で PC に共有します。**Stop sharing（共有を停止）** をタップすればいつでもクリーンに切断できます。
- **`Client`**：2 台目の Android デバイス（例：Galaxy Tab）を Bluetooth 経由でスマートフォンに接続します。ポケットに入れたスマートフォンで推論を行い、タブレットの大画面で快適にチャットできます。**Use local（ローカルを使用）** をタップすればいつでも端末単体実行に戻れます。

### マルチターンコンテキスト保持、全文検索＆オフライン書き出し
- **マルチターンコンテキスト＆ Web 検索記憶の保持**：Web 検索の調査結果、KV プレフィックスチェックポイント、停止した応答ターンが会話コンテキスト内に保持され、追加質問時に無駄な再検索を行いません。
- **オブシディアン・ダーク / Apple Frost ライト**、**会話履歴の全文検索**、**スワイプ・複数選択削除**、**折りたたみ可能な `<think>` カード**、**PDF / `.docx` / `.pptx` / CSV / ソースコードの添付**、および **A4 PDF・16:9 PPTX・Markdown・ソースコードへのオフライン書き出し** に対応しています。
- **オプトイン方式の API キー不要 Web 検索**：最新情報が必要なときだけコンポーザーの **Web** をオンにできます。**OFF** のままにすれば完全な機内モード級のプライバシーを保てます。

### コンピュートサーバー共有（USB-C Web UI · Bluetooth · `tarkh-desktop`）
**Models → Share（モデル → 共有）** を開くと、以下を提供できます：
- **インストール不要 USB-C Web UI + モデルギャラリー**（`adb forward tcp:8080 tcp:8080` 実行後に `http://127.0.0.1:8080/` へアクセス）。
- **Pure-Rust 製 `tarkh-desktop` ヘビークライアント**（`700 KB`、`⚡ KV Cache %` テレメトリ付き）。
- **Bluetooth RFCOMM ブリッジ**（`python3 bin/tarkh-bridge.py --bt auto --port 8080`）— ノート PC や Raspberry Pi 向け。
- **ワンタップ・クライアントプリセット**：**OpenCode**、**Claude Code**、**Cline / Roo**、**`curl`** に対応。
- 詳細は [docs/USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) および [docs/RASPBERRY-PI.md](./RASPBERRY-PI.md) をご覧ください。

---

## 4. トラブルシューティングと活用のコツ

- **12 GB 端末で `Qwen4-256E-Unpruned`（`15.42 GiB`）向けに空き RAM を最大化する**：**Purge background RAM（バックグラウンド RAM 解放）**（必要に応じて **Airplane mode** も）をタップしてください。Tarkh は最大 `6.06 GiB` を Vulkan KGSL メモリにロックし、コールドエキスパートを UFS 4.0 から `0.0 MiB` スワップでスムーズにストリーミングします。
- **`Qwen4` を `0.06 s` で高速コールド起動する**：`./quanta_core --repack-q4-inplace <model.gguf>` を一度実行して `Q4_0` 密テンソルをプリパックします（`--unpack-q4-inplace` でいつでも元に戻せます）。
- **画像生成および Browser-Use についての注意**：どちらの実験的モジュールも、モバイルエンジンのさらなる最適化が進められている間は `v1.3.0` UI 上で意図的に無効化されています。
