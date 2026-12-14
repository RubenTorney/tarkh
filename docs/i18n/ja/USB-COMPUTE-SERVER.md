# スマートフォンをコンピュートサーバー化 — USB-C 1 タップペアリング、Tarkh Desktop & Bluetooth Continuity（`v2.0`）

**Tarkh v2.0** は、現代の Android スマートフォンを **完全プライベート・ゼロクラウド・OpenAI 互換のモバイルコンピュート＆エージェントサーバー**へと変貌させます（ループバック `:8080`、**USB-C 1 タップペアリング**による PC 別厳格 Bearer 認証、ネイティブ OpenAI `tools`/`tool_calls`、**Lazy Vision `--mmproj`（起動 `0 ms`/`0 MiB`）**、自動 **Quanta ホットエキスパート RAM プール**、最大 **`256K` リモートコンテキスト**対応の自動 **`TARKH-MFlashKV-Edge v2`**、さらに Tarkh Desktop から USB-C リモートブリッジ経由で直接管理できる **1 クリック完全バンドル**を搭載）。エキスパート剪定 0% の **`.tarkh`（`TARKH001`）** 主力 4 モデル（**`Qwen4-35B-A3B`**、**`MiniCPM5-15B-A2.5B`**、**`Inkling-2-Mini`**、**`Nanbeige4.3-3B`**）すべてを実行できます。

<p align="center">
  <img src="../../../reports/v2/i18n/ja/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 統合コンピュートサーバー & マルチデバイス連携アーキテクチャ（Tarkh CLI — 近日公開）" /><br/>
  <sub><i>注：概要図中の対話型 <b>Tarkh CLI</b> は <b>近日公開 (TBA)</b> として今後のリリースで提供予定です。</i></sub>
</p>

---

## 1. 接続モードの選択（モデル再読込ゼロ）

Tarkh v2.0 では `quanta_core` は **必ず `127.0.0.1:8080` のみにバインド**され、ループバック通信を含めすべての `/v1/*`・`/tarkh/*` エンドポイントで `Authorization: Bearer <token>` を必須とします。これにより、スマホ上の他アプリがユーザーの明示的許可なくローカルエンジンへアクセスすることを防ぎます。

| モード | 開く場所 | レイテンシ / バッテリー | 最適な用途 |
|---|---|---|---|
| **モード 1 · `tarkh-desktop v2.0`（USB-C 1 タップペアリング）** | `./tarkh-desktop`（`1.7 MiB` Pure Rust；Linux / macOS / Windows / Pi 5） | `< 0.3 ms` · ライブ計器 + Web 検索 V2 | 複数ファイル編集、Deep Research V2、Auto-Compact、`@file` コンテキスト & IDE ゲートウェイ |
| **モード 2 · インストール不要 USB-C Web UI** | `adb forward` 後に任意のデスクトップブラウザで `http://127.0.0.1:8080/` | `< 0.3 ms` · インストール不要 | 即席ブラウザチャット & スマホ上のモデル切替 |
| **モード 3 · Bluetooth Continuity（スマホ ↔ タブレット / PC）** | **Tarkh Continuity（`ホスト \| クライアント`）** または `bin/tarkh-bridge.py --bt` | `~15 ms` · 省電力、**Wi-Fi 消費ゼロ** | スマホをポケットに入れたままタブレットやノート PC を完全オフライン駆動 |

---

## 2. クイックスタート（30 秒）

### ステップ 1 — スマホに 1 クリック完全 Tarkh v2.0 バンドルを読み込む（または Tarkh Desktop からリモート読込）
1. *（12 GB スマホ向け任意）* **モデル → 詳細 → 端末メモリ → バックグラウンド RAM を解放** をタップ、または USB 経由で実行：
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. スマホの **モデル → カタログ**、あるいは **Tarkh Desktop** 内の **USB-C リモートブリッジ** から任意の **1 クリック完全 Tarkh v2.0 バンドル** を導入・読み込みします（`TARKH-MFlashKV-Edge v2` が最大 `256K` まで `0-ULP` 精度・KV RAM `-84.1%`〜`-90.3%` で **100% 自動有効化**）：
   - **`Qwen4-35B-A3B-Tarkh-v2`**（`8.79 GiB` `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`**、初回画像添付まで `0 ms`/`0 MiB`）— ファン冷却 S24 Ultra：`0.5K` **`69.8 | 22.0 t/s`**、`16K` **`66.6 | 19.5`**、`64K` **`60.6 | 17.4`**、`128K` **`59.9 | 17.0 t/s`**（KV `-85.0%`）、**`256K` `49.9 | 11.2 t/s`**（KV `-88.5%` / `-2.0 GiB`）、実機 JSON **`28.4 t/s`** / コード **`22.7 t/s`**、`15/16 (93.8%)` ツール呼出、`GSM8K-50 94.0%`。
   - **`MiniCPM5-15B-A2.5B-Tarkh-v2`**（`4.04 GiB` + `0.03 GiB` `EAGLE-3` Tree-5）— `0.5K` **`136.8(pk) / 79.0 | 41.5 (39.9) t/s`**、`16K` **`87.8 | 49.3 t/s`**、`64K` **`63.5 | 32.8 t/s`**、`128K` **`46.8 | 11.7 t/s`**（KV `-84.1%`）、**`256K` `28.6 | 8.2 t/s`**（KV `-87.6%` / `-2.73 GiB`）。
   - **`Inkling-2-Mini-Tarkh-v2`**（`6.63 GiB` + `0.21 GiB` `DFLASH-2` 16K、厳密 `K=8`）— `KL 0.135`、`14/16 (87.5%)` ツール呼出、`0.5K` **`22.9 | 23.1 t/s`**、`64K` **`22.7 | 14.9`**、`128K` **`31.9 | 9.9 t/s`**（KV `-84.4%`）。
   - **`Nanbeige4.3-3B-Tarkh-v2`**（`1.65 GiB` + `0.26 GiB` `DFLASH-2` 16K）— `16/16 (100%)` ツール呼出、`0.5K` **`72.3 | 16.0 t/s`**、`128K` **`19.1 | 1.5 t/s`**（KV `-90.3%` / `-8.84 GiB`）、4–6 GB スマホ適合。

### ステップ 2 — USB-C 1 タップペアリングで PC と接続（推奨）
1. Android スマホを USB-C で PC に接続し（初回のみ **USB デバッグ** を有効化）、**`tarkh-desktop`** を起動します：
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
2. Tarkh Desktop で **スマホをペアリング**（`POST /tarkh/pair/request`）をクリックします。
3. スマホ画面に 6 桁の確認コードが表示されます：
   **`<PC 名> の接続を許可しますか？ コード：123-456` `[許可]` `[拒否]`**
4. **許可** をタップすると、その PC 専用の 256-bit Bearer トークンが 1 回限り発行されます。ペアリング済み PC は **モデル → PC に接続（USB-C）** からいつでも個別解除または **`すべて失効`** できます。

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-ja-live.png" width="90%" alt="USB-C 接続とライブ診断コックピットを備えた Tarkh Desktop v2.0" />
</p>

### 手動 USB-C トンネル（ブラウザ Web UI または直接 `curl`）
```bash
# USB-C 経由でポート 8080 を転送（自動再接続には ./bin/tarkh-usb-connect.sh 8080 を利用可能）
adb -d forward tcp:8080 tcp:8080

# ブラウザでインストール不要 Web UI を開く：
#   http://127.0.0.1:8080/

# Bearer トークンで OpenAI API を直接確認：
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <PAIRING_TOKEN>"
```

---

## 3. Bluetooth Classic SPP / RFCOMM（`TKBT` v1）— スマホ ↔ タブレット & スマホ ↔ PC

電車・機内・制限付き Wi-Fi 環境でも 100% オフラインかつ低消費電力で動作します：

- **スマホ ↔ Android タブレット（Tarkh Continuity）**：Android の Bluetooth 設定で一度ペアリング → スマホで **Continuity（`⇄`）→ `ホスト`** → タブレットで **Continuity（`⇄`）→ `クライアント`** を選びスマホを選択（またはペアリング QR をスキャン）。いつでも **ローカルを使用** で戻せます。
- **スマホ ↔ PC / ノート PC / Raspberry Pi（`bin/tarkh-bridge.py`）**：OS の Bluetooth 設定で一度ペアリング → スマホで **Bluetooth RFCOMM ブリッジを ON** → PC で実行（Pure Python 3 標準ライブラリのみ）：
  ```bash
  python3 bin/tarkh-bridge.py --bt auto --port 8080
  ```

---

## 4. コーディングエージェント接続（`OpenCode`、`Claude Code`、`Cline / Roo`）

> **フル速度のヒント：** **PC に接続（USB-C）** で **画面を常時オン（フル速度）** をオンにし、最低輝度＋80% バイパス充電（[docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md)）を使うと、スリープ時に Android が高性能 CPU コアを制限するのを防げます。

### Pi Coding Agent 1コマンド自動ペアリング（スマホ最速・`~1.3K` トークン）
```bash
npm install -g @earendil-works/pi-coding-agent
python3 bin/tarkh-bridge.py --usb --pair-pi
pi --offline --no-skills --no-mcp
```
*（`read` / `write` / `edit` / `bash` の 4 ツールのみで軽量、KV キャッシュを壊す裏タイトル生成リクエストもゼロ。）*

### OpenCode 1コマンド自動ペアリング
```bash
python3 bin/tarkh-bridge.py --usb --pair-opencode
```
*（`adb forward` を確立し、スマホに 6 桁の承認コードを表示して `~/.config/opencode/opencode.json` を `chmod 600` で自動生成します。）*

### OpenCode（`~/.config/opencode/opencode.json`）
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

# ローカル LiteLLM ブリッジ経由で Claude Code に接続：
litellm --model openai/quanta-local --api_base "$OPENAI_BASE_URL" --api_key "$OPENAI_API_KEY" --port 4000
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## 5. セキュリティアーキテクチャ

- **ループバック専用エンジン + 必須 Bearer 認証**：`quanta_core` は `127.0.0.1:8080` のみにバインドし、全リクエストで `Authorization: Bearer <token>` を必須とします。
- **PC 別・即時失効可能なペアリングトークン**：各デスクトップはスマホ画面上の明示的な 6 桁承認後に専用 256-bit トークンを受け取り、失効操作と同時に無効化されます。
- **暗号化 Bluetooth ブリッジ**：明示的オプトイン時のみ有効で、OS レベルの Bluetooth ペアリング（`BLUETOOTH_CONNECT`）とエンドツーエンド Bearer 認証を要求します。
- **クリーン終了 & デスクトップ終了処理**：**共有を停止**、モデルアンロード、または Tarkh Desktop 終了時に、全 USB-C／Bluetooth ブリッジおよび管理下デスクトップ子プロセスが確実に終了し、孤児プロセスや古いロックを残しません。*（注：対話型 **Tarkh CLI** は **近日公開 (TBA)** として今後のリリースで提供予定です。）*
