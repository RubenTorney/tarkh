# スマートフォンをコンピュートサーバーとして使う — USB-C Web UI、Tarkh Desktop & Bluetooth Continuity（`v1.3.0`）

**Tarkh `v1.3.1`** は、現代の Android スマートフォンを **100% プライベート・ゼロクラウド・OpenAI 互換のモバイルコンピュート＆エージェントサーバー** へと変貌させます（固定ポート `:8080`、永続・ローテーション可能な Bearer API キー、**ネイティブ OpenAI `tools`/`tool_calls`**、組み込み **インストール不要 Web UI + モデルギャラリー**、**root 化不要で最大 `6.06 GiB` までの Vulkan KGSL スワップ不可 RAM ロック**）。**4 つのネイティブモバイルエンジン（`Nanbeige4.3-3B`、`Qwen4-35B-A3B`、`MiniCPM5-15B-A2.5B`、`Inkling-2-Mini`）** とフルラインナップの **Tarkh モバイルエージェントギャラリー** に対応しています。

<p align="center">
  <img src="../../archive/v1/reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.1 Continuity＆コンピュートサーバーアーキテクチャ — USB-C Web UI、Tarkh Desktop、Bluetooth タブレットペアリング、Raspberry Pi 5" />
</p>

---

## モード選択（モデル再読み込みゼロで切り替え！）

Tarkh `v1.3.1` では、`quanta_core` は **常に `127.0.0.1:8080` のみに厳格バインド** し、すべての `/v1/*` リクエストで Bearer API キー認証を強制します。

| モード | アクセス先 | レイテンシ / バッテリー | 最適な用途 |
|---|---|---|---|
| **モード 1 · USB-C Web UI + ギャラリー** | `adb forward` 後に任意の PC ブラウザで `http://127.0.0.1:8080/` | `<0.3 ms` · インストール不要 | ブラウザですぐにチャット + PC からスマートフォンのモデルを切り替え |
| **モード 2 · `tarkh-desktop` ヘビークライアント** | `./tarkh-desktop-linux-x86_64`（`700 KB` 静的 Rust） | `<0.3 ms` · `⚡ KV Cache %` | マルチファイルローカルコードエディタ + `@file` コンテキスト固定 + LAN ゲートウェイ |
| **モード 3 · Bluetooth Continuity（スマホ ↔ タブレット / PC）** | **Tarkh Continuity (`Host \| Client`)** または `bin/tarkh-bridge.py --bt` | `~15 ms` · 低消費電力、**Wi-Fi 消費なし** | ポケットや 45W PD 充電中のスマホで Samsung タブレットやノート PC を駆動 |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI ライトモード" /></a><br/>
      <sub><b>USB-C Web UI（インストール不要）</b> — 丸型フローティングバナー + ストリーミングチャット · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">1.0× MP4 を再生</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.1 USB-C Web UI モデルギャラリー" /><br/>
      <sub><b>組み込み Web モデルギャラリー</b> — PC ブラウザから直接ロード済みモデルを切り替え</sub>
    </td>
  </tr>
</table>

---

## クイックスタート（30 秒）

### ステップ 1 — スマートフォンにモデルをロード
1. *（オプション — 追加で +1.5 〜 +2.5 GiB の空き RAM を確保！）* **Models → Engine → Purge background RAM** をタップするか、USB 経由で以下を実行します：
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. 任意の `v1.3.0` モデルを読み込みます（**Models → Gallery** からダウンロード、または `/Android/media/dev.quanta.quanta_app/models/` へゼロコピー配置）：
   - **`Nanbeige4.3-3B Tarkh Boost`**（`2.46 GiB`、`0%` プルーニング、`80.4%` macro、`nanbeige43-dflash2-q4.pack` 併用で S24U にて **`19.9 tok/s`**）。
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`**（`15.42 GiB` / `--vk-lock` ロック `6.06 GiB`、`8.9/10`、`246 MiB` Dec-7 `SymQ2` MTP 併用で **`10.91–15.08 tok/s`**）。
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`**（`5.74 GiB`、スワップ `0`、短文 **`24.13 tok/s`** / **`16K` 時 `15.69 tok/s`**）。
   - **`Inkling-2-Mini v3-Turbo`**（`3.17 GiB`、**`4K` 時 `28.5 tok/s`** / **`128K` 時 `19.3 tok/s`**）。
3. スマートフォンで **Models → Share（モデル → 共有）** を開き、永続 API キーをコピーして **USB-C** または **Bluetooth** を選択します。

---

### モード 1 — USB-C（Web UI + OpenAI API + モデルギャラリー）

```bash
# 1 回限りの USB トンネル接続（自動再接続する場合は ./bin/tarkh-usb-connect.sh 8080 を使用）
adb -d forward tcp:8080 tcp:8080

# 任意のブラウザでインストール不要の Web UI＆モデルギャラリーを開く：
#   http://127.0.0.1:8080/

# OpenAI API を直接確認：
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### モード 2 — `tarkh-desktop v1.3.1`（Pure-Rust ヘビークライアント、`700 KB`）

スマートフォンに直接接続する超軽量なスイス・モノクロームのデスクトップワークスペースを起動します（リアルタイム **`⚡ KV Cache %`** テレメトリ、`@file` コンテキスト固定、Think デフォルト OFF、ライト/ダークテーマに対応）：

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="USB-C 経由で接続された Tarkh Desktop v1.3.0 オブシディアン・ダークとライブ KV Cache テレメトリ" /></a><br/>
  <sub><b>USB-C 経由の Tarkh Desktop `v1.3.0`</b> — ライブ <code>⚡ KV Cache %</code> テレメトリ + コードワークスペース · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">1.0× MP4 を再生</a></sub>
</p>

---

### モード 3 — Bluetooth Classic SPP / RFCOMM（`TKBT` v1）— スマホ ↔ タブレット & スマホ ↔ PC

新幹線・飛行機・制限されたネットワーク環境下でも完全オフラインで動作し、USB-PD 急速充電を併用しながら**スマートフォンのバッテリー消費を最小限**に抑えます：

#### スマホ ↔ Android タブレット（Tarkh Continuity）
1. Android の Bluetooth 設定でスマートフォンとタブレットを一度だけペアリングします。
2. **スマートフォン**（コンピュートホスト）側：**Continuity（`⇄`）** アイコン → **`Host`** → **Bluetooth / BLE を ON** にします。
3. **タブレット**（クライアント）側：**Continuity（`⇄`）** → **`Client`** → お使いのスマートフォンを選択（またはペアリング QR をスキャン）します。タブレット上のすべてのチャットメッセージはスマートフォンのローカルエンジンで処理され、暗号化 Bluetooth 経由でリアルタイムにストリーミングされます！いつでも **Use local（ローカルを使用）** をタップすれば端末単体実行に戻せます。

#### スマホ ↔ PC / ノート PC / Raspberry Pi（`bin/tarkh-bridge.py`）
1. OS の Bluetooth 設定でスマートフォンとコンピュータを一度だけペアリングします。
2. スマートフォン側：**Models → Share → Bluetooth** を開き、**Bluetooth RFCOMM Bridge を ON** にします（必要に応じて **Make visible (Pair PC)** をタップしてください）。
3. PC 側で実行します（サードパーティ依存ゼロ — Pure Python 3.9+ 標準ライブラリのみ使用、Linux では最新の BlueZ 5 D-Bus `ProfileManager1` を利用）：
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # またはスマートフォンの Bluetooth MAC アドレスを明示的に指定：
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. **Web UI（`http://127.0.0.1:8080/`）** と **OpenAI API（`http://127.0.0.1:8080/v1`）** のどちらも、多重化された `TKBT` v1 フレームストリーム上で同一に動作します（`python3 bin/tarkh-bridge.py --self-test` で検証可能）。

---

## OpenCode への接続（VS Code 統合ターミナルまたは CLI）

> **モバイル高速化のヒント（`v1.3.0` ネイティブ Tool Calling）：** `"tool_call": true` と主要ツール（`shell`、`write`、`read`、`edit`、`webfetch`）のみを指定したスリムな `"tarkh-builder"` エージェントを定義すると、完全な自律ツール実行を維持したままプロンプトのオーバーヘッドを **約 `7×` 削減** できます！（または **Models → Share** 内で **OpenCode** をタップすると、入力済みの JSON をそのままコピーできます。）

`~/.config/opencode/opencode.json` に `tarkh-phone` を追加します：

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

## Claude Code、Cline、Roo Code、Aider、Continue.dev への接続

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

**Claude Code** 向け（ローカル LiteLLM ブリッジ経由）：
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## セキュリティアーキテクチャ

- **`quanta_core` はパブリックソケットを一切公開しません**：常に `127.0.0.1:8080` にのみバインドし、すべての `/v1/*` リクエストで `Authorization: Bearer <tk-...>` を必須としています。
- **Bluetooth RFCOMM ブリッジはオプトイン方式です**：OS レベルの暗号化済み Bluetooth ペアリング（Android 12+ では `BLUETOOTH_CONNECT` 権限）が必要であり、エンドツーエンドで Bearer API キーを強制検証します。
- **Stop sharing（共有を停止）** をタップするか、モデルをアンロード、または Tarkh を終了すると、すべてのリモートブリッジは自動的に停止します。
