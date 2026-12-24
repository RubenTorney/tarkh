# Tarkh macOS ガイド（Apple Silicon M1-M4 および旧型 Intel x86_64 Mac、8 GB / 16 GB+）

**言語（16 言語）：** [English](../../MACOS-GUIDE.md) | [Français](../fr/MACOS-GUIDE.md) | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | **日本語** | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **macOS コミュニティベータ（ブランチ `feat/macos-intel-universal`、プレリリース `v2.4.1-macos-beta.1`）**
> **Apple Silicon (M1-M4)**、**2013-2020 年の旧型 Intel Mac（8 GB / 16 GB+）**、および **2013 年以前の Intel Mac** で 0% 削減の 15B〜35B Tarkh `.tarkh` MoE モデルを完全オフライン実行できます。Python 不要・Docker 不要・クラウドキー不要で、**Tarkh Desktop** と **Tarkh.app** の両方に**全 16 言語 UI** を内蔵しています。

- **macOS ベータバイナリのダウンロード：** [GitHub Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **テスト結果・ベンチマークの共有：** [ハードウェアベンチマーク Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [バグ報告 / フィードバック](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. macOS 実機 UI スクリーンショット

macOS 版 Tarkh は、Linux・Windows・Android・Raspberry Pi 5 と完全に同一のスイスモノクロデザイン、ライブ診断コックピット、ワンクリックモデルギャラリー、IDE ゲートウェイ、LAN Wi-Fi サーバー、16 言語 UI を備えています。

### ライトテーマ（Paper Light）＆ ライブ診断コックピット（macOS）
![macOS 版 Tarkh Desktop - ワークスペースとライブ診断コックピット](../../assets/screenshots/macos-desktop-cockpit.png)

### ローカル `quanta_core` エンジン、安全メモリ上限 ＆ Eco / Balanced / Max プロファイル
![macOS 版 Tarkh Desktop - ローカル quanta_core エンジン](../../assets/screenshots/macos-desktop-engine.png)

### ワンクリックモデルギャラリー（Tarkh v2 チャンピオン）
![macOS 版 Tarkh Desktop - モデルギャラリー](../../assets/screenshots/macos-desktop-gallery.png)

### IDE ゲートウェイ ＆ 家庭用 Wi-Fi サーバー共有（LAN）
![macOS 版 Tarkh Desktop - IDE ゲートウェイと LAN 共有](../../assets/screenshots/macos-desktop-ide-lan.png)

### ダークモード（Obsidian）＆ 16 言語ライブ切り替え
![macOS 版 Tarkh Desktop - ダークモード](../../assets/screenshots/macos-desktop-dark.png)
![macOS 版 Tarkh Desktop - 多言語インターフェース](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. 対応 Mac と推奨バイナリ

| Mac 世代 | CPU アーキテクチャ / ISA | 最小 macOS | 推奨バイナリ |
|---|---|---|---|
| **Apple Silicon（2020-2026：M1 / M2 / M3 / M4）** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64`（または Universal） |
| **旧型 Intel Mac（2013-2020：Haswell〜Comet Lake）** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64`（または Universal） |
| **2013 年以前の Intel Mac（2011-2012：Sandy/Ivy Bridge）** | `x86_64` (SSE4.2、AVX2/FMA なし) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Universal Mac パッケージ（Intel 2013+ ＆ Apple Silicon）** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

---

## 3. Mac メモリ容量別おすすめモデル（8 GB / 16 GB / 24+ GB）

| Mac RAM | 普段使いの最適モデル | 大規模 MoE モデル | 備考 |
|---|---|---|---|
| **8 GB Mac**（Intel または M1/M2） | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) / **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`、自動 Hot-Expert Pool) | コンテキストは 8K-32K 推奨。 |
| **16 GB Mac**（旧型 Intel MacBook Pro / iMac / Mac mini または Apple Silicon） | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`、RAM 常駐) ＆ **`Inkling-2-Mini`** (`6.63 GiB`、RAM 常駐) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + `pread` PLE、自動 Hot-Expert Pool) | `F_NOCACHE` バイパスと `vm_statistics64` によりスワップ劣化を防止。 |
| **24 GB - 64+ GB Mac** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | 全 3 モデルが完全 RAM 常駐 | `BinKV-Q4` で最大 `128K` / `256K` コンテキスト対応。 |

---

## 4. クイックインストール（2 通り）

### 方法 A：1 行インストーラー（`tarkh-desktop` + `quanta_core`、推奨）

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

起動：

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### 方法 B：ネイティブ Universal アプリ（`Tarkh.app`）

1. [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1) から **`Tarkh-macOS-universal.app.zip`** をダウンロード。
2. 解凍して **`Tarkh.app`** を `/Applications/` に移動。
3. 未公証ベータ版のため、初回のみターミナルで Gatekeeper 隔離属性を解除：

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

---

## 5. 古い 16 GB Mac を静音ホーム Wi-Fi AI サーバー化

```bash
tarkh --lan --no-open
```

自動 Bearer トークン認証付きで、自宅 Wi-Fi 上のスマホ・PC・コーディングエージェント（OpenCode / Claude Code / Cline / Roo）から利用できます。

---

## 6. macOS でのソースビルド

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4):
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Intel Mac (2013-2020 AVX2+FMA+F16C):
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# 2013 年以前の Intel Mac (SSE4.2, AVX2 なし, macOS 10.15+):
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. テストフィードバックのお願い

`quanta_core --doctor` を実行し、Mac モデル名・macOS バージョン・使用バイナリ・実測 `pp` / `tg` (`tok/s`) を GitHub Issues で共有してください。

著者：Ruben Torney ([rubentorney.com](https://rubentorney.com))
