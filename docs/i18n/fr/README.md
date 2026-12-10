<p align="center">
  <img src="../../../docs/screenshots/app-icon.png" width="88" alt="Tarkh Monochrome App Icon" />
</p>

<h1 align="center">Tarkh — Moteur d'IA privé embarqué, application mobile, client bureau et Raspberry Pi 5</h1>

<p align="center"><a href="../../../README.md">English</a> · <a href="../zh-CN/README.md">简体中文</a> · <a href="../zh-TW/README.md">繁體中文</a> · <a href="../ja/README.md">日本語</a> · <a href="../ko/README.md">한국어</a> · <b>Français</b> · <a href="../es/README.md">Español</a> · <a href="../pt/README.md">Português</a> · <a href="../ru/README.md">Русский</a> · <a href="../de/README.md">Deutsch</a> · <a href="../it/README.md">Italiano</a> · <a href="../vi/README.md">Tiếng Việt</a> · <a href="../id/README.md">Bahasa Indonesia</a> · <a href="../th/README.md">ไทย</a> · <a href="../hi/README.md">हिन्दी</a> · <a href="../ar/README.md">العربية</a></p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Android%20APK-v1.3.0%20ARM64%20(19.9%20MB)-2D6A4F?style=for-the-badge&logo=android&logoColor=white" alt="Download Tarkh v1.3.0 Android APK"/></a>
  <a href="https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF"><img src="https://img.shields.io/badge/HF-Nanbeige4.3--3B%20Boost-111111?style=for-the-badge" alt="Nanbeige4.3-3B Tarkh Boost"/></a>
  <a href="https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Tarkh%20Agent%20Gallery-111111?style=for-the-badge" alt="Tarkh Agent Mobile Gallery"/></a>
  <a href="https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-Qwen4--35B--A3B%20(256E)-111111?style=for-the-badge" alt="Qwen4-35B-A3B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF"><img src="https://img.shields.io/badge/HF-MiniCPM5--15B%20(Hybrid8L)-111111?style=for-the-badge" alt="MiniCPM5-15B Mobile Models"/></a>
  <a href="https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile"><img src="https://img.shields.io/badge/HF-Inkling--2--Mini%20(128K)-111111?style=for-the-badge" alt="Inkling-2-Mini Mobile Models"/></a>
</p>

**Tarkh `v1.3.0`** est un écosystème d'IA privé et autonome propulsé par notre moteur d'inférence C++20 ARM64 sans dépendance (`quanta_core/`, `2.2 MiB`), notre application Android monochrome suisse (`quanta_app/`, APK ARM64 allégé de `19.94 MB`), une **interface Web USB-C** embarquée sans installation, le client **`tarkh-desktop` en Rust pur (binaire statique de `637–684 KB`)** et une accélération **native sur Raspberry Pi 5 (16 GB)** — avec **quatre architectures natives C++20**, une **galerie de modèles mobiles sélectionnés surpassant Unsloth Dynamic 2.0**, le **verrouillage en RAM UMA non swappable Vulkan KGSL (`0.0 MiB` de swap)**, la **Continuité USB-C / Bluetooth**, **zéro appel cloud et zéro clé API** :

1. **`Nanbeige4.3-3B` (NOUVEAU moteur natif bouclé 44L + Tarkh Boost)** — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) : `Mobile-GSQ-Q4_0` de `2.46 GiB` sans élagage + décodeur spéculatif pré-empaqueté DFlash2 bloc-8 de `469 MiB` (démarrage en `0.01 s`, sans perte `0-ULP`) atteignant **`80.42%` macro** (**`100%` Tool-Call**, **`84.2%` MBPP+**, **`87.3%` GSM8K**), **`19.9 tok/s`** sur Galaxy S24 Ultra et **`6.61 tok/s`** sur Raspberry Pi 5.
2. **`Qwen4-35B-A3B` (`256E-Unpruned-v2` sans élagage `0%` + Vision native + Raspberry Pi 5 `v6.3` Turbo)** — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) : qualité en direct de **`8.9 / 10`** sur un **Galaxy S24 Ultra 12 GB** standard (verrouillage Vulkan KGSL de `6.06 GiB` + MTP Dec-7 `SymQ2` de `246 MiB` → **`10.91 tok/s`** Python / **`15.08 tok/s`** édition de code `2.21×`), **`15.20 tok/s` en CLI / `14.41 tok/s` en SSE temps réel natif sur Raspberry Pi 5 (16 GB)** (`+95%` par rapport à `v4`, `0` swap), ainsi qu'un bouton natif **Qwen4 Vision** via `quanta_core --mmproj` (`Fixes #6`).
3. **`MiniCPM5-15B-A2.5B` (`160E-Hybrid8L-1KChat-v13PV` sans élagage `0%`)** — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) : `5.74 GiB` verrouillés à 100 % en RAM Vulkan KGSL (`-31.0%` KLD, **`8.8 / 10`**) atteignant **`24.13 tok/s`** en contexte court · **`15.69 tok/s` à `16K`** (`3.23×`) · **`12.84 tok/s` à `32K`** via MSA-2 + `K8V4`.
4. **`Inkling-2-Mini` (KV `Q4_0` résident en RAM sur `128K`)** — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) : MoE bouclé compact de `3.17–3.27 GiB` (`28.5 tok/s` `B=1`, **`19.3 tok/s` à `128K`** avec `0 MiB` de débordement disque) + packs LoRA auto-spéculatifs en 1 passe optionnels (`89.5%–92.6%` d'acceptation exacte).
5. **Galerie d'agents mobiles Tarkh (10+ modèles entraînés sous les 5B)** — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) : GGUF mobiles distillés et entraînés par QAT (`0.40–5.03 GB`) couvrant Qwen3, Qwen3.5, Ministral-3, Granite-4.0, Phi-4-mini, Llama-3.2, Gemma-3, SmolLM3, LFM2.5 et `Tarkh-Slides-0.8B` (PPTX hors ligne), surpassant l'officiel Unsloth Dynamic 2.0 de **`+11.6` à `+35.6` points TPAI** à taille égale ou inférieure.

<p align="center">
  <img src="../../../reports/v13/tarkh_v13_release_highlights.svg" width="100%" alt="Tarkh v1.3.0 Release Highlights" />
</p>

---

## Nouveautés de la `v1.3.0`

- **Moteur natif `Nanbeige4.3-3B` bouclé 44L (`quanta_core/nanbeige.hpp`) + Tarkh Boost** : Transformer bouclé complet 22×2 (`44` couches logiques) avec noyaux NEON SDOT / `i8mm` `148× TileQ4_0_4r` + décodage spéculatif bloc-8 DFlash2 pré-empaqueté `DF2P` (démarrage en `0.01 s`, sans perte `0-ULP`) — **`19.9 tok/s`** sur Galaxy S24 Ultra (`3.67×` par rapport à `B=1`) et **`6.61 tok/s`** sur Raspberry Pi 5 (`3.46×`).
- **Support natif Raspberry Pi 5 (16 GB) et moteur Turbo `v6.3`** : `Qwen4-35B-A3B 256E-Unpruned` (`0%` élagué) atteint **`15.20 tok/s`** en pic CLI et **`14.41 tok/s`** en HTTP SSE temps réel (`0.32 s` TTFT, `77.5%–87.5%` d'acceptation MTP, `0` swap) sur Pi 5 standard ARM Cortex-A76 (`2.4 GHz`) grâce aux noyaux DOTPROD à blocs entrelacés, au routage MoE Flat-6, au `lm_head` paresseux en 3 étapes et à la synchronisation complète du cache KV des invites MTP côté serveur. Inclut l'installateur en 1 commande [`bin/install-raspberry-pi.sh`](../../../bin/install-raspberry-pi.sh) et des binaires musl statiques précompilés `aarch64` (`684 KB`) et `armv7` (`659 KB`).
- **`tarkh-desktop v1.3.0` en Rust pur (binaire Linux statique de `637 KB`, zéro crate)** : Espace de travail bureautique monochrome suisse à 3 volets et passerelle OpenAI avec **télémétrie `⚡ KV Cache %` en direct**, mode Think désactivé par défaut, épinglage de contexte `@file`, isolation propre dans un dossier temporaire et connexion en 1 clic à votre téléphone (USB-C / Bluetooth), Raspberry Pi 5 ou `quanta_core` local.
- **Interface Web USB-C améliorée + Galerie de modèles intégrée** : Branchez votre téléphone en USB-C sur n'importe quel PC et ouvrez `http://127.0.0.1:8080/` — zéro installation, bannières flottantes arrondies au style monochrome suisse, bascule complète mode sombre/clair et **galerie intégrée de 11 modèles** pour inspecter et changer de modèle directement depuis votre navigateur.
- **Continuité Tarkh simplifiée à 2 modes (`[ Host | Client ]`)** : Connectez deux appareils Android (par ex. Galaxy S24 Ultra → Galaxy Tab) via **Bluetooth Classic SPP / BLE** — faible consommation batterie, zéro drainage lié au point d'accès Wi-Fi, fonctionne même en mode Avion.
- **Vision native Qwen4-35B (`quanta_core/qwen4_vision.hpp`, `Fixes #6`)** : Prise en charge ViT 27L intégrée de `mmproj-Qwen4-35B-A3B-Q8_0.gguf` directement dans `quanta_core` (encodage d'image en `2.93 s` sur Pi 5) avec un bouton Vision à 1 appui dans l'éditeur de message.
- **Verrouillage en RAM UMA non swappable Vulkan KGSL (`--vk-lock`)** : Verrouille `4.5–6.06 GiB` en mémoire UMA `HOST_CACHED` du pilote GPU sur Android sans root (`VmSwap = 0.0 MiB`, débit de `+31.5%` à `+53.4%`, TTFT `2.8×–4.5×` plus rapide).
- **Préservation du contexte multi-tours et des résultats de recherche Web** : Conserve les faits issus de la recherche Web, les points de contrôle de préfixe KV et les tours interrompus tout au long des relances sans recherches redondantes.
- **Apple Silicon (macOS / iOS — *Build expérimental · prêt pour les tests*)** : ABI C in-process (`QuantaCore.xcframework`) compilée et vérifiée sur CI `macos-15` pour les quatre moteurs (`Qwen4`, `MiniCPM5`, `Inkling-2`, `Nanbeige4.3`). Voir [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md).

---

## Nouvelles interfaces et captures en temps réel `1.0×`

### 1. Raspberry Pi 5 natif (16 GB) — `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` élagué) à `15.20 tok/s` CLI / `14.41 tok/s` SSE temps réel

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (1.0x real time, quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · SSE temps réel 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> en streaming à <code>14.41 tok/s</code> côté serveur (<code>0.32 s</code> TTFT, <code>77.5%</code> d'acceptation MTP, pic CLI de <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Voir la vidéo MP4 1.0×</a> · <a href="../../../docs/screenshots/tarkh-v13-launch-x-square.mp4">Voir le film complet de lancement v1.3.0</a></sub>
</p>

<p align="center">
  <img src="../../../reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speedup on Raspberry Pi 5" />
</p>

### 2. Interface Web USB-C sans installation et galerie de modèles intégrée (servie directement par votre téléphone)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Light Mode with floating rounded banners" /></a><br/>
      <sub><b>Interface Web USB-C (Mode clair)</b> — Espace navigateur sans installation servi via USB-C · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Voir le MP4 1.0× en direct</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Built-in Model Gallery" /><br/>
      <sub><b>Galerie de modèles Web intégrée</b> — Parcourez et changez de modèle mobile Tarkh directement depuis votre navigateur PC (<a href="../../../docs/screenshots/v13-webui-usbc-dark.png">Mode sombre</a>)</sub>
    </td>
  </tr>
</table>

### 3. `tarkh-desktop v1.3.0` en Rust pur (binaire statique de `637 KB`, télémétrie `⚡ KV Cache %`)

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-light.png" width="100%" alt="Tarkh Desktop v1.3.0 Light Mode with KV Cache telemetry" /></a><br/>
      <sub><b>Tarkh Desktop (Mode clair)</b> — Espace à 3 volets + <code>⚡ KV Cache %</code> en direct · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Voir le MP4 1.0× en direct</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="100%" alt="Tarkh Desktop v1.3.0 Dark Mode" /><br/>
      <sub><b>Tarkh Desktop (Obsidian Dark)</b> — Rust std pur, <code>637 KB</code> x86_64 / <code>684 KB</code> Pi 5 aarch64 (<a href="../../../tarkh_desktop/README.md">Documentation Desktop</a>)</sub>
    </td>
  </tr>
</table>

### 4. Nouvelle interface de l'application Android Tarkh (APK ARM64 allégé de `19.94 MB`)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Android Models Hub and RAM-Aware Gallery" /><br/>
      <sub><b>Hub Modèles adapté à la RAM</b> — S'ajuste automatiquement aux appareils de 6–24 GB avec badges de capacités en direct</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Partage de calcul (USB-C &amp; BT)</b> — OpenCode, Cline, Claude Code et Web UI en 1 appui</sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 Obsidian Dark Chat UI" /><br/>
      <sub><b>Espace Obsidian Dark</b> — Chat hors ligne, bouton Vision, export PDF/PPTX et Continuité</sub>
    </td>
  </tr>
</table>

---

## `Nanbeige4.3-3B` Tarkh Boost — Benchmarks de qualité et de vitesse

Intégré nativement dans `quanta_core/nanbeige.hpp` (`22×2 = 44` couches bouclées, `TileQ4_0_4r` + décodeur spéculatif bloc-8 `DF2P` DFlash2, `0%` élagué, `2.46 GiB`) :

<p align="center">
  <img src="../../../reports/tarkh_v13_nanbeige43_boost_bench.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost vs Official Base on 5 Benchmarks" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../../reports/tarkh_v13_nanbeige43_s24_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Samsung Galaxy S24 Ultra (19.9 tok/s)" />
    </td>
    <td width="50%">
      <img src="../../../reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Speed on Raspberry Pi 5 (6.61 tok/s)" />
    </td>
  </tr>
</table>

---

## Galerie d'agents mobiles Tarkh vs. Unsloth Dynamic 2.0 officiel

Chaque agent compact de [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) est entraîné via le pipeline de distillation sensible à la quantification et de model-soup de Tarkh, puis évalué face aux GGUF officiels Unsloth Dynamic 2.0 (voir aussi [`docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4`](../../../docs/screenshots/tarkh-v13-models-benchmark-showcase.mp4)) :

<p align="center">
  <img src="../../../reports/tarkh_vs_unsloth_pareto_frontier.svg" width="100%" alt="Tarkh Mobile Agent Gallery Pareto Frontier vs Official Unsloth Dynamic 2.0" />
</p>

<table>
  <tr>
    <td width="50%">
      <img src="../../../reports/tarkh_vs_unsloth_head2head_bars.svg" width="100%" alt="Direct Head-to-Head Benchmark Scores vs Unsloth Dynamic 2.0" />
    </td>
    <td width="50%">
      <img src="../../../reports/tarkh_cross_architecture_proof.svg" width="100%" alt="Cross-Architecture Proof Across 10 Model Families" />
    </td>
  </tr>
</table>

<p align="center">
  <img src="../../../reports/tarkh_slides_2b_benchmark.svg" width="78%" alt="Tarkh-Slides Offline Enterprise PPTX Model Benchmark" />
</p>

---

## Gamme de modèles (100 % alignée sur Hugging Face)

### 1. `Nanbeige4.3-3B` (Bouclé 44L) — [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) *(Nouveau `v1.3.0`)*

| Artefact (en ligne sur HF) | Taille | Élagage | Qualité 5-Bench (`Macro` / `Tool-Call` / `MBPP+`) | Galaxy S24 Ultra (`--vk-lock`) | Raspberry Pi 5 (16 GB) |
|---|---:|---:|---:|---:|---:|
| [**`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf) | **`2.46 GiB`** | **`0%`** (`44L`) | **`80.42%`** / **`100%`** / **`84.2%`** | **`19.9 tok/s`** *(+DFlash2, `3.67×`)* | **`6.61 tok/s`** *(+DFlash2, `3.46×`)* |
| [**`nanbeige43-dflash2-q4.pack`**](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF/resolve/main/nanbeige43-dflash2-q4.pack) | **`469 MiB`** | — | **100% sans perte `0-ULP`** | `0.01 s` démarrage · `acc 66–77%` | `0.01 s` démarrage · `520 ms` vérif. |

---

### 2. `Qwen4-35B-A3B` — [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)

MoE hybride 35B + Gated DeltaNet + PLE diffusé en Flash (`0 MiB` de RAM pour la table de n-grammes de 160M lignes) + MTP Dec-7 natif / DFlash2 / Vision native (`quanta_core/qwen4_vision.hpp`) :

| Modèle / Compagnon (en ligne sur HF) | Disque / RAM active | Élagage | Qualité (`En direct` / `Blind PPL`) | S24 Ultra (`quanta_core v1.3.0`) | Raspberry Pi 5 (`v6.3` Turbo) |
|---|---:|---:|---:|---:|---:|
| [**`256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf) | `15.42` / **`6.06 GiB`** *(`--vk-lock`)* | **`0%` (`256E`)** | **`8.9 / 10`** *(0% élagué)* | **`10.91`** Python · **`15.08`** Édition (`2.21×`) | **`15.20 tok/s`** CLI · **`14.41`** SSE temps réel (`0` swap) |
| [**`96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-BF16-BalREAP-Q4Core-SymQ2-PerBlockPV.gguf) | `10.10` / **`4.54 GiB`** *(`--vk-lock`)* | `62.5%` (`96E`) | `EN 12.29` / `ML-6 15.31` | **`18.8–20.9`** `B=1` · **`15.0` à `64K`** | Adapté aux ARM64 8–16 GB |
| [**`96E-Turbo-Q4Core-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-96E-Turbo-Q4Core-Q2-PV.gguf) | `10.10` / **`4.74 GiB`** | `62.5%` (`96E`) | `12.78` / `0.850` | **`21.3`** `B=1` · **`30.7`** Suf32 · **`58.0`** `pp` | **`13.10 tok/s`** (`+MTP`, `3.53 GiB` RAM) |
| [**`128E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-128E-Q2-PV.gguf) / [**`256E-Q2-PV.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/Qwen4-35B-A3B-Tarkh-Mobile-256E-Q2-PV.gguf) | `11.92` / `21.63 GiB` | `50%` / `0%` | `10.91` / **`9.71`** | Téléphones 16 GB / GPU / Apple Silicon | `132.6–168.0 tok/s` sur RTX 3090 |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40Core-SymQ2-Stripped.gguf) | **`245.7 MiB`** | — | **100% exact au bit près** | **`10.91`** Python · **`15.08`** Édition (`-218 MiB`) | Décodeur MTP mobile recommandé |
| [**`mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf) / [**`Q4K`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q4K-Stripped.gguf) | `462` / `464 MiB` | — | **100% exact au bit près** | `1.92×` CPU | **`15.20 tok/s`** Pi 5 (`87.5%` acc · `23.6 ms` draft) |
| [**`mmproj-Qwen4-35B-A3B-Q8_0.gguf`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-Q8_0.gguf) / [**`qwen4-dflash2-q4.pack`**](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF/resolve/main/qwen4-dflash2-q4.pack) | `586` / `212 MiB` | — | Vision native / DF2 | Vision 1-appui (`Fixes #6`) · `2.02×` DF2 | **`2.93 s`** encodage ViT 256×256 sur Pi 5 |

---

### 3. `MiniCPM5-15B-A2.5B` — [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF)

| Modèle / Compagnon (en ligne sur HF) | Taille / RAM active | Élagage / `K` | Blind KLD | S24 Ultra Court / `16K` / `32K` (`0` swap) | Qualité en direct | Appareil cible |
|---|---:|---:|---:|---:|---:|---|
| [**`160E-Hybrid8L-1KChat-v13PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid8L-1KChat-v13PV.gguf) | **`5.74 GiB`** *(`5.88` `--vk-lock`)* | **`0%`** (`160E`, `K=16`) | **`0.2332`** *(`-31%`)* | **`24.13`** / **`15.69`** / **`12.84 tok/s`** | **`8.8 / 10`** | **Flagships 12 GB — Champion Code & `32K`** |
| [**`160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Mobile-160E-Hybrid4L-Q4Core-Q2SymExp-PV.gguf) | **`5.10 GiB`** | **`0%`** (`160E`, `K=16`) | `0.3380` | **`27.5–29.5`** / **`25.5`** / **`23.9 tok/s`** | **`8.1 / 10`** | **Téléphones 12 GB — Vitesse brute maximale** |
| [**`MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors`**](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Tarkh-Prefetch2L-ML8-v2.safetensors) | `32.5 MiB` | — | Lookahead | Préchargeur d'experts sur 2 couches | Sans perte | Préchargeur de streaming optionnel |

---

### 4. `Inkling-2-Mini` — [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile)

| Modèle / Compagnon (en ligne sur HF) | Taille | Élagage / `K` | Blind KLD / Top-1 | S24 Ultra `4K` (`B=1` / `pp256`) | S24 Ultra `128K` (`0` débord.) | Appareil cible |
|---|---:|---:|---:|---:|---:|---|
| [**`Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Turbo-48E-AllQ2Core-K4-PV2.gguf) | **`3.17 GiB`** | `62.5%` (`48E`, `K=4`) | `0.597` / `70.9%` | **`28.5`** / **`36.1 tok/s`** | **`19.3 tok/s`** *(`5.18 GiB` libres)* | **Téléphones 6–12 GB (Vitesse `128K`)** |
| [**`Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-v3-Mobile-48E-PureQ2-Q4-K4-PV2.gguf) | **`3.27 GiB`** | `62.5%` (`48E`, `K=4`) | **`0.483`** / **`74.1%`** | **`24.3`** / **`37.1 tok/s`** | **`16.2 tok/s`** *(`4.97 GiB` libres)* | **Téléphones 8–12 GB (Qualité compacte)** |
| [**`Tarkh-Prism-Max-K6.gguf`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/Inkling-2-Mini-Tarkh-Prism-Max-K6.gguf) | **`7.26 GiB`** | **`0%`** (`128E`, `K=6`) | **`0.098`** / **`89.6%`** | `61.7 tok/s` sur RTX 3090 | *16 GB+ uniquement* | **Téléphones 16 GB+, Pi 5, GPU bureau** |
| [**`inkling-selfspec-p1-q8.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q8.pack) / [**`q4.pack`**](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile/resolve/main/inkling-selfspec-p1-q4.pack) | `31.3` / `16.6 MiB` | — | **100% sans perte** (`@tarat_211`) | **`89.5%–92.6%`** acc CPU · **`83.5%`** S24U | Retour arrière SWA KV exact au bit près | Optionnel `--self-spec-lora` |

---

### 5. Galerie d'agents mobiles sous les 5B — [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) *(Nouveau `v1.3.0`)*

| Modèle (en 1 appui dans le Hub Modèles Tarkh et la galerie Web USB-C) | Taille | Score notable vs. Unsloth Dynamic 2.0 | Palier RAM |
|---|---:|---|---:|
| **`Qwen3-0.6B · Tarkh Ultra-Hybrid`** (`Q4_K_M`) | `0.40 GB` | **`68.8 TPAI`** (`+35.6` vs Unsloth 0.6B — bat Unsloth 2B !) · `62 tok/s` S24U | `4–6 GB` |
| **`Tarkh-Slides-0.8B (PPTX)`** (`Q4_0`) | `0.50 GB` | **`89.2 / 100`** Eval-20 (`98.5` FR) · `47.9 tok/s` S24U | `4–6 GB` |
| **`LFM2.5-1.2B · Tarkh DistillV4`** (`Q4_0`) | `0.70 GB` | **`70.4 TPAI`** · `37 tok/s` S24U | `4–6 GB` |
| **`Qwen3-1.7B · Tarkh Ultra-Hybrid`** (`RCO-0.9G` / `Q4_0`) | `0.84–1.05 GB` | **`74.5–80.2 TPAI`** · `22 tok/s` S24U | `6 GB` |
| **`Qwen3.5-2B · Tarkh Omega`** (`Q4_K_M`) | `1.29 GB` | **`76.3 TPAI`** · agent hybride compact | `6–8 GB` |
| **`SmolLM3-3B` / `Llama-3.2-3B` / `Granite-4.0-Micro` · DistillV5** | `1.81–2.10 GB` | **`79.1–87.0 TPAI`** (`+11.6` à `+26.2` vs Unsloth) | `8 GB` |
| **`Ministral-3-3B · Tarkh DistillV5`** (`Q4_K_M`) | `2.15 GB` | **`94.0 TPAI`** · `PPL 8.07` | `8 GB` |
| **`Qwen3-4B · Tarkh Apex RCO`** (`Q4_0`) | `2.30 GB` | **`95.5 TPAI`** (`+13.4` vs Unsloth) | `8–12 GB` |
| **`Qwen3.5-4B · Tarkh QAT-V5`** / **`Phi-4-mini`** / **`Gemma-3-4B`** | `2.49–2.55 GB` | **`77.6–94.8 TPAI`** · `90%` HumanEval (`Phi-4-mini`) | `8–12 GB` |
| **`Qwen3-8B · Tarkh DistillV5`** (`Q4_K_M`) | `5.03 GB` | **`93.2 TPAI`** · `PPL 7.84` | `12 GB` |

---

## Architecture Continuité & Calcul (USB-C · Bluetooth · Raspberry Pi 5 · Tarkh Desktop)

<p align="center">
  <img src="../../../reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.0 Continuity Architecture — USB-C Web UI, Bluetooth Tablet Pairing, Tarkh Desktop, and Raspberry Pi 5" />
</p>

<p align="center">
  <img src="../../../reports/v13/tarkh_v13_msa2_qsa_long_context.svg" width="100%" alt="Tarkh v1.3.0 MSA-2 and QSA Long-Context Scaling on Samsung Galaxy S24 Ultra" />
</p>

- **Guide utilisateur complet de l'application** : [APP-GUIDE.md](./APP-GUIDE.md)
- **Serveur de calcul (Web UI USB-C, Bluetooth RFCOMM, OpenCode / Claude Code / Cline)** : [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 / Linux ARM64 (Qwen4 natif à `15.20 tok/s` + Nanbeige à `6.61 tok/s` + passerelle)** : [RASPBERRY-PI.md](./RASPBERRY-PI.md)
- **Client lourd en Rust pur (`tarkh-desktop`)** : [tarkh_desktop/README.md](../../../tarkh_desktop/README.md)
- **Apple Silicon (iOS / iPadOS / macOS — *Build expérimental · prêt pour les tests*)** : [docs/IOS-EXPERIMENTAL.md](../../../docs/IOS-EXPERIMENTAL.md)

---

## Installation et lancement en 60 secondes

1. **Application Android (APK ARM64 allégé de `19.94 MB`)** : Téléchargez `Tarkh-v1.3.0-arm64.apk` depuis [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (sélection automatique Dual-ISA `i8mm` + ARM64 portable).
2. **Ajouter des modèles (Galerie ou dossier de dépôt sans copie)** : Parcourez **Tarkh → Models** pour télécharger depuis la galerie adaptée à la RAM (`Nanbeige4.3-3B Tarkh Boost`, `Tarkh-Agent-Mobile-GGUF`, `Qwen4-35B`, `MiniCPM5-15B`, `Inkling-2-Mini`), ou déposez directement vos fichiers `.gguf` dans `/Android/media/dev.quanta.quanta_app/models/` et appuyez sur **Rescan**.
3. **Connecter un PC, une tablette ou un Raspberry Pi 5** :
   - **Interface Web USB-C (zéro installation)** : Branchez le téléphone en USB-C, exécutez `adb forward tcp:8080 tcp:8080` et ouvrez `http://127.0.0.1:8080/` dans n'importe quel navigateur de bureau.
   - **Tarkh Desktop (binaire Linux statique de `637 KB`)** : `./tarkh-desktop-linux-x86_64 --backend http://127.0.0.1:8080 --workspace .`
   - **Continuité Bluetooth (Téléphone ↔ Tablette / PC)** : Ouvrez **Tarkh Continuity (`Host | Client`)** ou exécutez `python3 bin/tarkh-bridge.py --bt auto --port 8080`.
   - **Raspberry Pi 5 (16 GB)** : `./bin/install-raspberry-pi.sh` ou lancez `quanta_core` nativement (`15.20 tok/s` CLI / `14.41 tok/s` SSE temps réel Qwen4-35B, `6.61 tok/s` Nanbeige4.3-3B).

---

## Compilation depuis les sources et vérifications

```bash
# 1. Compiler les moteurs Android Dual-ISA ARM64 (libquanta_core.so + libquanta_core_i8mm.so, NDK 28)
./bin/build-quanta-core.sh

# 2. Exécuter les tests unitaires C++20 sur hôte (35/35 noyaux + Nanbeige bouclé 44L + BPE + Qwen4 Vision + Inkling self-spec)
g++ -std=c++20 -O3 -Iquanta_core quanta_core/test_kernels.cpp -o /tmp/test_kernels -lpthread -ldl && /tmp/test_kernels

# 3. Vérifier la syntaxe C-ABI Apple Silicon, le pont Bluetooth TKBT et l'autotest Tarkh Desktop en Rust pur
g++ -std=c++20 -DQUANTA_APPLE_EMBEDDED=1 -fsyntax-only -Iquanta_core quanta_core/quanta_c_api.cpp
python3 bin/tarkh-bridge.py --self-test
./bin/build-desktop-release.sh dist/desktop-v1.3.0 && ./dist/desktop-v1.3.0/tarkh-desktop-linux-x86_64 --self-test

# 4. Exécuter l'analyse statique Flutter (0 problème), la suite de tests (75/75 PASS) et la compilation de l'APK ARM64 allégé <20 MB
cd quanta_app && flutter analyze && flutter test && flutter build apk --release --split-per-abi --target-platform android-arm64
```
