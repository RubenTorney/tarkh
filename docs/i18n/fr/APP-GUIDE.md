# Guide de l'application mobile Tarkh — Installation, configuration et usage quotidien (`v1.3.0`)

**Tarkh** est un espace de travail Android 100 % privé et hors ligne par conception (`quanta_app/`, **APK ARM64 allégé de `19.94 MB`**), propulsé par notre moteur d'inférence C++20 ARM64 sans dépendance (`quanta_core`, `2.2 MB`). Il exécute **quatre architectures natives C++20** — **`Nanbeige4.3-3B` (Bouclé 44L)**, **`Qwen4-35B-A3B`**, **`MiniCPM5-15B-A2.5B`** et **`Inkling-2-Mini`** — ainsi que la **galerie d'agents mobiles Tarkh** entièrement sur l'appareil, sans compte cloud, sans télémétrie et sans clé API.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-models-gallery.png" width="100%" alt="Tarkh v1.3.0 Mobile Models Hub" /><br/>
      <sub><b>Hub Modèles adapté à la RAM</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-share-usbc.png" width="100%" alt="Tarkh v1.3.0 Share Compute via USB-C and Bluetooth" /><br/>
      <sub><b>Partage de calcul (USB-C &amp; BT)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../../docs/screenshots/v13-mobile-chat-dark.png" width="100%" alt="Tarkh v1.3.0 Obsidian Dark Chat" /><br/>
      <sub><b>Espace Obsidian Dark</b></sub>
    </td>
  </tr>
</table>

---

## 1. Configuration requise et répartition matérielle

| Palier | RAM recommandée | Meilleurs modèles `v1.3.0` | Vitesse mesurée (Galaxy S24 Ultra, `--vk-lock`) |
|---|---:|---|---:|
| **Téléphones 4–6 GB** | 4–6 GB | **`Qwen3-0.6B Tarkh Ultra-Hybrid`** (`0.40 GB`, `68.8 TPAI`), **`Tarkh-Slides-0.8B`** (`0.50 GB`, PPTX), **`LFM2.5-1.2B`** (`0.70 GB`), **`Qwen3-1.7B Ultra-Hybrid`** (`0.84–1.05 GB`) | **`22–62 tok/s`** |
| **Téléphones 8 GB** | 8 GB | **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `80.4%` macro, `100%` Tool-Call) + `DFlash2`, **`Ministral-3-3B`** (`94.0 TPAI`), **`Qwen3-4B Apex`** (`95.5 TPAI`), **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, `128K`) | **`19.9 tok/s`** (`Nanbeige + DF2`), **`28.5 tok/s`** (`Inkling`) |
| **Flagships 12 GB** *(S24 Ultra, SD8 Gen 2/3/Elite)* | 12 GB | **`MiniCPM5-15B-A2.5B 160E Hybrid8L-1KChat`** (`5.74 GiB`, 0% élagué), **`Qwen4-35B 96E`** (`4.54 GiB` verrouillés), ou **`Qwen4-35B 256E-Unpruned-v2`** (`15.42 GiB`, 0% élagué, `6.06 GiB` verrouillés sous Vulkan !) | **`24.1–29.5 tok/s`** (`MiniCPM5`), **`15.9–20.9 tok/s`** (`Qwen4-96E`), **`10.9–15.1 tok/s`** (`Qwen4-256E`) |
| **Téléphones 16 GB+ / Tablettes / Pi 5 (16 GB) / Mac** | 16 GB+ | **`Qwen4-35B 256E-Unpruned-v2`** + **`Dec-7 MTP`**, **`Inkling-2-Mini Prism-Max-K6`** (`7.26 GiB`, 0% élagué) | **`15.20 tok/s`** CLI (`14.41` en direct) sur Pi 5 · `15–30+ tok/s` mobile |

- **Verrouillage en RAM UMA non swappable Vulkan KGSL (`--vk-lock`)** : Alloue le bloc chaud du modèle (`4.5–6.1 GiB`) en mémoire pilote GPU `DEVICE_LOCAL | HOST_VISIBLE | HOST_CACHED | HOST_COHERENT` sur Android sans root — réduisant `RssAnon` d'environ 95 %, maintenant **`VmSwap = 0.0 MiB`** et augmentant le débit multi-tours de **`+31.5%` à `+53.4%`** avec un TTFT **`2.8×–4.5×` plus rapide**.
- **Répartition automatique Dual-ISA** : Embarque à la fois `libquanta_core.so` (ARMv8.2-A `dotprod+fp16` portable) et `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) et sélectionne automatiquement le binaire sûr le plus rapide.
- **Boost ADPF PowerHAL** : Enregistre les threads travailleurs des cœurs haute performance auprès d'`ADynamicPerformanceHintManager` d'Android (`target=10 ms`) pour maintenir des fréquences d'horloge maximales.

---

## 2. Installation étape par étape (60 secondes)

### Étape 1 — Installer l'APK Android
1. Téléchargez **`Tarkh-v1.3.0-arm64.apk`** (`19.94 MB`) depuis [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (ou installez-le via `adb install -r Tarkh-v1.3.0-arm64.apk`).
2. Autorisez l'installation d'applications inconnues (**Install unknown apps**) si demandé, puis ouvrez **Tarkh**.

### Étape 2 — Choisir des modèles dans la galerie adaptée à la RAM (ou le dossier de dépôt)
Ouvrez **Models → Gallery** pour parcourir des modèles pré-testés filtrés automatiquement selon la RAM réelle de votre téléphone :
- **Meilleur modèle compact polyvalent (0% élagué, téléphones 8 GB+)** : [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF) — `Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf` (`2.46 GiB`, `80.42%` macro, `100%` Tool-Call) + `nanbeige43-dflash2-q4.pack` optionnel (`469 MiB`, **`19.9 tok/s`** sur S24 Ultra).
- **Agents sous les 5B ultra-rapides (téléphones 4–12 GB)** : [`RTorney/Tarkh-Agent-Mobile-GGUF`](https://huggingface.co/RTorney/Tarkh-Agent-Mobile-GGUF) — `Qwen3-0.6B Ultra-Hybrid` (`62 tok/s`), `Tarkh-Slides-0.8B` (PowerPoint hors ligne), `Ministral-3-3B`, `Qwen3-4B Apex` (`95.5 TPAI`), `Phi-4-mini`, `Llama-3.2`, `Gemma-3`, `Granite-4.0-Micro`.
- **MoE multimodal phare 35B (téléphones 12 GB+)** : [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF) — `256E-Unpruned-v2` (`0%` élagué, `8.9/10`) + MTP Dec-7 `SymQ2` de `246 MiB` + `mmproj-Qwen4-35B-A3B-Q8_0.gguf` optionnel (`586 MiB`, Vision native `Fixes #6`).
- **Phare 15B pour le code et le contexte long 32K (téléphones 12 GB)** : [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-GGUF) — `160E-Hybrid8L-1KChat-v13PV` (`5.74 GiB`, `0` swap, `24.13 tok/s`).
- **Contexte compact `128K` (téléphones 6–12 GB)** : [`RTorney/Inkling-2-Mini-Tarkh-Mobile`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile) — `v3-Turbo` (`3.17 GiB`, `19.3 tok/s @ 128K`).

**Dossier de dépôt sans copie (recommandé pour les GGUF de `5–16 GiB`)** : Copiez directement les fichiers `.gguf` / `.pack` / `mmproj-*.gguf` dans :
```text
/Android/media/dev.quanta.quanta_app/models/
```
Puis appuyez sur **Rescan** dans **Models → Installed**. Zéro permission de stockage requise, zéro duplication de fichier !

### Étape 3 — Auto-calibration (une seule fois)
Ouvrez **Models → Engine** et appuyez sur **Auto-Calibrate** afin que Tarkh mesure la topologie réelle de vos cœurs, votre bande passante LPDDR et la marge disponible pour le verrouillage UMA Vulkan.

---

## 3. Fonctionnalités principales et mode d'emploi

### Mode dédié et purge de RAM en 1 appui
Dans **Models → Engine → Phone memory** :
- **Jauge RAM / ZRAM en direct et pilule Vulkan Lock** : Confirme que les poids de votre modèle sont épinglés en mémoire KGSL non swappable (`VmSwap = 0`).
- **Bouton `Purge background RAM` en 1 appui** : Libère `1.0–2.5 GiB` de mémoire mise en cache en arrière-plan avant de charger `Qwen4-256E` ou `MiniCPM5-Hybrid8L`.
- **Raccourci `Airplane mode` en 1 appui** : Coupe les radios en arrière-plan et les démons de synchronisation pour obtenir la marge thermique et mémoire maximale en continu.

### Vision native Qwen4 en 1 appui (`mmproj`, `Fixes #6`)
- Placez `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (`586 MiB`) aux côtés de votre GGUF `Qwen4-35B-A3B` dans `/Android/media/dev.quanta.quanta_app/models/` (ou importez-le).
- Un **pictogramme œil Vision** apparaît dans la barre d'outils de l'éditeur de message — gardez Vision sur **OFF** pour le code texte pur afin d'économiser ~600 MiB de RAM, ou activez **ON** pour analyser des photos, documents, graphiques et captures d'écran 100 % hors ligne dans `quanta_core` !

### Continuité Tarkh simplifiée à 2 modes (`[ Host | Client ]`)
Appuyez sur l'icône **Continuity (`⇄`)** dans la barre supérieure :
- **`Host`** : Partagez le moteur de calcul local de votre téléphone via **Bluetooth / BLE** (faible consommation batterie, zéro drainage de point d'accès Wi-Fi) ou **USB-C** vers votre PC. Appuyez sur **Stop sharing** à tout moment pour déconnecter proprement.
- **`Client`** : Connectez un second appareil Android (par ex. Galaxy Tab) à votre téléphone via Bluetooth — discutez sur le grand écran de la tablette en vous appuyant sur le téléphone dans votre poche, et appuyez sur **Use local** à tout moment pour revenir à l'exécution locale.

### Préservation du contexte multi-tours, recherche plein texte et export hors ligne
- **Contexte multi-tours et rappel de recherche Web préservés** : Les résultats de recherche Web, les points de contrôle de préfixe KV et les tours interrompus restent intacts dans le contexte de la conversation au fil des messages suivants, évitant des recherches inutiles.
- **Obsidian Dark / Apple Frost Light**, **recherche plein texte dans l'historique**, **suppression par glissement / sélection multiple**, **cartes `<think>` repliables**, **pièces jointes PDF / `.docx` / `.pptx` / CSV / Code** et **export hors ligne vers PDF A4, PPTX 16:9, Markdown ou code source**.
- **Recherche Web optionnelle sans clé API** : Activez **Web** dans l'éditeur lorsque vous avez besoin de faits récents ; laissez-le sur **OFF** pour une confidentialité à 100 % en mode Avion.

### Partage du serveur de calcul (Web UI USB-C · Bluetooth · `tarkh-desktop`)
Ouvrez **Models → Share** pour servir :
- **Interface Web USB-C sans installation + Galerie de modèles** (`http://127.0.0.1:8080/` après `adb forward tcp:8080 tcp:8080`).
- **Client lourd `tarkh-desktop` en Rust pur** (`637 KB`, télémétrie `⚡ KV Cache %`).
- **Pont Bluetooth RFCOMM** (`python3 bin/tarkh-bridge.py --bt auto --port 8080`) pour ordinateurs portables et Raspberry Pi.
- **Préréglages clients en 1 appui** pour **OpenCode**, **Claude Code**, **Cline / Roo** et **`curl`**.
- Consultez [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) et [RASPBERRY-PI.md](./RASPBERRY-PI.md).

---

## 4. Dépannage et conseils avancés

- **RAM libre maximale pour `Qwen4-256E-Unpruned` (`15.42 GiB`) sur un téléphone de 12 GB** : Appuyez sur **Purge background RAM** (et éventuellement **Airplane mode**). Tarkh verrouille jusqu'à `6.06 GiB` en mémoire Vulkan KGSL tout en diffusant les experts froids avec fluidité depuis l'UFS 4.0 avec `0.0 MiB` de swap.
- **Démarrage à froid instantané en `0.06 s` sur `Qwen4`** : Pré-empaquetez une fois les tenseurs denses `Q4_0` avec `./quanta_core --repack-q4-inplace <model.gguf>` (réversible via `--unpack-q4-inplace`).
- **Remarque sur la génération d'images et Browser-Use** : Ces deux modules expérimentaux restent volontairement désactivés dans l'interface `v1.3.0` pendant que leurs moteurs mobiles poursuivent leur optimisation.
