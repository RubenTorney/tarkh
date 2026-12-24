# Guide Tarkh pour macOS (Apple Silicon M1-M4 et anciens Mac Intel x86_64, 8 Go / 16 Go+)

**Langues (16) :** [English](../../MACOS-GUIDE.md) | **Français** | [Español](../es/MACOS-GUIDE.md) | [Deutsch](../de/MACOS-GUIDE.md) | [Italiano](../it/MACOS-GUIDE.md) | [Português](../pt/MACOS-GUIDE.md) | [Русский](../ru/MACOS-GUIDE.md) | [简体中文](../zh-CN/MACOS-GUIDE.md) | [繁體中文](../zh-TW/MACOS-GUIDE.md) | [日本語](../ja/MACOS-GUIDE.md) | [한국어](../ko/MACOS-GUIDE.md) | [العربية](../ar/MACOS-GUIDE.md) | [हिन्दी](../hi/MACOS-GUIDE.md) | [Bahasa Indonesia](../id/MACOS-GUIDE.md) | [ไทย](../th/MACOS-GUIDE.md) | [Tiếng Việt](../vi/MACOS-GUIDE.md)

> **Bêta communautaire macOS (`v2.4.1-macos-beta.1` sur la branche `feat/macos-intel-universal`)**
> Faites tourner des modèles MoE Tarkh `.tarkh` de 15B à 35B (0% élagués) 100% hors ligne sur **Apple Silicon (M1-M4)**, **anciens Mac Intel 2013-2020 (8 Go / 16 Go+)** et **Mac Intel pré-2013**. Zéro Python, zéro Docker, zéro clé cloud, et **les 16 langues d'interface** intégrées nativement dans **Tarkh Desktop** et **Tarkh.app**.

- **Télécharger les binaires macOS Bêta :** [Pre-Release GitHub `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1)
- **Partager vos retours et benchmarks :** [Issue Benchmark Matériel](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) | [Signaler un bug / Retour](https://github.com/RubenTorney/tarkh/issues/new)

---

## 1. Vraies captures d'écran de l'interface sur macOS

Tarkh sur macOS propose exactement la même interface suisse monochrome, le Cockpit de diagnostic en direct, la Galerie de modèles en 1 clic, la passerelle IDE, le partage serveur Wi-Fi LAN et les 16 langues que sur Linux, Windows, Android et Raspberry Pi 5.

### Espace de travail clair (Paper Light) & Cockpit de diagnostic (macOS)
![Tarkh Desktop sur macOS - Espace de travail et Cockpit de diagnostic](../../assets/screenshots/macos-desktop-cockpit.png)

### Moteur local `quanta_core`, limite mémoire sûre et profils Éco / Équilibré / Max
![Tarkh Desktop sur macOS - Moteur local quanta_core et profils](../../assets/screenshots/macos-desktop-engine.png)

### Galerie de modèles en 1 clic (Champions Tarkh v2)
![Tarkh Desktop sur macOS - Galerie de modèles](../../assets/screenshots/macos-desktop-gallery.png)

### Passerelle IDE & Partage serveur sur Wi-Fi local (LAN)
![Tarkh Desktop sur macOS - Passerelle IDE et partage LAN](../../assets/screenshots/macos-desktop-ide-lan.png)

### Mode sombre Obsidian & sélecteur 16 langues en direct (exemple : Français)
![Tarkh Desktop sur macOS - Mode sombre Obsidian](../../assets/screenshots/macos-desktop-dark.png)
![Tarkh Desktop sur macOS - Interface en français](../../assets/screenshots/macos-desktop-fr.png)

---

## 2. Quel Mac et quel binaire choisir ?

| Génération de Mac | Architecture CPU et ISA | macOS minimum | Binaire recommandé |
|---|---|---|---|
| **Apple Silicon (2020-2026 : M1 / M2 / M3 / M4)** | `arm64` (NEON + DotProd + FP16) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-arm64` + `tarkh-desktop-macos-arm64` (ou Universal) |
| **Anciens Mac Intel (2013-2020 : Haswell à Comet Lake)** | `x86_64` (AVX2 + FMA + F16C) | macOS 11.0 (Big Sur)+ | `quanta_core-macos-x86_64` + `tarkh-desktop-macos-x86_64` (ou Universal) |
| **Mac Intel pré-2013 (2011-2012 : Sandy/Ivy Bridge)** | `x86_64` (SSE4.2, sans AVX2/FMA) | macOS 10.15 (Catalina)+ | `quanta_core-macos-x86_64-legacy` + `tarkh-desktop-macos-x86_64` |
| **Paquet Universal Mac (Intel 2013+ et Apple Silicon)** | Mach-O Universal `arm64` + `x86_64` | macOS 11.0 (Big Sur)+ | `Tarkh-macOS-universal.app.zip` / `quanta_core-macos-universal` / `tarkh-desktop-macos-universal` |

> **Détection matérielle automatique :** l'installeur 1 ligne ci-dessous détecte tout seul Apple Silicon (même depuis un terminal Rosetta 2), les Mac Intel 2013-2020 AVX2 et les anciens Mac Intel pré-2013 sans AVX2, vérifie le SHA-256 et retire la quarantaine Gatekeeper automatiquement.

---

## 3. Modèles recommandés selon la RAM du Mac (8 Go / 16 Go / 24+ Go)

Les trois champions MoE Tarkh v2 tournent 100% en local avec **`TARKH-MFlashKV-Edge v2`** automatique (`APFS` 4 Kio) et le **Quanta Hot-Expert RAM Pool** (`F_NOCACHE`) :

| RAM du Mac | Meilleur modèle au quotidien | Modèle MoE plus large | Notes |
|---|---|---|---|
| **Mac 8 Go** (Intel ou M1/M2) | **`MiniCPM5-15B-A2.5B-Tarkh-v2.1-S`** (`3.66 GiB`) ou **`v2.0`** (`4.04 GiB`) | **`Inkling-2-Mini-Tarkh-v2.1-S`** (`5.79 GiB`, Hot-Expert Pool auto) | Garder le contexte entre 8K et 32K pour rester fluide. |
| **Mac 16 Go** (ancien MacBook Pro / iMac / Mac mini Intel ou Apple Silicon) | **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`, 100% en RAM) et **`Inkling-2-Mini`** (`6.63 GiB`, 100% en RAM) | **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB` + PLE `pread`, Hot-Expert Pool auto) | Zéro swap thrashing grâce au bypass froid `F_NOCACHE` et au calcul mémoire `vm_statistics64`. |
| **Mac 24 Go - 64+ Go** | **`Qwen4-35B-A3B-Tarkh-v2`** (`L` / `XL`) | Les 3 champions 100% en RAM | Contexte jusqu'à `128K` / `256K` avec `BinKV-Q4`. |

---

## 4. Installation rapide (2 options)

### Option A : Installeur en 1 ligne (`tarkh-desktop` + `quanta_core`, recommandé)

Fonctionne sur **Apple Silicon**, **Mac Intel 2013-2020 (AVX2)** et **anciens Mac Intel pré-2013 (SSE4.2)** :

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash
```

Test à blanc sans rien modifier sur le disque (affiche le modèle Mac, AVX2, cœurs, RAM et modèle recommandé) :

```bash
curl -fsSL https://github.com/RubenTorney/tarkh/releases/download/v2.4.1-macos-beta.1/install-macos.sh | bash -s -- --check
```

Puis lancer Tarkh Desktop :

```bash
export PATH="$HOME/.local/bin:$PATH"
tarkh
```

### Option B : Application macOS native Universal (`Tarkh.app`)

1. Téléchargez **`Tarkh-macOS-universal.app.zip`** sur la [Pre-Release `v2.4.1-macos-beta.1`](https://github.com/RubenTorney/tarkh/releases/tag/v2.4.1-macos-beta.1).
2. Décompressez et glissez **`Tarkh.app`** dans `/Applications/`.
3. Comme cette bêta communautaire n'est pas encore notariée avec un certificat Apple Developer payant, retirez une fois l'attribut Gatekeeper dans le Terminal :

```bash
xattr -cr /Applications/Tarkh.app
open /Applications/Tarkh.app
```

4. Dans l'application, ouvrez **Paramètres -> Langue** pour choisir l'une des **16 langues supportées**, puis installez un modèle depuis la galerie en 1 clic.

---

## 5. Transformer un ancien Mac 16 Go en serveur IA Wi-Fi silencieux

Vous pouvez recycler un ancien MacBook Pro, Mac mini ou iMac 16 Go sur votre réseau local pour servir Tarkh sur vos téléphones, tablettes, PC portables et agents de code (OpenCode, Claude Code, Cline, Roo) via Wi-Fi avec authentification par jeton Bearer automatique :

```bash
# Serveur LAN headless + interface + passerelle OpenAI sur le port 4173 :
tarkh --lan --no-open
```

- Ouvrez l'URL LAN et le jeton Bearer affichés depuis n'importe quel appareil du Wi-Fi.
- Choisissez le profil **Éco** (ou `--power-mode eco`) pour garder les ventilateurs discrets.

---

## 6. Compiler depuis les sources sur macOS

```bash
git clone -b feat/macos-intel-universal https://github.com/RubenTorney/tarkh.git
cd tarkh

# Apple Silicon (M1-M4) :
clang++ -std=c++20 -O3 -mcpu=native -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Mac Intel (2013-2020 Haswell-Comet Lake, AVX2+FMA+F16C) :
clang++ -std=c++20 -O3 -mavx2 -mfma -mf16c -mmacosx-version-min=11.0 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Ancien Mac Intel pré-2013 (SSE4.2, sans AVX2/FMA, macOS 10.15+) :
clang++ -std=c++20 -O3 -mno-avx2 -mno-avx -mno-fma -msse4.2 -mmacosx-version-min=10.15 -pthread -Iquanta_core quanta_core/main.cpp -o quanta_core

# Tarkh Desktop en Rust pur (zéro crate externe) :
cd tarkh_desktop && MACOSX_DEPLOYMENT_TARGET=11.0 cargo build --release
```

---

## 7. Aidez-nous à tester (retours attendus)

Lancez le diagnostic matériel de 2 secondes et partagez vos retours (en particulier sur **anciens Mac Intel 16 Go** et **macOS 11/12/13**) :

```bash
quanta_core --doctor
```

Indiquez idéalement dans votre retour :
1. Modèle de Mac et année (ex. `MacBookPro15,1`, Intel i7 2018 16 Go, ou Mac mini M2 16 Go)
2. Version de macOS (`sw_vers -productVersion`)
3. Binaire testé (`install-macos.sh` / `Tarkh.app` / `x86_64` / `x86_64-legacy` / `arm64`)
4. Modèle testé + vitesses `pp` / `tg` (`tok/s`) et comportement RAM

Auteur : Ruben Torney ([rubentorney.com](https://rubentorney.com))
