# Guide de l'application mobile Tarkh : Installation, configuration et usage quotidien (`v2.4.3`)

**Tarkh v2.0** est un espace de travail IA mobile 100 % privé et hors-ligne par conception (`quanta_app/`, **16 langues** entièrement localisées dont **Français, English et 简体中文** avec changement instantané depuis la barre supérieure), propulsé par notre moteur C++20 ARM64 sans dépendance (`quanta_core` + format natif **`.tarkh` (`TARKH001`)**). Il exécute nos quatre champions v2.0 non-prunés (`0 %`) — **`Qwen4-35B-A3B` (`8,79 Gio`)**, **`Inkling-2-Mini` (`6,63 Gio`)**, **`MiniCPM5-15B-A2.5B` (`4,04 Gio`)** et **`Nanbeige4.3-3B` (`1,65 Gio`)** — entièrement sur l'appareil, sans compte cloud, sans télémétrie et sans clé API.

<table>
  <tr>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.1 Android en direct (Français)" /><br/>
      <sub><b>Espace Mobile (FR)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.1 Android en direct (English)" /><br/>
      <sub><b>Live Workspace (EN)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-share-usbc-fr-v21.png" width="100%" alt="Panneau USB-C & OpenCode Tarkh v2.1 (Français)" /><br/>
      <sub><b>USB-C & OpenCode</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-gallery-v21.png" width="100%" alt="Hub Modèles Signé Ed25519 Tarkh v2.1" /><br/>
      <sub><b>Hub Modèles Signé</b></sub>
    </td>
  </tr>
</table>

---

## Nouveautés Tarkh Mobile v2.4.3

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` activés par défaut (zéro flag)** : Activés automatiquement pour `Qwen4-35B-A3B` et `MiniCPM5-15B-A2.5B` avec **parité SHA-256 100 % bit-exacte** (`3/3` aiguilles exactes à `4,6K`) et **`-28,1 %` à `-28,3 %` de RAM KV** (`70,6 -> 50,6 Mio` sur Qwen4, `99,8 -> 71,8 Mio` sur MiniCPM5).
- **Benchmarks multi-contexte vérifiés sur Galaxy S24 Ultra (`12 Go`, `batt <= 35,0 C`, `temp=0.0`)** :
  - **`Qwen4-35B-A3B` (`7,96 Gio` `v2.1-M`)** : `0.5K` `pp 89,79 / tg 32,36` (`pic 56,35`, `50,6 Mio` KV) · `32K` **`79,17 / 31,32 t/s`** · `64K` **`78,76 / 30,70 t/s`** · `128K` **`69,05 / 25,12 t/s`** (`hot 60,6 Mio`) · **`256K` `56,64 / 21,39 t/s`** (`pic 31,81`, `hot 61,0 Mio`, SHA exact).
  - **`MiniCPM5-15B-A2.5B` (`4,04 Gio`)** : `0.5K` **`190,44 / 77,88 t/s`** (`86,49 t/s` avec `CoPrune-12` opt-in, `71,8 Mio` KV) · `4.6K` **`150,81 / 19,71 t/s`** (`3/3` aiguilles, SHA exact) · `16K` **`134,38 / 30,97 t/s`** · `32K` **`115,05 / 34,36 t/s`** · `64K` `63,50 / 9,34 t/s`.
  - **`Inkling-2-Mini` (`6,63 Gio`, 3-pass exact par défaut)** : `0.5K` **`53,04 / 23,05 t/s`** (`+11,5 %` prefill) · `4.6K` `42,54 / 7,25 t/s` (`3/3` exact) · `16K` **`39,98 / 19,20 t/s`** · `32K` `39,90 / 8,13 t/s`.
- **Correction UI Markdown (listes numérotées `1, 2, 3, 4`) et blocs de code RTL arabe** : Les listes numérotées séparées par des lignes vides conservent désormais leur numérotation continue (`1, 2, 3, 4` au lieu de `1, 1, 1, 1`), et les blocs de code restent strictement alignés de gauche à droite (`LTR`) dans les conversations en arabe (`RTL`).

---

## 1. Choix du modèle par RAM & réglages automatiques (zéro flag CLI)

Dans Tarkh v2.0, toutes les percées moteur — **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + débordement natif non lié `4 Kio` `f2fs` / `APFS`, parité `0-ULP`), **Lazy Geometric KV**, **Lazy Vision (`0 ms` / `0 Mio` au démarrage)**, **Quanta Hot-Expert RAM Pool**, **Prompt-Lookup lossless**, **cache persistant `.kvcache`**, **prefill hybride Vulkan** et **garde spéculative adaptative** — sont **100 % automatiques par défaut**, pilotées par trois profils simples : **`Éco / Équilibré / Max`**.

| Palier RAM | Bundle Clé en Main 1-Clic recommandé | Contenu & Architecture | Performances S24 Ultra ventilé (`12 Go`, 2× ventilateurs, `batt 27,0–31,4 °C`, zéro option) |
|---|---|---|---|
| **Téléphones 4–6 Go & iPhone 6 Go** | **`Nanbeige4.3-3B · Tarkh v2.0`** *(+ agents GGUF compacts)* | **`1,65 Gio`** `.tarkh` (`3,40 bpw`) + `0,26 Gio` `DFLASH-2` 16K | **`16/16 (100 %)`** TC · `0.5K`: **`pp 72,3 \| tg 16,0 t/s`** · `16K`: **`43,1 \| 7,1`** · `64K`: **`27,8 \| 2,8`** · `128K`: **`19,1 \| 1,5 t/s`** (`978,1` vs `10 032 Mio`, **`-90,3 %` / `-8,84 Gio`**) |
| **Téléphones 8 Go & iPhone 8 Go** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4,04 Gio`** `.tarkh` (`2,31 bpw`, 0 % pruné) + `0,03 Gio` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136,8 (pic) / 79,0 \| tg 41,5 (39,9) t/s`** · `16K`: **`87,8 \| 49,3 t/s`** (`acc 89 %`) · `64K`: **`63,5 \| 32,8 t/s`** (`-77 %` KV) · `128K`: **`46,8 \| 11,7 t/s`** (`-84,1 %`, `+13,9×` Block-16) · **`256K`: `28,6 \| 8,2 t/s`** (`-87,6 %`) |
| **Flagships 12 Go** *(Galaxy S24/S25 Ultra, Pixel 9 Pro)* | **`Qwen4-35B-A3B · Tarkh v2.0`** *(ou **`Inkling-2-Mini`** `6,63 Gio` + `0,21 Gio` `DFLASH-2`)* | **`8,79 Gio`** `.tarkh` (`2,15 bpw`, 0 % pruné) + `5,07 Gio` PLE `pread` + `0,14 Gio` `DFLASH-2` ML-24K + **`0,57 Gio` Lazy Vision `mmproj`** | `0.5K`: **`69,8 \| 22,0 t/s`** · `4K`: **`67,1 \| 20,1`** · `16K`: **`66,6 \| 19,5`** · `32K`: **`65,4 \| 19,6`** · `64K`: **`60,6 \| 17,4`** (`2,0×`) · `128K`: **`59,9 \| 17,0 t/s`** (`-85,0 %` KV) · **`256K`: `49,9 \| 11,2 t/s`** (`260,9` vs `2 260 Mio`, **`-88,5 %` / `-2,0 Gio`**) · Live JSON **`28,4`** / Code **`22,7 t/s`** · `GSM8K-50 94,0 %` · **Inkling-2** : `0.5K` **`22,9 \| 23,1`**, `128K` **`31,9 \| 9,9 t/s`** (`-84,4 %`) |
| **Téléphones / Tablettes 16 Go+** | **`Qwen4-35B-A3B · Tarkh v2.0`** *(Bundle Clé en Main + Lazy Vision)* | **`8,79 Gio`** résident plein + PLE + `DFLASH-2` + Lazy Vision | `0` page fault · Contexte `256K` via `TARKH-MFlashKV-Edge v2` + restauration `.kvcache` en **`159 ms`** (`46,7×` plus rapide) |

- **Quanta Hot-Expert RAM Pool automatique** : Sur Android/iOS `8–12 Go`, épingle les experts MoE chauds en RAM anonyme (`RssAnon`) et lit les experts froids via `::pread()` sans pollution du cache de pages (`POSIX_FADV_DONTNEED` sur Android ; `F_NOCACHE` + garde Jetsam `os_proc_available_memory()` sur iOS).
- **Double-ISA automatique** : Embarque `libquanta_core.so` (`dotprod+fp16`) et `libquanta_core_i8mm.so` (`i8mm SMMLA`) et sélectionne automatiquement le binaire optimal.
- **Profils `Éco / Équilibré / Max` & alerte thermique** : Par défaut sur **`Équilibré`**. En cas de chauffe prolongée, une bannière discrète propose un bouton **`Passer en Éco`** en 1 appui.

---

## 2. Installation étape par étape (60 secondes)

### Étape 1 — Installer l'APK Android (ou iOS Bêta)
1. Téléchargez **`Tarkh-v2.0-arm64.apk`** depuis [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (ou `adb install -r Tarkh-v2.0-arm64.apk`).
2. Autorisez l'installation d'applications inconnues si nécessaire puis lancez **Tarkh** (votre langue est détectée automatiquement parmi 16 langues ; le sélecteur en haut permet d'en changer à tout moment).
3. *Sur iPhone ?* Consultez [`docs/IOS-EXPERIMENTAL.md`](../../IOS-EXPERIMENTAL.md).

### Étape 2 — Bundles Galerie Clé en Main 1-Clic (Tous les fichiers associés · Réparation sans écrasement)
Ouvrez **Modèles → Catalogue** (ou déclenchez le téléchargement à distance depuis **Tarkh Desktop** via le pont USB-C) pour installer en 1 clic les bundles complets filtrés selon la RAM réelle :
- **Tous les fichiers associés téléchargés ensemble en 1 clic** : un seul clic sur **Télécharger** récupère automatiquement le modèle + tous ses compagnons — **`Qwen4-35B-A3B` (`v2.1-M / v2.1 / v2.1-L / v2.1-XL`)** télécharge la base `.tarkh` + la table obligatoire `qwen4_ple.tarkh` (`5,07 Gio`) + le drafter `DFLASH-2 v2.1` (`0,14 Gio`) + **Lazy Vision `mmproj` (`0,57 Gio`)** ; **`MiniCPM5-15B`** inclut `EAGLE-3` (`0,03 Gio`) ; **`Inkling-2-Mini`** inclut `DFLASH-2` (`0,21 Gio`).
- **Garde-fou compagnons manquants & réparation 1-clic sans écraser** : si un modèle a été téléchargé manuellement depuis Hugging Face sans fichier obligatoire (`qwen4_ple.tarkh`) ou sans son drafter, Tarkh **bloque le chargement d'un Qwen4 incomplet** et affiche un bouton 1-clic **« Télécharger les fichiers manquants »** (dans la bannière d'erreur et sur la carte du modèle installé) qui télécharge **uniquement** les fichiers manquants **sans jamais écraser ni retélécharger les fichiers existants**.
- **`ForegroundService` Android & WakeLock** : Les téléchargements continuent écran éteint dans `ModelDownloadService` avec notification temps réel (`%`, `Mo/s`, `ETA`, `Annuler`).
- **Reprise fiable & vérification `ETag` (`If-Range`)** : Reprend automatiquement après une coupure réseau, gère HTTP `416` sans re-télécharger, et libère instantanément les fichiers `.part` en cas d'annulation.
- **Dossier de dépôt sans copie (transfert USB local)** : Copiez vos fichiers `.tarkh` / `.pack` / `mmproj-*.gguf` dans `/Android/media/dev.quanta.quanta_app/models/` puis appuyez sur **Rescanner** dans **Modèles → Installés**.

---

## 3. Fonctionnalités clés v2.0

### Recherche Web & Deep Research Harness V2 (zéro clé API)
Laissez **Web** sur **OFF** pour un fonctionnement 100 % hors-ligne, ou activez **Web** (`8` sources) / **Deep Research** (`12–16` sources, expansion en 2 tours) :
- **Nettoyage de requête préservant les entités**, **filtrage thématique strict** (GitHub, Hacker News, arXiv interrogés uniquement sur les sujets tech/code/recherche), et **re-classement d'extraits de pages complètes Readability**.
- **Notification native Android de fin de Deep Research** : Vous pouvez verrouiller l'écran ou changer d'application pendant la synthèse — Android vous avertit (`Deep Research terminée`) dès que la réponse sourcée est prête.

### Contexte `256K` (`TARKH-MFlashKV-Edge v2`), `.kvcache` persistant & Auto-Compactage (`80 %`)
- **`TARKH-MFlashKV-Edge v2` automatique (`0.5K → 256K`)** : `Block-16 BinKV-Q4` + débordement natif non lié `4 Kio` `f2fs`/`APFS` + **Lazy Geometric KV** réduisent la RAM KV de **`-84,1 %` à `-90,3 %`** (parité **`0-ULP`** sur les 4 modèles, **`95,6×`** moins de lectures sur Vault-7).
- **Cache KV persistant `.kvcache`** : Restaure une conversation après redémarrage en **`159 ms`** sur Galaxy S24 Ultra (`46,7×` plus rapide en TTFT), interopérable `0-ULP` avec `MFlashKV-Edge v2`.
- **Auto-Compactage à `80 %`** : Compresse automatiquement les anciens tours en résumé mémoire tout en **conservant les 2 derniers tours verbatim**.

### Lazy Vision (`--mmproj`, `0 ms` / `0 Mio` au démarrage)
Inclus directement dans le **bundle 1-Clic `Qwen4-35B-A3B`** (`0,57 Gio`), l'encodeur ViT 27 couches reste totalement non mappé (`0 ms` de démarrage, `0 Mio` de RAM) tant que vous n'envoyez aucune image — il se charge automatiquement à la première photo, capture ou document joint 100 % hors-ligne. *(**Tarkh CLI** : **À venir (TBA)**.)*

### Connecter un PC (USB-C) & Appairage par QR code / 1-clic (zéro copier-coller)
Appuyez sur l'icône USB en haut du chat (ou **Modèles → Connecter PC (USB-C)**) :
- Chaque endpoint `/v1/*` et `/tarkh/*` exige un jeton `Authorization: Bearer <token>` même en boucle locale.
- **QR code & 1-clic (Web UI, Pi & OpenCode)** : ouvrez `http://127.0.0.1:8080/` dans votre navigateur ou lancez `python3 bin/tarkh-bridge.py --usb --pair-pi` (CLI ultra-léger avec `SYSTEM.md` compact + cache disque `.kvcache` dès `512` tokens) / `--pair-opencode` — puis appuyez sur **Autoriser** ou scannez directement le **QR code PC** via **Scanner un QR PC** dans Tarkh. Zéro copier-coller de clé !
- **Verrouillage écran OLED (pleine vitesse) & confirmation d'arrêt** : appuyez sur **Verrouiller l'écran (OLED · pleine vitesse)** pour passer en écran noir pur `#000000` (`~0,1 W` OLED tout en conservant Android en `cpuset:/top-app` à pleine vitesse). Verrouiller ou appuyer sur Retour ne coupe jamais le serveur par surprise.
- **Continuité Bluetooth (`Host | Client`)** pour alimenter une tablette ou un PC sans hotspot Wi-Fi. Voir [`USB-COMPUTE-SERVER.md`](./USB-COMPUTE-SERVER.md).

### Benchmark intégré double mode & partage communautaire opt-in
Dans **Modèles → Benchmark**, lancez un test **Session Réelle KV (`2K→256K`)** ou **Stress Froid**, puis utilisez éventuellement **Partager mon benchmark (GitHub)** pour envoyer un JSON anonymisé (`tarkh-bench-report-v1`, zéro prompt, zéro donnée personnelle) sur [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) afin d'affiner les profils automatiques de votre puce.

### Confort quotidien & confidentialité
- **Copie 1-tap & édition non-destructive** : chaque bulle utilisateur autorise la sélection libre au doigt, expose un bouton **Copier** dédié et permet de **Modifier** n'importe quel message (y compris le 1er) sans quitter la conversation (bandeau `Modification du message · Annuler`).
- **Mode Simple / Expert (mémorisé)**, **démarrage anti-OOM** (`Appuyer pour charger <modèle>` si la RAM libre est basse), **Continuer** sans faux prompt utilisateur, **Annuler** après *Nouveau chat*, pièces jointes **PDF / `.docx` / `.pptx` / CSV / code**, et **export hors-ligne en PDF A4, PPTX 16:9, Markdown ou code source**.

---

## 4. Dépannage & conseils

- **Libérer un maximum de RAM pour `Qwen4-35B-A3B` sur 12 Go** : Appuyez sur **Purger la RAM en arrière-plan** (et éventuellement **Mode Avion**) dans **Modèles → Avancé → Mémoire du téléphone**.
- **Sessions prolongées sur bureau ?** Consultez notre [Guide de refroidissement téléphone](../../PHONE-COOLING-GUIDE.md) (coque retirée, limite de charge bypass 80 % USB-C, écran OLED sombre à luminosité minimale avec **Garder l'écran actif (pleine vitesse)** activé, petit support ventilé) pour rester sous `39,5 °C` sans bridage CPU Android.

---

## Nouveautés v2.2.1 : Studio Documents, Navigateur intégré, Dictée continue et Verrouillage de langue

- **Studio Documents (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)** : prévisualisez directement dans l'application (page A4, tableau Excel multi-feuilles, carrousel de diapositives 16:9 ou Markdown) avant d'exporter, et ouvrez les pièces jointes `.docx`, `.xlsx`, `.pptx`, `.pdf`, `.md` ou `.csv` sans quitter Tarkh.
- **Sources cliquables et navigateur Web intégré** : chaque réponse de Recherche Web ou Deep Research rend cliquables les citations `[1]`, les liens Markdown et la barre de sources en bas de réponse dans une visionneuse ergonomique intégrée (barre de pouce Retour / Avancer / Copier / Fermer).
- **Dictée vocale continue à arrêt manuel** : la dictée accumule vos phrases à travers les pauses naturelles et ne s'arrête que lorsque vous rappuyez sur le bouton micro.
- **Verrouillage de langue (16 langues)** : les réponses suivent automatiquement la langue choisie dans l'application, même lorsque les sources Web ou Deep Research sont majoritairement en anglais.
- **Laptop Thermal & Frequency Guard (Desktop)** : sur PC portable, régulation thermique et fréquence sans root ni opt-in (`Eco / Équilibré / Max`), avec 0 surcoût sur fixe et Raspberry Pi 5.
