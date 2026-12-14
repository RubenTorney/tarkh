# Utiliser votre téléphone comme serveur de calcul — Appairage USB-C 1-tap, Tarkh Desktop & Continuité Bluetooth (`v2.0`)

**Tarkh v2.0** transforme votre smartphone Android en **serveur d'inférence IA local compatible OpenAI, 100 % privé et sans cloud** (port boucle locale `:8080`, authentification Bearer par PC via **appairage USB-C 1-tap**, appels d'outils OpenAI natifs, **Lazy Vision `--mmproj` (`0 ms`/`0 Mio` au démarrage)**, **Quanta Hot-Expert RAM Pool** auto, **`TARKH-MFlashKV-Edge v2` automatique jusqu'à `256K` en contexte distant** et **Bundles Clé en Main 1-Clic** gérables depuis Tarkh Desktop via le pont USB-C) sur nos quatre champions **`.tarkh` (`TARKH001`)** non-prunés.

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Architecture de continuité et serveur de calcul Tarkh v2.0 (Tarkh CLI — À venir)" /><br/>
  <sub><i>Note : <b>Tarkh CLI</b> est <b>À venir (TBA)</b> dans une version ultérieure.</i></sub>
</p>

---

## 1. Trois modes de connexion (zéro rechargement de modèle)

Dans Tarkh v2.0, `quanta_core` écoute strictement sur **`127.0.0.1:8080`** et impose un en-tête `Authorization: Bearer <token>` sur chaque route `/v1/*` et `/tarkh/*` — aucune autre application Android ne peut y accéder sans votre accord.

| Mode | Accès | Latence / Batterie | Idéal pour |
|---|---|---|---|
| **Mode 1 · `tarkh-desktop v2.0` (Appairage USB-C 1-tap)** | `./tarkh-desktop` (`1,7 Mio` Rust pur ; Linux / macOS / Windows / Pi 5) | `< 0,3 ms` · Cockpit live + Deep Research V2 | Éditeur de code multi-fichiers, `@file`, Auto-Compact, passerelle IDE |
| **Mode 2 · Interface Web USB-C sans installation** | `http://127.0.0.1:8080/` après `adb forward` | `< 0,3 ms` · Zéro installation | Chat navigateur instantané + changement de modèle |
| **Mode 3 · Continuité Bluetooth (Téléphone ↔ Tablette / PC)** | **Tarkh Continuity (`Host \| Client`)** ou `bin/tarkh-bridge.py --bt` | `~15 ms` · Basse consommation, **zéro hotspot Wi-Fi** | Téléphone en poche alimentant une tablette ou un PC 100 % hors-ligne |

---

## 2. Appairage USB-C en 1 appui (30 secondes)

1. Chargez un champion Tarkh v2.0 (`.tarkh`) sur votre téléphone (`MiniCPM5-15B`, `Qwen4-35B`, `Inkling-2-Mini` ou `Nanbeige4.3-3B`).
2. Branchez le téléphone en USB-C (avec *Débogage USB* activé une fois) et lancez **`tarkh-desktop`** :
   ```bash
   ./tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
   ```
3. Cliquez sur **Appairer le téléphone** dans Tarkh Desktop (`POST /tarkh/pair/request`).
4. Votre téléphone affiche un code de confirmation à 6 chiffres (`Autoriser <PC> à se connecter ? Code : 123-456` `[Autoriser]` `[Refuser]`).
5. Appuyez sur **Autoriser** : un jeton Bearer 256 bits dédié à ce PC est généré automatiquement (révocable individuellement ou via **Tout révoquer** dans **Modèles → Connecter PC (USB-C)**).

<p align="center">
  <img src="../../assets/screenshots/mobile-share-usbc-fr-v21.png" width="34%" alt="Panneau unifié USB-C & OpenCode Tarkh v2.1 sur Android (Français)" />
  &nbsp;&nbsp;
  <img src="../../assets/screenshots/i18n/desktop-fr-live.png" width="60%" alt="Tarkh Desktop v2.1 connecté en USB-C (Français)" />
</p>

---

## 3. Connexion OpenCode, Claude Code, Cline / Roo & Bluetooth

- **OpenCode en 1 commande (appairage automatique)** : branchez votre téléphone en USB-C avec un modèle chargé dans Tarkh, puis lancez sur votre PC :
  ```bash
  python3 bin/tarkh-bridge.py --usb --pair-opencode
  ```
  Le script ouvre le tunnel `adb forward`, envoie la demande d'appairage (`POST /tarkh/pair/request`), affiche le code à 6 chiffres et écrit automatiquement le jeton Bearer + `model` + `small_model` dans `~/.config/opencode/opencode.json` (`chmod 600`) dès que vous appuyez sur **Autoriser** sur votre téléphone.
- **Pleine vitesse sans mise en veille CPU** : laissez l'option **Garder l'écran actif (pleine vitesse)** activée dans le panneau **Connecter un PC (USB-C)** (luminosité minimale + limite de charge 80 %). Si l'écran s'éteint, les ordonnanceurs Android/Samsung basculent le moteur sur les petits cœurs (`cpuset:/moderate`, débit divisé par 2 à 3).
- **Claude Code / Cline / Aider** : `eval "$(python3 bin/tarkh-bridge.py --usb --pair-env)"` ou copiez directement **OpenCode JSON / Clé Bearer** depuis le panneau USB-C de Tarkh.
- **Pont Bluetooth RFCOMM** : `python3 bin/tarkh-bridge.py --bt auto --port 8080` (Python 3 stdlib, zéro dépendance).
- **Arrêt propre Desktop & refroidissement** : La fermeture de Tarkh Desktop coupe proprement tous les processus enfants et ponts USB-C sans orphelin. Pour les sessions prolongées, suivez [`docs/PHONE-COOLING-GUIDE.md`](../../PHONE-COOLING-GUIDE.md) et [`docs/DESKTOP-GUIDE.md`](../../DESKTOP-GUIDE.md).
