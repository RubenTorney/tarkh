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
  <img src="../../assets/screenshots/i18n/desktop-fr-live.png" width="90%" alt="Tarkh Desktop v2.0 connecté en USB-C (Français)" />
</p>

---

## 3. Connexion OpenCode, Claude Code, Cline / Roo & Bluetooth

- **OpenCode / Claude Code / Cline** : Ouvrez **Modèles → Connecter PC (USB-C)** sur le téléphone (ou **Serveur & IDE** dans Tarkh Desktop) pour copier la configuration pré-remplie pointant vers `http://127.0.0.1:8080/v1` (contexte distant jusqu'à **`256K`**) avec votre jeton Bearer.
- **Pont Bluetooth RFCOMM** : `python3 bin/tarkh-bridge.py --bt auto --port 8080` (Python 3 stdlib, zéro dépendance).
- **Arrêt propre Desktop & refroidissement** : La fermeture de Tarkh Desktop coupe proprement tous les processus enfants et ponts USB-C sans orphelin. Pour les sessions prolongées, suivez [`docs/PHONE-COOLING-GUIDE.md`](../../PHONE-COOLING-GUIDE.md) et [`docs/DESKTOP-GUIDE.md`](../../DESKTOP-GUIDE.md).
