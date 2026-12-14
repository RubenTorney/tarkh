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
  <img src="../../assets/screenshots/mobile-share-usbc-fr-v21.png" width="34%" alt="Panneau unifié USB-C, QR & Pi/OpenCode Tarkh v2.1 sur Android (Français)" />
  &nbsp;&nbsp;
  <img src="../../assets/screenshots/i18n/desktop-fr-live.png" width="60%" alt="Tarkh Desktop v2.1 connecté en USB-C (Français)" />
</p>

### Interface Web sans installation (`http://127.0.0.1:8080/`) — Appairage QR code & 1-clic (zéro copier-coller)
```bash
adb -d forward tcp:8080 tcp:8080
# Puis ouvrez http://127.0.0.1:8080/ dans votre navigateur
```
La page Web UI génère **automatiquement un code à 6 chiffres ET un QR code scannable** (`tarkh://approve?id=...&code=...`, zéro secret dans le QR) :
1. **Option 1 (1 clic) :** appuyez sur **Autoriser** directement sur la bannière de votre téléphone.
2. **Option 2 (Scan QR) :** dans Tarkh, ouvrez **Connecter un PC (USB-C) → Scanner un QR PC** et visez le QR code du navigateur — votre navigateur s'authentifie tout seul sans jamais copier-coller de clé Bearer !

<p align="center">
  <img src="../../assets/screenshots/webui-qr-pair-fr-v21.png" width="52%" alt="Écran d'appairage QR code & 1-clic de la Web UI Tarkh v2.1 (Français)" />
  &nbsp;&nbsp;
  <img src="../../assets/screenshots/mobile-oled-lock-v21.png" width="21%" alt="Verrouillage écran OLED pleine vitesse Tarkh v2.1" />
  &nbsp;&nbsp;
  <img src="../../assets/screenshots/mobile-stop-confirm-v21.png" width="21%" alt="Dialogue de confirmation avant arrêt du serveur Tarkh v2.1" />
</p>

---

## 3. Guide pas à pas : connecter **Pi** (ultra-léger) et **OpenCode** en USB-C

> **Pleine vitesse & protection verrouillage (Android/Samsung) :** laissez **Garder l'écran actif (pleine vitesse)** activé dans **Connecter un PC (USB-C)**, ou appuyez sur **Verrouiller l'écran (OLED · pleine vitesse)** pour passer en écran noir pur `#000000` (`~0,1 W` OLED, zéro appui involontaire, tout en gardant Android en `cpuset:/top-app` avec Cortex-X4 + I/O UFS pleine vitesse). Appuyer sur le bouton Power ou sur **Retour** ne coupe jamais le serveur par surprise : `EngineForegroundService` maintient le serveur actif, et toute coupure demande une confirmation explicite (**Garder actif (arrière-plan)** vs **Couper le serveur**). À combiner avec la charge bypass 80 % ([Guide de refroidissement](../../PHONE-COOLING-GUIDE.md)).

| Client CLI | Prompt système au Tour 1 | Requête titre cachée ? | Idéal pour | Appairage USB-C 1 commande |
|---|---:|---|---|---|
| **Pi** (`@earendil-works/pi-coding-agent`) *(Le plus rapide sur mobile)* | **`~700` tokens** (`SYSTEM.md` + 4 outils ; `< 1 s` en cache `.kvcache` !) | **Non (garde le KV cache chaud)** | TTFT ultra-rapide et boucles de code réactives sur téléphone / Pi 5 | `python3 tarkh-bridge.py --usb --pair-pi` |
| **OpenCode** | `~6K–10K+` tokens (outils complets + skills) | Oui (`small_model` titre) | Interface TUI complète avec skills et workflows projet | `python3 tarkh-bridge.py --usb --pair-opencode` |
| **Aider / Claude Code / Cline** | `~1,5K–4K` tokens | Non | Éditions par diff git / extensions IDE | `eval "$(python3 tarkh-bridge.py --usb --pair-env)"` |

---

### Étape 0 — Prérequis (une seule fois, 2 minutes)

1. **Sur votre téléphone Android (activer le débogage USB une fois)** :
   - Ouvrez **Paramètres → À propos du téléphone → Informations sur le logiciel** et tapez **7 fois** sur *Numéro de version*.
   - Revenez dans **Paramètres → Options de développement** et activez **Débogage USB**.
   - Branchez le câble USB-C sur votre PC et validez **Toujours autoriser à partir de cet ordinateur**.
2. **Sur votre PC (installer `adb` une fois)** :
   ```bash
   # Linux (Debian / Ubuntu)
   sudo apt install -y adb
   # macOS (Homebrew)
   brew install --cask android-platform-tools
   # Windows (winget)
   winget install Google.PlatformTools

   # Vérifier que le téléphone apparaît bien en état "device" (et non "unauthorized") :
   adb devices
   ```
3. **Sur votre téléphone dans Tarkh** :
   - *(Recommandé sur 12 Go de RAM)* Fermez les apps lourdes en arrière-plan (ou **Modèles → Avancé → Libérer la RAM**) pour laisser `5–6 Go` propres au moteur.
   - Ouvrez **Tarkh → Modèles → Catalogue** et chargez un modèle **`.tarkh`** (ex. `Qwen4-35B-A3B-Tarkh-v2-M.tarkh` ou `MiniCPM5-15B-A2.5B-Tarkh-v2-L.tarkh`).
   - Appuyez sur l'icône **USB** en haut du chat et vérifiez **Serveur prêt** (voyant vert) + **Garder l'écran actif (pleine vitesse)** activé.
4. **Récupérer `tarkh-bridge.py` sur votre PC** *(Python 3 standard pur, aucune dépendance — inutile si vous avez déjà cloné le dépôt)* :
   ```bash
   curl -fsSLO https://raw.githubusercontent.com/RubenTorney/tarkh/main/bin/tarkh-bridge.py
   ```

---

### Parcours A — Guide pas à pas : **Pi Coding Agent** *(Recommandé pour la vitesse maximale)*

1. **Installer Pi une fois** (Node.js 20+) :
   ```bash
   npm install -g @earendil-works/pi-coding-agent
   pi --version
   ```
2. **Appairer votre PC au téléphone en 1 commande** :
   ```bash
   python3 tarkh-bridge.py --usb --pair-pi
   ```
   - Le script établit automatiquement le tunnel `adb forward tcp:8080 tcp:8080`, vérifie `/health`, appelle `POST /tarkh/pair/request` et affiche un **code à 6 chiffres** dans votre terminal.
3. **Valider sur le téléphone (Autoriser OU Scanner le QR terminal)** :
   - Votre terminal affiche à la fois le **code à 6 chiffres** ET un **QR code scannable**.
   - Appuyez sur **Autoriser** sur la bannière Tarkh, OU ouvrez **Connecter un PC (USB-C) → Scanner un QR PC** pour scanner le QR directement.
   - Le script reçoit instantanément votre jeton Bearer révocable (`GET /tarkh/pair/status`), vérifie `/v1/models` et écrit automatiquement :
     - `~/.pi/agent/models.json` (`chmod 600`, en conservant vos providers existants)
     - `~/.pi/agent/settings.json` (`defaultProvider: "tarkh-phone"`, `defaultModel: "quanta-local"`, `defaultThinkingLevel: "off"`, `skills: ["!**/*"]`)
     - `~/.pi/agent/SYSTEM.md` (prompt compact de 288 octets divisant par 2 le pré-calcul au Tour 1 et persistant automatiquement sur UFS via `.kvcache` dès `512` tokens → `< 1 s` sur les sessions suivantes !)
4. **Coder directement depuis n'importe quel projet** :
   ```bash
   cd /chemin/vers/votre/projet
   pi --offline --no-skills --no-mcp
   ```
   - Le Tour 1 n'injecte que **`~1,3K` tokens** ; dès le Tour 2 et à chaque appel d'outil (`read`, `edit`, `bash`), le KV cache chaud sur le téléphone répond quasi instantanément.
   - Besoin de raisonnement approfondi sur un bug complexe ? Tapez `/thinking` dans Pi à tout moment (`off` par défaut pour la réactivité maximale).
5. **Reconnexion plus tard (après débranchement USB-C)** :
   - Votre jeton Bearer reste valide jusqu'à révocation dans Tarkh ! Relancez simplement le tunnel :
     ```bash
     adb forward tcp:8080 tcp:8080
     # Ou le mode reconnexion automatique dans un onglet dédié :
     python3 tarkh-bridge.py --usb
     ```

---

### Parcours B — Guide pas à pas : **OpenCode**

1. **Installer OpenCode une fois** :
   ```bash
   curl -fsSL https://opencode.ai/install | bash
   opencode --version
   ```
2. **Appairer en 1 commande** :
   ```bash
   python3 tarkh-bridge.py --usb --pair-opencode
   ```
   - Ouvre `adb forward tcp:8080 tcp:8080`, envoie `POST /tarkh/pair/request` et affiche le **code à 6 chiffres**.
3. **Valider sur le téléphone** :
   - Appuyez sur **Autoriser** dans Tarkh.
   - Le script fusionne proprement le provider `tarkh-phone` (`baseURL`, clé Bearer `apiKey`, `model`, `small_model`, `tool_call: true`, `context: 131072`, `output: 16384`, `timeout: 300000`) dans `~/.config/opencode/opencode.json` (`chmod 600`).
4. **Lancer OpenCode dans votre projet** :
   ```bash
   cd /chemin/vers/votre/projet
   opencode
   ```
   - *À savoir au Tour 1 :* l'agent `Build` d'OpenCode envoie `~6K–10K+` tokens (tous ses outils + vos skills) ainsi qu'une requête titre en parallèle, ce qui allonge le 1er tour comparé à **Pi** ; les tours suivants réutilisent le KV cache de Tarkh.
5. **Alternative manuelle (zéro Python)** :
   - Lancez `adb forward tcp:8080 tcp:8080` → appuyez sur l'icône USB dans Tarkh → appuyez sur **OpenCode JSON** → collez dans `~/.config/opencode/opencode.json` (`chmod 600`).

---

### Parcours C — Claude Code, Cline / Roo, Aider & Bluetooth

- **Variables OpenAI en 1 commande** : `eval "$(python3 tarkh-bridge.py --usb --pair-env)"` (ou copiez **Clé Bearer** depuis le panneau USB-C de Tarkh).
- **Pont Bluetooth RFCOMM** : `python3 tarkh-bridge.py --bt auto --port 8080` (Python 3 standard pur, zéro dépendance).
- **Dépannage express** :
  - `adb devices` affiche `unauthorized` → déverrouillez le téléphone et validez la boîte RSA.
  - `ECONNREFUSED` sur `127.0.0.1:8080` → vérifiez qu'un modèle est chargé dans Tarkh et relancez `adb forward tcp:8080 tcp:8080`.
  - `401 Unauthorized` → jeton révoqué : relancez `--pair-pi` ou `--pair-opencode` et appuyez sur **Autoriser**.
  - Débit lent (`2–5 tok/s`) → l'écran s'est éteint (`cpuset:/moderate`) ou manque de RAM : gardez Tarkh au premier plan avec **Garder l'écran actif (pleine vitesse)** ON, luminosité min, et fermez les apps en arrière-plan.
- **Arrêt propre Desktop & refroidissement** : La fermeture de Tarkh Desktop coupe proprement tous les processus enfants et ponts USB-C sans orphelin. Pour les sessions prolongées, suivez [`docs/PHONE-COOLING-GUIDE.md`](../../PHONE-COOLING-GUIDE.md) et [`docs/DESKTOP-GUIDE.md`](../../DESKTOP-GUIDE.md).
