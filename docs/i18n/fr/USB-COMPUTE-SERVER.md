# Utiliser votre téléphone comme serveur de calcul — Interface Web USB-C, Tarkh Desktop et Continuité Bluetooth (`v1.3.0`)

**Tarkh `v1.3.0`** transforme n'importe quel smartphone Android moderne en un **serveur mobile de calcul et d'agents 100 % privé, sans cloud et compatible OpenAI** (port fixe `:8080`, clé API Bearer persistante et renouvelable, **`tools`/`tool_calls` OpenAI natifs**, **interface Web + galerie de modèles embarquée sans installation** et **verrouillage en RAM non swappable Vulkan KGSL jusqu'à `6.06 GiB` sans root**) sur **4 moteurs mobiles natifs (`Nanbeige4.3-3B`, `Qwen4-35B-A3B`, `MiniCPM5-15B-A2.5B`, `Inkling-2-Mini`)** ainsi que l'ensemble de la **galerie d'agents mobiles Tarkh**.

<p align="center">
  <img src="../../../reports/tarkh_v13_continuity_architecture.svg" width="100%" alt="Tarkh v1.3.0 Continuity & Compute Server Architecture — USB-C Web UI, Tarkh Desktop, Bluetooth Tablet Pairing, and Raspberry Pi 5" />
</p>

---

## Choisissez votre mode (zéro rechargement de modèle !)

Dans Tarkh `v1.3.0`, `quanta_core` **écoute toujours strictement sur `127.0.0.1:8080`** avec une authentification par clé API Bearer imposée sur chaque appel `/v1/*`.

| Mode | Où l'ouvrir | Latence / Batterie | Idéal pour |
|---|---|---|---|
| **Mode 1 · Interface Web USB-C + Galerie** | `http://127.0.0.1:8080/` dans tout navigateur PC après `adb forward` | `<0.3 ms` · Zéro installation | Chat instantané dans le navigateur + changement de modèle sur votre téléphone |
| **Mode 2 · Client lourd `tarkh-desktop`** | `./tarkh-desktop-linux-x86_64` (`637 KB` Rust statique) | `<0.3 ms` · `⚡ KV Cache %` | Éditeur de code local multi-fichiers + contexte `@file` + passerelle LAN |
| **Mode 3 · Continuité Bluetooth (Téléphone ↔ Tablette / PC)** | **Tarkh Continuity (`Host \| Client`)** ou `bin/tarkh-bridge.py --bt` | `~15 ms` · Faible batterie, **zéro drainage Wi-Fi** | Téléphone en poche alimentant une tablette Samsung ou un ordinateur portable en charge PD 45W |

<table>
  <tr>
    <td align="center" width="50%">
      <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4"><img src="../../../docs/screenshots/v13-webui-usbc-light.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Light Mode" /></a><br/>
      <sub><b>Interface Web USB-C (Zéro installation)</b> — Bannières flottantes arrondies + chat en streaming · <a href="../../../docs/screenshots/tarkh-s24-usbc-webui-gallery-live-1x.mp4">Voir le MP4 1.0×</a></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../../docs/screenshots/v13-webui-model-gallery.png" width="100%" alt="Tarkh v1.3.0 USB-C Web UI Model Gallery" /><br/>
      <sub><b>Galerie de modèles Web embarquée</b> — Changez de modèle chargé directement depuis votre navigateur PC</sub>
    </td>
  </tr>
</table>

---

## Démarrage rapide (30 secondes)

### Étape 1 — Charger un modèle sur votre téléphone
1. *(Optionnel — +1.5 à +2.5 GiB de RAM supplémentaire !)* Appuyez sur **Models → Engine → Purge background RAM**, ou exécutez par USB :
   ```bash
   ./bin/tarkh-usb-boost.sh --aggressive
   ```
2. Chargez n'importe quel modèle `v1.3.0` (via **Models → Gallery** ou dépôt sans copie dans `/Android/media/dev.quanta.quanta_app/models/`) :
   - **`Nanbeige4.3-3B Tarkh Boost`** (`2.46 GiB`, `0%` élagué, `80.4%` macro, **`19.9 tok/s`** sur S24U avec `nanbeige43-dflash2-q4.pack`).
   - **`Qwen4-35B-A3B 256E-Unpruned-v2`** (`15.42 GiB` / `6.06 GiB` `--vk-lock`, `8.9/10`, **`10.91–15.08 tok/s`** avec MTP Dec-7 `SymQ2` de `246 MiB`).
   - **`MiniCPM5-15B-A2.5B 160E-Hybrid8L-1KChat-v13PV`** (`5.74 GiB`, `0` swap, **`24.13 tok/s`** court / **`15.69 tok/s` à `16K`**).
   - **`Inkling-2-Mini v3-Turbo`** (`3.17 GiB`, **`28.5 tok/s` à `4K`** / **`19.3 tok/s` à `128K`**).
3. Ouvrez **Models → Share** sur votre téléphone pour copier votre clé API persistante et choisir **USB-C** ou **Bluetooth**.

---

### Mode 1 — USB-C (Interface Web + API OpenAI + Galerie de modèles)

```bash
# Tunnel USB ponctuel (ou utilisez ./bin/tarkh-usb-connect.sh 8080 pour la reconnexion automatique)
adb -d forward tcp:8080 tcp:8080

# Ouvrez l'interface Web et la galerie de modèles sans installation dans n'importe quel navigateur :
#   http://127.0.0.1:8080/

# Vérifiez directement l'API OpenAI :
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer <API_KEY>"
```

---

### Mode 2 — `tarkh-desktop v1.3.0` (Client lourd en Rust pur, `637 KB`)

Lancez l'espace de travail bureautique monochrome suisse ultra-léger connecté directement à votre téléphone (affiche la télémétrie **`⚡ KV Cache %`** en direct, prend en charge l'épinglage de contexte `@file`, le mode Think désactivé par défaut et les thèmes Clair/Sombre) :

```bash
./tarkh-desktop-linux-x86_64 \
  --workspace /path/to/your/project \
  --backend http://127.0.0.1:8080 \
  --api-key "<PERSISTENT_API_KEY>"
```

<p align="center">
  <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4"><img src="../../../docs/screenshots/v13-tarkh-desktop-dark.png" width="88%" alt="Tarkh Desktop v1.3.0 Obsidian Dark connected over USB-C with live KV Cache telemetry" /></a><br/>
  <sub><b>Tarkh Desktop `v1.3.0` via USB-C</b> — Télémétrie <code>⚡ KV Cache %</code> en direct + espace de code · <a href="../../../docs/screenshots/tarkh-s24-usbc-desktop-live-1x.mp4">Voir le MP4 1.0×</a></sub>
</p>

---

### Mode 3 — Bluetooth Classic SPP / RFCOMM (`TKBT` v1) — Téléphone ↔ Tablette et Téléphone ↔ PC

Fonctionne entièrement hors ligne (trains, avions, Wi-Fi restreint) avec une **consommation batterie minimale sur le téléphone** pendant que votre téléphone se recharge rapidement en USB-PD :

#### Téléphone ↔ Tablette Android (Tarkh Continuity)
1. Associez votre téléphone et votre tablette une seule fois dans les paramètres Bluetooth d'Android.
2. Sur le **téléphone** (hôte de calcul) : appuyez sur l'icône **Continuity (`⇄`)** → **`Host`** → activez **Bluetooth / BLE ON**.
3. Sur la **tablette** (client) : appuyez sur **Continuity (`⇄`)** → **`Client`** → sélectionnez votre téléphone (ou scannez le QR code d'appairage). Chaque message de chat sur la tablette s'exécute désormais sur le moteur local de votre téléphone et s'affiche en direct via Bluetooth chiffré ! Appuyez sur **Use local** à tout moment pour revenir en exécution locale.

#### Téléphone ↔ PC / Ordinateur portable / Raspberry Pi (`bin/tarkh-bridge.py`)
1. Associez votre téléphone et votre ordinateur une seule fois dans les paramètres Bluetooth du système.
2. Sur votre téléphone : ouvrez **Models → Share → Bluetooth**, activez **Bluetooth RFCOMM Bridge ON** (et appuyez sur **Make visible (Pair PC)** si nécessaire).
3. Sur votre PC (zéro dépendance tierce — pure bibliothèque standard Python 3.9+, utilise BlueZ 5 D-Bus `ProfileManager1` moderne sous Linux) :
   ```bash
   python3 bin/tarkh-bridge.py --bt auto --port 8080
   # Ou indiquez explicitement l'adresse MAC Bluetooth du téléphone :
   python3 bin/tarkh-bridge.py --bt AA:BB:CC:DD:EE:FF --port 8080
   ```
4. L'**interface Web (`http://127.0.0.1:8080/`)** et l'**API OpenAI (`http://127.0.0.1:8080/v1`)** fonctionnent toutes deux à l'identique sur des flux tramés multiplexés `TKBT` v1 (`python3 bin/tarkh-bridge.py --self-test`).

---

## Connecter à OpenCode (terminal intégré VS Code ou CLI)

> **Astuce de vitesse mobile (`v1.3.0` Native Tool Calling) :** Définissez un agent épuré `"tarkh-builder"` avec `"tool_call": true` et les outils essentiels (`shell`, `write`, `read`, `edit`, `webfetch`) — réduisant la surcharge d'invite d'environ `~7×` tout en conservant une exécution autonome complète des outils ! (Ou appuyez sur **OpenCode** dans **Models → Share** pour copier le JSON prérempli.)

Ajoutez `tarkh-phone` à `~/.config/opencode/opencode.json` :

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

## Connecter à Claude Code, Cline, Roo Code, Aider ou Continue.dev

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8080/v1"
export OPENAI_API_KEY="<PERSISTENT_API_KEY>"
export OPENAI_MODEL="quanta-local"
```

Pour **Claude Code** (via passerelle LiteLLM locale) :
```bash
litellm --model openai/quanta-local \
  --api_base "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --port 4000

ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

---

## Architecture de sécurité

- **`quanta_core` n'expose jamais de socket public** : il se lie toujours à `127.0.0.1:8080` et exige `Authorization: Bearer <tk-...>` sur chaque requête `/v1/*`.
- **Le pont Bluetooth RFCOMM** est **activé sur choix explicite**, nécessite un appairage Bluetooth chiffré au niveau du système (`BLUETOOTH_CONNECT` sous Android 12+) et applique la clé API Bearer de bout en bout.
- Tous les ponts distants se ferment automatiquement lorsque vous appuyez sur **Stop sharing**, déchargez le modèle ou fermez Tarkh.
