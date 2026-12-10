# Tarkh sur Raspberry Pi (Pi 5 natif 16 GB + client Pi 4 / Pi 3 / Pi 2 / Zero 2 W)

Exécutez **`Qwen4-35B-A3B` (`256E-Unpruned` élagué à `0%`) jusqu'à `15.20 tok/s`** et **`Nanbeige4.3-3B Tarkh Boost` (bouclé `44L` + DFlash2) à `6.61 tok/s`** nativement sur un **Raspberry Pi 5 de 16 GB** — OU transformez n'importe quel Raspberry Pi (jusqu'à un Pi Zero 2 W de `512 MB`) en un **espace de travail IA LAN sans écran 24/7 et passerelle OpenAI** propulsé par votre smartphone Tarkh via **USB-C** ou **Bluetooth Classic SPP**.

<p align="center">
  <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">
    <img src="../../../docs/screenshots/tarkh-pi5-qwen4-v6-preview.png" width="76%" alt="Raspberry Pi 5 16GB streaming 0%-pruned Qwen4-35B-A3B live at 14.41 tok/s (quanta_core v6.3)" />
  </a><br/>
  <sub><b>Raspberry Pi 5 (16 GB) · Capture SSE temps réel 1.0×</b> — <code>Qwen4-35B-A3B 256E-Unpruned</code> + MTP natif en streaming à <code>14.41 tok/s</code> HTTP SSE temps réel (<code>0.32 s</code> TTFT, <code>77.5%</code> d'acceptation MTP, pic CLI de <code>15.20 tok/s</code>, <code>0</code> swap, <code>2400 MHz</code>) · <a href="../../../docs/screenshots/tarkh-pi5-qwen4-v6-live-1x.mp4">Voir la vidéo MP4 1.0×</a></sub>
</p>

---

## Cartes prises en charge et binaires statiques précompilés (`v1.3.1`)

`tarkh-desktop v1.3.1` est écrit en Rust `std` pur (zéro crate externe) et compile en un **binaire musl 100 % statique de `<700 KB` (`~6 MiB RSS`)** avec télémétrie **`⚡ KV Cache %`** en direct et zéro couplage à une version de glibc :

| Raspberry Pi OS | Architecture | Binaire précompilé | Taille |
|---|---|---|---:|
| **64 bits** (Pi 5, Pi 4, Pi 3, Zero 2 W) | `aarch64` | `tarkh-desktop-linux-aarch64` | `684 KB` |
| **32 bits** (Pi 2, Pi 3, Pi 4, Zero 2 W) | `armv7l` | `tarkh-desktop-linux-armv7` | `659 KB` |
| **Pont (tous les Pi)** | Python 3 pur | `bin/tarkh-bridge.py` (`tarkh-bridge`) | `69 KB` |

---

## Option A — Inférence locale native `Qwen4-35B-A3B` et `Nanbeige4.3-3B` sur Raspberry Pi 5 (16 GB)

Sur un **Raspberry Pi 5 de 16 GB** (4× ARM Cortex-A76 `armv8.2-a+fp16+dotprod` à `2.4 GHz`, gouverneur `performance`), compilez et exécutez **`quanta_core`** nativement sur le Pi avec `tarkh-desktop v1.3.1` — **sans smartphone ni Bluetooth requis** :

```bash
# 1. Compiler quanta_core natif ARMv8.2+DOTPROD (moteur v6.3) sur Pi 5
g++ -O3 -flto=auto -ffast-math -fno-finite-math-only -fno-math-errno -std=c++20 \
  -march=armv8.2-a+fp16+dotprod -mtune=cortex-a76 -fno-plt -pthread -Iquanta_core \
  quanta_core/main.cpp -o /usr/local/bin/quanta_core

# 2a. Champion vitesse maximale : Qwen4-35B-A3B-256E sans élagage (0%) + MTP natif (pic CLI 15.20 tok/s · v6.3)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --hot-head-tau 4.5 \
  --moe-layer-k 6,6,6 --moe-top-p 0.90 --moe-k-min 6 \
  --ram-reserve-mib 11500 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2b. Ou Tier-1 0-ULP sans perte Qwen4-35B-A3B-256E (K=8 complet, jusqu'à 11.69 tok/s)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Qwen4-35B-A3B-256E-Pi5 \
  -m Qwen4-35B-A3B-Tarkh-Mobile-256E-Unpruned-IQ4XS-Q4Core-SymQ2-PerBlockPV-v2.gguf \
  --draft-model mtp-Qwen4-35B-A3B-Tarkh-Dec7-Q40All-Stripped.gguf \
  --ram-reserve-mib 10240 --no-tmac --kv-k8v4 --codec latin -t 4 -c 4096

# 2c. Ou lancer Nanbeige4.3-3B Tarkh Boost (Bouclé 44L, 0% élagué, 2.46 GiB) + DFlash2 (6.61 tok/s, 0-ULP)
quanta_core --server --host 127.0.0.1 --port 8080 --alias Nanbeige4.3-3B-Tarkh-Boost \
  -m Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0.gguf \
  --dflash2 nanbeige43-dflash2-q4.pack --draft-tap output --spec-k 5 --draft-conf 0.20 \
  --kv-k8v4 --codec latin -t 4 -c 4096

# 3. Lancer l'interface Tarkh Desktop v1.3.0 + passerelle OpenAI LAN (binaire musl statique de 684 KB)
tarkh-desktop --host 0.0.0.0 --port 4173 --mode quanta --backend http://127.0.0.1:8080 --no-open
```

Téléchargez les modèles Pi 5 directement depuis Hugging Face :
- **`Qwen4-35B-A3B` (`256E-Unpruned-v2` + `Dec-7 Q40All` MTP)** : [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-GGUF)
- **`Nanbeige4.3-3B Tarkh Boost` (`Mobile-GSQ-Q4_0` + `nanbeige43-dflash2-q4.pack`)** : [`RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Boost-GGUF)

---

### Benchmarks mesurés et vérifiés sur Raspberry Pi 5 (16 GB, `2.4 GHz`, `0` défaut de page, `throttled=0x0`)

#### 1. `Qwen4-35B-A3B` (`256E-Unpruned`, `0%` élagué) — Duel de pointe et gains Turbo `v6.3`

<p align="center">
  <img src="../../../reports/tarkh_v13_qwen4_pi5_v6_speed.svg" width="100%" alt="Qwen4-35B-A3B 0% Pruned quanta_core v4 to v6.3 Speed on Raspberry Pi 5" />
</p>

`v6.3` s'appuie sur `v5` (`TileQ4_K_4r` + `PackedQ2_0` NEON SDOT, validation WY DeltaNet en 2 balayages, mixage fusionné `HC=4` sans RAM) avec des **noyaux ARMv8.2 DOTPROD contigus à blocs entrelacés** sur les 344 matrices denses `Q4_0`, un **routage MoE Flat-6 pondéré par sensibilité (`--moe-layer-k 6,6,6`)**, un **`lm_head` paresseux en 3 étapes (`16K → 64K → 248K`)** et une **synchronisation KV complète des invites MTP sur serveur HTTP + spinning actif du pool de threads** :

| Configuration (`Qwen4-35B-A3B` sur Pi 5 16 GB) | Élagage | Préfill | Décodage (`tok/s`) | Spec / Acceptation | RAM (`majflt`) |
|---|---:|---:|---:|---:|---|
| **`256E-Unpruned` + `v6.3` MTP (`--spec-k 5 --mtp-k 4 --mtp-draft-vocab 16384 --moe-layer-k 6,6,6`)** | **`0%`** | **`22.51 t/s`** | **`15.20 tok/s`** *(Pic CLI · `+95%` vs `v4`)* · **`14.41 tok/s`** *(SSE en direct)* · **`12.67 tok/s`** *(Python)* | `acc 77.5–87.5%` · `draft 23.6–27.7 ms` | `9.1 GiB` (`0` swap) |
| **`256E-Unpruned` + `v5` MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | **`0%`** | `22.35 t/s` | **`13.30 tok/s`** *(CLI)* · **`10.59 tok/s`** *(Desktop en direct)* | `acc 84.7%` · `mean 5.21` | `10.0 GiB` (`0` majflt) |
| **`96E-Turbo` + MTP Tier-2 (`--spec-k 5 --hot-head-tau 4.5 --moe-top-p 0.90 --moe-k-min 6`)** | `62.5%` | `23.80 t/s` | **`13.10 tok/s`** | `acc 82.9%` | `3.53 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (`P3_JSON`, `K=8` complet)** | **`0%`** | `20.95 t/s` | **`11.69 tok/s`** *(`+18.1%` vs `v4`)* | `302.5 ms/rd` | `10.0 GiB` (`0` majflt) |
| **`256E-Unpruned` Tier-1 `0-ULP` (moyenne 4 invites anglais, `K=8` complet)** | **`0%`** | `22.52 t/s` | **`9.35 tok/s`** *(`+20.2%` vs `v4` `7.78`)* | `309.6 ms/rd` | `10.0 GiB` (`0` majflt) |
| **Vision native `mmproj-Qwen4-35B-A3B-Q8_0`** (`256×256`, ViT 27L) | — | — | **`2.93 s`** *(contre `4.64 s`, `1.58×`)* | — | `+586 MiB` |

#### 2. `Nanbeige4.3-3B` (Bouclé `22×2=44L`, `0%` élagué) — `v4.1` Mobile-GSQ-Q4_0 + DFlash2 (`0-ULP` sans perte)

<p align="center">
  <img src="../../../reports/tarkh_v13_nanbeige43_pi5_speed.svg" width="100%" alt="Nanbeige4.3-3B Tarkh Boost Measured Speed on Raspberry Pi 5" />
</p>

| Modèle / Mode (`Nanbeige4.3-3B` sur Pi 5 16 GB) | Préfill invite | Décodage (`tok/s`) | Vérif. / tour | RAM (`majflt`) |
|---|---:|---:|---:|---|
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Code, EMA `spec-k 5`, `0-ULP`) | **`13.68 t/s`** | **`6.61 tok/s`** *(à chaud, `acc=66.4%`, **`3.46×`** vs `v1 B=1`)* | **`520.0 ms`** | `2.55 GiB` (`0` majflt, `0.01 s` boot df2) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, JSON, EMA `spec-k 7`, `0-ULP`) | `13.20 t/s` | **`6.47 tok/s`** *(`acc=65.0%`, `mean_len=4.92`)* | `633.3 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0 + DFlash2`** (`v4.1`, Prose difficile, EMA `spec-k 7`, `0-ULP`) | `13.71 t/s` | **`4.45 tok/s`** *(à chaud `acc=40.0%`, **`+66%`** vs `k=7` fixe)* | `423–486 ms` | `2.55 GiB` (`0` majflt) |
| **`Nanbeige4.3-3B-Tarkh-Boost-Mobile-GSQ-Q4_0`** (ligne de base `v4.1` `B=1`, `148× TileQ4_0_4r`) | `13.60 t/s` | **`2.48 tok/s`** *(`+29.8%` vs `v1`)* | — | `2.46 GiB` (`0` majflt) |

---

## Option B — Installation du client et de la passerelle LAN en 1 commande (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Transformez n'importe quel Raspberry Pi en une **passerelle OpenAI LAN sans écran + espace de travail `tarkh-desktop`** propulsé par votre smartphone Tarkh via **USB-C** (recommandé lorsque vous laissez le Bluetooth désactivé sur le Pi) ou **Bluetooth Classic SPP** :

```bash
# Plug-and-play USB-C (se reconnecte automatiquement dès que le téléphone est branché ; aucun Bluetooth requis)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Ou Bluetooth Classic SPP (uniquement sur les Pi où vous activez volontairement BlueZ)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd
```

Vérifiez immédiatement l'installation :

```bash
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Mode câble USB-C (latence minimale et zéro surcoût sans fil)

Branchez votre téléphone Android sur n'importe quel port USB du Raspberry Pi (activez **USB Debugging** une fois sur le téléphone et acceptez la demande RSA) :

```bash
# Exposer la puissance de calcul du téléphone sur tout votre LAN via le relais TCP SSE intégré sans mise en tampon :
tarkh-bridge --usb --host 0.0.0.0 --port 8080

# Lancer l'interface Tarkh Desktop + passerelle OpenAI LAN :
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 --backend http://127.0.0.1:8080 --no-open
```

- **Interface de travail** : `http://raspberrypi.local:4173/`
- **API OpenAI** : `http://raspberrypi.local:8080/v1` (pont direct) ou `http://raspberrypi.local:8081/v1` (passerelle)
- Compatible avec **OpenCode, Claude Code, Cline, Home Assistant Extended OpenAI Conversation, curl** et tout SDK OpenAI.

### Compiler les binaires Pi statiques précompilés depuis n'importe quel PC Linux

```bash
./bin/build-desktop-release.sh dist/desktop-v1.3.1
```

Ne nécessite que `rustup` (`rustc` + `rust-lld` intégré) — produit des binaires musl statiques pour `x86_64` (`700 KB`), `aarch64` (`684 KB`) et `armv7` (`659 KB`) sans aucune chaîne de compilation croisée C externe.
