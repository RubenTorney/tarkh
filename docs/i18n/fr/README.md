<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Icône Tarkh Monochrome" />
</p>

<h1 align="center">Tarkh v2.5: Moteur IA Local Natif, Vision Live, Voix Full-Duplex, Mobile, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <strong>Français</strong> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <a href="../es/README.md">Español</a> ·
  <a href="../pt/README.md">Português</a> ·
  <a href="../ru/README.md">Русский</a> ·
  <a href="../de/README.md">Deutsch</a> ·
  <a href="../it/README.md">Italiano</a> ·
  <a href="../vi/README.md">Tiếng Việt</a> ·
  <a href="../id/README.md">Bahasa Indonesia</a> ·
  <a href="../th/README.md">ไทย</a> ·
  <a href="../hi/README.md">हिन्दी</a> ·
  <a href="../ar/README.md">العربية</a>
</p>

<p align="center">
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.5-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Télécharger Tarkh v2.5 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Bêta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20Mio-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="https://github.com/RubenTorney/tarkhos"><img src="https://img.shields.io/badge/TarkhOS-v0.2.5%20Pi%205-2D6A4F?style=for-the-badge&logo=raspberrypi&logoColor=white" alt="TarkhOS v0.2.5"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-RTorney%20Tarkh%20v2-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Apporter une intelligence locale de classe frontière dans le téléphone de votre poche et sur votre bureau : sans GPU dédié, sans cloud, sans DGX B200."***

**Tarkh v2.5** est un moteur d'inférence IA local C++20 open-source et sans dépendance (`quanta_core`) accompagné d'un écosystème multi-appareils construit autour du format natif **`.tarkh` (`TARKH001`)**, faisant tourner des modèles **35B MoE (`MiniCPM-o 5.5`, `Qwen4-35B-A3B`), 26,1B bouclés (`Inkling-2-Mini`) et 15B MoE (`MiniCPM5-15B-A2.5B`) (`0 %` prunés, vocabulaire complet exact)** 100 % hors-ligne sur **Android**, **iPhone / iPad (iOS Bêta)**, **Raspberry Pi 5 (`8 Go` & `16 Go`, Stock OS & [TarkhOS v0.2.5](https://github.com/RubenTorney/tarkhos))**, **Tarkh Desktop (Linux / macOS / Windows / Pi 5)** et la **PWA Web Tarkh**.

---

## Nouveautés Tarkh v2.5 R2b (`MiniCPM-o 5.5` Live Vision & Full-Duplex 1-Passe, Robot Vocal, Supertonic 3 & Whisper STT, `.steer` & Abliterated)

- **Nouveau Flagship `MiniCPM-o 5.5 v2.5-S` (`7,59 Gio`, `0 %` pruné, sans shard PLE, référence vérifiée `openbmb/MiniCPM-o-5_5` `Official BF16`)** :
  - **Parité qualité Tier-2 Closed-Loop (`N = 294`, `temp=0`, `seed=42`)** : à `k=6`, `v2-S` atteint **`203/254` (`79,92 %`)** contre `204/254` (`80,31 %`) à `k=8` (**McNemar exact `p = 1,0000`**, `0` régression sur GSM8K `37/50`, JSON/Tool `20/20` et IFEval `19/20`, parité statistique avec `v2-M 9,05 Gio`, `p = 0,3616`), séparé des mesures **Tier-1 Teacher-Forced 1-step** (`FKL 0,2764`, `Top-1 85,12 %`, `Top-5 97,74 %`).
  - **Vision `Q8_0-Pad32` (`568,3 Mio`, `-119 Mio`) + `DSpark-Q4` officiel (`269,6 Mio`, `k=3, pmin=0.55`, bit-exact) + Full-Duplex `<unit>` 1-passe** :
    - **Galaxy S24 Ultra (`v2-S 7,59 Gio`, `0` majflt)** : Live Vision & Full-Duplex (`27,8 C` batt) : **`629 ms` (`6,3x`)** TTFT Vidéo Live à **`25,4 t/s`**, **`223 ms` (`4,7x`)** changement d'image ViT, **`271 ms` (`14,0x`)** Barge-In, **`758 ms`** HD-OCR (`4/4` EXACT à **`25,3 t/s`**) et **`238 ms` (`16,6x`)** Voix pure. **Multi-contexte `0.5K -> 64K`** (`temp=0.0`, `K4V4 + BinKV-Q4 + MFlashKV v3.2`, garde 4 capteurs) : **`33,59 t/s` (`59,57` pic, `91,82 pp`) à `0.5K`**, **`124,50 pp` & `3/3` aiguilles EXACTES à `4.6K`**, **`23,32 t/s` à `16K`**, **`22,86 t/s` à `32K`** et **`20,56 t/s` (`34,46` pic) à `64K`** (`60,6 Mio` RAM chaude constante, `SHA-16 = 8056404fe6673f4a` bit-exact).
    - **Desktop Linux (`Ryzen 5 5600X`, `6T AVX2+FMA`)** : **`991 ms` (sub-1s CPU, `4,75x`)** HD-OCR ViT (`4/4` EXACT), **`361,7 ms` (`6,72x` vs `2 431 ms`)** TTFT photo en chat classique via préchauffage KV `open_media_prefix` préemptible (`91/118` tokens cachés), **`340 ms` (`5,1x`)** ViT live, **`211 ms`** Barge-In et **`27,02 t/s`** DSpark 4 domaines (`33,78 t/s` prose).
    - **Raspberry Pi 5 (`16 Go`)** : **`2,05x`** plus rapide sur ViT HD 27 couches grâce à Flash-ViT MHA 4Q INT8+FP16 + tuilage cache `B=128` (`10 452 -> 5 107 ms` high, `5 375 -> 3 553 ms` medium, `cos = 0,9986`), **`9,3 t/s`** (`+39 %`) en live, **`465 ms` (`4,3x`)** Barge-In, **`521 ms` (`5,3x`)** Voix, et **`28,94 -> 23,36 t/s` à `128K`** (`100 %` hit MFlashKV).
- **Robot Vocal animé, Vidéo Live plein écran, 10 Voix Studio Supertonic 3 & Dictée Whisper 16 langues hors ligne** :
  - Nouveau **robot Tarkh animé**, mode caméra plein écran avec sous-titres en direct, **10 voix neurales Supertonic 3 (`138 Mo`, 44,1 kHz)** avec `AudioTrack` parallèle et premier bloc `30 car.` (`-34 %` latence de synthèse sans écrêtage à `steps=4`) + découpe rapide `12/15 car.`, **Whisper STT 16 langues (`240 Mo`)** avec décodage spéculatif (`-420 à -650 ms`), bascule haut-parleur et sélecteur de modèle unifié.
- **Modes non censurés opt-in (`.steer` en direct & `Abliterated` Direct-BF16)** :
  - Toggle `.steer` (`81-163 Kio`, OFF par défaut) sans recharger le modèle, ou variantes `Abliterated-S` autonomes (`0/20` refus, `130/164 = 79,27 %` HumanEval complet).
- **Résilience Android & TarkhOS v0.2.5** : Reconnexion Bluetooth auto après veille, fallback Android Thermal API + température en direct, protections MediaTek/Mali, suppression des évictions flash sur tours courts, et **TarkhOS v0.2.5 Terminal Edition** (`FixedScreen`, `[U]` `.steer`, `[C]` QR).

<p align="center">
  <img src="../../../reports/v2/tarkh_v25_minicpm_o55_4tier_l_xl.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 Audit Qualité 4 Tiers (v2-S, v2-M, v2-L HQ, v2-XL HQ face à Official BF16 et GGUF Q4_K_M / Q8_0)" />
</p>

<p align="center">
  <img src="../../../reports/v2/tarkh_v25_minicpm_o55_live_duplex_r2b.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 R2b Benchmarks Vision Live et Full-Duplex S24 Ultra, Desktop et Pi 5" />
</p>

<p align="center">
  <img src="../../../reports/v2/tarkh_v25_minicpm_o55_quality_audit.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5-S Audit Qualité Deux Niveaux face à Official BF16 et v2-M" />
</p>

<p align="center">
  <img src="../../../reports/v2/tarkh_v25_minicpm_o55_ram_and_dflash2.svg" width="100%" alt="MiniCPM-o 5.5 Tarkh v2.5 Multi-Contexte Galaxy S24 Ultra 64K, Raspberry Pi 5 128K et Pool RAM Zipf" />
</p>

### Audit Qualité Vérifié 4 Tiers MiniCPM-o 5.5 (Référence `Official BF16`, `temp=0`, `seed=42`)

| Variante (`0 %` prunée, sans shard PLE) | Poids (`bpw`) | Tier-1 Teacher-Forced (`20 480` tok vs `Official BF16`) | `HumanEval` (`164`) | `GSM8K` (`100`) | `MATH-500` (`60`) | `BFCL Live` (`120`) | `JSON+IF` (`40`) | **Total (`484`)** | `Long-Ctx` (`3`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **`Official GGUF Q8_0`** *(réf)* | `34,36 Gio` (`8,51`) | Baseline GPU `llama.cpp` officielle | `132/164` (`80,5 %`) | `88/100` (`88,0 %`) | `24/60` (`40,0 %`) | `102/120` (`85,0 %`) | `39/40` (`97,5 %`) | `385/484` (`79,55 %`) | `3/3` |
| **`Official GGUF Q4_K_M`** *(réf)* | `19,71 Gio` (`4,89`) | Baseline GPU `llama.cpp` officielle | `132/164` (`80,5 %`) | `88/100` (`88,0 %`) | `22/60` (`36,7 %`) | `103/120` (`85,8 %`) | `39/40` (`97,5 %`) | `384/484` (`79,34 %`) | `3/3` |
| **`MiniCPM-o 5.5 v2-XL HQ`** (`T6/T5+P8`) | **`22,66 Gio`** (`5,62`) | **`1-step FKL 0,0113` · `1-step Top-1 97,87 %` · `Code 98,89 %` · `2` HC90** | `130/164` (`79,3 %`) | **`88/100` (`88,0 %`)** | **`25/60` (`41,7 %`)** | `93/120` (`77,5 %`)* | **`39/40` (`97,5 %`)** | **`375/484` (`77,48 %`, `p=0,12`)** | **`3/3`** |
| **`MiniCPM-o 5.5 v2-L HQ`** (`100 % TVQ+P8`) | **`13,93 Gio`** (`3,45`) | **`1-step FKL 0,0405` · `1-step Top-1 95,05 %` · `Code 97,11 %` · `28` HC90** | **`136/164` (`82,9 %`)** | **`90/100` (`90,0 %`)** | **`24/60` (`40,0 %`)** | `99/120` (`82,5 %`)* | **`39/40` (`97,5 %`)** | **`388/484` (`80,17 %`, `p=0,74`)** | **`3/3`** |
| **`MiniCPM-o 5.5 v2-M`** (`stock`, `k=8`) | `9,05 Gio` (`2,24`) | `1-step FKL 0,2578` · `1-step Top-1 85,91 %` · `1-step Top-5 97,97 %` | `128/164` (`78,1 %`) | **`90/100` (`90,0 %`)** | `22/60` (`36,7 %`) | `96/120` (`80,0 %`)* | **`40/40` (`100 %`)** | `376/484` (`77,69 %`, `p=0,27`) | **`3/3`** |
| **`MiniCPM-o 5.5 v2-S`** (`4D-VQ`, `k=8`) | **`7,58 Gio`** (`1,88`) | `1-step FKL 0,2952` · `1-step Top-1 84,91 %` · `1-step Top-5 97,54 %` | `128/164` (`78,1 %`) | `84/100` (`84,0 %`) | **`26/60` (`43,3 %`)** | `88/120` (`73,3 %`)* | `39/40` (`97,5 %`) | `365/484` (`75,41 %`, `p=0,02`) | `2/3` |

> *\*Les 6 variantes ont tourné avec `0` erreur HTTP, `0` JSON invalide et `0` boucle de répétition (`Pad32 Vision OCR` : `v2-XL 2/2 = 100 %`, `v2-S/M/L 1/2`). Sur les splits actifs `BFCL` (`live_simple + live_multiple + live_parallel`, `N=95`), `v2-XL` (`80/95`), `v2-L` (`81/95`) et `v2-M` (`82/95`) dépassent `Q8_0` (`77/95`) et `Q4_K_M` (`78/95`) ; les tests McNemar bilatéraux confirment la parité statistique face à `Q8_0` pour `v2-M`, `v2-L` et `v2-XL`.*

### Benchmarks Multi-Contexte Vérifiés v2.5 (`0.5K` à `256K`, `temp=0.0`, Rappel `3/3` Aiguilles)

| Plateforme & OS | Champion (`.tarkh`, `0 %` pruné) | `0.5K` (`pp \| tg` · RAM KV) | `4.6K` 3-Aiguilles (`pp \| tg`) | `16K` / `32K` (`pp \| tg`) | `64K` / `128K` / `256K` (`pp \| tg`) |
|---|---|---|---|---|---|
| **Galaxy S24 Ultra** (`12 Go`, `batt <= 35.0 C` déc) | **`MiniCPM-o 5.5`** (`7,59 Gio` `v2-S`, sans PLE) | **`91,82 \| 33,59`** (`pic 59,57` · `25,3 Mio`) | **`124,50 \| 16,89`** (**`3/3`**, `pic 49,10`) | **`113,04 \| 23,32`** / **`94,14 \| 22,86`** (`60,3 Mio` chaud) | `64K` : **`73,31 \| 20,56`** (`pic 34,46` · `60,6 Mio` chaud · `81,8 %` hit · `SHA-16` exact) |
| **Galaxy S24 Ultra** (`12 Go`, `batt <= 34.5 C`) | **`Qwen4-35B-A3B`** (`7,96 Gio` `v2.1-M`) | **`92,64 \| 26,44`** (`pic 56,14` · `50,6 Mio`) | `76,86 \| 13,90` (**`3/3`**, SHA exact) | `32K` : **`73,85 \| 32,59`** (`pic 44,11`) | `64K` : **`77,61 \| 29,74`** · `128K` : **`67,17 \| 26,92`** · **`256K` : `59,59 \| 18,43`** |
| **Galaxy S24 Ultra** (`12 Go`, `batt <= 34.5 C`) | **`MiniCPM5-15B-A2.5B`** (`4,04 Gio`) | **`177,81 \| 76,56`** (`CoPrune-12` : **`81,76`**) | **`148,91 \| 23,73`** (**`3/3`**, SHA exact) | **`132,87 \| 30,91`** / **`110,02 \| 34,55`** | `64K` : `64,12 \| 9,19` (`hit 100 %`) |
| **Galaxy S24 Ultra** (`12 Go`, `batt <= 34.5 C`) | **`Inkling-2-Mini`** (`6,63 Gio`, 3-pass exact) | **`48,17 \| 23,09`** (`pic 39,97`) | **`42,36 \| 6,79`** (**`3/3`** exact) | **`39,36 \| 19,51`** / **`41,84 \| 16,27`** | Pool chaud `96,9 Mio` (`hit 100 %`) |
| **Raspberry Pi 5** (`16 Go`, Stock OS `2,40 GHz`) | **`MiniCPM-o 5.5`** (`7,59 Gio` `v2-S` / `9,05 Gio` `v2-M`) | **`47,11 \| 28,94`** (`pic 35,18` · `50,6 Mio`) | Code-Edit + Prompt-Lookup | **`43,03 \| 27,33`** / **`38,22 \| 27,22`** (`0M` spill) | `64K` : **`42,33 \| 22,16`** · **`128K` : `35,31 \| 23,36`** (`100 %` hit) |
| **Raspberry Pi 5** (`16 Go`, [**TarkhOS v0.2.5**](https://github.com/RubenTorney/tarkhos)) | **`Qwen4-35B-A3B`** (`7,96 Gio` `v2.1-M`) | **`40,76 \| 31,92`** (`pic 34,36` · `50,6 Mio`) | **`34,12 \| 12,93`** (**`3/3`**, SHA exact) | **`34,91 \| 25,57`** / **`33,76 \| 24,90`** (`0M` SSD) | `64K` : **`30,56 \| 23,30`** (`0M` SSD) · `128K` : **`32,85 \| 22,01`** · **`256K` : `29,82 \| 18,86`** |

<table>
  <tr>
    <td align="center" width="50%">
      <img src="../../assets/screenshots/desktop-v25-live.png" width="100%" alt="Tarkh Desktop v2.5" /><br/>
      <sub><b>Tarkh Desktop v2.5 (Rust pur · 16 langues)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../assets/screenshots/tarkhos-v25-console.png" width="100%" alt="TarkhOS v0.2.5 Pi 5" /><br/>
      <sub><b>TarkhOS v0.2.5 sur Raspberry Pi 5</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="../../assets/screenshots/mobile-v25-voice-robot.png" width="46%" alt="Tarkh Mobile v2.5 Robot Vocal" />
      <img src="../../assets/screenshots/mobile-v25-studio-voices.png" width="46%" alt="Tarkh Mobile v2.5 Voix Studio et Whisper STT" /><br/>
      <sub><b>Tarkh Mobile v2.5 (Robot Vocal · 10 Voix Studio &amp; Whisper 16 langues)</b></sub>
    </td>
    <td align="center" width="50%">
      <img src="../../assets/screenshots/web-v25-desktop.png" width="100%" alt="Tarkh Web UI v2.5" /><br/>
      <sub><b>Tarkh Web UI v2.5 (Local &amp; LAN :8080)</b></sub>
    </td>
  </tr>
</table>

---

## Historique v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2` Auto-RAM, Onboarding Néophyte, Google Play)

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` + Auto-dimensionnement RAM zéro écriture SSD activés par défaut** : Réduction de **`-28.1%` à `-28.3%`** de la RAM KV (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) avec **`3/3` aiguilles exactes et parité SHA-256 100 % bit-exacte** sur Galaxy S24 Ultra et Raspberry Pi 5. Reste strictement sobre (`~60-112 MiB`) sur smartphones `6-12 Go` et Pi 5 `8 Go`, tout en étendant automatiquement le pool RAM paresseux jusqu'à `512 MiB` sur Pi 5 / Mac `16 Go` (`>64K` Qwen4 et `>32K` MiniCPM5 avec **`0 octet` écrit sur SSD**) et `1024 MiB` sur PC `24+ Go` (`>128K` zéro écriture).
- **Galaxy S24 Ultra (`12 Go`, `batt <= 34.5 C`, `temp=0.0`, binaire final `v2.4.3`)** : **`Qwen4-35B`** `0.5K` `92.64 pp / 26.44 tg` (`50.6 MiB` KV, `-28.3%`), **`32K` `32.59 t/s` (`pk 44.11`)**, **`64K` `29.74 t/s`**, **`128K` `26.92 t/s` (`pk 37.60`)**, **`256K` `59.59 pp / 18.43 tg` (`hot 61.0 MiB` sobre)** · **`MiniCPM5-15B`** **`177.81 / 76.56 t/s`** (`+9.4%` vs `v2.4.1`, `CoPrune-12` opt-in **`81.76`, `pk 92.57`**), `4.6K` **`23.73 t/s` (`pk 45.11`, `3/3`)**, `32K` **`34.55 t/s` (`pk 47.12`)** · **`Inkling-2-Mini`** (3-pass exact par défaut) **`23.09 t/s` (`+51.3%`, `pk 39.97`)**, `16K` **`19.51 t/s`**, `32K` **`16.27 t/s` (`pk 22.95`)**.
- **Raspberry Pi 5 (`16 Go`, Stock OS `2.40G` vs [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos) `Smart OC v2`, binaire final `v2.4.3`)** : Zéro écriture SSD mesuré en live sur les 3 champions (`0.0 MiB` écrit sur SSD jusqu'à **`64K` Qwen4** vs `560.8 MiB` en `v2.4.1`, **`32K` MiniCPM5**, **`16K` Inkling-2**, et `-51%` à `-85.8%` d'écritures au-delà). Sur **TarkhOS v0.2** : **`Qwen4-35B`** `38.72 / 28.58` (à froid **`40.76 / 31.92`**) -> `64K` **`23.30` (`11.81` JSON, `+37.5%` vs Stock)** -> `128K` **`22.01`** -> **`256K` `18.86` CE / `10.49` JSON (`+30.6%` vs Stock)** · **`MiniCPM5-15B`** `58.87 / 28.72` (`31.74` CoPrune-12), `16K/32K/64K` **`13.18 / 12.54 / 10.55 t/s`** · **`Inkling-2-Mini`** **`26.20 / 11.81`** (`+28.8%` vs Stock), `16K/32K` **`9.60 / 9.23 t/s`**. Sur **Stock RPi OS `2.40G`** : **`Qwen4-35B`** **`32.32 / 26.86`** (`+6.8%` vs `v2.4.1`, JSON `13.70`) -> `32K` **`24.38`** -> `64K` **`23.05`** (`0M` SSD) -> `128K` **`21.30`** -> `256K` **`18.07 t/s`** (`maj=0`).
- **Onboarding néophyte, Aide/FAQ 16 langues, Correctifs Markdown & Prêt Google Play** : Guide de bienvenue en 3 étapes et Aide `?` avec recherche dans les 16 langues (Mobile et Desktop), listes numérotées continues (`1, 2, 3, 4` au lieu de `1, 1, 1, 1`), blocs de code `LTR` en arabe `RTL`, flavours Android `play` vs `github`, alignement ELF `16 Kio` (`0x4000`) vérifié et [Politique de confidentialité](../../PRIVACY-POLICY.md) publiée.

---

## Nouveautés majeures de Tarkh v2.2.1 (Boost MoE complet, MiniCPM5 Adreno 750, Studio Documents, Navigateur intégré & Garde Thermique Laptop)

- **Mise en avant MiniCPM5-15B-A2.5B (`3,75×` en chat FR, `163,0 t/s` en prefill hybride, pics à `93,6 t/s` sur Galaxy S24 Ultra, contexte `131K`)** : L'activation automatique de `MFlashKV-Edge`, le réglage spéculatif `Tree-4 k=3`, le pré-empaquetage `i8mm` jusqu'à `B<=512` et le **prefill hybride Vulkan Adreno 750** sans aucun flag transforment `MiniCPM5-15B-A2.5B` en modèle ultra-fluide à `131K` de contexte : **`34,7 t/s` soutenus (`93,6 t/s` en pic) en chat FR** (`9,3 -> 34,7 t/s`), **`39,3 t/s` soutenus (`83,9 t/s` en pic) en code EN**, **`38,5 t/s` (`97×` moins de défauts de page) en édition de code**, **`163,0 t/s` sur un prefill `1,56K`** et **`154,8 t/s` soutenus sur `4,65K`** (`0` défaut de page majeur, parité `0-ULP` bit-exacte vs CPU). **`Inkling-2-Mini`** progresse aussi à **`21,1 t/s` en code EN** et **`16,7 t/s` en chat FR (`+39 %`)**.
- **Studio Documents natif (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx` 16:9, PDF, Markdown, CSV)** : Prévisualisation en direct et export OOXML binaire en un geste dans **Tarkh Mobile**, **Tarkh Desktop** et la **PWA Web embarquée** (zéro cloud, zéro dépendance externe).
- **Sources cliquables et navigateur Web intégré** : Chaque réponse Recherche Web ou Deep Research affiche des puces `[1]` cliquables et une barre de sources qui ouvrent les pages directement dans le lecteur intégré de Tarkh sans quitter l'application.
- **Verrou de langue strict (16 langues) et dictée vocale continue** : Les réponses restent verrouillées dans la langue choisie (même à partir de sources Web anglaises) sur les 16 langues et sur tous les clients ; la dictée vocale Android continue d'écouter au-delà des pauses naturelles jusqu'à l'appui sur Stop.
- **Garde Thermique et Fréquence Laptop sans root (`Éco / Équilibré / Max`)** : Détection automatique des PC portables dans `quanta_core` et `tarkh_desktop`, régulation RAII (`intel_pstate`, `cpufreq`, DBus `powerprofilesctl`) et réduction dynamique des cœurs en cas de chauffe prolongée.

<table>
  <tr>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-v221-sources-fr.png" width="100%" alt="Tarkh v2.2.1 MiniCPM5 et sources cliquables sur S24 Ultra" /><br/>
      <sub><b>MiniCPM5 + Sources cliquables</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-v221-inapp-browser.png" width="100%" alt="Tarkh v2.2.1 Navigateur Web intégré sur S24 Ultra" /><br/>
      <sub><b>Navigateur Web intégré</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-v221-studio-excel.png" width="100%" alt="Tarkh v2.2.1 Studio Documents Excel sur S24 Ultra" /><br/>
      <sub><b>Studio Documents (.xlsx)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-v221-studio-pptx.png" width="100%" alt="Tarkh v2.2.1 Studio Documents PowerPoint 16:9 sur S24 Ultra" /><br/>
      <sub><b>Studio Documents (.pptx 16:9)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="../../assets/screenshots/desktop-v221-studio-pptx.png" width="100%" alt="Tarkh Desktop v2.2.1 Studio Documents 16:9" /><br/>
      <sub><b>Tarkh Desktop Studio Documents (.docx / .xlsx / .pptx)</b></sub>
    </td>
    <td align="center" colspan="2">
      <img src="../../assets/screenshots/desktop-v221-laptop-guard.png" width="100%" alt="Tarkh Desktop v2.2.1 Garde Thermique Laptop sans root" /><br/>
      <sub><b>Tarkh Desktop Garde Thermique Laptop</b></sub>
    </td>
  </tr>
</table>

---

## Nouveautés majeures de Tarkh v2.0

- **Format natif autonome `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** : Fichiers uniques embarquant poids vectoriels pré-empaquetés (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), embeddings `INT8`, normes & routeurs exacts `BF16/FP32`, tokenizer et configuration. Noyaux natifs `NEON / SDOT / i8mm` (ARM64), **Prefill Hybride Vulkan 1.1 DP4A sur Adreno 750** et `AVX2` (x86-64) vérifiés à parité `0-ULP`, avec **`0 %` de pruning d'experts** et **vocabulaire complet exact**. Voir [`docs/TARKH-FORMAT.md`](../../TARKH-FORMAT.md).
- **`TARKH-MFlashKV-Edge v2` automatique (`Block-16 BinKV-Q4` + débordement natif non lié `4 Kio` `f2fs` / `APFS`), zéro option jusqu'à `256K`** : Activé **100 % automatiquement** sur les 4 champions et sur Android, iOS, Raspberry Pi 5 et Tarkh Desktop, avec parité bit-exacte **`0-ULP` (`0.000000e+00`)** prouvée sur les 4 checkpoints `.tarkh` (frais, interop `.kvcache`, troncature et `128K`), et **Needle-in-a-Haystack Vault-7 (`6 146` tokens, `67 %` sur disque)** retrouvant `AMBER-FALCON-9421` avec **`95,6×` moins d'amplification de lecture** (`1 559,23 → 16,30 Mio`). Réduit la RAM KV `128K–256K` de **`-84,1 %` à `-90,3 %`**, débloquant le **premier MoE 35B à `256K` sur un téléphone 12 Go** (`Qwen4-35B` : `pp 49,9 / tg 11,2 t/s`, `260,9` vs `2 260 Mio`, **`-2,0 Gio` RAM**), `Qwen4-35B` à `128K` à **`pp 59,9 / tg 17,0 t/s`** (`170,5 Mio`) et **`7,96 t/s` JSON** (`70,6 Mio`, `0` swap) sur **Raspberry Pi 5 16 Go**, ainsi que `Nanbeige4.3-3B` à `128K` (**`-90,3 %` / `-8,84 Gio` RAM**). Complété par **Lazy Geometric KV**, `.kvcache` persistant (`159 ms` S24 Ultra, `34,9 ms` Pi 5) et **Auto-Compactage (`80 %` + `/compact`)**.
- **Quanta Hot-Expert RAM Pool automatique & Boost Qwen4 v2.0 (zéro option CLI, zéro perte qualité)** : Sur les appareils contraints (`8–12 Go` Android/iPhone, Pi 5 `8 Go`), `quanta_core` épingle automatiquement les experts MoE chauds en RAM anonyme (`RssAnon`) et lit les experts froids via `::pread()` sans pollution (`POSIX_FADV_DONTNEED` sous Linux/Android, `F_NOCACHE` + plancher Jetsam `os_proc_available_memory()` sous iOS), avec **ThreadPool `work-stealing` 20/80**, **cache PLE `.tarkh` avec `::pread()` `QD=6`**, et **EMNLP 2026 *"Watch Your Norms"* (Éq. 4) `token_alpha`** (`GSM8K-50 = 94,0 %`, `26/26` `100 %` `TC16 + Math10` à `K=6`).
- **Bundles Galerie Clé en Main 1-Clic + Vision Paresseuse (`0 ms` / `0 Mio` au démarrage)** : Installez chaque modèle complet en 1 clic dans **Tarkh Mobile** ou **Tarkh Desktop / Pont USB-C** : le **bundle 1-clic `Qwen4-35B-A3B`** embarque directement Base (`8,79 Gio`) + PLE (`5,07 Gio`) + `DFLASH-2` ML-24K (`0,14 Gio`) + **Lazy Vision `mmproj` (`0,57 Gio`, ViT 27 couches)** avec **`0 ms` de démarrage et `0 Mio` de RAM** tant qu'aucune image n'est envoyée ! Tous les bundles incluent leurs drafters lossless (`DFLASH-2` / `EAGLE-3`) + **Prompt-Lookup lossless** automatique (`+38,0 %` S24 Ultra, `+87,5 %` Pi 5).
- **Recherche Web & Deep Research Harness V2 (zéro clé API, durci SSRF)** : Recherche fédérée (`8` sources Rapide / `12–16` sources Deep Research) avec nettoyage préservant les entités, filtrage thématique strict (GitHub, HN, arXiv), re-classement Readability et notifications natives Android & Desktop.
- **Tarkh Desktop (`1,7 Mio` Rust pur) & Mobile (16 langues)** : Profils simples **`Éco / Équilibré / Max`**, appairage USB-C 1-tap, **arrêt propre Desktop** (zéro processus orphelin), **contexte distant `256K`**, téléchargeur Android **`ForegroundService`**, iOS `QuantaCore.xcframework` Bêta et **benchmarks matériels opt-in (`hardware-bench.yml`)**. *(**Tarkh CLI** : **À venir (TBA)**.)*

---

## Galerie de captures en direct (v2.4.3)

<table>
  <tr>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.1 Android en direct (Français)" /><br/>
      <sub><b>Mobile en direct (Français)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-en-live.png" width="100%" alt="Tarkh v2.1 Android en direct (English)" /><br/>
      <sub><b>Mobile en direct (English)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.1 Android en direct (简体中文)" /><br/>
      <sub><b>Mobile en direct (简体中文)</b></sub>
    </td>
    <td align="center" width="25%">
      <img src="../../assets/screenshots/mobile-share-usbc-fr-v21.png" width="100%" alt="Panneau USB-C & OpenCode Tarkh v2.1 (Français)" /><br/>
      <sub><b>USB-C & OpenCode 1-tap</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="4">
      <img src="../../assets/screenshots/i18n/desktop-fr-live.png" width="92%" alt="Tarkh Desktop v2.4.3 en direct avec cockpit diagnostic (Français)" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Rust pur · 1,7 Mio · Linux / macOS / Windows / Pi 5)</b> · <i>Appairage QR sans copier-coller + <code>--pair-pi</code> (~700 tok) / <code>--pair-opencode</code> + <code>quanta_core --doctor</code>: <a href="USB-COMPUTE-SERVER.md">Guide pas à pas Pi, QR &amp; OpenCode</a></i></sub>
    </td>
  </tr>
</table>

---

## 1. Les quatre champions Tarkh v2.0 figés (`0 %` pruning, vocabulaire complet)

| Modèle champion | Architecture | Bundle Clé en Main 1-Clic | bpw | Drafter lossless | Dérive 6-dom teacher-forced (1-step logit) vs BF16 | **Tool-Calling (16 tâches)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35,0B MoE (`256E`, 0 % pruné) | **`8,79 Gio`** `.tarkh` + `5,07 Gio` PLE `pread` + `0,14 Gio` `DFLASH-2` + **`0,57 Gio` Lazy Vision `mmproj`** | `2,15` | `DFLASH-2` 5L ML-24K (`0,14 Gio`) | `KL 0,2769` · `Top-1 82,3 %` (1-step teacher-forced) · `ΔPPL +3,71 %` | **`15/16 (93,8 %)`** | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26,1B 3-boucles 48L (`K=8` exact) | **`6,63 Gio`** `.tarkh` + `0,21 Gio` `DFLASH-2` | `2,18` | `DFLASH-2` 5L 16K (`0,21 Gio`) | `KL 0,1353` · `Top-1 88,1 %` (1-step teacher-forced) · `0 % flip JSON` | **`14/16 (87,5 %)`** | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15,0B MoE (`160E`, top-16, 0 % pruné) | **`4,04 Gio`** `.tarkh` + `0,03 Gio` `EAGLE-3` | `2,31` | `EAGLE-3` Tree-5 (`0,03 Gio`) | `KL 0,2300` · `Top-1 83,7 %` (1-step teacher-forced) · `ΔPPL +7,35 %` | **`12/16 (75,0 %)`** | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4,17B 2-boucles 44L Dense | **`1,65 Gio`** `.tarkh` + `0,26 Gio` `DFLASH-2` | `3,40` | `DFLASH-2` 3L 16K (`0,26 Gio`) | `ΔPPL +0,79 %` · `KL 0,4373` | **`16/16 (100,0 %)`** | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Pourquoi Tarkh v2.0 livre uniquement la version complète `8,79 Gio` de `Qwen4-35B-A3B` (sans variante `S` 1-bit) :** Lors de notre audit qualité, une expérimentation `Qwen4-S` (`7,52 Gio`) compressant les experts froids en 1-bit a fait chuter `GSM8K` de `73,0 %` à `10,0 %` et a été mise en quarantaine pour la v2.0. Fidèle à notre règle **zéro régression qualité**, Tarkh v2.0 conserve 100 % des 256 experts en `TVQ2 + PV-Tuning` avec le **Quanta Hot-Expert RAM Pool** automatique (`0 %` de perte qualité) sur téléphones 12 Go et Pi 5, et recommande **`MiniCPM5-15B-A2.5B` (`4,04 Gio`)** comme champion MoE sur téléphones 8 Go. Une future variante compacte `S` en v2.1 visera `>=1,5 bpw` (`TVQ1.5`, protégeant code & maths) avec un seuil strict `GSM8K >= 70 %`.

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Anatomie de quantification mixte par rôle Tarkh v2.0" />
</p>

---

## 2. Qualité multi-benchmarks face aux références BF16 & GGUF (`seed=42`)

Toutes les variantes sont évaluées sur le même pack gelé (`sha256=e5a5ec12...`, `temp=0.0`, vocabulaire complet). Les benchmarks génératifs (`GSM8K`, `HumanEval`, `Tool-Calling 16 tâches`) de Tarkh v2.0 tournent directement sur le moteur natif C++20 `quanta_core`. Rapport complet & intervalles `± SE` : **[`docs/QUALITY-PAPER-v2.md`](../../QUALITY-PAPER-v2.md)** · Protocole : **[`benchmarks/QUALITY-PROTOCOL.md`](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Frontière de Pareto Mobile Tarkh v2.0" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Qualité multi-benchmarks Tarkh v2.0 face aux références BF16 et GGUF" />
</p>

| Famille | Variante | Taille active | MMLU (`1 140`) | Moy. 4-Bench | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Calling (16)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(plafond)* | `55,87 Gio` | `81,49 %` | `74,18 %` | `91,00 %` | `84,76 %` | `7,175` | - |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(réf.)* | `32,77 Gio` | `81,75 %` | `74,75 %` | `89,50 %` | `86,59 %` | `7,166` | `16/16 (100,0 %)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(compacte)* | `21,79 Gio` | `81,49 %` | `73,68 %` | `89,50 %` | `81,71 %` | `6,744`† | `15/16 (93,8 %)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8,79 Gio*`** | **`76,32 %`** | **`71,72 %`** *(96,7 % BF16)* | **`73,00 %`** | **`50,61 %`** | **`8,111`** | **`15/16 (93,8 %)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(plafond)* | `21,30 Gio` | `80,26 %` | `74,96 %` | `90,50 %` | `63,41 %` | `7,212` | - |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(réf.)* | `15,47 Gio` | `80,53 %` | `75,04 %` | `90,00 %` | `67,07 %` | `7,224` | `15/16 (93,8 %)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(compacte)* | `7,90 Gio` | `78,77 %` | `73,03 %` | `90,00 %` | `57,93 %` | `7,742` | `12/16 (75,0 %)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6,63 Gio`** | **`73,60 %`** | **`69,54 %`** *(92,8 % BF16)* | **`76,50 %`** | **`57,93 %`** | **`9,033`** | **`14/16 (87,5 %)`** |
| **MiniCPM5-15B** | Officiel `BF16` *(plafond)* | `27,97 Gio` | `77,46 %` | `68,80 %` | `83,00 %` | `76,83 %` | `9,664` | - |
| MiniCPM5-15B | Officiel `Q4_K_M` *(réf.)* | `8,49 Gio` | `78,33 %` | `69,02 %` | `81,50 %` | `75,00 %` | `9,668` | `14/16 (87,5 %)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(compacte)* | `5,41 Gio` | `75,09 %` | `65,90 %` | `73,50 %` | `71,95 %` | `10,859` | `12/16 (75,0 %)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4,04 Gio`** | **`69,21 %`** | **`63,66 %`** *(92,5 % BF16)* | **`68,00 %`** | **`53,05 %`** | **`12,871`** | **`12/16 (75,0 %)`** |
| **Nanbeige4.3-3B** | Officiel `BF16` *(plafond)* | `7,77 Gio` | `59,74 %` | `56,82 %` | `67,00 %` | `15,85 %` | `34,987`‡ | `15/16 (93,8 %)` |
| Nanbeige4.3-3B | Officiel `Q4_K_M` *(réf.)* | `2,60 Gio` | `58,16 %` | `56,39 %` | `62,50 %` | `14,02 %` | `30,806`‡ | `15/16 (93,8 %)` |
| Nanbeige4.3-3B | Communauté `Q3_K_M` *(compacte)* | `2,02 Gio` | `52,02 %` | `52,35 %` | `51,00 %` | `15,85 %` | `33,649`‡ | `14/16 (87,5 %)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1,65 Gio`** | **`42,72 %`** | **`48,89 %`** *(86,0 % BF16)* | **`35,00 %`** | **`15,24 %`** | **`37,931`**‡ | **`16/16 (100,0 %)`** |

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tool-Calling multilingue en direct et taille Tarkh v2.0 face aux références" />
</p>

---

## 3. Benchmarks matériels vérifiés (`Protocole Transparent v2.0` & Sessions réelles)

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Benchmarks Tarkh v2.0 Galaxy S24 Ultra et Raspberry Pi 5" />
</p>

### A. Tableau consolidé 4 modèles sur Galaxy S24 Ultra (`12 Go`), `TARKH-MFlashKV-Edge v2` (Zéro option)

Mesuré sur **Galaxy S24 Ultra ventilé (`12 Go`, 2× ventilateurs actifs, garde froide 4 capteurs `batt 27,0–31,4 °C`)**, **`0-ULP` (`0.000000e+00`) bit-exact** sur les 4 checkpoints `.tarkh` et **Vault-7 `6 146` tokens (`67 %` sur disque)** retrouvant `AMBER-FALCON-9421` avec **`95,6×` moins de lectures** (`1 559,23 → 16,30 Mio`) :

| Champion (`0 %` pruné, Bundle 1-Clic) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · RAM KV) | `256K` (`pp \| tg` · RAM KV) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8,79 Gio` + PLE + `DFLASH-2` + Lazy Vision, Vulkan + `K=6+Éq.4`) | **`69,8 \| 22,0 t/s`** (`6,1 Mio`) · `4K`: **`67,1 \| 20,1`** (`41,1 Mio`) | **`66,6 \| 19,5 t/s`** (`91,8 Mio`, `-35 %`) · `32K`: **`65,4 \| 19,6`** (`103,0 Mio`, `-64 %`) | **`60,6 \| 17,4 t/s`** (`125,5 Mio`, `-78 %`, `2,0×`) | **`59,9 \| 17,0 t/s`** (`170,5` vs `1 130 Mio`, **`-85,0 %` / `-960 Mio`**) | **`49,9 \| 11,2 t/s`** (`260,9` vs `2 260 Mio`, **`-88,5 %` / `-2,0 Gio`**, 1er 35B MoE 256K sur 12 Go !) |
| **`MiniCPM5-15B-A2.5B`** (`4,04 Gio` + `EAGLE-3` Tree-5) | **`136,8 (pic) / 79,0 \| 41,5 (39,9) t/s`** (`13,2 Mio`) | **`87,8 \| 49,3 t/s`** (`acc 89,0 %`, `130,9 Mio`) | **`63,5 \| 32,8 t/s`** (`acc 88,0 %`, `183,4 Mio`, `-77 %`) | **`46,8 \| 11,7 t/s`** (`253,4` vs `1 597 Mio`, **`-84,1 %` / `-1,31 Gio`**, `+13,9×` Block-16) | **`28,6 \| 8,2 t/s`** (`394,5` vs `3 194 Mio`, **`-87,6 %` / `-2,73 Gio`**) |
| **`Inkling-2-Mini`** (`6,63 Gio` + `DFLASH-2` 16K, `K=8` exact) | **`22,9 \| 23,1 t/s`** (`acc 68,8 %`, `56,3 Mio`) | **`36,0 \| 13,9 t/s`** (`244,6 Mio`) | **`22,7 \| 14,9 t/s`** (`304,6 Mio`, `-77 %`) | **`31,9 \| 9,9 t/s`** (`384,6` vs `2 464 Mio`, **`-84,4 %` / `-2,03 Gio`**) | - |
| **`Nanbeige4.3-3B`** (`1,65 Gio` + `DFLASH-2` 16K, Vulkan) | **`72,3 \| 16,0 t/s`** (`72,5 Mio`) | **`43,1 \| 7,1 t/s`** (`208,1 Mio`) | **`27,8 \| 2,8 t/s`** (`538,1 Mio`) | **`19,1 \| 1,5 t/s`** (`978,1` vs `10 032 Mio`, **`-90,3 %` / `-8,84 Gio`**, auparavant impossible sur 12 Go !) | - |

- **Pics live Galaxy S24 Ultra (`Qwen4-35B`)** : **`28,4 t/s`** JSON structuré / **`22,7 t/s`** Code · **`GSM8K-50 = 94,0 %`** & **`26/26 (100 % TC16 + Math10)`** avec `K=6 + EMNLP 2026 Éq. 4`.
- **Raspberry Pi 5 (`16 Go`, `128K` `MFlashKV-Edge v2`)** : **`Qwen4-35B-A3B`** atteint **`7,96 t/s` JSON** à **`128K`** avec seulement **`70,6 Mio` de RAM KV (`0` swap)** !

### B. Raspberry Pi 5 (`8 Go` & `16 Go`) et sessions réelles en direct
- **Raspberry Pi 5 (`16 Go`, `DOTPROD 4T`)** :
  - **Qwen4-35B-A3B** : **`7,96 t/s` JSON @ `128K`** (`kv 70,6 Mio`, `0` swap) · **`pp 21,6 t/s`** / **`10,58 t/s`** en résumé Desktop · **`6,48 t/s`** `B=1` (`7,19 t/s` `K=6+Éq.4`) · Prompt-Lookup **`19,93 t/s`** (`+87,5 %`).
  - **MiniCPM5-15B** : **`12,04 t/s`** `B=1` · **`45,6 t/s`** prefill · **`17,84 t/s`** soutenu (`EAGLE-3`) · **`9,32 t/s` constant** sur Tarkh Desktop (compatible Pi 5 `8 Go` & `16 Go`).
  - **Nanbeige4.3-3B** : **`6,21 t/s`** (`B=1 : 4,61`) · **Inkling-2-Mini** : **`5,76 t/s`** (`B=1 : 5,18`).
- **Galaxy S24 Ultra (Tarkh Mobile, `MiniCPM5-15B`, batterie `38,0 °C`)** : **`31,20 t/s`** (Tour 1) · **`17,74 t/s`** (`3,2K`) · **`13,21 t/s`** (`10,6K`) · **`12,54 t/s`** (résumé `10,8K`).

---

## 4. Démarrage rapide & Guides détaillés

- **Application Mobile (Android + iOS Bêta)** : Bundles Clé en Main 1-Clic (incluant Base + PLE + `DFLASH-2` + Lazy Vision `mmproj` pour Qwen4), `TARKH-MFlashKV-Edge v2` auto jusqu'à `256K` : [Guide Mobile (FR)](./APP-GUIDE.md) · [iOS Bêta (EN)](../../IOS-EXPERIMENTAL.md)
- **Tarkh Desktop v2.4.3 (`1,7 Mio` Rust pur: Linux / macOS / Windows / Pi 5)** : Bundles 1-Clic distants USB-C, contexte `256K` distant, arrêt propre sans orphelins: [Guide Desktop (EN)](../../DESKTOP-GUIDE.md) · [Serveur USB-C / BT (FR)](./USB-COMPUTE-SERVER.md)
- **Raspberry Pi 5 (`8 Go` & `16 Go`)** : `TARKH-MFlashKV-Edge v2` auto (`7,96 t/s` JSON @ `128K`, `70,6 Mio` KV, `0` swap sur Pi 5 16 Go) : [Guide Raspberry Pi 5 (FR)](./RASPBERRY-PI.md)
- **Tarkh CLI (À venir / TBA)** : L'interface terminale interactive est reportée au-delà de la v2.0 (voir [`docs/ROADMAP.md`](../../ROADMAP.md)).
- **Benchmarks communautaires opt-in** : Lancez `quanta_core --model <modele.tarkh> --bench-report` (ou cliquez sur **Partager mon benchmark (GitHub)** dans l'app) pour contribuer au [formulaire hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).

---

## Contributeurs 🙏

Un grand merci à toutes celles et ceux qui contribuent au code, aux correctifs, aux retours terrain et aux benchmarks réels sur Tarkh 🙏

<a href="https://github.com/RubenTorney/tarkh/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=RubenTorney/tarkh" alt="Contributeurs Tarkh" />
</a>

- **[@dpthinker-ai](https://github.com/dpthinker-ai)** : SpecInfer-Tree `T>0` sans perte, sampler NEON 11x, pinning de fréquences Android en temps réel, threads de décodage `Auto(0)` et option Vulkan decode (PR [`#46`](https://github.com/RubenTorney/tarkh/pull/46), PR [`#47`](https://github.com/RubenTorney/tarkh/pull/47))
- **[@david01570](https://github.com/david01570)** : Payload OpenAI standard pour les APIs distantes (Groq / endpoints hébergés) et détection automatique de la fenêtre de contexte tout en préservant les serveurs LAN / Tailscale (PR [`#53`](https://github.com/RubenTorney/tarkh/pull/53))
- **[@Vert53](https://github.com/Vert53)** : Correction de la dérive de tokens greedy sur contexte court pour Inkling en vérification spéculative (PR [`#22`](https://github.com/RubenTorney/tarkh/pull/22))
- **Testeurs et retours communauté** : **[@hiandy168](https://github.com/hiandy168)** (`#36`), **[@gomszab](https://github.com/gomszab)** (`#14`), et toutes les personnes qui partagent leurs logs et benchmarks !

---

## Licence

Tarkh v2.0 utilise une double licence transparente **Open Source + Commerciale** (Copyright © 2026 [Ruben Torney](https://rubentorney.com)) :

- **Moteur, Mobile & Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)** : **[GNU AGPL-3.0-or-later](../../../LICENSE)** OU **[Licence Commerciale / OEM Tarkh](../../../COMMERCIAL-LICENSE.md)**.
- **Protocole de benchmark, Documentation & Spécification `TARKH001` (`benchmarks/`, `docs/`)** : **[Apache-2.0](../../../benchmarks/LICENSE)**.
- **Poids des modèles (`RTorney/*`)** : Conservent leurs licences amont respectives.
