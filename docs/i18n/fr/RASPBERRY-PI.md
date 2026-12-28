# Tarkh v2.4.3 sur Raspberry Pi 5 (`8 Go` & `16 Go` Natif + TarkhOS v0.2 + Passerelle Pi 4 / 3 / Zero 2 W)

Exécutez **Tarkh v2.4.3** en format natif `.tarkh` (`TARKH001`, `0 %` pruning d'experts, vocabulaire complet exact, **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2` auto-dimensionné zéro écriture SSD**) directement sur **Raspberry Pi 5 (`8 Go` ou `16 Go`, 4× ARM Cortex-A76 `DOTPROD`)**, sous **Stock Raspberry Pi OS (`2,40 GHz`)** ou sous notre OS bare-metal multiboot anti-brick [**`TarkhOS v0.2`**](https://github.com/RubenTorney/tarkhos), OU transformez n'importe quel Raspberry Pi (jusqu'au Pi Zero 2 W `512 Mo`) en **passerelle OpenAI LAN 24/7** (contexte distant `256K` + arrêt propre Desktop) alimentée par votre smartphone Tarkh via **USB-C** ou **Bluetooth**.

<p align="center">
  <img src="../../../reports/v2/i18n/fr/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Benchmarks multi-contexte Tarkh v2.4.3 sur Raspberry Pi 5 et Galaxy S24 Ultra" />
</p>

---

## Mise à jour Tarkh v2.4.3 & TarkhOS v0.2 (Raspberry Pi 5 `16 Go` / `8 Go`, binaire final vérifié)

- **Pool RAM Auto-Dimensionné Zéro Écriture SSD (`MFlashKV-Edge v3.2`)** : Sur Pi 5 `16 Go`, **`0,0 MiB` écrit sur SSD/SD** jusqu'à **`64K` sur `Qwen4-35B`** (contre `560,8 MiB` en `v2.4.1`, `-100 %` d'usure SSD !), **`32K` sur `MiniCPM5-15B`** et **`16K` sur `Inkling-2-Mini`**, et réduction de **`-51 %` à `-85,8 %`** des écritures au-delà (`128K` Qwen4 : `431,8 MiB`, `64K` MiniCPM5 : `379,1 MiB`, `32K` Inkling-2 : `66,1 MiB`). Les Pi 5 `8 Go` restent automatiquement sobres (`~60-112 MiB`).
- **Coordination `PowerGovernor` Mode 8** : `quanta_core v2.4.3` détecte automatiquement `/run/tarkhos/thermal_status.json` sous [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos) (`sleep=0.0ms`) et protège Stock RPi OS `2.40G` contre le throttle `80 C` (`0` falaise).
- **`Qwen4-35B-A3B` (`7.96 GiB`)** : Sur **TarkhOS v0.2** : `0.5K` **`38.72 / 28.58`** (à froid **`40.76 / 31.92`**, `50.6 MiB` KV, `-28.3%`) · `16K/32K/64K` **`25.57 / 24.90 / 23.30 t/s`** (**`0.0 MiB` SSD**, JSON `64K` **`11.81 t/s`, `+37.5%`** vs Stock) · `128K` **`22.01`** · **`256K` `18.86` CE / `10.49` JSON (`+30.6%` vs Stock, `0` swap)** · `4.6K` **`3/3` aiguilles SHA exact**. Sur **Stock RPi OS `2.40G`** : `0.5K` **`32.32 / 26.86`** (`+6.8%` vs `v2.4.1`, JSON `13.70`) -> `16K/32K/64K` **`24.91 / 24.38 / 23.05`** (`0.0 MiB` SSD) -> `128K` **`21.30`** -> `256K` **`18.07 t/s`** (`maj=0`).
- **`MiniCPM5-15B-S` (`3.66 GiB`) & `Inkling-2-Mini-S` (`5.79 GiB`)** : Sur **TarkhOS v0.2** : **MiniCPM5** `0.5K` **`58.87 / 28.72`** (`31.74` CoPrune-12, `71.8 MiB` KV), `4.6K` **`46.28 / 9.47`** (`3/3`), `16K/32K` **`13.18 / 12.54`** (`0.0 MiB` SSD), `64K` **`10.55 t/s`** · **Inkling-2** `0.5K` **`26.20 / 11.81`** (`+28.8% tg` vs Stock), `4.6K` `3/3` exact 3-pass, `16K/32K` **`9.60 / 9.23 t/s`** (`0.0 MiB` SSD à `16K`, `-85.8%` SSD à `32K`). Sur **Stock RPi OS** : **MiniCPM5** `0.5K` `52.78 / 27.29` (`30.83` CoPrune-12), `16K/32K/64K` `12.56 / 11.96 / 10.10 t/s` · **Inkling-2** `0.5K` `23.73 / 9.17`, `16K/32K` `9.49 / 8.67 t/s`.

---

## 1. Guide Raspberry Pi 5 `8 Go` vs `16 Go`

Tarkh v2.0 s'adapte automatiquement à la mémoire `MemAvailable` réelle grâce au **Quanta Hot-Expert RAM Pool** (aucun flag CLI requis) :

| Carte | Champions `.tarkh` v2.0 recommandés | Gestion mémoire | Points forts |
|---|---|---|---|
| **Raspberry Pi 5 (`8 Go`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4,04 Gio`) · **`Nanbeige4.3-3B-Tarkh-v2`** (`1,65 Gio`) | **100 % résident en RAM** (`0` swap) pour MiniCPM5 & Nanbeige ; **Quanta Hot-Expert RAM Pool** auto (`RssAnon` + `::pread()` sans pollution) pour `Inkling-2-Mini` (`6,63 Gio`) et `Qwen4-35B` (`8,79 Gio`) | **`12,04–17,84 t/s`** (`MiniCPM5`) · **`9,32 t/s` constant** en Desktop · **`16/16`** Tool-Calling (`Nanbeige`) |
| **Raspberry Pi 5 (`16 Go`)** | **Les 4 champions figés** : **`Qwen4-35B-A3B`** (`8,79 Gio` + PLE `pread` + `DFLASH-2` + Lazy Vision `mmproj`), **`Inkling-2-Mini`** (`6,63 Gio`), **`MiniCPM5-15B`** (`4,04 Gio`), **`Nanbeige4.3-3B`** (`1,65 Gio`) | **100 % résident en RAM** (`0` swap) + **`TARKH-MFlashKV-Edge v2`** auto + cache de préfixe `.kvcache` (**`34,9 ms`** de restauration, `49,2×` plus rapide en TTFT) | **`Qwen4-35B`** : **`7,96 t/s` JSON @ `128K` (`kv 70,6 Mio`, `0` swap)** · `pp 21,6 t/s`, **`10,58 t/s`** résumé Desktop · `pp 20,9` plat à `128K` · Prompt-Lookup **`19,93 t/s`** (`+87,5 %`) |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | Client **`tarkh-desktop v2.0`** (`1,7 Mio` Rust statique musl) + `tarkh-bridge` relié à votre téléphone Tarkh | `< 6 Mio` RSS | Interface Web + passerelle OpenAI LAN (`:4173` / `:8081`) |

---

## 2. Benchmarks vérifiés sur Raspberry Pi 5 (`Tarkh v2.0`, `Cortex-A76 2,4 GHz`, `4T DOTPROD`)

### A. Sessions réelles Tarkh Desktop & `MFlashKV-Edge v2` (`128K`)
- **`Qwen4-35B-A3B-Tarkh-v2`** (`8,79 Gio*` + Lazy Vision `0 ms`/`0 Mio` au démarrage) : **`7,96 t/s` JSON à `128K` (`kv 70,6 Mio`, `0` swap)** · **`pp 21,6 t/s`** / **`10,58 t/s`** en résumé Desktop · **`K=6 + EMNLP 2026 Éq. 4`** : **`24,00 t/s`** Q1 `pp` (`+48 %`) / **`7,19 t/s`** `B=1` pur (**`GSM8K-50 = 94,0 %`**, `26/26` `100 % TC16 + Math10`).
- **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4,04 Gio`) : **`9,32 t/s` constant** (fluide sur Pi 5 `8 Go` et `16 Go`).

### B. Protocole Transparent v2.0 (`temp=0.0`, vocabulaire complet, Needle `3/3`)

| Champion (`.tarkh`) | Plain `B=1` Decode / Prefill | Spéculatif Lossless | Contexte & Needle `3/3` | Rapport |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`** (`4,04 Gio`) | **`12,04 t/s`** · **`pp 45,6`** | **`17,84 t/s`** soutenu (`EAGLE-3 Tree-5`) | **`4K`** @ **`17,84 t/s`** (`pp 31,9`, `3/3` PASS) | - |
| **`Qwen4-35B-A3B`** (`8,79 Gio*`) | **`6,48 t/s`** (`K=6+Éq.4` `7,19`) · `pp 24,2` | **`9,93 t/s`** Code / **`9,17 t/s`** JSON | **`128K`** @ **`7,96 t/s` JSON** (`kv 70,6 Mio`, `0` swap ; **`pp 20,9` 100 % plat**) | [MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`** (`6,63 Gio`) | **`5,18 t/s`** · `pp 20,4` | **`5,76 t/s`** (`acc 72 %`) | `216` tok @ `5,76 t/s` (`3/3` PASS) | - |
| **`Nanbeige4.3-3B`** (`1,65 Gio`) | **`4,61 t/s`** · `pp 19,3` | **`6,21 t/s`** JSON | **`2 468`** tok @ `2,46 t/s` (`3/3` PASS) | [MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **Prompt-Lookup lossless (édition de code)** : **`10,63 → 19,93 tok/s` (`+87,5 %`, `100 %` bit-exact)**.
- **Restauration `.kvcache`** : **`34,9 ms`** (`49,2×` plus rapide en TTFT, interop `0-ULP` avec `MFlashKV-Edge v2`). *(**Tarkh CLI** : **À venir (TBA)**.)*

---

## 3. Installation rapide sur Raspberry Pi 5

```bash
# 1. Compiler quanta_core nativement (Cortex-A76 DOTPROD)
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm

# 2. Lancer MiniCPM5-15B (compatible Pi 5 8 Go & 16 Go) ou Qwen4-35B
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# 3. Lancer Tarkh Desktop v2.0 (UI Web + Passerelle OpenAI LAN)
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-fr-live.png" width="90%" alt="Tarkh Desktop v2.0 en direct sur Raspberry Pi 5 (Français)" />
</p>

Pour transformer un Raspberry Pi en passerelle USB-C / Bluetooth reliée à votre téléphone : `./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd`.
