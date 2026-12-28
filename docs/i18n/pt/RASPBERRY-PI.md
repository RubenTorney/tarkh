# Tarkh v2.4.3 no Raspberry Pi 5 (`8 GB` e `16 GB` Nativo + Gateway Pi 4 / 3 / Zero 2 W)

Execute o **Tarkh v2.0** no formato nativo `.tarkh` (`TARKH001`, `0%` de poda de experts, vocabulário completo exato e **`TARKH-MFlashKV-Edge v2` automático sem opt-in**) localmente em um **Raspberry Pi 5 (`8 GB` ou `16 GB`, 4× ARM Cortex-A76 `DOTPROD` @ `2.4 GHz`)** — com **Qwen4-35B-A3B (256E sem poda)** entregando **`7.96 t/s` JSON em contexto `128K` usando apenas `70.6 MiB` de RAM KV (`0` swap)** além de **`pp 21.6 t/s` e `10.58 t/s` em resumo ao vivo no Tarkh Desktop**, e **MiniCPM5-15B-A2.5B** alcançando **`17.84 tok/s`** sustentados (`9.32 t/s` estável no Desktop) — OU transforme qualquer Raspberry Pi antigo (até um Pi Zero 2 W de `512 MB`) em um **espaço de trabalho de IA LAN 24/7 e gateway OpenAI headless** (com **contexto remoto de `256K`** e **encerramento limpo do Desktop**) alimentado pelo seu smartphone Tarkh via **USB-C** ou **Bluetooth**.

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 — Benchmarks Multi-Contexto no Raspberry Pi 5 e Galaxy S24 Ultra" />
</p>

---

## Atualização Tarkh v2.4.3 e TarkhOS v0.2 (Raspberry Pi 5 `16 GB` / `8 GB`)

- **`Qwen4-35B-A3B` (`7.96 GiB`, `K4V4 + AdapBinKV + MFlashKV v3.2`)**: No [**TarkhOS v0.2**](https://github.com/RubenTorney/tarkhos): `0.5K` **`40.76 pp / 31.92 tg`** (`50.6 MiB` KV) · `32K` **`27.10 tg`** · `128K` **`22.61 tg`** · **`256K` `19.46 tg` CE / `10.53 tg` JSON (`+32.3%` vs v0.1, `Throt=0x0`)**. Stock RPi OS: `128K` **`28.82 / 21.24 t/s`**.
- **`MiniCPM5-15B-S` (`3.66 GiB`) e `Inkling-2-Mini-S` (`5.79 GiB`)**: No TarkhOS v0.2: **MiniCPM5** `0.5K` **`60.01 / 32.58`** (`K4V4`: `29.09`, `-28.1%` KV), `4.6K` **`47.31 / 9.92`** (`3/3`), `32K` **`12.94 t/s` (`+21.8%`)** · **Inkling-2** `0.5K` **`27.84 / 12.21`**, `16K` **`10.03 t/s`**.

---

## 1. Guia de Compatibilidade: Raspberry Pi 5 `8 GB` vs `16 GB`

O Tarkh v2.0 adapta-se automaticamente ao `MemAvailable` real da placa por meio do **Quanta Hot-Expert RAM Pool** e do **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + spill não vinculado de `4 KiB` + **Lazy Geometric KV**, `0-ULP` bit-exato) — **zero flags CLI necessárias**:

| Placa | Campeões `.tarkh` Tarkh v2.0 Recomendados | Comportamento de Memória | Destaques |
|---|---|---|---|
| **Raspberry Pi 5 (`8 GB`)** | **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) · **`Nanbeige4.3-3B-Tarkh-v2`** (`1.65 GiB`) | **100% residente em RAM** (`0` swap) para MiniCPM5 e Nanbeige; **Quanta Hot-Expert RAM Pool** + **`TARKH-MFlashKV-Edge v2`** automáticos (`-84%` a `-90.3%` RAM KV) permitem rodar `Inkling-2-Mini` (`6.63 GiB`) e `Qwen4-35B` (`8.79 GiB`) com segurança sem thrashing OOM | **`12.04–17.84 t/s`** (`MiniCPM5`) · **`9.32 t/s`** estável no Desktop · **`16/16`** Tool-Calling (`Nanbeige`) |
| **Raspberry Pi 5 (`16 GB`)** | **Todos os 4 Campeões Congelados**: **`Qwen4-35B-A3B`** (`8.79 GiB` + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision `mmproj`), **`Inkling-2-Mini`** (`6.63 GiB`), **`MiniCPM5-15B`** (`4.04 GiB`), **`Nanbeige4.3-3B`** (`1.65 GiB`) | **100% residente em RAM** (`0` swap, Quanta Pool desativado automaticamente) + **`TARKH-MFlashKV-Edge v2`** automático + cache de prefixo `.kvcache` em NVMe/SD (**restauração em `34.9 ms`**, `49.2×` mais rápido em TTFT) | **`Qwen4-35B`**: **`7.96 t/s` JSON @ `128K` (`kv 70.6 MiB`, `0` swap)** · `pp 21.6 t/s`, **`10.58 t/s`** resumo ao vivo · `pp 20.9` estável até `128K` · Prompt-Lookup **`19.93 t/s`** (`+87.5%`) |
| **Pi 4 / Pi 3 / Pi 2 / Zero 2 W** | **`tarkh-desktop v2.0`** headless + cliente `tarkh-bridge` conectado ao celular Tarkh via USB-C / Bluetooth | `< 6 MiB` RSS (binário Rust estático musl de `1.7 MiB`) · encerramento limpo do Desktop | Interface Web completa + contexto remoto `256K` + gateway OpenAI LAN (`:4173` / `:8081`) alimentado pelo celular |

---

## 2. Benchmarks Verificados no Raspberry Pi 5 (`Tarkh v2.0`, `Cortex-A76 2.4 GHz`, `4T DOTPROD`)

### A. Streaming Real no Tarkh Desktop e `MFlashKV-Edge v2` (`128K`)

| Modelo (`.tarkh` `0%` podado) | Taxa Real ao Vivo e `MFlashKV-Edge v2` | Observações |
|---|---|---|
| **`Qwen4-35B-A3B-Tarkh-v2`** (`8.79 GiB*`) | **`128K` `MFlashKV-Edge v2`: `7.96 t/s` JSON (`kv 70.6 MiB`, `0` swap)** · Desktop ao vivo **`pp 21.6 t/s`** / **`10.58 t/s`** resumo | 256E 0% podado · paridade `0-ULP` · Vault-7 `95.6×` menos `pread` · Lazy Vision `0 ms`/`0 MiB` no boot |
| **`Qwen4-35B-A3B-Tarkh-v2`** (`K=6 + EMNLP 2026 Eq. 4`) | **`24.00 t/s`** Q1 `pp` (`+48%`) · **`25.53 t/s`** KV-Sum `pp` · **`7.19 t/s`** decode puro `B=1` | Validado **`GSM8K-50 = 94.0%`** e **`26/26 (100% TC16 + Math10)`** vs `25/26` ingênuo |
| **`MiniCPM5-15B-A2.5B-Tarkh-v2`** (`4.04 GiB`) | **`9.32 t/s` estável** | Streaming fluido no Tarkh Desktop (cabe tanto no Pi 5 de **8 GB** quanto no de **16 GB**!) |

### B. Suíte do Protocolo de Benchmark Transparente v2.0 (`temp=0.0`, Vocabulário Completo Exato, Agulha `3/3`)

| Campeão (`.tarkh`, `0%` podado) | Plain `B=1` Decode / Prefill | Especulativo Sem Perdas Pico / Sustentado | Escala Multi-Contexto (Agulha `3/3`) | Relatório |
|---|---:|---:|---|---|
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB`) | **`12.04 t/s`** · **`pp 45.6`** | **`17.84 t/s`** sustentado (`EAGLE-3 Tree-5`, `0 majflt`) | **`4K` tok** @ **`17.84 t/s`** (`pp 31.9`, `3/3` PASS) | — |
| **`Qwen4-35B-A3B`** (`8.79 GiB*`) | **`6.48 t/s`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93 t/s`** Código / **`9.17 t/s`** JSON (`DF2` / `E3`) | **`128K` tok** @ **`7.96 t/s` JSON** (`kv 70.6 MiB`, `0` swap; `4.87 t/s` pré-MFlashKV; **`pp 20.9` 100% estável**) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **`Inkling-2-Mini`** (`6.63 GiB`) | **`5.18 t/s`** · `pp 20.4` | **`5.76 t/s`** (`acc 72%`, `0 majflt`) | `216` tok @ `5.76 t/s` (`3/3` PASS) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB`) | **`4.61 t/s`** · `pp 19.3` | **`6.21 t/s`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` PASS) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

- **Prompt-Lookup Sem Perdas (Edição e Refatoração de Código)**: **`10.63 → 19.93 tok/s` (`+87.5%`, `100%` bit-exato)** no Raspberry Pi 5!
- **Restauração de Prefixo `.kvcache` Persistente (`TKVC0001`)**: Restaura contexto multi-turno de NVMe/SD em **`34.9 ms`** (**`49.2×` mais rápido em TTFT**), com interoperabilidade `0-ULP` verificada com o `TARKH-MFlashKV-Edge v2`.
- **Visão Sob Demanda Nativa do Qwen4 (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB`, ViT 27L)**: **`0 ms` / `0 MiB` no boot e em repouso** até o envio da primeira imagem (`2.93 s` para codificar `256×256` no Pi 5).

---

## 3. Opção A — Inferência Local Nativa no Raspberry Pi 5 (`8 GB` e `16 GB`)

### Passo 1 — Compile o `quanta_core` Nativamente (`Cortex-A76 DOTPROD`)
```bash
g++ -std=c++20 -O3 -mcpu=cortex-a76 -fno-math-errno -fno-trapping-math \
  -pthread -Iquanta_core quanta_core/main.cpp -o /usr/local/bin/quanta_core -lm
```

*(Dica: defina o governor da CPU como `performance` com `echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor` e utilize o Raspberry Pi Active Cooler oficial.)*

### Passo 2 — Baixe os Campeões `.tarkh` Tarkh v2.0 no Hugging Face
- **Qwen4-35B-A3B** (`8.79 GiB` + `5.07 GiB` `qwen4_ple.tarkh` + `144 MiB` `DFLASH-2` + opcional `586 MiB` `mmproj`): [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2)
- **MiniCPM5-15B-A2.5B** (`4.04 GiB` + `29 MiB` `EAGLE-3`, ideal para Pi 5 **8 GB e 16 GB**): [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2)
- **Inkling-2-Mini** (`6.63 GiB` + `210 MiB` `DFLASH-2`): [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2)
- **Nanbeige4.3-3B** (`1.65 GiB` + `264 MiB` `DFLASH-2`, `16/16` Tool-Calling): [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2)

### Passo 3 — Inicie `quanta_core --serve` + `tarkh-desktop v2.0`
*(O `TARKH-MFlashKV-Edge v2` e o Quanta Hot-Expert RAM Pool são ativados **100% automaticamente** — nenhuma flag de spill KV é necessária! O **Tarkh CLI** interativo está **A Anunciar (TBA)** para uma versão futura — na v2.0 use `quanta_core --serve` com `tarkh-desktop` ou qualquer cliente OpenAI.)*
```bash
# Exemplo 1: MiniCPM5-15B-A2.5B (cabe 100% em RAM no Pi 5 8 GB e 16 GB)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh \
  --eagle3 minicpm5-15b-eagle3-tarkh-v2.pack \
  --spec-tree --tree-max-nodes 5 --spec-k 4 \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Exemplo 2: Qwen4-35B-A3B (Pi 5 16 GB full-RAM, ou Pi 5 8 GB via Quanta Pool + MFlashKV-Edge v2 automáticos)
quanta_core --serve --host 127.0.0.1 --port 8080 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --kv-cache-dir ~/.cache/tarkh-kv -t 4 -c 131072

# Iniciar Tarkh Desktop v2.0 (UI Rust pura 1.7 MiB + Pacotes 1 Clique + Busca Web V2 + Gateway OpenAI LAN):
tarkh-desktop --host 0.0.0.0 --port 4173 --gateway-port 8081 \
  --mode quanta --backend http://127.0.0.1:8080 --no-open
```

<p align="center">
  <img src="../../assets/screenshots/i18n/desktop-pt-live.png" width="90%" alt="Tarkh Desktop v2.0 em execução no Raspberry Pi 5 (Português)" />
</p>

- **Interface Web**: `http://raspberrypi.local:4173/` (protegida por `--server-token` gerado automaticamente em binds de LAN)
- **Gateway OpenAI**: `http://raspberrypi.local:8081/v1` — compatível com **OpenCode, Claude Code, Cline / Roo, Home Assistant** e qualquer SDK OpenAI.

---

## 4. Opção B — Cliente Headless e Gateway LAN em 1 Comando (Pi 2 / 3 / 4 / 5 / Zero 2 W)

Transforme qualquer Raspberry Pi em um **gateway de IA LAN 24/7 e workspace `tarkh-desktop`** alimentado pelo seu smartphone Tarkh via **USB-C** (recomendado) ou **Bluetooth Classic SPP**:

```bash
# USB-C plug-and-play (reconecta automaticamente ao plugar o celular; sem Bluetooth)
./bin/install-raspberry-pi.sh --mode usb --host 0.0.0.0 --port 8080 --enable-systemd

# Ou Bluetooth Classic SPP (quando o BlueZ estiver ativo)
./bin/install-raspberry-pi.sh --mode bt --host 0.0.0.0 --port 8080 --enable-systemd

# Verificar instalação
tarkh-bridge --self-test
tarkh-desktop --self-test
```

### Compilação Cruzada de Binários Estáticos para Raspberry Pi em Qualquer PC Linux
```bash
./bin/build-desktop-release.sh dist/desktop-v2.0
```
Requer apenas `rustup` (`rustc` + `rust-lld` integrado) — gera binários musl estáticos em Rust puro (`~1.7 MiB`, zero crates) para `x86_64`, `aarch64` (Pi 5/4/3 64-bit) e `armv7` (Pi 2/3/Zero 2 W 32-bit).

---

## 5. Compartilhe Seu Benchmark do Raspberry Pi

Ajude a calibrar os perfis automáticos do Tarkh v2.0 em diferentes coolers, NVMe HATs e placas de 8 GB / 16 GB:
```bash
quanta_core --model MiniCPM5-15B-A2.5B-Tarkh-v2.tarkh --bench-report
```
Envie o JSON anonimizado exibido no terminal em [Relatório de Benchmark de Hardware](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml).
