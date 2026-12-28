<p align="center">
  <img src="../../screenshots/app-icon.png" width="84" alt="Ícone Monocromático Tarkh" />
</p>

<h1 align="center">Tarkh v2.4.3: Motor de IA Local Nativo, Mobile, Desktop &amp; Raspberry Pi 5</h1>

<p align="center">
  <a href="../../../README.md">English</a> ·
  <a href="../fr/README.md">Français</a> ·
  <a href="../zh-CN/README.md">简体中文</a> ·
  <a href="../zh-TW/README.md">繁體中文</a> ·
  <a href="../ja/README.md">日本語</a> ·
  <a href="../ko/README.md">한국어</a> ·
  <a href="../es/README.md">Español</a> ·
  <strong>Português</strong> ·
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
  <a href="https://github.com/RubenTorney/tarkh/releases/latest"><img src="https://img.shields.io/badge/Tarkh%20v2.4.3-Android%20ARM64%20APK-111111?style=for-the-badge&logo=android&logoColor=white" alt="Baixar Tarkh v2.0 Android APK"/></a>
  <a href="../../IOS-EXPERIMENTAL.md"><img src="https://img.shields.io/badge/iPhone%20%2F%20iOS-XCFramework%20Beta-333333?style=for-the-badge&logo=apple&logoColor=white" alt="Tarkh iOS Beta"/></a>
  <a href="../../DESKTOP-GUIDE.md"><img src="https://img.shields.io/badge/Tarkh%20Desktop-Rust%201.7%20MiB-111111?style=for-the-badge&logo=rust&logoColor=white" alt="Tarkh Desktop Rust"/></a>
  <a href="../../ROADMAP.md"><img src="https://img.shields.io/badge/Tarkh%20CLI-A%20Anunciar%20(TBA)-71717A?style=for-the-badge" alt="Tarkh CLI — A Anunciar (TBA)"/></a>
  <a href="../../../benchmarks/PROTOCOL.md"><img src="https://img.shields.io/badge/Benchmarks-Protocolo%20Transparente%20v2.0-2D6A4F?style=for-the-badge" alt="Protocolo de Benchmark Transparente v2.0"/></a>
  <a href="https://huggingface.co/RTorney"><img src="https://img.shields.io/badge/Hugging%20Face-104K%2B%20Downloads-111111?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face 104K+ Downloads"/></a>
</p>

<p align="center">
  <a href="https://buymeacoffee.com/rubentorneo" target="_blank"><img src="https://img.shields.io/badge/Buy%20Me%20a%20Coffee-Support%20Tarkh-FFDD00?style=for-the-badge&logo=buymeacoffee&logoColor=111111" alt="Buy Me a Coffee" /></a>
</p>

> ***"Leve inteligência local de nível fronteira para o celular no seu bolso e para a mesa à sua frente — sem GPU dedicada, sem nuvem, sem DGX B200."***

O **Tarkh v2.0** é um motor de inferência de IA local C++20 open-source e sem dependências externas (`quanta_core`) com ecossistema multidispositivo construído em torno do formato autônomo pré-empacotado para hardware **`.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)** — executando modelos **35B MoE, 26.1B com raciocínio em loop, 15B MoE e 4.17B densos com 0% de poda de experts** de forma nativa e 100% offline no **Android**, **iPhone (iOS Beta)**, **Raspberry Pi 5 (8 GB e 16 GB)** e **Tarkh Desktop (Linux / macOS / Windows / Pi 5)**. *(O **Tarkh CLI** interativo está **A Anunciar (TBA)** para uma versão futura.)*

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_ecosystem_architecture.svg" width="100%" alt="Tarkh v2.0 — Ecossistema Unificado de IA Local (Tarkh CLI — A Anunciar)" /><br/>
  <sub><i>Nota: A interface de terminal interativa <b>Tarkh CLI</b> exibida na visão geral do ecossistema está <b>A Anunciar (TBA)</b> — adiada do lançamento v2.0 para uma atualização futura.</i></sub>
</p>

---

## Novidades no Tarkh v2.4.3 (`K4V4 + Adaptive BinKV-Q4`, `MFlashKV v3.2`, TarkhOS v0.2 e Correções Markdown)

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` automáticos**: Reduzem a RAM KV em **`-28.1%` a `-28.3%`** (`50.6 MiB` Qwen4, `71.8 MiB` MiniCPM5) com **`3/3` agulhas exatas e paridade SHA-256 100% bit-exata** no Galaxy S24 Ultra e Raspberry Pi 5.
- **Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`)**: **`Qwen4-35B`** até **`256K` a `pp 56.64 / tg 21.39 t/s`** (`31.32 t/s` em `32K`, `25.12 t/s` em `128K`) · **`MiniCPM5-15B`** **`190.44 / 77.88 t/s`** (`86.49` CoPrune-12, `34.36` em `32K`) · **`Inkling-2-Mini`** **`+11.5%` prefill** (3-pass exato padrão).
- **Raspberry Pi 5 (`16 GB`, Stock OS e [TarkhOS v0.2](https://github.com/RubenTorney/tarkhos))**: **`Qwen4-35B`** **`31.92 t/s`** (`0.5K`) -> **`19.46 t/s` CE / `10.53 t/s` JSON em `256K` (`+32.3%` vs v0.1, `Throt=0x0`)** · **`MiniCPM5-15B`** **`30.17-32.58 t/s`** (`12.94 t/s` em `32K`) · **`Inkling-2-Mini`** **`27.84 pp / 12.21 tg`**.
- **Correções Markdown e 16 idiomas**: Listas numeradas (`1, 2, 3, 4`), blocos de código `LTR` em árabe `RTL` e capturas atualizadas nos 16 idiomas.

---

## Novidades do Tarkh v2.0

- **Formato Nativo Autônomo `.tarkh` (`TARKH001`, `TVQ + PV-Tuning`)**: Pacotes de arquivo único que embutem pesos quantizados vetorialmente pré-empacotados para hardware (`TVQ2 / TVQ2.5 / TVQ3 / TVQ4`), embeddings `INT8`, normas e roteadores exatos `BF16/FP32`, tokenizador e configuração do modelo. Kernels nativos `NEON / SDOT / i8mm` (ARM64), **Prefill Híbrido Vulkan 1.1 DP4A na Adreno 750** (troca automática CPU/GPU sensível à RAM) e `AVX2` (x86-64) verificados com paridade `0-ULP`. Todos os quatro campeões contam com **0% de poda de experts** e **logits exatos em 100% do vocabulário completo**. Veja [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).
- **`TARKH-MFlashKV-Edge v2` Automático (`Block-16 BinKV-Q4` + Spill Nativo Não Vinculado de `4 KiB` em `f2fs` / `APFS`) — Zero Opt-In até `256K`**: Ativado **100% automaticamente** nos 4 campeões e em Android, iOS, Raspberry Pi 5 e Tarkh Desktop — comprovadamente **`0-ULP` (`0.000000e+00`) bit-exato** em `MFlashKV` limpo, interoperabilidade de salvar/restaurar `.kvcache`, truncamento/restauração parcial e `128K`, com o teste **Vault-7 Needle-in-a-Haystack de `6,146` tokens** (`67%` despejados em disco) recuperando exatamente `AMBER-FALCON-9421` com **`95.6×` menos amplificação de leitura** (`1,559.23 → 16.30 MiB`). Reduz a RAM KV em `128K–256K` de **`-84.1%` a `-90.3%`** — desbloqueando o **primeiro MoE 35B a `256K` em um celular de 12 GB** (`Qwen4-35B`: `pp 49.9 / tg 11.2 t/s`, `260.9 MiB` vs `2,260 MiB`, **`-2.0 GiB` de RAM**), `Qwen4-35B` em `128K` a **`pp 59.9 / tg 17.0 t/s`** (`170.5 MiB`) e **`7.96 t/s` JSON** (`70.6 MiB`, `0` swap) no **Raspberry Pi 5 16 GB**, e `Nanbeige4.3-3B` em `128K` com **`-8.84 GiB` de RAM** (`978.1 vs 10,032 MiB`)! Combinado com **Lazy Geometric KV**, `.kvcache` persistente (`159 ms` no S24 Ultra, `34.9 ms` no Pi 5) e **Auto-Compactação (`80%` + `/compact`)**.
- **Quanta Hot-Expert RAM Pool Automático e Boost de Runtime Qwen4 v2.0 (Zero Opt-In, Zero Perda de Qualidade)**: Em dispositivos com memória restrita (`8–12 GB` Android/iPhone, `8 GB` Raspberry Pi 5), o `quanta_core` fixa automaticamente os experts MoE quentes em RAM anônima (`RssAnon`) enquanto faz streaming dos experts frios via bypass `::pread()` sem poluição de cache (`POSIX_FADV_DONTNEED` no Linux/Android; `F_NOCACHE` + piso estrito de segurança Jetsam via `os_proc_available_memory()` no iOS). Combinado com nosso **`ThreadPool` work-stealing 20/80**, **cache de RAM PLE nativo `.tarkh` com `::pread()` paralelo `QD=6`** e **escalonamento de roteador `token_alpha` EMNLP 2026 *"Watch Your Norms"* (Eq. 4)** (`GSM8K-50 = 94.0%`, `26/26` `100%` `TC16 + Math10` em `K=6`). Em dispositivos com `>=16 GB`, os modelos permanecem 100% residentes em RAM com zero sobrecarga. **Nenhuma flag CLI necessária.**
- **Pacotes Prontos da Galeria em 1 Clique + Visão Sob Demanda (`0 ms` / `0 MiB` no Boot)**: Instale pacotes completos prontos para rodar com um único toque no **Tarkh Mobile** ou **Tarkh Desktop / Ponte Remota USB-C** — o **Pacote 1 Clique do `Qwen4-35B-A3B`** inclui Base (`8.79 GiB`) + PLE `pread` (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Visão Sob Demanda `mmproj` (`0.57 GiB`, ViT de 27 camadas)** com **`0 ms` de impacto no boot e `0 MiB` de RAM em repouso** até você anexar a primeira imagem! Todos os 4 pacotes incluem seus drafters sem perdas alinhados (`DFLASH-2` / `EAGLE-3`) mais **Prompt-Lookup sem perdas** automático (`+38.0%` S24 Ultra, `+87.5%` Pi 5, `100%` bit-exato).
- **Busca Web e Deep Research Harness V2 (Zero Chave de API, Protegido contra SSRF)**: Busca federada multiproveedor (`8` fontes Rápida / `12–16` fontes Deep Research) com **limpeza de consultas preservando entidades**, **filtragem temática estrita para fontes dev/pesquisa** (GitHub, Hacker News e arXiv consultados somente quando relevantes), **reclassificação de trechos completos via Readability focada na consulta** e **notificações nativas de conclusão de Deep Research** no Android e no Tarkh Desktop.
- **Tarkh Desktop (`1.7 MiB` Rust Puro) e Novo App Mobile (16 Idiomas)**: Cliente desktop em Rust puro sem crates externas para **Linux, macOS, Windows e Raspberry Pi 5 (8 GB e 16 GB)** com **Pareamento USB-C em 1 Toque**, **encerramento limpo do Desktop** (zero processos órfãos), **suporte a contexto remoto de `256K`**, cockpit de diagnóstico ao vivo, downloader Android resumível em **`ForegroundService`**, Beta nativo iOS `QuantaCore.xcframework`, perfis limpos **`Eco / Equilibrado / Max`** e **Benchmarks de Hardware Comunitários opt-in (`hardware-bench.yml`)**. *(**Tarkh CLI** interativo — **A Anunciar (TBA)**.)*

---

## Galeria de Capturas ao Vivo (v2.4.3)

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-pt-live.png" width="100%" alt="Tarkh v2.0 Android ao vivo (Português)" /><br/>
      <sub><b>Mobile ao Vivo (Português)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-fr-live.png" width="100%" alt="Tarkh v2.0 Android ao vivo (Français)" /><br/>
      <sub><b>Mobile ao Vivo (Français)</b></sub>
    </td>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-zh-cn-live.png" width="100%" alt="Tarkh v2.0 Android ao vivo (简体中文)" /><br/>
      <sub><b>Mobile ao Vivo (简体中文)</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center" colspan="3">
      <img src="../../assets/screenshots/i18n/desktop-pt-live.png" width="92%" alt="Tarkh Desktop v2.4.3 ao vivo em Português com cockpit de diagnóstico" /><br/>
      <sub><b>Tarkh Desktop v2.4.3 (Rust Puro · 1.7 MiB · Linux / macOS / Windows / Pi 5)</b> · <i>Tarkh CLI: A Anunciar (TBA)</i></sub>
    </td>
  </tr>
</table>

---

## 1. Quatro Modelos Campeões Congelados do Tarkh v2.0

Todos os quatro campeões utilizam **0% de poda de experts**, **100% de logits exatos em vocabulário completo** (sem truncamento com perdas) e pesos unificados **`TARKH001` (`TVQ + PV-Tuning`)**:

| Modelo Campeão | Arquitetura | Pacote Pronto em 1 Clique | bpw Efetivo | Drafter Associado | Fidelidade 6-Domínios vs BF16 | **Tool-Calling ao Vivo (16 Tarefas)** | Hugging Face v2 |
|---|---|---|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B`** | 35.0B MoE (`256E`, 0% podado) | **`8.79 GiB`** `.tarkh` + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` + **`0.57 GiB` Lazy Vision `mmproj`** | `2.15` | `DFLASH-2` 5L ML-24K (`0.14 GiB`) | `KL 0.2769` · `Top-1 82.3%` · `ΔPPL +3.71%` | **`15/16 (93.8%)`** *(iguala `UD-IQ2_XXS` 21.79 GiB)* | [`RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Qwen4-35B-A3B-Tarkh-Mobile-v2) |
| **`Inkling-2-Mini`** | 26.1B 3-Loop 48L (`K=8` exato) | **`6.63 GiB`** `.tarkh` + `0.21 GiB` `DFLASH-2` | `2.18` | `DFLASH-2` 5L 16K (`0.21 GiB`) | `KL 0.1353` · `Top-1 88.1%` · `0% JSON flip` | **`14/16 (87.5%)`** *(vs `UD-IQ2_XXS` 7.90 GiB: 12/16)* | [`RTorney/Inkling-2-Mini-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Inkling-2-Mini-Tarkh-Mobile-v2) |
| **`MiniCPM5-15B-A2.5B`** | 15.0B MoE (`160E`, top-16, 0% podado) | **`4.04 GiB`** `.tarkh` + `0.03 GiB` `EAGLE-3` | `2.31` | `EAGLE-3` Tree-5 (`0.03 GiB`) | `KL 0.2300` · `Top-1 83.7%` · `ΔPPL +7.35%` | **`12/16 (75.0%)`** *(iguala `IQ2_M` 5.41 GiB; `92.3%` JSON, `100%` abst.)* | [`RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/MiniCPM5-15B-A2.5B-Tarkh-Mobile-v2) |
| **`Nanbeige4.3-3B`** | 4.17B 2-Loop 44L Denso | **`1.65 GiB`** `.tarkh` + `0.26 GiB` `DFLASH-2` | `3.40` | `DFLASH-2` 3L 16K (`0.26 GiB`) | `ΔPPL +0.79%` · `KL 0.4373` | **`16/16 (100.0%)`** *(vs `BF16` & `Q4_K_M`: 15/16)* | [`RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2`](https://huggingface.co/RTorney/Nanbeige4.3-3B-Tarkh-Mobile-v2) |

> **Por que o Tarkh v2.0 entrega o build completo `TVQ` de `8.79 GiB` do `Qwen4-35B-A3B` (sem variante `S` de 1 bit com perdas):** Em nossa auditoria de qualidade, um experimento `Qwen4-S` (`7.52 GiB`) com experts frios em 1 bit derrubou o `GSM8K` de `73.0%` para `10.0%` e foi colocado em quarentena fora da v2.0. Em vez de comprometer a qualidade, o Tarkh v2.0 entrega a versão íntegra **`8.79 GiB` `TVQ2 + PV-Tuning`** do Qwen4 combinada ao nosso **Quanta Hot-Expert RAM Pool** automático (`0%` de perda de qualidade) para celulares de 12 GB e Pi 5 de 8–16 GB, recomendando **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** para celulares de 8 GB. Uma variante compacta `S` com gate de qualidade (`>=1.5 bpw` `TVQ1.5`, protegendo experts de código e matemática) está prevista para a v2.1; veja [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md).

### Anatomia Exata da Quantização de Precisão Mista por Papel

Como cada papel de tensor tem sensibilidade diferente, o Tarkh v2.0 aloca precisão explicitamente por função — divulgada na íntegra diretamente do cabeçalho `TARKH001` de cada arquivo:

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_quantization_anatomy.svg" width="100%" alt="Tarkh v2.0 — Anatomia Exata da Quantização Mista por Papel" />
</p>

---

## 2. Qualidade Multi-Benchmark, Fronteira de Pareto e Tool-Calling vs Alvos de Referência

> **Filosofia de avaliação:** Nosso objetivo **não** é "derrotar" Unsloth, Bartowski ou llama.cpp. Usamos checkpoints em precisão completa **BF16 / Q8_0** e GGUFs comunitários consagrados (**Unsloth Dynamic `UD-Q4_K_M` / `UD-IQ2_XXS`**, **Bartowski `IQ2_M`**, oficiais **`Q4_K_M` / `Q3_K_M`**) como **alvos confiáveis de referência de qualidade** no exato mesmo pacote determinístico fixo (`seed=42`, `sha256=e5a5ec12...`) — oferecendo uma métrica honesta e verificável de quanta fidelidade o Tarkh v2.0 preserva dentro da RAM de smartphones e Raspberry Pi. Relatório completo e tabelas `± SE`: **[docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md)** · Harness aberto de reprodução: **[benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md)**.

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_pareto_quality_vs_size.svg" width="100%" alt="Tarkh v2.0 — Fronteira de Pareto Móvel: Qualidade em 4 Benchmarks vs Memória Ativa" />
</p>

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_quality_paper_benchmarks.svg" width="100%" alt="Tarkh v2.0 — Qualidade Multi-Benchmark vs BF16 e GGUFs da Comunidade" />
</p>

### Resumo Geral de Qualidade (`Pacote Fixo seed=42`, `temp=0.0`, Vocabulário Completo Exato)

As tarefas generativas (`GSM8K`, `HumanEval`, `Tool-Calling 16 Tarefas`) do Tarkh v2.0 foram executadas diretamente no runtime real C++20 **`quanta_core`** lendo os arquivos `.tarkh` congelados:

| Família | Variante | Tamanho Ativo | MMLU (`1,140`) | Média 4-Bench | GSM8K (`200`) | HumanEval (`164`) | WT2 `60×512` PPL | **Tool-Call (16)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | BF16 / `Q8_0` *(teto)* | `55.87 GiB` | `81.49%` | `74.18%` | `91.00%` | `84.76%` | `7.175` | — |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(ref)* | `32.77 GiB` | `81.75%` | `74.75%` | `89.50%` | `86.59%` | `7.166` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(ref comp.)* | `21.79 GiB` | `81.49%` | `73.68%` | `89.50%` | `81.71%` | `6.744`† | `15/16 (93.8%)` |
| **Qwen4-35B-A3B** | **`Tarkh v2.0` (`.tarkh`)** | **`8.79 GiB*`** | **`76.32%`** | **`71.72%`** *(96.7% BF16)* | **`73.00%`** | **`50.61%`** | **`8.111`** | **`15/16 (93.8%)`** |
| **Inkling-2-Mini** | BF16 / `UD-Q8_K_XL` *(teto)* | `21.30 GiB` | `80.26%` | `74.96%` | `90.50%` | `63.41%` | `7.212` | — |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(ref)* | `15.47 GiB` | `80.53%` | `75.04%` | `90.00%` | `67.07%` | `7.224` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(ref comp.)* | `7.90 GiB` | `78.77%` | `73.03%` | `90.00%` | `57.93%` | `7.742` | `12/16 (75.0%)` |
| **Inkling-2-Mini** | **`Tarkh v2.0` (`.tarkh`)** | **`6.63 GiB`** | **`73.60%`** | **`69.54%`** *(92.8% BF16)* | **`76.50%`** | **`57.93%`** | **`9.033`** | **`14/16 (87.5%)`** |
| **MiniCPM5-15B** | Oficial `BF16` *(teto)* | `27.97 GiB` | `77.46%` | `68.80%` | `83.00%` | `76.83%` | `9.664` | — |
| MiniCPM5-15B | Oficial `Q4_K_M` *(ref)* | `8.49 GiB` | `78.33%` | `69.02%` | `81.50%` | `75.00%` | `9.668` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(ref comp.)* | `5.41 GiB` | `75.09%` | `65.90%` | `73.50%` | `71.95%` | `10.859` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **`Tarkh v2.0` (`.tarkh`)** | **`4.04 GiB`** | **`69.21%`** | **`63.66%`** *(92.5% BF16)* | **`68.00%`** | **`53.05%`** | **`12.871`** | **`12/16 (75.0%)`** |
| **Nanbeige4.3-3B** | Oficial `BF16` *(teto)* | `7.77 GiB` | `59.74%` | `56.82%` | `67.00%` | `15.85%` | `34.987`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Oficial `Q4_K_M` *(ref)* | `2.60 GiB` | `58.16%` | `56.39%` | `62.50%` | `14.02%` | `30.806`‡ | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Comunidade `Q3_K_M` *(ref comp.)* | `2.02 GiB` | `52.02%` | `52.35%` | `51.00%` | `15.85%` | `33.649`‡ | `14/16 (87.5%)` |
| **Nanbeige4.3-3B** | **`Tarkh v2.0` (`.tarkh`)** | **`1.65 GiB`** | **`42.72%`** | **`48.89%`** *(86.0% BF16)* | **`35.00%`** | **`15.24%`** | **`37.931`**‡ | **`16/16 (100.0%)`** |

> *Resultados completos de `ARC-Challenge (1,172)`, `HellaSwag (1,000)`, `WinoGrande (1,267)`, limites `± SE`, concordância de escolha e notas metodológicas (`†` refinamento imatrix WikiText-2, `‡` alinhamento BOS por bloco) estão publicados em [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) e [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md).*

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_quality_toolcalling_vs_gguf.svg" width="100%" alt="Tarkh v2.0 — Tool-Calling Multilíngue ao Vivo e Tamanho vs Referências" />
</p>

### Fidelidade Distribucional (`Divergência KL` vs Alvos `BF16` / `Q8_0`)

Para medir a fidelidade da compressão de pesos com transparência total e sem seleção enviesada, reportamos a **Divergência KL** (`KL(P_ref || P_quant)`) e **Concordância Top-1** em texto reservado ao lado de referências GGUF estabelecidas (`llama-perplexity --kl-divergence` no teste `wikitext-2-raw-v1`):

| Família | Variante | Tamanho | Base Ref. | Divergência KL (`↓` menor é mais fiel) | Acerto Top-1 | Tool-Calling (16) |
|---|---|---:|---|---:|---:|---:|
| **Qwen4-35B-A3B** | **Tarkh v2.0 (`.tarkh`)** | **`8.79 GiB*`** | `BF16` *(6-dom)* | **`0.2769`** *(ΔPPL `+3.71%`)* | **`82.3%`** | **`15/16 (93.8%)`** |
| Qwen4-35B-A3B | Unsloth `UD-Q4_K_M` *(alvo ref)* | `32.77 GiB` | `Q8_0` *(WT2)* | `0.0476 ± 0.0032` | `91.6%` | `16/16 (100.0%)` |
| Qwen4-35B-A3B | Unsloth `UD-IQ2_XXS` *(ref comp.)* | `21.79 GiB` | `Q8_0` *(WT2)* | `0.2342 ± 0.0089` | `80.4%` | `15/16 (93.8%)` |
| **Inkling-2-Mini** | **Tarkh v2.0 (`.tarkh`)** | **`6.63 GiB`** | `BF16` *(6-dom)* | **`0.1353`** *(0% JSON HC-flip)* | **`88.1%`** | **`14/16 (87.5%)`** |
| Inkling-2-Mini | Unsloth `UD-Q4_K_M` *(alvo ref)* | `15.47 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0028 ± 0.0003` | `97.8%` | `15/16 (93.8%)` |
| Inkling-2-Mini | Unsloth `UD-IQ2_XXS` *(ref comp.)* | `7.90 GiB` | `UD-Q8_K_XL` *(WT2)* | `0.0921 ± 0.0030` | `87.1%` | `12/16 (75.0%)` |
| **MiniCPM5-15B** | **Tarkh v2.0 (`.tarkh`)** | **`4.04 GiB`** | `BF16` *(6-dom)* | **`0.2300`** *(ΔPPL `+7.35%`, Top-5 `97.6%`)* | **`83.7%`** | **`12/16 (75.0%)`** |
| MiniCPM5-15B | Oficial `Q4_K_M` *(alvo ref)* | `8.49 GiB` | `Q8_0` *(WT2)* | `0.0368 ± 0.0009` | `91.2%` | `14/16 (87.5%)` |
| MiniCPM5-15B | Bartowski `IQ2_M` *(ref comp.)* | `5.41 GiB` | `Q8_0` *(WT2)* | `0.1799 ± 0.0052` | `81.8%` | `12/16 (75.0%)` |
| **Nanbeige4.3-3B** | **Tarkh v2.0 (`.tarkh`)** | **`1.65 GiB`** | `BF16` *(6-dom)* | **`0.4373`** *(ΔPPL `+0.79%`)* | **`76.1%`** | **`16/16 (100.0%)`** |
| Nanbeige4.3-3B | Oficial `Q4_K_M` *(alvo ref)* | `2.60 GiB` | `BF16` *(WT2)* | `0.0749 ± 0.0060` | `89.0%` | `15/16 (93.8%)` |
| Nanbeige4.3-3B | Comunidade `Q3_K_M` *(ref comp.)* | `2.02 GiB` | `BF16` *(WT2)* | `0.3596 ± 0.0127` | `73.2%` | `14/16 (87.5%)` |

> *Nota: KL `6-dom` é medida contra `BF16` completo em 6 domínios reservados (prosa, código, matemática, JSON, ferramentas, multilíngue) com simulação de ativação `INT8` em tempo de execução (`a8=True`). KL `WT2` é medida no teste `wikitext-2-raw-v1` (blocos de `512` tokens, segunda metade pontuada, igual ao `llama-perplexity --kl-divergence`). `*` Pesos residentes do Qwen4-35B são `8.79 GiB` + tabela PLE `::pread()` de `5.07 GiB` sem readahead.*

---

## 3. Benchmarks de Hardware Reprodutíveis (`Protocolo Transparente v2.0` e Sessões Reais)

Cada benchmark abaixo separa rigorosamente prefill (`pp`) de decode (`tg`), nunca contabiliza tokens rejeitados do drafter, divulga SHA256 exato do binário/modelo, RAM/swap, leituras térmicas, Plain `B=1` vs Especulativo Sem Perdas e **escalonamento multi-contexto não repetitivo com validação factual Needle-in-a-Haystack de 3 campos**.

<p align="center">
  <img src="../../../reports/v2/i18n/pt/tarkh_v2_s24_pi5_speed_multicontext.svg" width="100%" alt="Tarkh v2.0 — Benchmarks Multi-Contexto no Galaxy S24 Ultra e Raspberry Pi 5" />
</p>

### A. Escalonamento Consolidado dos 4 Modelos no Galaxy S24 Ultra (`12 GB`) — `TARKH-MFlashKV-Edge v2` (Zero Opt-In Auto)

Medido em um **Galaxy S24 Ultra com refrigeração ativa (`12 GB`, 2× coolers ativos, gate frio de 4 sensores `batt 27.0–31.4 °C`)** com **zero flags opt-in**: `TARKH-MFlashKV-Edge v2` automático (`Block-16 BinKV-Q4` + spill nativo não vinculado de `4 KiB` em `f2fs`/`APFS`), **paridade bit-exata `0-ULP` (`0.000000e+00`)** provada nos 4 modelos `.tarkh`, e **Vault-7 Needle-in-a-Haystack de `6,146` tokens (`67%` em disco)** recuperando exatamente `AMBER-FALCON-9421` com **`95.6×` menos amplificação de leitura** (`1,559.23 → 16.30 MiB`):

| Campeão (`0%` podado, Pacote 1 Clique) | `0.5K` (`pp \| tg`) | `16K` (`pp \| tg`) | `64K` (`pp \| tg`) | `128K` (`pp \| tg` · RAM KV) | `256K` (`pp \| tg` · RAM KV) |
|---|---|---|---|---|---|
| **`Qwen4-35B-A3B`** (`8.79 GiB` + PLE + `DFLASH-2` + Lazy Vision, Adreno 750 Vulkan + `K=6+Eq.4`) | **`69.8 \| 22.0 t/s`** (`kv 6.1 MiB`, `0` spill) · `4K`: **`67.1 \| 20.1`** (`41.1 MiB`) | **`66.6 \| 19.5 t/s`** (`kv 91.8 MiB`, `-35%`) · `32K`: **`65.4 \| 19.6`** (`103.0 MiB`, `-64%`) | **`60.6 \| 17.4 t/s`** (`kv 125.5 MiB`, `-78%`, `2.0×`) | **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%` / `-960 MiB`**) | **`49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`** — 1º MoE 35B a 256K em celular de 12 GB!) |
| **`MiniCPM5-15B-A2.5B`** (`4.04 GiB` + `EAGLE-3` Tree-5) | **`136.8 (pico) / 79.0 \| 41.5 (39.9) t/s`** (`kv 13.2 MiB`, `0` spill) | **`87.8 \| 49.3 t/s`** (`acc 89.0%`, `kv 130.9 MiB`) | **`63.5 \| 32.8 t/s`** (`acc 88.0%`, `kv 183.4 MiB`, `-77%`) | **`46.8 \| 11.7 t/s`** (`253.4 vs 1,597 MiB`, **`-84.1%` / `-1.31 GiB`**, `+13.9×` Block-16) | **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%` / `-2.73 GiB`**) |
| **`Inkling-2-Mini`** (`6.63 GiB` + `DFLASH-2` 16K, `K=8` exato) | **`22.9 \| 23.1 t/s`** (`acc 68.8%`, `kv 56.3 MiB`, `0` spill) | **`36.0 \| 13.9 t/s`** (`kv 244.6 MiB`) | **`22.7 \| 14.9 t/s`** (`kv 304.6 MiB`, `-77%`) | **`31.9 \| 9.9 t/s`** (`384.6 vs 2,464 MiB`, **`-84.4%` / `-2.03 GiB`**) | — |
| **`Nanbeige4.3-3B`** (`1.65 GiB` + `DFLASH-2` 16K, Adreno 750 Vulkan) | **`72.3 \| 16.0 t/s`** (`kv 72.5 MiB`, `0` spill) | **`43.1 \| 7.1 t/s`** (`kv 208.1 MiB`) | **`27.8 \| 2.8 t/s`** (`kv 538.1 MiB`) | **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`** — antes impossível em 12 GB!) | — |

- **Picos ao Vivo por Domínio no Galaxy S24 Ultra (`Qwen4-35B`)**: **`28.4 t/s`** JSON estruturado / **`22.7 t/s`** Código; **`GSM8K-50 = 94.0%`** e **`26/26 (100% TC16 + Math10)`** com `K=6 + EMNLP 2026 Eq. 4`.
- **Raspberry Pi 5 (`16 GB`, `0.5K → 256K` `MFlashKV-Edge v2` Auto)**: **`Qwen4-35B-A3B`** sustenta **`7.8 → 7.4 t/s @ 128K → 6.3 t/s @ 256K`** (`pp 22.8 → 22.2 → 19.5`, `170.5–260.9 MiB` KV, `0` swap); **`MiniCPM5-15B`** atinge **`13.1 → 13.3 @ 64K → 10.3 @ 128K → 6.0 t/s @ 256K`** (`pp 32.9 → 19.8 → 14.0`); **`Inkling-2-Mini`** sustenta **`5.2 → 3.8 t/s @ 128K`** (`pp 21.1 → 15.5`, `384.6 MiB` KV)!

### B. Raspberry Pi 5 (`16 GB` / `8 GB`), Baselines Plain `B=1` e Sessões Multi-Turno ao Vivo

| Campeão (`0%` podado, vocab completo exato) | Dispositivo | Plain `B=1` Decode / Prefill (t/s) | Destaques Especulativo / Ao Vivo | Multi-Contexto Verificado + Agulha `3/3` | Relatório |
|---|---|---:|---:|---|---|
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`19.43`** · `pp 77.2` | **`28.4`** JSON ao vivo / **`22.7`** Código (`41.76` pico protocolo) | **`256K` tok** @ **`11.2 t/s`** (`128K` @ **`17.0 t/s`**, `kv 170.5 MiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-qwen4-35b-tarkh-v2-boosted.md) |
| **Qwen4-35B-A3B** (`8.79 GiB*`) | **Raspberry Pi 5** (`4T`) | **`6.48`** *(K=6+Eq.4 `7.19`)* · `pp 24.2` | **`9.93`** Código / **`10.58`** resumo ao vivo no Desktop | **`256K` tok** @ **`6.3 t/s`** (`128K` @ **`7.4 t/s`**, `pp 22.2` estável, `0` swap) | [JSON/MD](../../../benchmarks/results/pi5-16gb-qwen4-35b-tarkh-v2-boosted.md) |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`21.91`** · **`pp 136.8`** | **`49.3`** @ `16K` (`acc 89%`) · **`31.20`** Turno 1 app ao vivo | **`256K` tok** @ **`8.2 t/s`** (`128K` @ `11.7`, `64K` @ **`32.8 t/s`**) | — |
| **MiniCPM5-15B-A2.5B** (`4.04 GiB`) | **Raspberry Pi 5** (`4T`) | **`12.04`** · **`pp 45.6`** | **`17.84`** sustentado (`EAGLE-3`) · **`13.3`** @ `64K` | **`256K` tok** @ **`6.0 t/s`** (`128K` @ **`10.3 t/s`**, `kv 253.4 MiB`) | — |
| **Inkling-2-Mini** (`6.63 GiB`) | **Galaxy S24 Ultra** (`6T`) | **`14.62`** *(pico `16.47`)* · `pp 64.0` | **`23.1`** @ `0.5K` (`27.16` pico JSON, `acc 69%`) | **`128K` tok** @ **`9.8 t/s`** (`kv 384.6 MiB`, `-84.4%`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-inkling2-mini-tarkh-v2-pv-boosted.md) |
| **Inkling-2-Mini** (`6.63 GiB`) | **Raspberry Pi 5** (`4T`) | **`5.18`** · `pp 20.4` | **`5.76`** (`acc 72%`, `0 majflt`) | **`128K` tok** @ **`3.8 t/s`** (`pp 15.5`, `kv 384.6 MiB`) | — |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Galaxy S24 Ultra** (`6T+Vk`) | **`9.95`** *(pico `10.52`)* · **`pp 72.3`** | **`22.59`** JSON / **`17.73`** Código (`16.0` @ `0.5K`) | **`128K` tok** @ **`1.5 t/s`** (`kv 978.1 MiB`, `-90.3%` / `-8.84 GiB`) | [JSON/MD](../../../benchmarks/results/s24ultra-12gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |
| **Nanbeige4.3-3B** (`1.65 GiB`) | **Raspberry Pi 5** (`4T`) | **`4.61`** · `pp 19.3` | **`6.21`** JSON (`0 majflt`) | **`2,468` tok** @ `2.46 t/s` (`3/3` Agulha) | [JSON/MD](../../../benchmarks/results/pi5-16gb-nanbeige43-3b-tarkh-v2-pv-boosted.md) |

> **Validação `K=6` EMNLP 2026 *"Watch Your Norms"* (Eq. 4 `token_alpha`) (`Qwen4-35B-A3B`):** Validada em **`94.0%` no `GSM8K-50`** e **`26/26 (100% TC16 + Math10)`** vs `25/26` ingênuo — reduzindo leituras UFS em `-27%` enquanto sustenta **`pp 59.9 / tg 17.0 t/s` em `128K`** e **`pp 49.9 / tg 11.2 t/s` em `256K`** no **Galaxy S24 Ultra**, e **`24.00 t/s` Q1 `pp` (`+48%`) / `7.19 t/s` puro `B=1` / `7.96 t/s` JSON em `128K`** no **Raspberry Pi 5 (`16 GB`)**.

### Reproduza no Seu Próprio Dispositivo (1 Comando)

```bash
# Raspberry Pi 5 / Linux ARM64 / x86-64
python3 benchmarks/run_transparent_bench.py \
  --binary ./quanta_core --arch qwen4 \
  --model Qwen4-35B-A3B-Tarkh-v2.tarkh --ple-file qwen4_ple.tarkh \
  --dflash2 qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 4 --contexts 128,2048,4096,8192,16384

# Smartphone Android via USB-C (ex.: Galaxy S24 Ultra)
python3 benchmarks/run_transparent_bench.py \
  --adb-serial <DEVICE_SERIAL> \
  --binary /data/local/tmp/libquanta_core_i8mm.so --arch qwen4 \
  --model /sdcard/Android/media/dev.quanta.quanta_app/models/Qwen4-35B-A3B-Tarkh-v2.tarkh \
  --ple-file /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4_ple.tarkh \
  --dflash2 /sdcard/Android/media/dev.quanta.quanta_app/models/qwen4-35b-dflash2-tarkh-v2.pack \
  --threads 6 --contexts 128,2048,4096,8192,16384
```

### Benchmarks de Hardware Comunitários Opt-In e Perfis Automáticos por Dispositivo

Execute `./quanta_core --model <model.tarkh> --bench-report` (ou toque em **Compartilhar meu benchmark (GitHub)** no Tarkh Mobile / Desktop) para enviar um relatório JSON anonimizado (`tarkh-bench-report-v2` — dispositivo/SoC exato, sensores térmicos, limites de frequência de CPU, nível de bateria, perfil KV/MFlashKV e tempos; zero prompts, zero dados pessoais) via [GitHub Benchmark Report Issue](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml). A telemetria da comunidade alimenta perfis automáticos por dispositivo em flagships Android, iPhones, Pixels, Raspberry Pi 5 e Chromebooks — mantendo controles simples (**`Eco / Equilibrado / Max`**) sem excesso de flags CLI.

---

## 4. Interfaces e Início Rápido

### A. Tarkh Desktop v2.4.3 (Rust Puro · 1.7 MiB · Linux / macOS / Windows / Raspberry Pi 5)

Binário em Rust puro de **`1.7 MiB`** sem dependências que se conecta via USB-C (Pareamento em 1 Toque) ao seu celular, via LAN ao Raspberry Pi 5 (`8 GB` e `16 GB`), ou diretamente ao `quanta_core` local — com `~/TarkhWorkspace` isolado, **Pacotes Prontos da Galeria em 1 Clique** (incluindo downloads remotos no celular via USB-C), **suporte a contexto remoto de `256K`**, **encerramento limpo do Desktop** (zero processos filhos órfãos), **Busca Web e Deep Research Harness V2**, **Auto-Compactação (`80%` + `/compact`)**, envio em 1 clique de benchmark/bug ao GitHub, cockpit de diagnóstico ao vivo (sparkline de decode, MHz por núcleo, RAM KV, Watts/°C), **Visão Sob Demanda (`mmproj`, `0 ms`/`0 MiB` no boot)** e interface em 16 idiomas + STT opcional:

```bash
cd tarkh_desktop && cargo build --release
./target/release/tarkh-desktop --backend http://127.0.0.1:8080 --mode usb
```

Guia completo do Desktop (Linux / macOS / Windows / Pi 5): **[docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md)**.

### B. App Android, iPhone / iOS Beta e Raspberry Pi 5

- **Android (`quanta_app/`)**: Baixe **`Tarkh-v2.0-arm64.apk`** em [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest), abra **Modelos → Campeões Tarkh v2** e toque em **Baixar Pacote** para um **Pacote Pronto em 1 Clique** (downloads resumíveis via `ForegroundService` — o pacote do Qwen4 inclui automaticamente Base + PLE + `DFLASH-2` + **Visão Sob Demanda `mmproj`** com `0 ms`/`0 MiB` em repouso). Veja [Guia do App Mobile (PT)](./APP-GUIDE.md) e [Servidor de Computação USB-C (PT)](./USB-COMPUTE-SERVER.md).
- **iPhone / iOS (Beta)**: Compile `QuantaCore.xcframework` nativamente com `bin/build-ios-experimental.sh` — suporte completo ao motor `.tarkh` com Quanta Hot-Expert RAM Pool automático (guarda estrita Jetsam via `os_proc_available_memory()`) e **`TARKH-MFlashKV-Edge v2`** automático (spill não vinculado `APFS` alinhado a `4 KiB`). Veja [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md).
- **Raspberry Pi 5 (`8 GB` e `16 GB`)**: Instalador em 1 comando `bash bin/install-raspberry-pi.sh` ou `quanta_core --serve` local + `tarkh-desktop` (incluindo `TARKH-MFlashKV-Edge v2` automático — **`7.96 t/s` JSON @ `128K`**, `kv 70.6 MiB`, `0` swap no Pi 5 16 GB). Veja [Guia Raspberry Pi 5 (PT)](./RASPBERRY-PI.md).

### C. Tarkh CLI — A Anunciar (TBA)

O chat interativo em terminal (**Tarkh CLI**) foi adiado da v2.0 e retornará em uma versão futura (**A Anunciar / TBA**). Na v2.0, utilize o **Tarkh Mobile**, o **Tarkh Desktop** ou o servidor local compatível com OpenAI (`quanta_core --serve`). Veja [docs/ROADMAP.md](../../ROADMAP.md).

---

## Índice de Documentação

| Guia | Descrição |
|---|---|
| [docs/QUALITY-PAPER-v2.md](../../QUALITY-PAPER-v2.md) | **Relatório Multi-Benchmark de Qualidade e Pareto Móvel** (`MMLU`, `ARC-C`, `HellaSwag`, `WinoGrande`, `GSM8K`, `HumanEval`, `WT2 KLD/PPL`) |
| [benchmarks/QUALITY-PROTOCOL.md](../../../benchmarks/QUALITY-PROTOCOL.md) | Protocolo aberto e determinístico de avaliação de qualidade (`seed=42`, `run_quality_eval_v2.py`) |
| [docs/TARKH-FORMAT.md](../../TARKH-FORMAT.md) | Formato `TARKH001` (`TVQ + PV-Tuning`), Quanta Hot-Expert RAM Pool e arquitetura KV 256K |
| [docs/EVALUATION-PROTOCOL.md](../../EVALUATION-PROTOCOL.md) | Protocolo completo de qualidade, divergência KL, tool-calling de 16 tarefas e velocidade transparente |
| [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md) | Guia do Tarkh Desktop v2.4.3 (Linux, macOS, Windows e Raspberry Pi 5 8 GB / 16 GB) |
| [APP-GUIDE.md](./APP-GUIDE.md) | Guia do app Android em Português (16 idiomas, Deep Research V2, Auto-Compactação, Visão, perfis) |
| [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) | Transforme seu celular em um servidor de IA USB-C / LAN / Bluetooth com Pareamento em 1 Toque |
| [RASPBERRY-PI.md](./RASPBERRY-PI.md) | Guia nativo Raspberry Pi 5 (8 GB e 16 GB), números reais e otimização Cortex-A76 |
| [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) | Guia iPhone / iOS `QuantaCore.xcframework` nativo `.tarkh` com segurança Jetsam |
| [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) | Guia prático de resfriamento passivo/ativo para sessões prolongadas em smartphones |
| [benchmarks/PROTOCOL.md](../../../benchmarks/PROTOCOL.md) | Especificação do Protocolo de Benchmark Transparente Tarkh v2.0 |
| [docs/ROADMAP.md](../../ROADMAP.md) | Roadmap Tarkh v2.x (`Tarkh CLI` TBA, velocidade v2.1, variantes compactas com gate de qualidade e auto-perfis) |

---

## Licença

O Tarkh v2.0 utiliza uma **Licença Dupla Transparente Open Source + Comercial** (Copyright (c) 2026 [Ruben Torney](https://rubentorney.com)):

- **Motor, Mobile e Desktop (`quanta_core/`, `quanta_app/`, `tarkh_desktop/`)**: Licenciamento duplo sob **[GNU AGPL-3.0-or-later](../../../LICENSE)** (100% gratuito e open source para indivíduos, pesquisadores e projetos open-source compatíveis com AGPL) **OU** uma **[Licença Comercial e OEM Tarkh](../../../COMMERCIAL-LICENSE.md)** (para apps de código fechado, distribuição na App Store / Play Store, pré-instalação OEM/SoC ou integração comercial de SDK).
- **Protocolo de Benchmark Transparente, Docs e Especificação `TARKH001` (`benchmarks/`, `docs/`)**: Licenciados permissivamente sob **[Apache-2.0](../../../benchmarks/LICENSE)** para que qualquer pessoa audite, reproduza e desenvolva ferramentas compatíveis livremente.
- **Pesos dos Modelos (`RTorney/*` no Hugging Face)**: Os pesos quantizados derivados mantêm as respectivas licenças dos modelos originais (`Qwen4`, `Inkling-2`, `MiniCPM5`, `Nanbeige4.3`).
- **Contribuições e Atribuições**: Veja [CLA.md](../../../CLA.md) e [NOTICE](../../../NOTICE).
