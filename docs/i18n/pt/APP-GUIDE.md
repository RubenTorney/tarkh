# Guia do Aplicativo Mobile Tarkh: Instalação, Configuração e Uso Diário (`v2.4.3`)

O **Tarkh v2.0** é um espaço de trabalho de IA mobile 100% privado e offline por padrão (`quanta_app/`, **16 idiomas** com tradução nativa completa incluindo **Português, English, Français e 简体中文**, com troca instantânea na barra superior) alimentado pelo nosso motor C++20 ARM64 sem dependências externas (`quanta_core` + formato nativo autônomo **`.tarkh` (`TARKH001`)**). Ele executa nossos quatro campeões congelados Tarkh v2.0 com 0% de poda — **`Qwen4-35B-A3B` (`8.79 GiB`)**, **`Inkling-2-Mini` (`6.63 GiB`)**, **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)** e **`Nanbeige4.3-3B` (`1.65 GiB`)** — inteiramente no dispositivo, sem contas na nuvem, sem telemetria e sem chaves de API.

<table>
  <tr>
    <td align="center" width="33%">
      <img src="../../assets/screenshots/mobile-pt-live.png" width="100%" alt="Tarkh v2.0 Android ao vivo (English)" /><br/>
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
</table>

---

## Novidades do Tarkh Mobile v2.4.3

- **`K4V4 + Adaptive BinKV-Q4 + MFlashKV-Edge v3.2 Elastic` automáticos (zero flags)**: Ativados por padrão para `Qwen4-35B-A3B` e `MiniCPM5-15B-A2.5B` com **paridade SHA-256 100% bit-exata** (`3/3` agulhas em `4.6K`) e **`-28.1%` a `-28.3%` menos RAM KV** (`70.6 -> 50.6 MiB` no Qwen4, `99.8 -> 71.8 MiB` no MiniCPM5).
- **Benchmarks multicontexto verificados no Galaxy S24 Ultra (`12 GB`, `batt <= 35.0 C`, `temp=0.0`)**:
  - **`Qwen4-35B-A3B` (`7.96 GiB`)**: `0.5K` `pp 89.79 / tg 32.36` (`pk 56.35`) · `32K` **`79.17 / 31.32 t/s`** · `64K` **`78.76 / 30.70 t/s`** · `128K` **`69.05 / 25.12 t/s`** · **`256K` `56.64 / 21.39 t/s`** (`hot 61.0 MiB`, SHA exato).
  - **`MiniCPM5-15B-A2.5B` (`4.04 GiB`)**: `0.5K` **`190.44 / 77.88 t/s`** (`86.49` com `CoPrune-12` opcional) · `4.6K` **`150.81 / 19.71 t/s`** (`3/3`) · `16K` **`134.38 / 30.97 t/s`** · `32K` **`115.05 / 34.36 t/s`**.
  - **`Inkling-2-Mini` (`6.63 GiB`, Exact 3-pass padrão)**: `0.5K` **`53.04 / 23.05 t/s`** (`+11.5%` prefill) · `16K` **`39.98 / 19.20 t/s`**.
- **Correção de listas numeradas Markdown (`1, 2, 3, 4`) e blocos de código RTL árabe**: Listas com linhas em branco preservam a numeração sequencial e blocos de código mantêm direção `LTR`.

---

## 1. Guia de Modelos por RAM e Ajuste Automático por Dispositivo

O Tarkh v2.0 adota uma experiência **zero flags opt-in**: **`TARKH-MFlashKV-Edge v2`** (`Block-16 BinKV-Q4` + spill nativo não vinculado de `4 KiB` em `f2fs` / `APFS`, `0-ULP` bit-exato), **Lazy Geometric KV**, **Visão Sob Demanda (`0 ms` / `0 MiB` no boot e em repouso)**, **Quanta Hot-Expert RAM Pool**, **Prompt-Lookup** sem perdas, **cache de prefixo persistente `.kvcache`**, **prefill híbrido Adreno 750 Vulkan** e **Guarda Especulativa Adaptativa** vêm **100% ativados automaticamente por padrão** por trás de três perfis simples: **`Eco / Equilibrado / Max`**.

| Faixa de RAM do Aparelho | Pacote Pronto 1 Clique Recomendado | Conteúdo e Arquitetura do Pacote | S24 Ultra Ventilado Verificado (`12 GB`, 2× Coolers, `batt 27.0–31.4 °C`, Zero Opt-In) |
|---|---|---|---|
| **Celulares 4–6 GB e iPhones 6 GB** | **`Nanbeige4.3-3B · Tarkh v2.0`** *(+ agentes GGUF compactos opcionais `0.40–1.29 GB`)* | **`1.65 GiB`** `.tarkh` (`3.40 bpw`, 4.17B 2×22L Denso) + `0.26 GiB` `DFLASH-2` 16K | **`16/16 (100%)`** Tool-Calling · `0.5K`: **`pp 72.3 \| tg 16.0 t/s`** (`kv 72.5 MiB`) · `16K`: **`43.1 \| 7.1`** · `64K`: **`27.8 \| 2.8`** · `128K`: **`19.1 \| 1.5 t/s`** (`978.1 vs 10,032 MiB`, **`-90.3%` / `-8.84 GiB`**) |
| **Celulares 8 GB e iPhones 8 GB** | **`MiniCPM5-15B-A2.5B · Tarkh v2.0`** | **`4.04 GiB`** `.tarkh` (`2.31 bpw`, 15B MoE `160E`, 0% podado) + `0.03 GiB` `EAGLE-3` Tree-5 | `0.5K`: **`pp 136.8 (pico) / 79.0 \| tg 41.5 (39.9) t/s`** · `16K`: **`87.8 \| 49.3 t/s`** (`acc 89.0%`) · `64K`: **`63.5 \| 32.8 t/s`** (`-77%` KV) · `128K`: **`46.8 \| 11.7 t/s`** (`-84.1%` KV, `+13.9×` Block-16) · `256K`: **`28.6 \| 8.2 t/s`** (`394.5 vs 3,194 MiB`, **`-87.6%`**) |
| **Flagships 12 GB** *(Galaxy S24/S25 Ultra, SD8 Gen 2/3/Elite, Pixel 9 Pro)* | **`Qwen4-35B-A3B · Tarkh v2.0`** *(ou **`Inkling-2-Mini · Tarkh v2.0`** `6.63 GiB` + `0.21 GiB` `DFLASH-2`)* | **`8.79 GiB`** `.tarkh` (`2.15 bpw`, 35B MoE `256E`, 0% podado) + `5.07 GiB` `pread` PLE + `0.14 GiB` `DFLASH-2` ML-24K + **`0.57 GiB` Lazy Vision `mmproj`** | `0.5K`: **`pp 69.8 \| tg 22.0 t/s`** · `4K`: **`67.1 \| 20.1`** · `16K`: **`66.6 \| 19.5`** (`-35%`) · `32K`: **`65.4 \| 19.6`** (`-64%`) · `64K`: **`60.6 \| 17.4`** (`-78%`, `2.0×`) · `128K`: **`59.9 \| 17.0 t/s`** (`170.5 vs 1,130 MiB`, **`-85.0%`**) · **`256K`: `49.9 \| 11.2 t/s`** (`260.9 vs 2,260 MiB`, **`-88.5%` / `-2.0 GiB`**) · JSON ao vivo **`28.4`** / Código **`22.7 t/s`** · `K=6+Eq.4` **`GSM8K-50 94.0%`** · **Inkling-2**: `0.5K` **`22.9 \| 23.1`**, `64K` **`22.7 \| 14.9`**, `128K` **`31.9 \| 9.9 t/s`** (`-84.4%` KV) |
| **Celulares / Tablets 16 GB+** | **`Qwen4-35B-A3B · Tarkh v2.0`** *(Pacote Pronto c/ Lazy Vision)* | **`8.79 GiB`** 100% residente em RAM + `5.07 GiB` PLE + `0.14 GiB` `DFLASH-2` + `0.57 GiB` Lazy Vision | `0` page faults · Contexto completo `256K` via `TARKH-MFlashKV-Edge v2` + restauração instantânea `.kvcache` (`159 ms`, `46.7×` mais rápido em TTFT) |

- **`TARKH-MFlashKV-Edge v2` Automático (Zero Opt-In)**: Combina `Block-16 BinKV-Q4` com spill nativo não vinculado alinhado a `4 KiB` em `f2fs` (Android) / `APFS` (iOS) e **Lazy Geometric KV** — comprovadamente **`0-ULP` (`0.000000e+00`) bit-exato** nos 4 modelos `.tarkh`, recuperando exatamente `AMBER-FALCON-9421` no Vault-7 (`6,146` tokens, `67%` em disco) com **`95.6×` menos amplificação de leitura** (`1,559.23 → 16.30 MiB`).
- **Quanta Hot-Expert RAM Pool Automático**: Em celulares Android e iPhones de 8–12 GB, o Tarkh fixa experts MoE quentes em RAM anônima (`RssAnon`) e lê experts frios via `::pread()` sem poluição (`POSIX_FADV_DONTNEED` no Android; `F_NOCACHE` + piso estrito de segurança Jetsam `os_proc_available_memory()` no iOS) — prevenindo thrashing do `kswapd` e encerramentos OOM com paridade `0-ULP` exata.
- **Seleção Automática Dual-ISA**: Empacota tanto `libquanta_core.so` (ARMv8.2-A `dotprod+fp16`) quanto `libquanta_core_i8mm.so` (ARMv8.6-A `i8mm SMMLA`) e escolhe automaticamente o motor mais rápido e seguro.
- **Perfis de Energia (`Eco` / `Equilibrado` / `Max`) e Proteção Térmica**: O padrão é **`Equilibrado`** (ponto ideal de eficiência). Quando o aparelho aquece, o Tarkh exibe um banner térmico discreto no chat com um botão de 1 toque **`Mudar para Eco`** para estabilizar frequências e manter a bateria confortável. *(O **Tarkh CLI** interativo está **A Anunciar (TBA)** para uma versão futura.)*

---

## 2. Instalação Passo a Passo (60 Segundos)

### Passo 1 — Instale o APK Android (ou iOS Beta)
1. Baixe **`Tarkh-v2.0-arm64.apk`** em [GitHub Releases](https://github.com/RubenTorney/tarkh/releases/latest) (ou instale via `adb install -r Tarkh-v2.0-arm64.apk`).
2. Permita **Instalar apps desconhecidos** se solicitado e abra o **Tarkh**. O idioma do sistema é detectado automaticamente entre **16 idiomas totalmente localizados** (toque no selo de idioma na barra superior a qualquer momento para alternar entre Português, English, Français, 简体中文 e outros).
3. *Usa iPhone?* Consulte [docs/IOS-EXPERIMENTAL.md](../../IOS-EXPERIMENTAL.md) para o build nativo iOS Beta `QuantaCore.xcframework`.

### Passo 2 — Pacotes Prontos da Galeria em 1 Clique (Downloads Resilientes ou Pasta Sem Cópia)
Abra **Modelos → Catálogo** (ou toque em **Instalar melhor modelo** na tela inicial vazia) para baixar **Pacotes Prontos da Galeria em 1 Clique** filtrados para a RAM real do seu aparelho (também acionável remotamente pelo **Tarkh Desktop** via USB-C!):
- **Pacotes Completos em 1 Clique**: Cada campeão instala todos os arquivos obrigatórios de forma atômica em um toque — **`Qwen4-35B-A3B`** baixa automaticamente Base (`8.79 GiB`) + PLE `pread` (`5.07 GiB`) + `DFLASH-2` ML-24K (`0.14 GiB`) + **Visão Sob Demanda `mmproj` (`0.57 GiB`)**; **`MiniCPM5-15B`** baixa Base (`4.04 GiB`) + `EAGLE-3` Tree-5 (`0.03 GiB`); **`Inkling-2-Mini`** baixa Base (`6.63 GiB`) + `DFLASH-2` 16K (`0.21 GiB`); **`Nanbeige4.3-3B`** baixa Base (`1.65 GiB`) + `DFLASH-2` 16K (`0.26 GiB`).
- **`ForegroundService` Android e WakeLock**: Downloads de vários gigabytes rodam no `ModelDownloadService` (serviço em primeiro plano `dataSync` com WakeLock parcial, trava de Wi-Fi e notificação em tempo real com `%`, `MB/s`, `ETA` e `Cancelar`) — os downloads continuam normalmente com a tela desligada.
- **Retomada Segura e Verificada por ETag (`If-Range`)**: Retoma transferências interrompidas automaticamente, trata HTTP `416` sem rebaixar, tenta novamente após quedas breves (`2s → 5s → 10s`) e libera arquivos `.part` imediatamente ao cancelar.
- **Drafters Compactos por Idioma**: Emparelha cada modelo automaticamente com seu drafter sem perdas `DFLASH-2` / `EAGLE-3` correspondente.

**Pasta de Depósito Sem Cópia (Opcional para Transferência Local via USB):** Copie arquivos `.tarkh` / `.gguf` / `.pack` / `mmproj-*.gguf` diretamente para:
```text
/Android/media/dev.quanta.quanta_app/models/
```
Depois toque em **Reescanear** em **Modelos → Instalados** — zero permissões extras de armazenamento e zero duplicação de arquivos.

---

## 3. Recursos Principais do Tarkh v2.0 e Como Usar

### Busca Web e Deep Research Harness V2 (Zero Chave de API)
Mantenha **Web** em **OFF** para privacidade 100% offline em modo avião, ou ative **Web** / **Deep Research** no campo de mensagem quando precisar de fatos recentes:
- **Busca Web Rápida (`8` fontes)** e **Deep Research (`12–16` fontes, expansão de consulta em 2 rodadas)** — totalmente gratuito e sem nenhuma chave de API.
- **Inteligência Harness V2**: Usa **limpeza de consulta que preserva entidades**, **provedores dev/pesquisa filtrados estritamente por tema** (consultando GitHub, Hacker News e arXiv apenas em prompts de tecnologia/código/pesquisa) e **reclassificação de trechos de páginas completas via Readability** nos melhores resultados.
- **Notificações Nativas de Conclusão de Deep Research**: Inicie uma síntese Deep Research multifonte, bloqueie a tela ou troque de aplicativo e o Android exibirá uma notificação nativa **`Deep Research pronta`** assim que o relatório citado terminar.

### Contexto Longo (`256K`) via `TARKH-MFlashKV-Edge v2`, `.kvcache` e Auto-Compactação
- **`TARKH-MFlashKV-Edge v2` Automático (`0.5K → 256K`)**: `Block-16 BinKV-Q4` + spill nativo não vinculado de `4 KiB` em `f2fs`/`APFS` + **Lazy Geometric KV** cortam a RAM KV em `128K–256K` de **`-84.1%` a `-90.3%`** (`0-ULP` bit-exato nos 4 modelos, **`95.6×` menos `pread`** no Vault-7) — liberando `256K` em celulares de 12 GB (`Qwen4-35B` `260.9 MiB`, `MiniCPM5-15B` `394.5 MiB`) e `128K` no `Nanbeige4.3-3B` (`-8.84 GiB` RAM) automaticamente sem flags.
- **Cache de Prefixo Persistente `.kvcache`**: Retoma conversas multi-turno após trocar de app ou reiniciar em **`159 ms`** no Galaxy S24 Ultra (`46.7×` mais rápido em TTFT), com interoperabilidade `0-ULP` verificada com o `MFlashKV-Edge v2`.
- **Auto-Compactação (Limite de `80%`)**: Quando uma conversa longa atinge `80%` do orçamento de contexto ativo, o Tarkh compacta automaticamente turnos antigos em um bloco conciso de memória **preservando os últimos 2 turnos literalmente**.

### Visão Sob Demanda (`--mmproj`, `0 ms` / `0 MiB` no Boot e Repouso)
- Incluído diretamente no **Pacote 1 Clique do `Qwen4-35B-A3B`** (`mmproj-Qwen4-35B-A3B-Q8_0.gguf`, `0.57 GiB` / `586 MiB`), o codificador ViT de 27 camadas permanece completamente não mapeado na inicialização e durante chats somente texto (**`0 ms` no boot, `0 MiB` de RAM**) até você anexar sua primeira foto, captura, gráfico ou documento.
- Basta tocar no botão de anexar imagem no compositor sempre que quiser análise visual 100% offline — zero chaves manuais ou RAM desperdiçada.

### Conectar PC (USB-C) e Pareamento em 1 Toque (Autenticação Bearer Estrita)
Toque em **Conectar PC (USB-C)** na barra superior ou em **Modelos → Conectar PC (USB-C)**:
- **Zero Acesso Não Autenticado**: Todo endpoint `/v1/*` e `/tarkh/*` exige um cabeçalho válido `Authorization: Bearer <token>` — até mesmo em loopback.
- **Pareamento USB-C em 1 Toque**: Conecte seu PC via USB-C e inicie o **`tarkh-desktop`**. Seu celular exibe uma confirmação com código de 6 dígitos (**`Permitir que <cliente> se conecte? Código: 123-456`** `[Permitir]` `[Negar]`) e emite um token exclusivo de 256 bits por PC que pode ser revogado individualmente ou de uma só vez a qualquer momento.
- **Continuidade Bluetooth (`Host | Client`)**: Alimente um tablet ou notebook via Bluetooth RFCOMM/BLE criptografado sem drenar bateria com roteador Wi-Fi.
- **Predefinições de IDE em 1 Toque** para **OpenCode**, **Claude Code**, **Cline / Roo** e **`curl`**. Veja [USB-COMPUTE-SERVER.md](./USB-COMPUTE-SERVER.md) e [docs/DESKTOP-GUIDE.md](../../DESKTOP-GUIDE.md).

### Benchmarks Integrados em Modo Duplo e Envio Comunitário Opt-In em 1 Clique
Abra **Modelos → Benchmark** para executar testes realistas de **Sessão Real KV (`2K→256K`)** ou **Estresse Frio** diretamente no celular e, se desejar, toque em **Compartilhar meu benchmark (GitHub)** para enviar um JSON anonimizado (`tarkh-bench-report-v2`) em [hardware-bench.yml](https://github.com/RubenTorney/tarkh/issues/new?template=hardware-bench.yml) (zero prompts, zero números de série, zero dados privados) — ajudando o Tarkh a ajustar perfis automáticos para o seu chip exato.

### Acabamento no Dia a Dia
- **Modo Simples vs. Especialista (Persistido)**: O modo Simples mantém a interface limpa; o modo Especialista revela `tok/s` ao vivo, `TTFT`, % de acerto KV, medidores ZRAM/RAM e calibração manual.
- **Inicialização Segura para Memória**: Verifica a RAM real disponível antes de recarregar o último modelo — exibindo um banner seguro **`Toque para carregar <modelo>`** se apps em segundo plano ocuparem muita RAM.
- **Continuação Limpa e Desfazer Novo Chat**: **Continuar** completa respostas truncadas sem prompts falsos; **Novo chat** oferece barra **Desfazer**.
- **Anexos e Exportação Offline**: Anexe PDF / `.docx` / `.pptx` / CSV / código-fonte e exporte respostas offline em **PDF A4**, **PPTX 16:9**, **Markdown** ou **Código-fonte** nos temas **Obsidian Dark** ou **Apple Frost Light**.

---

## 4. Solução de Problemas e Dicas

- **Máxima RAM livre para `Qwen4-35B-A3B` em celulares de 12 GB**: Abra **Modelos → Avançado → Memória do telefone** e toque em **Limpar RAM em segundo plano** (e opcionalmente **Modo avião**) antes de carregar.
- **Sessões de programação de várias horas na mesa?** Siga [docs/PHONE-COOLING-GUIDE.md](../../PHONE-COOLING-GUIDE.md) (sem capinha, limite de carga bypass USB-C a 80%, tela OLED escura no brilho mínimo com **Manter tela ativa (velocidade máxima)** ativado, pequeno suporte/ventoinha de mesa) para ficar bem abaixo de `39.5 °C` na bateria.
- **Celular aquecendo no meio do chat?** Toque em **Mudar para Eco** diretamente no banner térmico para aplicar o ritmo Eco sem reiniciar o motor.

---

## Novidades v2.2.1: Estúdio de Documentos, Navegador interno, Ditado contínuo e Trava de idioma

- **Estúdio de Documentos (Word `.docx`, Excel `.xlsx`, PowerPoint `.pptx`, PDF `.pdf`, Markdown `.md`)**: visualize documentos, planilhas e slides 16:9 ao vivo antes de exportar e abra anexos diretamente no Tarkh.
- **Fontes clicáveis e navegador integrado**: citações `[1]`, links Markdown e a barra de fontes da Busca Web e Deep Research abrem dentro do app com barra inferior prática para navegar e fechar com um toque.
- **Ditado contínuo com parada manual**: continua gravando entre pausas naturais até você tocar novamente no microfone.
- **Trava de idioma (16 idiomas)**: mantém as respostas no idioma escolhido mesmo quando as fontes web estão em inglês.
- **Proteção térmica e de frequência sem root para notebooks (Desktop)**: detecta notebooks automaticamente para manter temperatura e ventoinhas controladas.
