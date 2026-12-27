# humanizador-ptbr-ml

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Abraao-SPX/humanizador-ptbr-ml/ci.yml?branch=main&label=CI)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Qwen3--8B%20GGUF-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf)
[![HF Downloads](https://img.shields.io/huggingface/downloads/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf?label=HF%20Downloads&color=FFD21E)](https://huggingface.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abraao-SPX/humanizador-ptbr-ml/blob/main/notebooks/03_testar_modelo_colab.ipynb)

> **Teste agora em 1 comando (Ollama — `system`, `template` e `params` carregados nativamente via `hf.co/`):**
> ```bash
> ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0     # Alta fidelidade (v6, 8,11 GiB / 8,71 GB SI, GPU 12 GB+ / Colab T4)
> ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q4_K_M   # Leve (v4, 4,68 GiB / 5,03 GB SI, GPU 8 GB)
> ```
>
> **PC fraco / sem GPU?** Clique em **Open In Colab** acima e rode **100% de graça na GPU T4 (15 GB)** do Google Colab (tanto `Q4_K_M` quanto `Q8_0` cabem com folga, sem precisar de Google Drive!).

Pipeline open source de **curadoria de dados, validação, fine-tuning e avaliação** de modelos de linguagem (LLMs) para **reescrita natural e humanização de textos em Português Brasileiro (PT-BR)**, baseado em **`Qwen3-8B`** (`unsloth/Qwen3-8B`, com opção leve `unsloth/Qwen3-4B`) + **Unsloth + Google Colab Pro + Ollama**.

O pipeline utiliza o **`Qwen3`** em modo **`non-thinking`** (`enable_thinking=False` no treino/chat template e `"think": false` no Ollama), garantindo respostas diretas e naturais em PT-BR sem blocos de raciocínio `<think>...</think>`.

---

## Exemplo: Antes vs. Depois

> *Exemplo ilustrativo curado de [`data/examples/sample_pairs.jsonl`](data/examples/sample_pairs.jsonl), mostrando a preservação integral de números e datas (`2024`, `320`, `75%`, `42%`, `4 horas`, `50 minutos`) enquanto elimina clichês robóticos.*

**Antes (texto com tom típico de IA):**
> No cenário contemporâneo de engenharia de software, a adoção de testes automatizados consolidou-se como um pilar fundamental para a sustentabilidade de sistemas digitais. Em uma pesquisa realizada em 2024 com 320 equipes de desenvolvimento no Brasil, constatou-se que times com cobertura mínima de 75% nos módulos críticos reduziram em 42% a incidência de falhas em produção após cada nova entrega. Além disso, o tempo médio de recuperação de incidentes caiu de 4 horas para aproximadamente 50 minutos quando havia integração contínua ativa. Nesse contexto, investir em testes unitários e de integração deixa de representar um custo adicional e passa a configurar uma estratégia direta de previsibilidade operacional e economia de recursos ao longo do ciclo de vida da aplicação.

**Depois (PT-BR natural e direto):**
> Quem já precisou corrigir um bug urgente numa sexta-feira à noite sabe o valor real de uma boa suíte de testes automatizados. Um levantamento feito em 2024 com 320 equipes brasileiras de desenvolvimento mostrou que times que mantêm pelo menos 75% de cobertura nos módulos críticos enfrentam 42% menos falhas em produção depois de publicar atualizações. Com integração contínua rodando direito, o tempo médio para resolver um incidente também despencou: passou de 4 horas para cerca de 50 minutos. No dia a dia, escrever testes unitários e de integração não atrasa o projeto; pelo contrário, traz calma para o time, evita retrabalho caro e deixa cada deploy muito mais previsível.

---

## Como usar corretamente (Google Colab vs. PC local)

### No Google Colab grátis (GPU T4 15 GB — PC fraco / sem GPU)

1. Clique no botão **[Open In Colab](https://colab.research.google.com/github/Abraao-SPX/humanizador-ptbr-ml/blob/main/notebooks/03_testar_modelo_colab.ipynb)** no topo do README.
2. Vá em **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4** *(obrigatório — em CPU fica muito lento)*.
3. Na **Célula 1** (formulário com código oculto), escolha `MODEL_VARIANT = "Q8_0"` *(máxima fidelidade)* ou `"Q4_K_M"` *(mais rápido)* e mantenha `USE_GOOGLE_DRIVE = False`.
4. Clique em **Ambiente de execução → Executar tudo** (`Ctrl+F9`) e aguarde **2–4 min** na 1ª execução.
5. Abra o link **`https://....gradio.live`** gerado na última célula, cole **somente o texto original** (sem prefixos como *"humanize o texto abaixo:"*) ou suba um **`.txt`** (textos longos de `1.000` a `10.000+` palavras já usam chunking automático de `550` palavras/bloco) e clique em **✨ Humanizar Texto**.
6. Ao terminar, clique em **Ambiente de execução → Desconectar e excluir ambiente de execução** para economizar a cota gratuita da T4.

### No PC local (Windows, Linux e macOS)

- **Requisitos:** `Q4_K_M` (`4,68 GiB` / `5,03 GB` SI: GPU `6–8 GB` VRAM ou `8–12 GB` RAM em CPU) · `Q8_0` (`8,11 GiB` / `8,71 GB` SI: GPU `10–12 GB+` VRAM ou `16 GB` RAM em CPU).
- **Ollama em 1 comando** (instale em [ollama.com/download](https://ollama.com/download) — já carrega `system`, `template` e `params` nativamente):
  ```bash
  ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0   # Alta fidelidade (v6)
  ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q4_K_M # Leve (v4)
  ```
  - Envie **apenas o texto** (sem saudações ou *"reescreva isso:"*).
  - Para **vários parágrafos** no terminal, digite `"""` + `Enter`, cole o texto e feche com `"""` + `Enter`.
  - Digite **`/clear`** entre textos diferentes para não estourar os `4096` tokens de contexto.
  - No chat direto, mantenha até **~600–800 palavras** por envio; acima disso, use a CLI `humanizar` (chunking automático + retry).
- **LM Studio / `llama.cpp` (`llama-server`):** baixe `Q8_0` ou `Q4_K_M` de `Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf`, cole obrigatoriamente o conteúdo de [`ollama/hf/system`](ollama/hf/system) como *System Prompt*, desative *thinking* (`--reasoning-budget 0` no `llama-server`), configure `num_ctx 4096`, `temperature 0.75`, `top_p 0.90`, `top_k 40`, `repeat_penalty 1.10` e abra um **novo chat** por texto.

---

## Por que este projeto existe?

Treinar um modelo local de reescrita/humanização em PT-BR costuma falhar pelos mesmos problemas clássicos:

- **Ruído de scraping e baixa qualidade textual**: textos cheios de artefatos de HTML, listas quebradas, traduções literais ou trechos fora de domínio degradam a fluidez do modelo.
- **Overfitting em poucos exemplos sintéticos**: repetir padrões rígidos gera textos artificiais, com perda de fidelidade semântica e alucinações.
- **Chat template incorreto e vazamento de `<think>`**: formatar prompts fora do template nativo do modelo base (`Qwen3-8B` / `Qwen3-4B`) ou não desativar o modo de raciocínio (`enable_thinking=False`) causa respostas truncadas, blocos `<think>` indesejados, repetição de tokens de parada ou queda drástica de qualidade na inferência.
- **Cálculo de loss sobre a entrada**: aplicar loss tanto no prompt/entrada quanto na resposta faz o modelo desperdiçar capacidade memorizando instruções em vez de focar exclusivamente na geração humanizada (`train_on_responses_only`).

O **humanizador-ptbr-ml** organiza o fluxo ponta a ponta com scripts reproduzíveis, validação automática de datasets e métricas objetivas antes e depois do fine-tuning.

---

## Estrutura do Repositório

```text
humanizador-ptbr-ml/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Lint (Ruff), testes (Pytest) e scan de segredos (Gitleaks)
├── data/
│   └── examples/
│       ├── benchmark_ptbr.jsonl         # Benchmark (20 textos: escola, faculdade, TCC, bullets e multidomínio)
│       └── sample_pairs.jsonl           # Amostra versionada no formato de treino/validação
├── docs/
│   └── HF_MODEL_CARD.md                 # Model Card oficial publicado no Hugging Face Hub
├── notebooks/
│   ├── 01_gerar_dataset_colab_pro.ipynb     # Dataset v4/v6 100% humano (sem viés de resumo) + vLLM Qwen3-14B
│   ├── 02_treinar_unsloth_colab_pro.ipynb   # Fine-tuning v6 Qwen3-8B/4B (SFT + DPO híbrido + rollback) + GGUF Q8_0
│   ├── 03_testar_modelo_colab.ipynb         # Teste interativo no Colab T4 (HF direto, Gradio com upload .txt e copiar)
│   └── 04_publicar_huggingface_colab.ipynb  # Publicação em CPU (0 GPU) dos GGUFs + system/template/params + Model Card
├── ollama/
│   ├── Modelfile                        # Configuração pronta v4/v6 para criar o modelo local no Ollama
│   └── hf/
│       ├── params                       # Parâmetros JSON nativos para integração HF ↔ Ollama
│       ├── system                       # System prompt sincronizado com src/humanizador/prompts.py
│       └── template                     # Template Go ChatML non-thinking para integração HF ↔ Ollama
├── scripts/
│   ├── prepare_human_corpus.py          # Limpeza e preparação de corpus humano em PT-BR
│   ├── validate_dataset.py              # Validação de schema, qualidade e estatísticas do JSONL
│   ├── evaluate_model.py                # Avaliação de saídas do modelo (ex.: via Ollama)
│   ├── humanize.py                      # Wrapper compatível para a CLI `humanizar`
│   └── publish_hf_metadata.py           # Publica metadados (system/template/params/Modelfile/README) no HF
├── src/
│   └── humanizador/                     # Biblioteca principal (cli, prompts, filters, dataset, dpo, evaluate, pipeline)
├── tests/                               # Suíte de testes unitários com Pytest (incl. sincronismo HF/Ollama)
├── .env.example                         # Variáveis de ambiente opcionais (Ollama / HF)
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE                              # Apache License 2.0
├── pyproject.toml
├── README.md
└── SECURITY.md
```

---

## Instalação Local

Requer **Python 3.10+**.

```bash
git clone https://github.com/Abraao-SPX/humanizador-ptbr-ml.git
cd humanizador-ptbr-ml

python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# Windows (PowerShell): .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -e ".[dev]"
```

Se quiser configurar variáveis opcionais (como `OLLAMA_HOST`, `OLLAMA_MODEL` ou `HF_TOKEN`), copie o arquivo de exemplo:

```bash
cp .env.example .env
```

---

## Uso dos CLIs

Todos os scripts possuem `--help` com a lista completa de argumentos:

### 1. Preparação do corpus humano (`prepare_human_corpus.py`)

Limpa, filtra e segmenta textos humanos em PT-BR para servir de base para geração de pares de treinamento:

```bash
python scripts/prepare_human_corpus.py --help
# Exemplo com diretório local de arquivos .txt:
python scripts/prepare_human_corpus.py --input-dir data/raw/textos --output data/processed/human_corpus.jsonl
# Exemplo coletando artigos da Wikipédia PT-BR:
python scripts/prepare_human_corpus.py --wikipedia-titles "Machado de Assis" "Clarice Lispector" --output data/processed/human_corpus.jsonl
```

### 2. Validação do dataset (`validate_dataset.py`)

Valida estrutura JSONL, campos obrigatórios, comprimentos, duplicatas e qualidade básica dos pares (opcionalmente exportando `train.jsonl` e `eval.jsonl` com `--output-dir`):

```bash
python scripts/validate_dataset.py --input data/examples/sample_pairs.jsonl --dry-run
# Para validar e exportar splits conversacionais:
python scripts/validate_dataset.py --input data/examples/sample_pairs.jsonl --output-dir data/processed
```

### 3. Avaliação do modelo (`evaluate_model.py`)

Executa testes de reescrita contra um modelo servido localmente (por padrão no Ollama) ou avalia saídas já presentes no JSONL (`--predictions-field`):

```bash
python scripts/evaluate_model.py --help
# Avaliação offline usando um campo já presente no JSONL:
python scripts/evaluate_model.py --input data/examples/sample_pairs.jsonl --predictions-field human_output
# Avaliação gerando reescritas via Ollama:
python scripts/evaluate_model.py --input data/examples/sample_pairs.jsonl --ollama-model humanizador-ptbr
```

### 4. Humanização em produção com pipeline v4/v6 (`humanizar` / `scripts/humanize.py`)

Executa o pipeline completo de `src/humanizador/pipeline.py` (`preprocess_ai_input` → **auto-chunking por parágrafos** → geração via Ollama com temperaturas progressivas → `postprocess_output` → `score_candidate` / `humanize_with_retry`), aceitando texto direto, arquivo `.txt` ou lote `.jsonl`:

```bash
humanizar --help
# Texto direto com exibição de métricas no stderr:
humanizar --text "Nesse contexto, cabe destacar dois pontos: - **Eficiência:** reduz custos em 20%." --show-metrics
# Equivalente via wrapper de script:
python scripts/humanize.py --text "Nesse contexto, cabe destacar dois pontos: - **Eficiência:** reduz custos em 20%." --show-metrics
# Processamento em lote (.jsonl) salvando em arquivo de saída:
humanizar --input data/examples/benchmark_ptbr.jsonl --output data/processed/humanized.jsonl --show-metrics
```

### 5. Publicação leve de metadados e Model Card no Hugging Face (`publish_hf_metadata.py`)

Atualiza apenas `system`, `template`, `params`, `Modelfile` e `README.md` no Hugging Face Hub sem reenviar os arquivos `.gguf`:

```bash
python scripts/publish_hf_metadata.py --dry-run   # Valida os 5 arquivos localmente
pip install huggingface_hub
python scripts/publish_hf_metadata.py             # Solicita HF_TOKEN via env ou getpass
```

---

## Treinamento no Google Colab Pro (L4/A100) — Pipeline v4 → v6

O pipeline **v4 → v6** foi calibrado para GPUs **NVIDIA L4 (24 GB)** ou **A100 (40/80 GB)** no Google Colab Pro, combinando **fontes 100% humanas revisadas (sem `FineWeb-2` bruto)**, **controle de viés de extensão (`0.82–1.18`)**, **DPO híbrido com rollback automático**, **exportação `Q8_0` / `Q4_K_M`** e **pipeline determinístico com auto-chunking (`src/humanizador/pipeline.py`)**:

1. **Gerar o dataset (`notebooks/01_gerar_dataset_colab_pro.ipynb`)**:
   - Coleta **5.000 blocos 100% humanos revisados** via Hugging Face (**zero `FineWeb-2` bruto**): **45% ENEM USP (`Apache 2.0`)** (`kamel-usp/aes_enem_dataset`, configs `JBCS2025`, `gradesThousand`, `PROPOR2024`, nota `>= 760`, sem parágrafo de proposta de intervenção), **35% Jornalismo PT-BR revisado** (`iara-project/news-articles-ptbr-dataset`) e **20% Wikipédia PT-BR longa** (`wikimedia/wikipedia`, `20231101.pt`, artigos `>= 800` palavras, atuando também como fallback automático).
   - Aplica filtros rigorosos (`strip_wiki_headings`, sem bullets markdown, sem cabeçalhos espúrios, `max_sentence_words <= 55`, `count_em_dashes <= 1`) e correção de razão de comprimento na `v6` (`0.82–1.18`).
   - Executa um **passo único no vLLM (`Qwen/Qwen3-14B-AWQ`, `non-thinking`)** com os 6 perfis de `AI_STRUCTURAL_REWRITE_PROMPTS` (**35% com bullets** + **65% discursivos/acadêmicos/corporativos/resumo**), exigindo reestruturação sintática profunda (`sequence_similarity <= 0.58`) preservando 100% dos fatos, números, datas, siglas, negações e termos técnicos.
   - Valida com filtro factual bidirecional (`check_factual_consistency=True`), faixa `0.20 <= sequence_similarity <= 0.58` e filtro anti-inversão de negação (`has_negation_mismatch`), salvando `raw_pairs.jsonl`, `train.jsonl` e `eval.jsonl` no Google Drive.

2. **Treinar (SFT + DPO híbrido) e exportar GGUF com segurança (`notebooks/02_treinar_unsloth_colab_pro.ipynb`)**:
   - **Etapa A (SFT)**: treina **`unsloth/Qwen3-8B`** (ou **`unsloth/Qwen3-4B`**) em **`bf16`** com **Unsloth**, LoRA `r=32`, `3` épocas, `lr=1.5e-4`, `warmup_ratio=0.08`, `eval_steps=40`, `EarlyStoppingCallback(patience=3)`, `enable_thinking=False` e `train_on_responses_only`.
   - **Etapa B (DPO híbrido com rollback automático)**: usa `src/humanizador/dpo.py` para combinar candidatos *on-policy* com *hard negatives* factuais (corrupção de números, inversão de negação, *oversummary*, títulos inventados e clichês de IA), fazendo rollback para o checkpoint SFT se as métricas piorarem.
   - Avalia automaticamente nos 20 textos de **`data/examples/benchmark_ptbr.jsonl`** (`temperature=0.75, top_p=0.90, top_k=40, repetition_penalty=1.10`) aplicando `postprocess_output` e exibindo todas as métricas (`pass_rate`, `avg_sequence_similarity`, `avg_sentence_length_std`, `spurious_heading_rate`, `avg_em_dash_count`, `avg_max_sentence_words`, `negation_mismatch_rate`).
   - Exporta o **GGUF** primeiro no disco local da VM (`/content/gguf_local`), valida tamanho `> 1 GB` e copia com segurança para `MyDrive/humanizador-ptbr-ml/gguf_v6/` (`Qwen3-8B-v6.Q8_0.gguf`, com suporte também a `gguf_v4/Qwen3-8B-v4.Q4_K_M.gguf`) com `os.sync()` + `drive.flush_and_unmount()` antes da desconexão.

3. **Testar interativamente com Gradio (`notebooks/03_testar_modelo_colab.ipynb`)**:
   - Baixa diretamente do Hugging Face (ou localiza no Drive `gguf_v6/` → `gguf_v4/` → `gguf_v3/` → `gguf_v2/` → `gguf_gguf/` → `gguf/`), sobe o **Ollama** com `ollama/Modelfile` (substituindo dinamicamente a linha `FROM` via regex) e abre a nova interface **Gradio** com código oculto via Colab forms, **upload `.txt`**, **botão copiar**, exemplos prontos e **`humanize_with_retry`** com auto-chunking.

---

## Inferência Local com Ollama (CLI `humanizar` / `Modelfile`)

Para textos longos (`.txt` / `.jsonl` com chunking automático e retry) você pode apontar a CLI direto para o modelo baixado via `hf.co/` ou criar um modelo local com o `ollama/Modelfile` (`ollama/Qwen3-8B-v6.Q8_0.gguf` por padrão, ou altere `FROM` para `./Qwen3-8B-v4.Q4_K_M.gguf`):

```bash
# Direto com o modelo baixado via hf.co/ (sem precisar montar Modelfile):
humanizar --ollama-model hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0 \
  --input relatorio_longo.txt --output relatorio_revisado.txt --show-metrics

# Ou criando o alias local via Modelfile:
ollama create humanizador-ptbr -f ollama/Modelfile
humanizar --text "Nesse contexto, a solução apresenta resultados significativos em 2026." --show-metrics
python scripts/evaluate_model.py --input data/examples/sample_pairs.jsonl --ollama-model humanizador-ptbr
```

---

## Testes e Lint

Execute os mesmos checks configurados no CI antes de enviar contribuições:

```bash
ruff check .
ruff format --check .
pytest -v
```

---

## Roadmap

- [x] **Fase 1**: Estrutura base do repositório open source, licença Apache 2.0, políticas de contribuição/segurança e CI (Ruff + Pytest + Gitleaks).
- [x] **Fase 2**: Biblioteca `src/humanizador`, scripts de preparação/validação/avaliação, exemplos de dataset e testes unitários.
- [x] **Fase 3**: Notebooks reproduzíveis para **Google Colab Pro** com **vLLM + Qwen3-14B** (geração de pares) e **Unsloth + `Qwen3-8B`/`Qwen3-4B`** (`bf16`, LoRA `r=32`, modo `non-thinking`, `train_on_responses_only` e exportação GGUF).
- [x] **Fase 4**: **`Modelfile`** otimizado para **Ollama**, suporte nativo a Qwen3 (`"think": false` e detecção de vazamento `<think>`) e guia de inferência/avaliação local.
- [x] **Fase 5 (v2)**: Dataset multidomínio com foco **60% escola/faculdade**, filtro factual bidirecional (números/siglas/cabeçalhos), benchmark de 20 textos (`benchmark_ptbr.jsonl`), exportação GGUF segura contra FUSE e Notebook 03 com **Gradio**.
- [x] **Fase 6 (v3)**: Dataset **100% escrito por humanos reais** (ENEM USP, Corpus Carolina, CC-News PT e Wikipédia longa), reescrita estrutural em passo único no vLLM (35% com bullets), filtro de distância estrutural (`0.20 <= sequence_similarity <= 0.68`) e métricas de **burstiness** (`sentence_length_std`).
- [x] **Fase 7 (v4)**: Dataset **100% humano revisado sem `FineWeb-2` bruto** (45% ENEM USP `>= 760` Apache 2.0, 35% Jornalismo PT-BR revisado, 20% Wikipédia longa `>= 800` palavras), `MAX_SIMILARITY=0.58`, filtro de inversão de negação, **DPO leve anti-título** pós-SFT, pipeline `src/humanizador/pipeline.py` e CLI `scripts/humanize.py`.
- [x] **Fase 8 (v5/v6 + HF Nativo)**: Auto-chunking por parágrafos (até 10.000+ palavras em `num_ctx 4096`), proteção contra viés de resumo (`0.82–1.18`), **DPO híbrido** (*on-policy* + *hard negatives* factuais) com rollback automático, exportação **`Q8_0`** (`8,11 GiB` / `8,71 GB` SI), UI Gradio aprimorada (upload `.txt`, copiar, exemplos), arquivos nativos **`ollama/hf/{system,template,params}`**, CLI instalada **`humanizar`** e testes de sincronismo.

---

## Fontes de Dados, Licenças e Atribuição

- **[`kamel-usp/aes_enem_dataset`](https://huggingface.co/datasets/kamel-usp/aes_enem_dataset)** — **Apache 2.0** (USP / KAMEL).
- **[`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.pt`)** — **CC BY-SA 4.0** / GFDL (atribuição: *© Contribuidores da Wikipédia em português*).
- **[`iara-project/news-articles-ptbr-dataset`](https://huggingface.co/datasets/iara-project/news-articles-ptbr-dataset)** — licença **não declarada explicitamente** no Dataset Card do Hugging Face (utilizado apenas como referência estilística na geração de pares sintéticos; nenhum texto original do corpus é redistribuído neste repositório).

---

## Contribuição e Segurança

- Leia o [CONTRIBUTING.md](CONTRIBUTING.md) para detalhes sobre setup, padrões de código e regras de licença aberta para datasets (apenas CC BY-SA / Domínio Público, 100% PT-BR).
- Consulte [SECURITY.md](SECURITY.md) para reporte responsável de vulnerabilidades e boas práticas com credenciais.

---

## Licença

Distribuído sob a licença **Apache License 2.0**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
