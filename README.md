# humanizador-ptbr-ml

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Abraao-SPX/humanizador-ptbr-ml/ci.yml?branch=main&label=CI)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Qwen3--8B%20GGUF-FFD21E.svg?logo=huggingface&logoColor=black)](https://huggingface.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abraao-SPX/humanizador-ptbr-ml/blob/main/notebooks/03_testar_modelo_colab.ipynb)

> **Teste agora em 1 comando (Ollama):**
> ```bash
> ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q4_K_M   # Leve (4,68 GB, GPU 8 GB)
> ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0     # Alta fidelidade (8,11 GB, GPU 12 GB+ / Colab T4)
> ```
>
> **PC fraco / sem GPU?** Clique em **Open In Colab** acima e rode **100% de graça na GPU T4 (15 GB)** do Google Colab (tanto `Q4_K_M` quanto `Q8_0` cabem com folga, sem precisar de Google Drive!).

Pipeline open source de **curadoria de dados, validação, fine-tuning e avaliação** de modelos de linguagem (LLMs) para **reescrita natural e humanização de textos em Português Brasileiro (PT-BR)**, baseado em **`Qwen3-8B`** (`unsloth/Qwen3-8B`, com opção leve `unsloth/Qwen3-4B`) + **Unsloth + Google Colab Pro + Ollama**.

O pipeline utiliza o **`Qwen3`** em modo **`non-thinking`** (`enable_thinking=False` no treino/chat template e `"think": false` no Ollama), garantindo respostas diretas e naturais em PT-BR sem blocos de raciocínio `<think>...</think>`.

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
│       └── ci.yml                  # Lint (Ruff), testes (Pytest) e scan de segredos (Gitleaks)
├── data/
│   └── examples/
│       ├── benchmark_ptbr.jsonl    # Benchmark (20 textos: escola, faculdade, TCC, bullets e multidomínio)
│       └── sample_pairs.jsonl      # Amostra versionada no formato de treino/validação
├── docs/
│   └── HF_MODEL_CARD.md            # Model Card oficial publicado no Hugging Face Hub
├── notebooks/
│   ├── 01_gerar_dataset_colab_pro.ipynb   # Dataset v4 100% humano revisado (sem FineWeb-2) + vLLM Qwen3-14B
│   ├── 02_treinar_unsloth_colab_pro.ipynb # Fine-tuning v4 Qwen3-8B/4B (SFT + DPO leve) + benchmark + GGUF seguro
│   ├── 03_testar_modelo_colab.ipynb       # Teste interativo v4 no Colab (Ollama GGUF + humanize_with_retry + Gradio)
│   └── 04_publicar_huggingface_colab.ipynb # Publicação em CPU (0 GPU) do GGUF v4 + Model Card no Hugging Face Hub
├── ollama/
│   └── Modelfile                   # Configuração pronta v4 para criar o modelo local no Ollama
├── scripts/
│   ├── prepare_human_corpus.py     # Limpeza e preparação de corpus humano em PT-BR
│   ├── validate_dataset.py         # Validação de schema, qualidade e estatísticas do JSONL
│   ├── evaluate_model.py           # Avaliação de saídas do modelo (ex.: via Ollama)
│   └── humanize.py                 # CLI de produção v4 (preprocess + retry guiado por métricas + postprocess)
├── src/
│   └── humanizador/                # Biblioteca principal (prompts, filters, dataset, evaluate, pipeline)
├── tests/                          # Suíte de testes unitários com Pytest
├── .env.example                    # Variáveis de ambiente opcionais (Ollama / HF)
├── .gitignore
├── CONTRIBUTING.md
├── LICENSE                         # Apache License 2.0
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

### 4. Humanização em produção com pipeline v4 (`humanize.py`)

Executa o pipeline completo de `src/humanizador/pipeline.py` (`preprocess_ai_input` → geração via Ollama com temperaturas progressivas → `postprocess_output` → `score_candidate` / `humanize_with_retry`), aceitando texto direto, arquivo `.txt` ou lote `.jsonl`:

```bash
python scripts/humanize.py --help
# Texto direto com exibição de métricas no stderr:
python scripts/humanize.py --text "Nesse contexto, cabe destacar dois pontos: - **Eficiência:** reduz custos em 20%." --show-metrics
# Processamento em lote (.jsonl) salvando em arquivo de saída:
python scripts/humanize.py --input data/examples/benchmark_ptbr.jsonl --output data/processed/humanized.jsonl --show-metrics
```

---

## Treinamento no Google Colab Pro (L4/A100) — Pipeline v4

O pipeline **v4** foi calibrado para GPUs **NVIDIA L4 (24 GB)** ou **A100 (40/80 GB)** no Google Colab Pro, elevando a qualidade do corpus com **fontes 100% humanas revisadas (sem `FineWeb-2` bruto)**, **limite estrito de similaridade (`0.20 <= sequence_similarity <= 0.58`)**, **DPO leve anti-título pós-SFT** e **pipeline determinístico de inferência com retry (`src/humanizador/pipeline.py`)**:

1. **Gerar o dataset v4 (`notebooks/01_gerar_dataset_colab_pro.ipynb`)**:
   - Coleta **5.000 blocos 100% humanos revisados** via Hugging Face (**zero `FineWeb-2` bruto**): **45% ENEM USP (`MIT`)** (`kamel-usp/aes_enem_dataset`, configs `JBCS2025`, `gradesThousand`, `PROPOR2024`, nota `>= 760`, sem parágrafo de proposta de intervenção), **35% Jornalismo PT-BR revisado** (`iara-project/news-articles-ptbr-dataset`) e **20% Wikipédia PT-BR longa** (`wikimedia/wikipedia`, `20231101.pt`, artigos `>= 800` palavras, atuando também como fallback automático).
   - Aplica filtros rigorosos v4 em todos os blocos (`strip_wiki_headings`, sem bullets markdown, sem cabeçalhos espúrios, `max_sentence_words <= 55`, `count_em_dashes <= 1`).
   - Executa um **passo único no vLLM (`Qwen/Qwen3-14B-AWQ`, `non-thinking`)** com os 6 perfis de `AI_STRUCTURAL_REWRITE_PROMPTS` (**35% com bullets** + **65% discursivos/acadêmicos/corporativos/resumo**), exigindo reestruturação sintática profunda (`sequence_similarity <= 0.58`) preservando 100% dos fatos, números, datas, siglas, negações e termos técnicos.
   - Valida com filtro factual bidirecional (`check_factual_consistency=True`), faixa `0.20 <= sequence_similarity <= 0.58` e filtro anti-inversão de negação (`has_negation_mismatch`), salvando `raw_pairs.jsonl`, `train.jsonl` e `eval.jsonl` em `MyDrive/humanizador-ptbr-ml/data_v4/`.

2. **Treinar (SFT + DPO leve) e exportar GGUF com segurança (`notebooks/02_treinar_unsloth_colab_pro.ipynb`)**:
   - **Etapa A (SFT)**: treina **`unsloth/Qwen3-8B`** (ou **`unsloth/Qwen3-4B`**) em **`bf16`** com **Unsloth**, LoRA `r=32`, `3` épocas, `lr=1.5e-4`, `warmup_ratio=0.08`, `eval_steps=40`, `EarlyStoppingCallback(patience=3)`, `enable_thinking=False` e `train_on_responses_only`.
   - **Etapa B (DPO leve anti-título)**: constrói até `400` pares de preferência pós-SFT (`RUN_DPO=True`, `lr=5e-6`, `beta=0.1`, 1 época) penalizando título curto inventado na 1ª linha, cópia preguiçosa da entrada e clichês de IA com travessão (protegido por `try/except` para máxima resiliência).
   - Avalia automaticamente nos 20 textos de **`data/examples/benchmark_ptbr.jsonl`** (`temperature=0.75, top_p=0.90, top_k=40, repetition_penalty=1.10`) aplicando `postprocess_output` e exibindo todas as métricas v4 (`pass_rate`, `avg_sequence_similarity`, `avg_sentence_length_std`, `spurious_heading_rate`, `avg_em_dash_count`, `avg_max_sentence_words`, `negation_mismatch_rate`).
   - Exporta o **GGUF (`q4_k_m`)** primeiro no disco local da VM (`/content/gguf_local`), valida tamanho `> 1 GB` e copia com segurança para `MyDrive/humanizador-ptbr-ml/gguf_v4/` (`Qwen3-8B-v4.Q4_K_M.gguf`) com `os.sync()` + `drive.flush_and_unmount()` antes da desconexão.

3. **Testar interativamente com Gradio v4 (`notebooks/03_testar_modelo_colab.ipynb`)**:
   - Localiza automaticamente o `.gguf` (`gguf_v4/` → `gguf_v3/` → `gguf_v2/` → `gguf_gguf/` → `gguf/`), sobe o **Ollama** com `ollama/Modelfile` (ou aciona fallback automático para `transformers` + `bitsandbytes` 4-bit) e usa **`humanize_with_retry`** (`src/humanizador/pipeline.py`) tanto no teste rápido quanto na interface **Gradio** (`share=True`), exibindo tentativas usadas, score e todas as métricas v4.

---

## Inferência Local com Ollama

Com o arquivo `.gguf` exportado posicionado conforme o `ollama/Modelfile` (`MyDrive/humanizador-ptbr-ml/gguf_v4/` → `ollama/humanizador-ptbr-q4_k_m.gguf`), crie o modelo local, humanize textos com o pipeline v4 (`scripts/humanize.py`) e valide as saídas com a CLI de avaliação:

```bash
ollama create humanizador-ptbr -f ollama/Modelfile
python scripts/humanize.py --text "Nesse contexto, a solução apresenta resultados significativos em 2026." --show-metrics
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
- [x] **Fase 3**: Notebooks reproduzíveis para **Google Colab Pro** com **vLLM + Qwen3-14B** (geração de pares) e **Unsloth + `Qwen3-8B`/`Qwen3-4B`** (`bf16`, LoRA `r=32`, modo `non-thinking`, `train_on_responses_only` e exportação GGUF `q4_k_m`).
- [x] **Fase 4**: **`Modelfile`** otimizado para **Ollama**, suporte nativo a Qwen3 (`"think": false` e detecção de vazamento `<think>`) e guia de inferência/avaliação local.
- [x] **Fase 5 (v2)**: Dataset multidomínio com foco **60% escola/faculdade**, filtro factual bidirecional (números/siglas/cabeçalhos), benchmark de 20 textos (`benchmark_ptbr.jsonl`), exportação GGUF segura contra FUSE e Notebook 03 com **Gradio**.
- [x] **Fase 6 (v3)**: Dataset **100% escrito por humanos reais** (ENEM USP, Corpus Carolina, CC-News PT e Wikipédia longa), reescrita estrutural em passo único no vLLM (35% com bullets), filtro de distância estrutural (`0.20 <= sequence_similarity <= 0.68`) e métricas de **burstiness** (`sentence_length_std`).
- [x] **Fase 7 (v4)**: Dataset **100% humano revisado sem `FineWeb-2` bruto** (45% ENEM USP `>= 760` MIT, 35% Jornalismo PT-BR revisado, 20% Wikipédia longa `>= 800` palavras), `MAX_SIMILARITY=0.58`, filtro de inversão de negação, **DPO leve anti-título** pós-SFT, pipeline `src/humanizador/pipeline.py` (`preprocess_ai_input`, `postprocess_output`, `humanize_with_retry`) e CLI `scripts/humanize.py`.

---

## Contribuição e Segurança

- Leia o [CONTRIBUTING.md](CONTRIBUTING.md) para detalhes sobre setup, padrões de código e regras de licença aberta para datasets (apenas CC BY-SA / Domínio Público, 100% PT-BR).
- Consulte [SECURITY.md](SECURITY.md) para reporte responsável de vulnerabilidades e boas práticas com credenciais.

---

## Licença

Distribuído sob a licença **Apache License 2.0**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
