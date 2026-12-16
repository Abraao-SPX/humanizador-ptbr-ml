# humanizador-ptbr-ml

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Abraao-SPX/humanizador-ptbr-ml/ci.yml?branch=main&label=CI)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)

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
├── notebooks/
│   ├── 01_gerar_dataset_colab_pro.ipynb   # Dataset v3 100% humano real + reescrita estrutural (vLLM + Qwen3-14B)
│   ├── 02_treinar_unsloth_colab_pro.ipynb # Fine-tuning v3 Qwen3-8B/4B com Unsloth + benchmark + GGUF seguro
│   └── 03_testar_modelo_colab.ipynb       # Teste interativo v3 no Colab (Ollama GGUF + fallback 4-bit + Gradio)
├── ollama/
│   └── Modelfile                   # Configuração pronta para criar o modelo local no Ollama
├── scripts/
│   ├── prepare_human_corpus.py     # Limpeza e preparação de corpus humano em PT-BR
│   ├── validate_dataset.py         # Validação de schema, qualidade e estatísticas do JSONL
│   └── evaluate_model.py           # Avaliação de saídas do modelo (ex.: via Ollama)
├── src/
│   └── humanizador/                # Biblioteca principal de curadoria, validação e avaliação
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

---

## Treinamento no Google Colab Pro (L4/A100) — Pipeline v3

O pipeline **v3** foi calibrado para GPUs **NVIDIA L4 (24 GB)** ou **A100 (40/80 GB)** no Google Colab Pro, evoluindo para um **dataset 100% escrito por humanos reais** (zero texto gerado por IA no `human_output`), **filtro de distância estrutural (`0.20 <= sequence_similarity <= 0.68`)** para eliminar reescritas rasas estilo copia-e-cola e **métricas de burstiness (`sentence_length_std`)**:

1. **Gerar o dataset v3 (`notebooks/01_gerar_dataset_colab_pro.ipynb`)**:
   - Coleta **5.000 blocos 100% humanos reais** via Hugging Face: **40% ENEM USP** (`kamel-usp/aes_enem_dataset`, nota `>= 720`, sem parágrafo de proposta de intervenção), **25% Corpus Carolina** (`carolina-c4ai/corpus-carolina`), **20% Jornalismo PT-BR** (`eduagarcia/cc_news_pt`) e **15% Wikipédia PT-BR longa** (`wikimedia/wikipedia`, `20231101.pt`, artigos `>= 600` palavras, com fallback automático para completar a meta).
   - Executa um **passo único no vLLM (`Qwen3-14B-AWQ`, `non-thinking`)** com os 6 perfis de `AI_STRUCTURAL_REWRITE_PROMPTS` (**35% com bullets** + **65% discursivos/acadêmicos/corporativos/resumo**), reestruturando profundamente a sintaxe e preservando 100% dos números, datas, siglas e termos técnicos.
   - Valida com filtro factual bidirecional (`check_factual_consistency=True`) e distância estrutural (`0.20 <= sequence_similarity <= 0.68`), salvando `raw_pairs.jsonl`, `train.jsonl` e `eval.jsonl` em `MyDrive/humanizador-ptbr-ml/data_v3/`.

2. **Treinar e exportar GGUF com segurança (`notebooks/02_treinar_unsloth_colab_pro.ipynb`)**:
   - Treina **`unsloth/Qwen3-8B`** (ou **`unsloth/Qwen3-4B`**) em **`bf16`** com **Unsloth**, LoRA `r=32`, `3` épocas, `lr=1.5e-4`, `warmup_ratio=0.08`, `eval_steps=40`, `EarlyStoppingCallback(patience=3)`, `enable_thinking=False` e `train_on_responses_only`.
   - Avalia automaticamente nos 20 textos de **`data/examples/benchmark_ptbr.jsonl`** (`temperature=0.85, top_p=0.90, top_k=40, repetition_penalty=1.10`) medindo `pass_rate`, `avg_sequence_similarity`, `avg_sentence_length_std` (burstiness), `markdown_bullets_rate`, `hallucinated_numbers_rate` e `avg_ai_cliche_count`.
   - Exporta o **GGUF (`q4_k_m`)** primeiro no disco local da VM (`/content/gguf_local`), valida tamanho `> 1 GB` e copia com segurança para `MyDrive/humanizador-ptbr-ml/gguf_v3/` (`Qwen3-8B-v3.Q4_K_M.gguf`) com `os.sync()` + `drive.flush_and_unmount()` antes da desconexão.

3. **Testar interativamente com Gradio (`notebooks/03_testar_modelo_colab.ipynb`)**:
   - Localiza automaticamente o `.gguf` (`gguf_v3/` → `gguf_v2/` → `gguf_gguf/` → `gguf/`), sobe o **Ollama** com `ollama/Modelfile` (ou aciona fallback automático para `transformers` + `bitsandbytes` 4-bit caso existam apenas safetensors) e abre uma interface **Gradio** (`share=True`) exibindo todas as métricas v3 (`sequence_similarity`, `sentence_length_std`, `has_markdown_bullets`, `hallucinated_numbers`, `ai_cliche_count`).

---

## Inferência Local com Ollama

Com o arquivo `.gguf` exportado posicionado conforme o `ollama/Modelfile`, crie o modelo local e valide as saídas com a CLI de avaliação (que envia `"think": false` automaticamente ao `/api/chat` e verifica vazamento de tags `<think>`):

```bash
ollama create humanizador-ptbr -f ollama/Modelfile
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

---

## Contribuição e Segurança

- Leia o [CONTRIBUTING.md](CONTRIBUTING.md) para detalhes sobre setup, padrões de código e regras de licença aberta para datasets (apenas CC BY-SA / Domínio Público, 100% PT-BR).
- Consulte [SECURITY.md](SECURITY.md) para reporte responsável de vulnerabilidades e boas práticas com credenciais.

---

## Licença

Distribuído sob a licença **Apache License 2.0**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
