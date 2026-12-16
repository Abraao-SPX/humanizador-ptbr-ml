# humanizador-ptbr-ml

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CI](https://img.shields.io/github/actions/workflow/status/Abraao-SPX/humanizador-ptbr-ml/ci.yml?branch=main&label=CI)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)

Pipeline open source de **curadoria de dados, validação, fine-tuning e avaliação** de modelos de linguagem (LLMs) para **reescrita natural e humanização de textos em Português Brasileiro (PT-BR)**, baseado em **`Qwen2.5-7B-Instruct` + Unsloth + Google Colab Pro + Ollama**.

---

## Por que este projeto existe?

Treinar um modelo local de reescrita/humanização em PT-BR costuma falhar pelos mesmos problemas clássicos:

- **Ruído de scraping e baixa qualidade textual**: textos cheios de artefatos de HTML, listas quebradas, traduções literais ou trechos fora de domínio degradam a fluidez do modelo.
- **Overfitting em poucos exemplos sintéticos**: repetir padrões rígidos gera textos artificiais, com perda de fidelidade semântica e alucinações.
- **Chat template incorreto**: formatar prompts fora do template nativo do modelo base (`Qwen2.5-7B-Instruct`) causa respostas truncadas, repetição de tokens de parada ou queda drástica de qualidade na inferência.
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
│       └── sample_pairs.jsonl      # Amostra versionada no formato de treino/validação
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
- [ ] **Fase 3**: Notebooks reproduzíveis para **Google Colab Pro** com **Unsloth** + **`Qwen2.5-7B-Instruct`** (QLoRA, chat template nativo, `train_on_responses_only` e exportação GGUF).
- [ ] **Fase 4**: **`Modelfile`** otimizado para **Ollama**, guia de inferência local e benchmark comparativo pré/pós fine-tuning.

---

## Contribuição e Segurança

- Leia o [CONTRIBUTING.md](CONTRIBUTING.md) para detalhes sobre setup, padrões de código e regras de licença aberta para datasets (apenas CC BY-SA / Domínio Público, 100% PT-BR).
- Consulte [SECURITY.md](SECURITY.md) para reporte responsável de vulnerabilidades e boas práticas com credenciais.

---

## Licença

Distribuído sob a licença **Apache License 2.0**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
