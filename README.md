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
│       ├── benchmark_ptbr.jsonl    # Benchmark v2 (20 textos: escola, faculdade, TCC e multidomínio)
│       └── sample_pairs.jsonl      # Amostra versionada no formato de treino/validação
├── notebooks/
│   ├── 01_gerar_dataset_colab_pro.ipynb   # Dataset v2 em 2 passos (vLLM + Qwen3-14B, 60% escola/faculdade)
│   ├── 02_treinar_unsloth_colab_pro.ipynb # Fine-tuning v2 Qwen3-8B/4B com Unsloth + exportação GGUF segura
│   └── 03_testar_modelo_colab.ipynb       # Teste interativo no Colab (Ollama GGUF + fallback 4-bit + Gradio)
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

## Treinamento no Google Colab Pro (L4/A100) — Pipeline v2

O pipeline **v2** foi calibrado para GPUs **NVIDIA L4 (24 GB)** ou **A100 (40/80 GB)** no Google Colab Pro, com foco principal em **atividades escolares e universitárias (60%) + multidomínio (40%)** e **filtro factual bidirecional** (rejeição automática de números e siglas inventados, cabeçalhos espúrios e pontuação quebrada):

1. **Gerar o dataset v2 (`notebooks/01_gerar_dataset_colab_pro.ipynb`)**:
   - Coleta artigos longos da **Wikipédia PT-BR** (`>= 600` palavras, sem esboços nem subtítulos) e notícias abertas do **Wikinews PT** (CC BY 2.5).
   - Executa um pipeline em **2 passos no vLLM (`Qwen3-14B-AWQ`, `non-thinking`)** compondo **2.500 pares** (`60%` escola/faculdade, `15%` jornalismo aberto, `10%` Wikipédia longa limpa, `10%` gêneros práticos do dia a dia e `5%` baixa intervenção) com 7 estilos de entrada "IA-ês".
   - Valida com filtro factual bidirecional (`check_factual_consistency=True`) e salva `train.jsonl` e `eval.jsonl` em `MyDrive/humanizador-ptbr-ml/data_v2/`.

2. **Treinar e exportar GGUF com segurança (`notebooks/02_treinar_unsloth_colab_pro.ipynb`)**:
   - Treina **`unsloth/Qwen3-8B`** (ou **`unsloth/Qwen3-4B`**) em **`bf16`** com **Unsloth**, LoRA `r=32`, `2` épocas, `lr=1e-4`, `EarlyStoppingCallback`, `enable_thinking=False` e `train_on_responses_only`.
   - Avalia automaticamente no benchmark **`data/examples/benchmark_ptbr.jsonl`** (20 textos cobrindo escola, faculdade, TCC, e-mail, notícia, técnico e financeiro) medindo `pass_rate`, alucinação de números/siglas, cabeçalhos espúrios e clichês de IA.
   - Exporta o **GGUF (`q4_k_m`)** primeiro no disco local da VM (`/content/gguf_local`), valida tamanho `> 1 GB` e copia com segurança para `MyDrive/humanizador-ptbr-ml/gguf_v2/` com `os.sync()` + `drive.flush_and_unmount()` antes da desconexão.

3. **Testar interativamente com Gradio (`notebooks/03_testar_modelo_colab.ipynb`)**:
   - Localiza automaticamente o `.gguf` (`gguf_v2/` → `gguf_gguf/` → `gguf/`), sobe o **Ollama** com `ollama/Modelfile` (ou aciona fallback automático para `transformers` + `bitsandbytes` 4-bit caso existam apenas safetensors) e abre uma interface **Gradio** (`share=True`) com todas as métricas v2 em tempo real.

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

---

## Contribuição e Segurança

- Leia o [CONTRIBUTING.md](CONTRIBUTING.md) para detalhes sobre setup, padrões de código e regras de licença aberta para datasets (apenas CC BY-SA / Domínio Público, 100% PT-BR).
- Consulte [SECURITY.md](SECURITY.md) para reporte responsável de vulnerabilidades e boas práticas com credenciais.

---

## Licença

Distribuído sob a licença **Apache License 2.0**. Veja o arquivo [LICENSE](LICENSE) para mais detalhes.
