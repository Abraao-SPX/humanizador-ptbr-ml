---
license: apache-2.0
language:
- pt
base_model: Qwen/Qwen3-8B
tags:
- gguf
- ollama
- qwen3
- pt-br
- portuguese
- text-rewriting
- humanizer
- unsloth
- dpo
- sft
library_name: gguf
pipeline_tag: text-generation
---

# Humanizador PT-BR — `Qwen3-8B-v4` (GGUF)

Modelo open source (`Apache 2.0`) ajustado a partir do **`Qwen/Qwen3-8B`** (SFT + DPO via **Unsloth**) para **reescrever textos gerados por IA em Português Brasileiro (PT-BR) natural, fluido e direto**, preservando integralmente fatos, números, datas, siglas, negações e termos técnicos.

- **Repositório de código, pipeline, testes e notebooks:** [Abraao-SPX/humanizador-ptbr-ml](https://github.com/Abraao-SPX/humanizador-ptbr-ml)
- **Quantização publicada:** `Q4_K_M` (`4,68 GB`) — compatível com **Ollama** e **llama.cpp**
- **Modo de operação:** `non-thinking` (`enable_thinking=False`) — respostas diretas sem blocos `<think>`

---

## Como usar em 1 comando (Ollama)

```bash
ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf
```

Ou criando um modelo local com o `Modelfile` oficial deste repositório (já calibrado com `SYSTEM_PROMPT` v4, template ChatML `non-thinking` e `temperature 0.75`):

```bash
ollama create humanizador-ptbr -f Modelfile
ollama run humanizador-ptbr "Nesse contexto, a energia solar cresceu 38% em 2025 no Brasil."
```

### Uso recomendado com pipeline inteligente (CLI do repositório)
Para resultados máximos (pré-processamento automático de listas com bullets `- **Tópico:**`, **chunking automático por parágrafos** para textos longos de até 10.000+ palavras dentro de `num_ctx 4096`, proteção contra encolhimento de palavras e *retry* automático caso a similaridade fique alta):

```bash
git clone https://github.com/Abraao-SPX/humanizador-ptbr-ml.git
cd humanizador-ptbr-ml
pip install -e .
python scripts/humanize.py --ollama-model humanizador-ptbr --text "Seu texto aqui..."
# Para documentos longos (ex: relatórios técnicos ou artigos), o chunking automático (padrão 550 palavras/bloco) entra em ação:
python scripts/humanize.py --ollama-model humanizador-ptbr --input relatorio_longo.txt --output relatorio_revisado.txt --show-metrics
```

---

## Como o modelo foi treinado (`v4`)

1. **Dataset 100% escrito por humanos reais revisados (`2.399` pares de elite em `data_v4/`):**
   - **ENEM USP (`MIT`)** (`kamel-usp/aes_enem_dataset`, nota `>= 760`, sem parágrafo de proposta de intervenção)
   - **Jornalismo PT-BR revisado** (`iara-project/news-articles-ptbr-dataset`)
   - **Wikipédia PT-BR longa** (`wikimedia/wikipedia`, `20231101.pt`, `>= 800` palavras, sem cabeçalhos)
   - Entradas sintéticas ("IA-ês") geradas em passo único com `Qwen/Qwen3-14B-AWQ` via `vLLM` (incluindo listas com bullets e estilos discursivos/acadêmicos) e filtradas rigorosamente:
     - Distância estrutural obrigatória: `0.20 <= sequence_similarity <= 0.58` (média final: `0.405`)
     - Fidelidade factual bidirecional (bloqueio de números, siglas e negações inventadas/invertidas)
     - Bloqueio de PT-PT, ES, FR, cabeçalhos espúrios, travessões excessivos e frases gigantes (`> 55` palavras)
2. **Etapa A — SFT (`bf16`, LoRA `r=32`, `train_on_responses_only`, `enable_thinking=False`):**
   - `EarlyStopping` restaurou o melhor checkpoint (`step 280`, `Validation Loss = 0.9450`).
3. **Etapa B — DPO Leve (`396` pares `chosen` vs `rejected`, `beta=0.1`, `lr=5e-6`):**
   - Penalizou diretamente títulos inventados na 1ª linha, cópia quase literal da entrada e clichês/travessões de IA (`rewards/accuracies = 100%`, `rewards/margins = 1.358`).

---

## Resultados Reais (Benchmark de 30 Textos de Faculdade)

Avaliação controlada em **30 textos discursivos reais de matérias universitárias** (Engenharia de Software, Gestão de Projetos, Redes, Banco de Dados, Segurança, Python, ML/IA, Cloud e LGPD) gerados pelo Gemini e testados um a um no **ZeroGPT**:

| Métrica (30 textos reais) | `v3` | **`v4` (+ DPO + Retry)** |
| :--- | :---: | :---: |
| **Média ZeroGPT** | `31,55%` | **`21,55%`** (-10,0 p.p.) |
| **Mediana ZeroGPT** | `0%` | **`0%`** |
| **Textos com `0%` (`Human written`)** | `17 / 30` (`56,7%`) | **`21 / 30` (`70,0%`)** |
| **Textos `< 50%` IA** | `21 / 30` (`70,0%`) | **`23 / 30` (`76,7%`)** |
| **Casos `98%–100%` IA** | `7 / 30` (`23,3%`) | **`2 / 30` (`6,7%`)** |
| **Títulos inventados** | `11 / 30` | **`0 / 30`** |
| **Travessões (`—`) / Clichês de IA** | Presentes | **`0,0` / `0,0`** |
| **Preservação de números originais** | `100%` | **`100%`** |

---

## Limitações e Uso Responsável

- Por ser um modelo de **8B parâmetros quantizado em 4-bit (`Q4_K_M`)**, textos altamente técnicos podem ocasionalmente sofrer pequenas imprecisões pontuais; recomenda-se uma revisão humana rápida antes de publicação ou entrega final.
- Este projeto tem foco em **melhoria de fluidez, clareza e naturalidade editorial em Português do Brasil**, preservando o conteúdo factual original.

---

## Licença

Distribuído sob a licença **Apache 2.0**, compatível com o modelo base `Qwen/Qwen3-8B`.
