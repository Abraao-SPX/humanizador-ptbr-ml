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

# Humanizador PT-BR — `Qwen3-8B` (GGUF: `v4 Q4_K_M` + `v6 Q8_0`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Abraao-SPX/humanizador-ptbr-ml/blob/main/notebooks/03_testar_modelo_colab.ipynb)

Modelo open source (`Apache 2.0`) ajustado a partir do **`Qwen/Qwen3-8B`** (SFT + DPO via **Unsloth**) para **reescrever textos gerados por IA em Português Brasileiro (PT-BR) natural, fluido e direto**, preservando integralmente fatos, números, datas, siglas, negações e termos técnicos.

- **Repositório de código, pipeline, testes e notebooks:** [Abraao-SPX/humanizador-ptbr-ml](https://github.com/Abraao-SPX/humanizador-ptbr-ml)
- **Modo de operação:** `non-thinking` (`enable_thinking=False`) — respostas diretas sem blocos `<think>`

### Qual versão escolher?

| Arquivo GGUF | Precisão | Tamanho | VRAM recomendada | Quando usar |
| :--- | :---: | :---: | :---: | :--- |
| **`Qwen3-8B-v4.Q4_K_M.gguf`** | 4-bit | `4,68 GB` | `>= 6–8 GB` | **Versão leve** — ideal para PCs/notebooks locais com GPU de 8 GB ou uso rápido via Ollama |
| **`Qwen3-8B-v6.Q8_0.gguf`** | 8-bit | `8,11 GB` | `>= 10–12 GB` (ou **Colab grátis T4 15 GB**) | **Alta fidelidade** — `pass_rate 80%` raw, `97,9%` de preservação de extensão, `0` clichês e `-26,6 p.p.` de detecção vs 4-bit |

---

## Como rodar de graça no Google Colab (para PCs fracos / sem GPU)

Não tem placa de vídeo ou está em um PC fraco? Você pode rodar tanto o **`Q4_K_M` (~6 GB VRAM)** quanto o **`Q8_0` (~10 GB VRAM)** **100% de graça na GPU T4 (15 GB) do Google Colab** sem instalar nada no seu computador:

1. Clique no botão **[Open In Colab](https://colab.research.google.com/github/Abraao-SPX/humanizador-ptbr-ml/blob/main/notebooks/03_testar_modelo_colab.ipynb)** acima.
2. No Colab, vá em **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4**.
3. Escolha `MODEL_VARIANT = "Q8_0"` (máxima fidelidade) ou `"Q4_K_M"` (mais rápido) e clique em **Executar tudo** — o notebook baixa direto do Hugging Face, sobe o Ollama na nuvem e abre uma interface web (Gradio) pronta para usar!

---

## Como usar localmente em 1 comando (Ollama)

```bash
# Versão leve (Q4_K_M - 4,68 GB)
ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q4_K_M

# Versão alta fidelidade (Q8_0 - 8,11 GB)
ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0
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

## Novos Benchmarks (`v6 Q8_0` vs `Q4_K_M` e Textos Longos até 10.000 Palavras)

### 1. Comparativo `Q4_K_M` vs `Q8_0` na `v6` (5 temas: Tecnologia, Saúde, Economia, Direito e Educação)

Na **`v6`** (dataset unificado com `0,0%` de viés de resumo + DPO híbrido *on-policy* + *hard negatives* factuais), o benchmark *raw* (20 textos sem retry) subiu de `75,0%` (`v4`) para **`80,0%`**, com **`97,9%`** de preservação de extensão e **`0,00`** clichês. Na comparação direta de quantização nos mesmos 5 temas (`200` a `5.000` palavras):

| Caso (Tema) | `v6 Q4_K_M` (`4,68 GB`) | **`v6 Q8_0` (`8,11 GB`)** | Diferença (`Q8_0` vs `Q4_K_M`) |
| :--- | :---: | :---: | :---: |
| **`200w` (Tecnologia)** | `0,0%` IA | **`0,0%` IA** (`0` clichês) | Empate em `0,0%` IA |
| **`500w` (Saúde)** | `96,6%` IA | **`14,4%` IA** (`Human Written`) | **`-82,2 p.p.`** |
| **`1.000w` (Economia)** | `27,8%` IA | **`24,2%` IA** (`0` clichês) | **`-3,6 p.p.`** |
| **`3.000w` (Direito)** | `65,4%` IA | **`37,3%` IA** (`100%` números) | **`-28,1 p.p.`** |
| **`5.000w` (Educação)** | `65,9%` IA | **`46,4%` IA** (`100%` números) | **`-19,5 p.p.`** |
| **Média nos 5 temas** | `51,1%` IA | **`24,5%` IA** | **`-26,6 p.p.` a favor do `Q8_0`** |

- **`0` alucinações numéricas em 100% dos 10 testes** (`Q4_K_M` e `Q8_0`).

### 2. Validação de Textos Longos com Chunking Automático (`500` a `10.025` palavras, `num_ctx 4096`)

| Tamanho de entrada | Pico de tokens (`num_ctx 4096`) | Números preservados | **ZeroGPT (% IA)** | Veredito |
| :--- | :---: | :---: | :---: | :--- |
| **`500` palavras** (`1` bloco) | `2.350 / 4.096` | `92,3%` | **`0,0%`** | **Human Written** |
| **`1.500` palavras** (`2` blocos) | `2.958 / 4.096` | `97,0%` | **`2,0%`** | **Human Written** |
| **`3.000` palavras** (`4` blocos) | `2.973 / 4.096` | **`100%`** | **`6,52%`** | **Human Written** |
| **`10.025` palavras** (`14` blocos) | `2.956 / 4.096` | **`100%`** | **`3,54%`** *(5 fatias)* | **Human Written** |

---

## Limitações e Uso Responsável

- Por ser um modelo de **8B parâmetros quantizado em 4-bit (`Q4_K_M`)**, textos altamente técnicos podem ocasionalmente sofrer pequenas imprecisões pontuais; recomenda-se uma revisão humana rápida antes de publicação ou entrega final.
- Este projeto tem foco em **melhoria de fluidez, clareza e naturalidade editorial em Português do Brasil**, preservando o conteúdo factual original.

---

## Licença

Distribuído sob a licença **Apache 2.0**, compatível com o modelo base `Qwen/Qwen3-8B`.
