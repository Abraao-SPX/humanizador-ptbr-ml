---
license: apache-2.0
language:
- pt
base_model: Qwen/Qwen3-8B
datasets:
- kamel-usp/aes_enem_dataset
- iara-project/news-articles-ptbr-dataset
- wikimedia/wikipedia
tags:
- gguf
- ollama
- qwen3
- pt-br
- portuguese
- brazilian-portuguese
- text-rewriting
- paraphrase
- humanizer
- unsloth
- dpo
- sft
- lm-studio
- llama-cpp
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
| **`Qwen3-8B-v4.Q4_K_M.gguf`** | 4-bit | `4,68 GiB` (`5,03 GB` SI) | `>= 6–8 GB` | **Versão leve** — ideal para PCs/notebooks locais com GPU de 8 GB ou uso rápido via Ollama |
| **`Qwen3-8B-v6.Q8_0.gguf`** | 8-bit | `8,11 GiB` (`8,71 GB` SI) | `>= 10–12 GB` (ou **Colab grátis T4 15 GB**) | **Alta fidelidade** — `pass_rate 80%` raw, `97,9%` de preservação de extensão, `0` clichês e `-26,6 p.p.` de detecção vs 4-bit |

> **Por que `v4` no `Q4_K_M` e `v6` no `Q8_0`?** O `Q4_K_M` permanece na `v4` por entregar o melhor equilíbrio leve em 4-bit, enquanto o `Q8_0` traz a geração `v6` (correção de viés de comprimento/resumo + DPO híbrido *on-policy* e *hard negatives* factuais).

---

## Exemplo: Antes vs. Depois

> *Exemplo ilustrativo curado do repositório (`data/examples/sample_pairs.jsonl`), demonstrando o padrão de transformação esperado: remove clichês robóticos, melhora ritmo/naturalidade e preserva integralmente os dados factuais (`2024`, `320`, `75%`, `42%`, `4 horas`, `50 minutos`).*

**Antes (texto com tom típico de IA):**
> No cenário contemporâneo de engenharia de software, a adoção de testes automatizados consolidou-se como um pilar fundamental para a sustentabilidade de sistemas digitais. Em uma pesquisa realizada em 2024 com 320 equipes de desenvolvimento no Brasil, constatou-se que times com cobertura mínima de 75% nos módulos críticos reduziram em 42% a incidência de falhas em produção após cada nova entrega. Além disso, o tempo médio de recuperação de incidentes caiu de 4 horas para aproximadamente 50 minutos quando havia integração contínua ativa. Nesse contexto, investir em testes unitários e de integração deixa de representar um custo adicional e passa a configurar uma estratégia direta de previsibilidade operacional e economia de recursos ao longo do ciclo de vida da aplicação.

**Depois (PT-BR natural e direto):**
> Quem já precisou corrigir um bug urgente numa sexta-feira à noite sabe o valor real de uma boa suíte de testes automatizados. Um levantamento feito em 2024 com 320 equipes brasileiras de desenvolvimento mostrou que times que mantêm pelo menos 75% de cobertura nos módulos críticos enfrentam 42% menos falhas em produção depois de publicar atualizações. Com integração contínua rodando direito, o tempo médio para resolver um incidente também despencou: passou de 4 horas para cerca de 50 minutos. No dia a dia, escrever testes unitários e de integração não atrasa o projeto; pelo contrário, traz calma para o time, evita retrabalho caro e deixa cada deploy muito mais previsível.

---

## Como usar corretamente no Google Colab (grátis na GPU T4 — PC fraco / sem GPU)

Não tem placa de vídeo ou está em um PC fraco? Você pode rodar tanto o **`Q4_K_M` (~6 GB VRAM)** quanto o **`Q8_0` (~10 GB VRAM)** **100% de graça na GPU T4 (15 GB) do Google Colab**, sem instalar nada no seu computador e sem precisar de Google Drive:

1. Clique no botão **[Open In Colab](https://colab.research.google.com/github/Abraao-SPX/humanizador-ptbr-ml/blob/main/notebooks/03_testar_modelo_colab.ipynb)** acima.
2. No Colab, vá em **Ambiente de execução → Alterar o tipo de ambiente de execução → GPU T4** *(obrigatório — em CPU a inferência fica muito lenta)*.
3. No formulário da **Célula 1** (código oculto):
   - Escolha `MODEL_VARIANT = "Q8_0"` *(padrão, máxima fidelidade)* ou `"Q4_K_M"` *(mais rápido)*.
   - Mantenha `USE_GOOGLE_DRIVE = False` para baixar direto do Hugging Face sem precisar montar o Drive.
4. Clique em **Ambiente de execução → Executar tudo** (`Ctrl+F9`) e aguarde cerca de **2 a 4 minutos** na primeira execução.
5. Ao final, abra o link público **`https://....gradio.live`** exibido na última célula (ou use a interface embutida no próprio Colab).
6. **Envie corretamente:** cole **somente o texto original** (sem prefixos como *"humanize o texto abaixo:"*) ou faça upload de um arquivo **`.txt`**. Para textos longos (`1.000` a `10.000+` palavras), o **chunking automático** (`550` palavras/bloco, ajustável em *Configurações avançadas*) já cuida da divisão sem estourar o contexto. Clique em **✨ Humanizar Texto** e use o botão copiar.
7. Ao terminar, vá em **Ambiente de execução → Desconectar e excluir ambiente de execução** para economizar sua cota gratuita de GPU T4.

---

## Como usar corretamente no PC (Windows, Linux e macOS)

### Requisitos recomendados de hardware

| Versão | Arquivo | VRAM (GPU) | RAM (se rodar em CPU) |
| :--- | :---: | :---: | :---: |
| **Leve (4-bit)** | `Q4_K_M` (`4,68 GiB` / `5,03 GB` SI) | `>= 6–8 GB` | `>= 8–12 GB` |
| **Alta fidelidade (8-bit)** | `Q8_0` (`8,11 GiB` / `8,71 GB` SI) | `>= 10–12 GB` | `>= 16 GB` |

### Opção 1 — Ollama em 1 comando (mais fácil)

Instale o Ollama em [ollama.com/download](https://ollama.com/download). Este repositório já inclui os arquivos nativos **`system`**, **`template`** e **`params`**, portanto os comandos `hf.co/` carregam automaticamente o `SYSTEM_PROMPT`, o template ChatML em modo `non-thinking` (`<think>\n\n</think>\n\n`) e os parâmetros calibrados (`temperature 0.75`, `top_p 0.90`, `top_k 40`, `repeat_penalty 1.10`, `num_ctx 4096`):

```bash
# Versão alta fidelidade (Q8_0 - 8,11 GiB / 8,71 GB SI)
ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0

# Versão leve (Q4_K_M - 4,68 GiB / 5,03 GB SI)
ollama run hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q4_K_M
```

**4 cuidados essenciais ao usar no terminal do Ollama:**
1. **Não escreva saudações nem instruções** (como *"reescreva isso:"* ou *"oi"*) — cole **apenas o texto**; o `system` prompt já está configurado nativamente.
2. **Textos com vários parágrafos:** digite `"""` + `Enter`, cole todo o texto, digite `"""` + `Enter` novamente — assim o terminal não envia cada parágrafo separado pela metade.
3. **Limpe o histórico entre textos diferentes:** digite `/clear` antes de enviar um novo texto para não acumular contexto anterior e desperdiçar a janela de `4096` tokens.
4. **Limite por envio no chat direto:** mantenha até **~600–800 palavras** por envio; acima disso, use a Opção 2 (CLI com chunking automático).

Ou, se preferir baixar o `.gguf` manualmente e usar o `Modelfile` oficial deste repositório (por padrão aponta para `./Qwen3-8B-v6.Q8_0.gguf`; para 4-bit, troque a linha `FROM` para `./Qwen3-8B-v4.Q4_K_M.gguf`):

```bash
ollama create humanizador-ptbr -f Modelfile
ollama run humanizador-ptbr "Nesse contexto, a energia solar cresceu 38% em 2025 no Brasil."
```

### Opção 2 — Pipeline completo no PC (textos longos `.txt`, chunking automático + retry)

Para resultados máximos em artigos, TCCs e relatórios longos (`1.000` a `10.000+` palavras): pré-processamento automático de listas com bullets (`- **Tópico:**`), **chunking automático por parágrafos** dentro de `num_ctx 4096`, proteção contra encolhimento de palavras e *retry* guiado por métricas:

```bash
git clone https://github.com/Abraao-SPX/humanizador-ptbr-ml.git
cd humanizador-ptbr-ml
pip install -e .

# Usando direto o modelo hf.co já baixado pelo Ollama:
humanizar --ollama-model hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0 --text "Seu texto aqui..."
# Arquivo longo (.txt) com métricas de qualidade no terminal:
humanizar --ollama-model hf.co/Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf:Q8_0 --input relatorio_longo.txt --output relatorio_revisado.txt --show-metrics
# Equivalente via script (caso prefira sem o alias):
python scripts/humanize.py --ollama-model humanizador-ptbr --input relatorio_longo.txt --output relatorio_revisado.txt --show-metrics
```

### Opção 3 — Interface gráfica no PC (LM Studio) ou `llama.cpp` (`llama-server`)

Para obter o mesmo comportamento fora do Ollama:
1. No **LM Studio**, busque `Abraao-SPX/humanizador-ptbr-qwen3-8b-gguf` e baixe `Q8_0` ou `Q4_K_M`.
2. **System Prompt (obrigatório):** copie exatamente o conteúdo do arquivo [`system`](system) deste repositório para o campo *System Prompt*.
3. **Modo `non-thinking`:** desative raciocínio/thinking (no `llama-server`, passe `--reasoning-budget 0`; no chat template, mantenha `<think>\n\n</think>\n\n` no turno do assistente).
4. **Parâmetros recomendados:** `Context Length 4096`, `temperature 0.75`, `top_p 0.90`, `top_k 40`, `repeat_penalty 1.10`.
5. Abra um **novo chat** a cada texto diferente e envie somente o texto original.

```bash
# Exemplo com llama-server (llama.cpp)
llama-server -m Qwen3-8B-v6.Q8_0.gguf -c 4096 --reasoning-budget 0 \
  --temp 0.75 --top-p 0.90 --top-k 40 --repeat-penalty 1.10
```

---

## Como o modelo foi treinado (`v4` → `v6`)

### Base `v4` (`Qwen3-8B-v4.Q4_K_M.gguf`)
1. **Dataset 100% escrito por humanos reais revisados (`2.399` pares de elite em `data_v4/`):**
   - **ENEM USP (`Apache 2.0`)** (`kamel-usp/aes_enem_dataset`, nota `>= 760`, sem parágrafo de proposta de intervenção)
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

### Evolução `v6` (`Qwen3-8B-v6.Q8_0.gguf`)
- **Correção do viés de comprimento/resumo no dataset:** filtro de razão de palavras `0.82–1.18`, eliminando o viés de encurtamento (`0,0%` de viés de resumo).
- **DPO híbrido com rollback automático:** combina candidatos *on-policy* com *hard negatives* factuais (corrupção numérica, inversão de negação e *oversummary*), com rollback automático caso o DPO piore as métricas do checkpoint SFT.
- **Exportação em 8-bit (`Q8_0`, `8,11 GiB` / `8,71 GB` SI):** preserva a calibração da reescrita com queda drástica de detecção em textos médios e longos em comparação ao 4-bit.

---

## Resultados Reais (Benchmark de 30 Textos de Faculdade)

Avaliação controlada em **30 textos discursivos reais de matérias universitárias** (Engenharia de Software, Gestão de Projetos, Redes, Banco de Dados, Segurança, Python, ML/IA, Cloud e LGPD) gerados pelo Gemini e testados um a um no **ZeroGPT**:

| Métrica (30 textos reais) | `v3` | `v4 Q4_K_M` *(raw, sem retry)* | **`v4 Q4_K_M` (+ DPO + Retry)** |
| :--- | :---: | :---: | :---: |
| **Média ZeroGPT** | `31,55%` | — | **`21,55%`** (-10,0 p.p.) |
| **Mediana ZeroGPT** | `0%` | — | **`0%`** |
| **Textos com `0%` (`Human written`)** | `17 / 30` (`56,7%`) | — | **`21 / 30` (`70,0%`)** |
| **Textos `< 50%` IA** | `21 / 30` (`70,0%`) | — | **`23 / 30` (`76,7%`)** |
| **Casos `98%–100%` IA** | `7 / 30` (`23,3%`) | — | **`2 / 30` (`6,7%`)** |
| **Títulos inventados** | `11 / 30` | — | **`0 / 30`** |
| **Travessões (`—`) / Clichês de IA** | Presentes | — | **`0,0` / `0,0`** |
| **Preservação de números originais** | `100%` | `96,2%` | **`100%`** |
| **Números inventados** | — | `10%` | **`0%`** |

> **Nota sobre `raw` vs pipeline:** os números de `v4 Q4_K_M (raw, sem retry)` refletem a geração em passo único sem `humanize_with_retry`. Já o `100%` de preservação de números, `0%` de números inventados e `0/30` títulos inventados vêm da combinação de **DPO + validador com retry (até 3x)**. Os indicadores de ZeroGPT acima foram avaliados exclusivamente com o pipeline completo (`—` indica métrica não coletada isoladamente em passo único).

---

## Novos Benchmarks (`v6 Q8_0` vs `Q4_K_M` e Textos Longos até 10.000 Palavras)

### 1. Comparativo `Q4_K_M` vs `Q8_0` na `v6` (5 temas: Tecnologia, Saúde, Economia, Direito e Educação)

Na **`v6`** (dataset unificado com `0,0%` de viés de resumo + DPO híbrido *on-policy* + *hard negatives* factuais), o benchmark *raw* (20 textos sem retry) subiu de `75,0%` (`v4`) para **`80,0%`**, com **`97,9%`** de preservação de extensão e **`0,00`** clichês. Na comparação direta de quantização nos mesmos 5 temas (`200` a `5.000` palavras):

| Caso (Tema) | `v6 Q4_K_M` (`4,68 GiB` / `5,03 GB` SI) | **`v6 Q8_0` (`8,11 GiB` / `8,71 GB` SI)** | Diferença (`Q8_0` vs `Q4_K_M`) |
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

> **Nota sobre o validador por bloco:** este benchmark rodou em `Qwen3-8B-v4.Q4_K_M.gguf` (`800` palavras/bloco, `max_attempts=2`), antes das atualizações de normalização numérica (`1.500 == 1500`, `10 % == 10%`) e de endurecimento do retry. O validador com retry (`_humanize_single_block` em `src/humanizador/pipeline.py`) roda **por bloco** (e `evaluate_single_output` roda novamente no texto remontado apenas para métricas agregadas). No caso de `500` palavras (`1` bloco), `92,3%` (`12/13`) ficou acima do limiar `MIN_NUMBERS_PRESERVED_RATIO = 0.8` de `evaluate.py` e encerrou na 1ª tentativa; o pipeline atual exige `numbers_preserved_ratio >= 1.0` para parada antecipada do retry e penaliza perda parcial de números em `score_candidate`.

---

## Fontes de Dados, Licenças e Atribuição

- **[`kamel-usp/aes_enem_dataset`](https://huggingface.co/datasets/kamel-usp/aes_enem_dataset)** — **Apache 2.0** (USP / KAMEL).
- **[`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.pt`)** — **CC BY-SA 4.0** / GFDL (atribuição: *© Contribuidores da Wikipédia em português*).
- **[`iara-project/news-articles-ptbr-dataset`](https://huggingface.co/datasets/iara-project/news-articles-ptbr-dataset)** — licença **não declarada explicitamente** no Dataset Card do Hugging Face (utilizado apenas como referência estilística na geração de pares sintéticos; nenhum texto original do corpus é redistribuído neste repositório).

---

## Limitações e Uso Responsável

- Por serem modelos de **8B parâmetros quantizados** (`v4 Q4_K_M` em 4-bit e `v6 Q8_0` em 8-bit), textos altamente técnicos podem ocasionalmente sofrer pequenas imprecisões pontuais (mais frequentes em 4-bit do que em 8-bit); recomenda-se uma revisão humana rápida antes de publicação ou entrega final.
- Este projeto tem foco em **melhoria de fluidez, clareza e naturalidade editorial em Português do Brasil**, preservando o conteúdo factual original.

---

## Licença

Distribuído sob a licença **Apache 2.0**, compatível com o modelo base `Qwen/Qwen3-8B`.
