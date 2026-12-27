# Atributos de Qualidade e SLOs — `humanizador-ptbr-ml`

Especificação formal no formato **Cenário Arquitetural SEI** (*Fonte → Estímulo → Artefato → Ambiente → Resposta → Medida/SLO*), instrumentada por `compute_slo_metrics` em `src/humanizador/pipeline.py`.

## Cenários Formais de Qualidade

| Atributo | Fonte & Estímulo | Artefato & Ambiente | Resposta Esperada | Medida / SLO Alvo |
| :--- | :--- | :--- | :--- | :--- |
| **Desempenho (GPU T4 15 GB)** | Usuário envia bloco de até 550 palavras via CLI/Gradio | `humanize_with_retry` + Ollama (`Qwen3-8B-v6:Q8_0`) sob carga normal | Reescrita em 1 bloco com `think=false` | `p50 <= 12 s`, `p95 <= 25 s`, `p99 <= 40 s` |
| **Desempenho (CPU 8–16 GB RAM)** | Usuário envia bloco de até 550 palavras via CLI local | `humanize_with_retry` + Ollama (`Q4_K_M`) em CPU local | Reescrita local sem timeout HTTP | `p50 <= 45 s`, `p95 <= 90 s`, `timeout <= 120 s` |
| **Confiabilidade / Resiliência** | Texto longo (1.000–10.000 palavras) ou falha transitória de rede | `split_text_into_chunks` + `generate_ollama` (backoff exponencial) | Auto-chunking com continuidade (`_extract_last_sentence`) e retry guiado por score | `retry_rate <= 0.25`, `0%` truncamento por estouro de `num_ctx=4096` |
| **Fidelidade Factual & Segurança** | Texto acadêmico/técnico com datas, números, siglas e negações | `evaluate_single_output` + `postprocess_output` | Preservação factual e bloqueio de `<think>` / cabeçalhos espúrios | `numbers_preserved_ratio == 1.0`, `think_leak_rate == 0.0`, `hallucinated_numbers_rate == 0.0` |

## Como medir SLOs na prática

```python
from humanizador.pipeline import compute_slo_metrics, humanize_with_retry

results = [humanize_with_retry(text, my_generator) for text in texts]
slos = compute_slo_metrics(results)
# Retorna: total_requests, latency_p50_ms, latency_p95_ms, latency_p99_ms, retry_rate, pass_rate, avg_chunks
```
