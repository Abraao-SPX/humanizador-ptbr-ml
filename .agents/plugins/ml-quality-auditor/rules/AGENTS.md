# Protocolo Contínuo de Auditoria — humanizador-ptbr-ml

Este projeto possui um motor determinístico de auditoria (`scripts/audit_ml_practices.py`) e o subagente especialista `ml-quality-auditor`, alinhados aos 6 pilares de ML, Engenharia de Prompt, QA na Era da IA e Arquitetura/SLOs.

## Quando executar obrigatoriamente

Sempre que uma tarefa modificar arquivos em qualquer uma das pastas abaixo:
- `src/humanizador/`
- `scripts/`
- `notebooks/`
- `data/`
- `ollama/`
- `.github/workflows/`

Siga este fluxo antes de encerrar a entrega ou preparar commit:
1. Execute `.venv/bin/python scripts/audit_ml_practices.py --strict` (fallback: `python3 scripts/audit_ml_practices.py --strict`).
2. Para entregas significativas, invoque o subagente `ml-quality-auditor` (`TypeName: "ml-quality-auditor"`) para revisão independente em modo somente leitura.

## Guardrails inegociáveis

1. **Pré-processamento & Dados**: preserve validação factual, limpeza e deduplicação (`content_hash`) antes de treino ou publicação.
2. **EDA, Estatística & Balanceamento**: monitore outliers (IQR), equilíbrio entre estilos/fontes pós-filtro e valide ganhos entre versões com teste estatístico (ex.: Wilcoxon/bootstrap).
3. **Holdout & Zero Data Leakage**: nunca permita sobreposição entre treino e avaliação; mantenha dev set separado do test set selado (≥ 100 textos).
4. **Otimização, Seeds & Reprodutibilidade**: mantenha `pyproject.toml` e `src/humanizador/__init__.py` na mesma versão, seed fixa e prefira ablações controladas com múltiplas seeds.
5. **Métricas, Prompt Profissional & QA/CI**: mantenha `SYSTEM_PROMPT`, `ollama/hf/system` e `ollama/Modelfile` idênticos, CI com Ruff + Pytest + Gitleaks, e evolua além de heurísticas para métricas semânticas (embeddings/NLI).
6. **Arquitetura & SLOs Mensuráveis**: preserve `humanize_with_retry`, `split_text_into_chunks` e continuidade entre blocos; registre SLOs mensuráveis (`p50`/`p95`, `retry_rate`).
