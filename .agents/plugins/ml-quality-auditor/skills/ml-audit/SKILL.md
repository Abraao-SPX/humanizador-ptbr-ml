---
name: ml-audit
description: >-
  Executa auditoria contínua de boas práticas de Machine Learning, Engenharia de Prompt,
  QA/CI e Arquitetura/SLOs no projeto humanizador-ptbr-ml. Use quando o usuário pedir
  para auditar o projeto, verificar data leakage, validar datasets/balanceamento ou antes
  de treinar, commitar ou publicar novas versões do modelo.
---

# Auditoria ML, Prompt, QA e Arquitetura (`ml-audit`)

Este runbook executa a verificação determinística dos 6 pilares e combina com a revisão independente do subagente `ml-quality-auditor`.

## Passos

1. **Executar o auditor automático**:
   - Padrão (Markdown + bloqueio apenas em `FAIL`):
     ```bash
     .venv/bin/python scripts/audit_ml_practices.py --strict
     ```
   - Saída estruturada em JSON:
     ```bash
     .venv/bin/python scripts/audit_ml_practices.py --format json --strict
     ```
   - Com datasets/splits customizados:
     ```bash
     .venv/bin/python scripts/audit_ml_practices.py \
       --dataset data/processed/train.jsonl \
       --train data/processed/train.jsonl \
       --test data/processed/test_sealed.jsonl \
       --strict
     ```
   - Modo rigoroso (falha também em `WARN`): adicione `--fail-on-warn`.
   - *(Se `.venv/bin/python` não existir, use `python3` ou o comando instalado `humanizar-auditar`.)*

2. **Invocar o subagente auditor independente**:
   - Em revisões profundas, alterações em treino/DPO ou antes de PR/release, chame `invoke_subagent` com `TypeName: "ml-quality-auditor"` e `Role: "ML Quality Auditor"` passando o escopo alterado.

3. **Interpretar os status**:
   - **`PASS`**: pilar aderente às boas práticas verificadas.
   - **`WARN`**: sem falha bloqueante, mas há lacuna metodológica aberta (registre no backlog ou ataque na próxima iteração).
   - **`FAIL`**: bloqueador — corrija antes de treinar, fazer merge ou publicar.

4. **Registrar auditorias relevantes no Obsidian**:
   - Ao concluir uma rodada relevante (ex.: mudança de versão `v6 → v7` ou fechamento de lacunas), registre o resultado com `/home/vanytas/Documentos/GitHub/obsidian/scripts/registrar.sh`.
