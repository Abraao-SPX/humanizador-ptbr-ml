# Política de Segurança

## Versões Suportadas

Mantemos correções de segurança ativas na branch principal (`main`).

## Relatando Vulnerabilidades

Se você encontrar qualquer problema de segurança (como vazamento de credenciais, injeção de comandos em scripts ou vulnerabilidade em dependências):

1. **Não abra uma issue pública** expondo detalhes exploráveis.
2. Utilize o recurso **Private Vulnerability Reporting** na aba **Security** deste repositório no GitHub.
3. Inclua passos para reprodução e impacto estimado.

## Boas Práticas Obrigatórias neste Repositório

- **Zero segredos no código:** nunca inclua chaves de API (`GROQ_API_KEY`, `GEMINI_API_KEY`, `HF_TOKEN`) em scripts, notebooks ou datasets. Use `.env` localmente ou **Colab Secrets** no Google Colab.
- **Zero dados pessoais (PII) em datasets:** apenas textos públicos com licença aberta compatível (ex.: Wikipédia PT-BR CC BY-SA 4.0 ou Domínio Público) devem ser usados na construção de datasets.
- **Secret Scanning ativo:** o CI executa **Gitleaks** em todos os pushes e Pull Requests.
