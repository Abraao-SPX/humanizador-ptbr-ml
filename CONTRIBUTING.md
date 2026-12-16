# Contribuindo com o `humanizador-ptbr-ml`

Contribuições são muito bem-vindas! Este projeto segue boas práticas de engenharia de ML e software open source.

## Fluxo de Contribuição

1. Faça um fork do repositório e crie uma branch descritiva a partir da `main`:
   ```bash
   git checkout -b feat/melhoria-filtro-ptbr
   ```
2. Instale as dependências de desenvolvimento:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Rode o linter e os testes antes de abrir o Pull Request:
   ```bash
   ruff check .
   pytest -v
   ```

## Padrão de Commits

Utilizamos **Conventional Commits** em português (`pt-BR`), com commits pequenos e atômicos:

- `feat(dataset): adiciona filtro de marcadores PT-PT`
- `fix(notebook): ajusta modo non-thinking do chat template Qwen3`
- `test(dataset): cobre remoção de entidades HTML`
- `docs: atualiza instruções de execução no Colab Pro`
- `ci: adiciona verificação de secret scanning`

## Diretrizes para Datasets e Notebooks

- **Licenciamento:** só envie ou referencie fontes com licença aberta compatível (CC BY-SA, Domínio Público, Apache 2.0, MIT).
- **Notebooks limpos:** limpe saídas sensíveis/pesadas antes de commitar alterações em `.ipynb` e nunca deixe tokens de API ou do Hugging Face em células.
- **Uso responsável:** o foco do projeto é melhorar a naturalidade, fluidez e clareza de textos em Português do Brasil, preservando fidelidade factual.
