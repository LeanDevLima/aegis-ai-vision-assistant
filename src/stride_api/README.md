# Desafio 1 (BairesDev - Machine Learning Training / DIO) — STRIDE Threat Modeling API

API em **Python + FastAPI + Azure OpenAI** que recebe a imagem de um diagrama de arquitetura (`png`, `jpg`, `jpeg`, `webp`), aplica engenharia de prompt estruturada e retorna uma modelagem de ameaças completa seguindo as 6 categorias **STRIDE**:

- **S**poofing (Falsificação de Identidade)
- **T**ampering (Adulteração de Dados)
- **R**epudiation (Repúdio)
- **I**nformation Disclosure (Divulgação de Informações)
- **D**enial of Service (Negação de Serviço)
- **E**levation of Privilege (Elevação de Privilégio)

## Estrutura do Módulo

- `app.py`: Aplicação FastAPI com `GET /health` e `POST /api/v1/analyze-stride`.
- `service.py`: Validação da imagem (extensão, MIME, limite de 10 MB), codificação Base64, chamada multimodal ao Azure OpenAI e renderização de relatório Markdown.
- `prompts.py`: *System prompt* e *user prompt* estruturados para saída JSON consistente.
- `schemas.py`: Modelos Pydantic validando as 6 categorias STRIDE e severidades.
- `config.py`: Carregamento seguro das credenciais `AZURE_OPENAI_*` via `.env`.

## Como Executar

1. Configure as variáveis no arquivo `.env` a partir do `.env.example`:
   ```env
   AZURE_OPENAI_ENDPOINT=https://seu-recurso.openai.azure.com/
   AZURE_OPENAI_API_KEY=sua-chave-azure-openai
   AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4o
   AZURE_OPENAI_API_VERSION=2024-06-01
   ```
2. Suba o servidor FastAPI:
   ```bash
   uvicorn src.stride_api.app:app --reload --port 8000
   ```
3. Acesse a documentação interativa em `http://localhost:8000/docs` ou envie uma requisição `cURL`:
   ```bash
   curl -X POST "http://localhost:8000/api/v1/analyze-stride" \
     -F "diagram=@images/meu_diagrama.png" \
     -F "context=Aplicação web financeira sujeita à LGPD"
   ```

## Exemplos de Entrada e Saída

Consulte a pasta [`docs/stride/`](../../docs/stride/architecture_example.md):
- [`docs/stride/architecture_example.md`](../../docs/stride/architecture_example.md) — Diagrama de arquitetura de referência e guia passo a passo.
- [`docs/stride/sample_stride_output.json`](../../docs/stride/sample_stride_output.json) — Exemplo completo de resposta JSON da API.
- [`docs/stride/sample_stride_report.md`](../../docs/stride/sample_stride_report.md) — Exemplo de relatório STRIDE em Markdown.
