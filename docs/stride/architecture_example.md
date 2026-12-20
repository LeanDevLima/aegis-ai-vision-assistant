# Exemplo de Arquitetura e Uso — STRIDE Threat Modeling API

Este documento apresenta um diagrama de arquitetura de referência (aplicação web/cloud de pagamentos e autenticação) e instruções de como submetê-lo ao endpoint `POST /api/v1/analyze-stride`.

## Diagrama de Arquitetura de Referência

```mermaid
flowchart LR
    User["Usuário Web / Mobile"] -->|HTTPS / TLS 1.3| WAF["WAF + CDN"]
    WAF --> APIGW["API Gateway (OAuth2 / JWT)"]
    APIGW --> AuthSvc["Serviço de Autenticação (OIDC / Entra ID)"]
    APIGW --> OrderSvc["Microsserviço de Pedidos (FastAPI)"]
    OrderSvc --> Queue["Fila de Mensagens (Azure Service Bus)"]
    Queue --> PayWorker["Worker de Pagamentos"]
    OrderSvc --> DB[("Banco SQL (Dados PII)")]
    PayWorker --> Blob[("Blob Storage (Comprovantes)")]
    PayWorker --> ExtGateway["Gateway de Pagamento Externo"]
    OrderSvc --> KeyVault["Azure Key Vault (Segredos)"]
```

## Passo a Passo para Analisar uma Imagem do Diagrama

1. Exporte seu diagrama (Draw.io, Lucidchart, Excalidraw, Mermaid Live) em formato `.png`, `.jpg`, `.jpeg` ou `.webp`.
2. Inicie a API localmente:
   ```bash
   uvicorn src.stride_api.app:app --reload --port 8000
   ```
3. Envie o arquivo via Swagger UI (`http://localhost:8000/docs`) ou via `curl`:
   ```bash
   curl -X POST "http://localhost:8000/api/v1/analyze-stride" \
     -F "diagram=@meu_diagrama_arquitetura.png" \
     -F "context=E-commerce em nuvem com dados pessoais (LGPD) e integração de pagamentos" \
     | jq .
   ```

## Saídas de Referência
- Resposta JSON completa: [`sample_stride_output.json`](sample_stride_output.json)
- Relatório Markdown pronto para PR/Wiki: [`sample_stride_report.md`](sample_stride_report.md)
