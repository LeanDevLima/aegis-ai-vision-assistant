# Relatório de Modelagem de Ameaças (STRIDE) — Exemplo de Saída

## Resumo da Arquitetura
Arquitetura baseada em microsserviços em nuvem com acesso de clientes Web/Mobile protegido por WAF/CDN e API Gateway, delegando autenticação a um provedor OIDC, processando pedidos em FastAPI de forma assíncrona via Azure Service Bus, com persistência relacional (dados PII), Blob Storage para comprovantes e integração com gateway de pagamento externo.

## Componentes Identificados
- Usuário Web / Mobile
- WAF + CDN
- API Gateway
- Serviço de Autenticação (OIDC / Entra ID)
- Microsserviço de Pedidos (FastAPI)
- Fila de Mensagens (Azure Service Bus)
- Worker de Pagamentos
- Banco SQL (Dados PII)
- Blob Storage (Comprovantes)
- Gateway de Pagamento Externo
- Azure Key Vault

## Fronteiras de Confiança (*Trust Boundaries*)
- Internet Pública → WAF + CDN → API Gateway
- API Gateway → Rede Privada de Microsserviços (VNet)
- Worker de Pagamentos → Gateway de Pagamento Externo
- Serviços de Aplicação → Camada de Dados (Banco SQL, Blob Storage, Key Vault)

## Análise STRIDE Detalhada

### 1. Spoofing (Autenticação)
- **[Alta] Falsificação ou reutilização de tokens JWT no API Gateway** (`API Gateway`, `Serviço de Autenticação`)
  - **Cenário:** Reapresentação de tokens expirados, forjados ou capturados via XSS para assumir identidade de usuários.
  - **Mitigações:** Validação estrita RS256/ES256 (`iss`, `aud`, `exp`), MFA, refresh token rotation e mTLS/Managed Identity interno.

### 2. Tampering (Integridade)
- **[Crítica] Adulteração de mensagens de pagamento na fila assíncrona** (`Azure Service Bus`, `Worker de Pagamentos`)
  - **Cenário:** Manipulação de payloads na fila alterando valores ou destinatários antes do pagamento.
  - **Mitigações:** Assinatura HMAC do payload, revalidação de valores no Banco SQL, RBAC separado para produtor/consumidor e TLS 1.3.

### 3. Repudiation (Não-Repúdio)
- **[Média] Ausência de trilha de auditoria imutável em transações financeiras** (`Microsserviço de Pedidos`, `Worker de Pagamentos`)
  - **Cenário:** Contestação de transações sem logs correlacionados e íntegros.
  - **Mitigações:** Logs estruturados com `correlation_id`, `user_id`, NTP UTC e envio para SIEM com armazenamento imutável (WORM).

### 4. Information Disclosure (Confidencialidade)
- **[Crítica] Exposição pública de comprovantes no Blob Storage ou vazamento de PII** (`Blob Storage`, `Banco SQL`)
  - **Cenário:** Containers públicos ou credenciais expostas levando a vazamento de dados pessoais (LGPD).
  - **Mitigações:** Bloqueio de acesso anônimo, SAS tokens de curta duração, TDE/CMK via Key Vault, mascaramento de PII em logs e Private Endpoints.

### 5. Denial of Service (Disponibilidade)
- **[Alta] Flooding de requisições L7 e saturação da fila** (`WAF + CDN`, `API Gateway`, `Azure Service Bus`)
  - **Cenário:** Exaustão de conexões do banco ou fila por ataques automatizados.
  - **Mitigações:** Rate Limiting/quotas no WAF e API Gateway, Dead-Letter Queue, timeouts, circuit breakers e autoscaling.

### 6. Elevation of Privilege (Autorização)
- **[Crítica] IDOR/BOLA em endpoints de pedidos e permissões amplas no Key Vault** (`Microsserviço de Pedidos`, `Azure Key Vault`)
  - **Cenário:** Acesso a recursos de outros usuários via manipulação de IDs ou acesso lateral a segredos de outros serviços.
  - **Mitigações:** Verificação de ownership/RBAC em todos os endpoints (OWASP API1) e Managed Identities dedicadas com menor privilégio.

## Recomendações Prioritárias
1. Isolar Banco SQL, Service Bus e Blob Storage com Private Endpoints e bloquear acesso público.
2. Validar assinatura e integridade das mensagens de pagamento no Worker contra o Banco SQL.
3. Aplicar RBAC granular por Managed Identity no Azure Key Vault e verificação anti-BOLA na API FastAPI.
4. Configurar Rate Limiting no WAF/API Gateway e trilha de auditoria imutável para transações.
