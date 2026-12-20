# Desafio 2 (BairesDev - Machine Learning Training / DIO) — Agente Gerador de Testes com Pytest

Agente de IA em **Python + LangChain + Azure OpenAI** que recebe um arquivo `.py` (ou trecho de código) e gera automaticamente o arquivo `test_<nome>.py` em **Python puro**, garantindo:

- `import pytest` exatamente na primeira linha.
- Remoção automática de cercas Markdown (` ```python ... ``` `) e prosa extra do LLM.
- Validação sintática via `ast.parse` e verificação da presença de funções `def test_*` cobrindo casos de sucesso, borda e exceções.

## Estrutura do Módulo

- `agent.py`: Classe `PytestGeneratorAgent` com cadeia LCEL (`ChatPromptTemplate | AzureChatOpenAI | StrOutputParser`) e CLI.
- `prompts.py`: Engenharia de prompt estruturada para geração de testes determinísticos em `pytest`.
- `sanitizer.py`: Pós-processador determinístico que limpa cercas Markdown, posiciona `import pytest` na linha 1 e valida o código via AST.

## Como Executar

1. Configure as credenciais do Azure OpenAI no arquivo `.env` (a partir do `.env.example`).
2. Execute o agente sobre um arquivo Python de exemplo:
   ```bash
   python -m src.pytest_agent.agent examples/calculadora.py
   python -m src.pytest_agent.agent examples/validador_senhas.py
   ```
3. Execute a suíte gerada com `pytest`:
   ```bash
   pytest examples/ -v
   ```

## Exemplos Incluídos (`examples/`)
- [`examples/calculadora.py`](../../examples/calculadora.py) → [`examples/test_calculadora.py`](../../examples/test_calculadora.py)
- [`examples/validador_senhas.py`](../../examples/validador_senhas.py) → [`examples/test_validador_senhas.py`](../../examples/test_validador_senhas.py)
