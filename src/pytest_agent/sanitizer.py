"""Sanitizador deterministico para garantir codigo Python puro e valido com pytest."""

from __future__ import annotations

import ast
import re


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove cercas Markdown (```python ... ```) e prosa envolvente retornadas pelo LLM."""
    text = raw_text.strip()
    if not text:
        return ""

    # Extrai o bloco cercado se o modelo envolveu o codigo em ```python ... ```
    fenced_blocks = re.findall(
        r"```(?:python|py)?\s*\n(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if fenced_blocks:
        return "\n\n".join(block.strip() for block in fenced_blocks if block.strip()).strip()

    # Remove eventuais marcadores soltos no inicio ou fim
    lines = text.splitlines()
    if lines and lines[0].strip().lower().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def sanitize_pytest_code(raw_output: str) -> str:
    """Normaliza e valida o codigo gerado pelo LLM para gravacao em `test_<nome>.py`.

    Garantias:
    - Remove cercas Markdown (` ```python `, ` ``` `).
    - Garante `import pytest` exatamente na primeira linha (sem duplicatas).
    - Valida a sintaxe Python com `ast.parse`.
    - Confirma a presenca de pelo menos uma funcao `def test_*`.
    """
    cleaned = _strip_markdown_fences(raw_output)
    if not cleaned:
        raise ValueError("O modelo retornou uma resposta vazia ao gerar os testes.")

    # Remove todas as ocorrencias isoladas de `import pytest` para reposiciona-la na linha 1
    filtered_lines: list[str] = []
    for line in cleaned.splitlines():
        if re.match(r"^\s*import\s+pytest\s*$", line):
            continue
        filtered_lines.append(line)

    # Remove linhas em branco iniciais antes do restante do codigo
    while filtered_lines and not filtered_lines[0].strip():
        filtered_lines.pop(0)

    final_code = "import pytest\n" + "\n".join(filtered_lines).rstrip() + "\n"

    # Valida sintaxe Python pura via AST
    try:
        tree = ast.parse(final_code)
    except SyntaxError as exc:
        raise ValueError(f"Codigo de teste gerado possui erro de sintaxe Python: {exc}") from exc

    # Verifica se existe ao menos uma funcao `def test_*`
    has_test_func = any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_")
        for node in ast.walk(tree)
    )
    if not has_test_func:
        raise ValueError(
            "O codigo gerado nao contem nenhuma funcao de teste (`def test_*`)."
        )

    return final_code
