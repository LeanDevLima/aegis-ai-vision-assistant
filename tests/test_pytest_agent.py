"""Testes automatizados para o Desafio 2: Agente Gerador de Testes com Pytest."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.pytest_agent.agent import PytestGeneratorAgent, infer_module_import_path
from src.pytest_agent.sanitizer import sanitize_pytest_code

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestPytestSanitizerAndAgent(unittest.TestCase):
    """Valida sanitizacao de cercas Markdown, `import pytest` na linha 1 e geracao de arquivo."""

    def test_sanitizer_strips_markdown_fences_and_enforces_import_pytest_first_line(self) -> None:
        llm_output_with_fences = (
            "Aqui estao os testes solicitados:\n\n"
            "```python\n"
            "from examples.calculadora import somar, dividir\n"
            "import pytest\n\n"
            "def test_somar():\n"
            "    assert somar(2, 3) == 5.0\n\n"
            "def test_dividir_zero():\n"
            "    with pytest.raises(ZeroDivisionError):\n"
            "        dividir(1, 0)\n"
            "```\n"
            "Espero que ajude!"
        )
        cleaned = sanitize_pytest_code(llm_output_with_fences)
        lines = cleaned.splitlines()

        self.assertEqual(lines[0], "import pytest")
        self.assertNotIn("```", cleaned)
        self.assertEqual(lines.count("import pytest"), 1)
        ast.parse(cleaned)  # Deve ser Python valido

    def test_sanitizer_rejects_empty_syntax_error_or_missing_test_functions(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_pytest_code("   ")
        with self.assertRaises(ValueError):
            sanitize_pytest_code("def test_quebrado(:\n    pass")
        with self.assertRaises(ValueError):
            sanitize_pytest_code("import pytest\n\ndef funcao_comum():\n    return 1\n")

    def test_agent_generates_pure_python_test_file_with_mocked_langchain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src_file = tmp_dir / "matematica.py"
            src_file.write_text("def dobrar(x: int) -> int:\n    return x * 2\n", encoding="utf-8")

            fake_llm_code = (
                "```python\n"
                "from matematica import dobrar\n\n"
                "def test_dobrar_positivo():\n"
                "    assert dobrar(4) == 8\n"
                "```"
            )
            agent = PytestGeneratorAgent()
            with patch.object(agent, "_invoke_chain", return_value=fake_llm_code):
                out_file = agent.generate_tests_for_file(src_file, output_dir=tmp_dir)

            self.assertEqual(out_file.name, "test_matematica.py")
            self.assertTrue(out_file.exists())
            content = out_file.read_text(encoding="utf-8")
            self.assertTrue(content.startswith("import pytest\n"))
            self.assertIn("def test_dobrar_positivo():", content)
            ast.parse(content)

    def test_infer_module_import_path_and_example_files_contract(self) -> None:
        inferred = infer_module_import_path(PROJECT_ROOT / "examples/calculadora.py")
        self.assertEqual(inferred, "examples.calculadora")

        for example_test in (
            PROJECT_ROOT / "examples/test_calculadora.py",
            PROJECT_ROOT / "examples/test_validador_senhas.py",
        ):
            self.assertTrue(example_test.exists())
            content = example_test.read_text(encoding="utf-8")
            self.assertEqual(content.splitlines()[0], "import pytest")
            ast.parse(content)


if __name__ == "__main__":
    unittest.main()
