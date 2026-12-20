"""Agente Gerador de Testes Automatizados em Pytest usando LangChain + Azure OpenAI.

Recebe um arquivo `.py` (ou trecho de codigo Python), gera testes unitarios
cobrindo cenarios de sucesso e falha via cadeia LCEL do LangChain e grava
`test_<nome>.py` em Python puro com `import pytest` na primeira linha.

Uso via CLI:
    python -m src.pytest_agent.agent examples/calculadora.py
    python -m src.pytest_agent.agent examples/calculadora.py --output-dir examples
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.stride_api.config import AzureOpenAISettings

from .prompts import PYTEST_SYSTEM_PROMPT, PYTEST_USER_TEMPLATE
from .sanitizer import sanitize_pytest_code

logger = logging.getLogger("aegis_ai.pytest_agent")


def infer_module_import_path(source_path: Path, project_root: Path | None = None) -> str:
    """Deduz o caminho de import Python (ex.: `examples.calculadora`) a partir do arquivo."""
    root = (project_root or _PROJECT_ROOT).resolve()
    resolved = Path(source_path).resolve()
    try:
        relative = resolved.relative_to(root)
        parts = list(relative.with_suffix("").parts)
        return ".".join(parts)
    except ValueError:
        return resolved.stem


class PytestGeneratorAgent:
    """Agente de IA baseado em LangChain + Azure OpenAI para geracao de testes pytest."""

    def __init__(
        self,
        settings: AzureOpenAISettings | None = None,
        llm: Any | None = None,
        temperature: float = 0.1,
    ) -> None:
        self.settings = settings or AzureOpenAISettings.from_env()
        self._llm = llm
        self.temperature = temperature

    def _build_llm(self) -> Any:
        """Instancia `AzureChatOpenAI` do `langchain-openai` usando variaveis de ambiente."""
        if self._llm is not None:
            return self._llm

        self.settings.validate()
        try:
            from langchain_openai import AzureChatOpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Biblioteca 'langchain-openai' nao instalada. "
                "Instale com: pip install langchain langchain-openai"
            ) from exc

        self._llm = AzureChatOpenAI(
            azure_endpoint=self.settings.endpoint,
            api_key=self.settings.api_key,
            azure_deployment=self.settings.deployment_name,
            api_version=self.settings.api_version,
            temperature=self.temperature,
            timeout=self.settings.timeout_seconds,
        )
        return self._llm

    def _invoke_chain(
        self,
        source_code: str,
        module_import_path: str,
        source_filename: str,
    ) -> str:
        """Executa a cadeia LangChain LCEL (ChatPromptTemplate | AzureChatOpenAI | StrOutputParser)."""
        llm = self._build_llm()
        try:
            from langchain_core.output_parsers import StrOutputParser  # type: ignore[import-not-found]
            from langchain_core.prompts import ChatPromptTemplate  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Biblioteca 'langchain' nao instalada. "
                "Instale com: pip install langchain langchain-openai"
            ) from exc

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", PYTEST_SYSTEM_PROMPT),
                ("human", PYTEST_USER_TEMPLATE),
            ]
        )
        chain = prompt | llm | StrOutputParser()
        return str(
            chain.invoke(
                {
                    "module_import_path": module_import_path,
                    "source_filename": source_filename,
                    "source_code": source_code,
                }
            )
        )

    def generate_tests_from_code(
        self,
        source_code: str,
        module_import_path: str = "modulo_alvo",
        source_filename: str = "modulo_alvo.py",
    ) -> str:
        """Recebe codigo-fonte Python e retorna codigo puro de testes pytest sanitizado."""
        if not source_code or not source_code.strip():
            raise ValueError("O codigo-fonte Python fornecido esta vazio.")

        raw_response = self._invoke_chain(
            source_code=source_code,
            module_import_path=module_import_path,
            source_filename=source_filename,
        )
        return sanitize_pytest_code(raw_response)

    def generate_tests_for_file(
        self,
        source_path: Path,
        output_dir: Path | None = None,
        module_import_path: str | None = None,
    ) -> Path:
        """Le um arquivo `.py`, gera os testes e grava `test_<nome>.py` em Python puro."""
        src = Path(source_path)
        if not src.exists():
            raise FileNotFoundError(f"Arquivo Python nao encontrado: {src}")
        if src.suffix.lower() != ".py":
            raise ValueError(f"Esperado um arquivo com extensao '.py' (recebido: '{src.name}').")

        source_code = src.read_text(encoding="utf-8")
        import_path = module_import_path or infer_module_import_path(src)

        logger.info("Gerando testes pytest para '%s' (import: %s)...", src, import_path)
        generated_code = self.generate_tests_from_code(
            source_code=source_code,
            module_import_path=import_path,
            source_filename=src.name,
        )

        target_dir = Path(output_dir) if output_dir is not None else src.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        test_filename = src.name if src.name.startswith("test_") else f"test_{src.name}"
        output_path = target_dir / test_filename
        output_path.write_text(generated_code, encoding="utf-8")

        logger.info("Arquivo de testes gerado com sucesso em: %s", output_path)
        return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser de argumentos da CLI do agente gerador de testes."""
    parser = argparse.ArgumentParser(
        description=(
            "Aegis AI (Desafio 2 - BairesDev ML Training): "
            "Agente Gerador de Testes Pytest com LangChain + Azure OpenAI."
        )
    )
    parser.add_argument(
        "source_file",
        type=Path,
        help="Caminho do arquivo Python (.py) para o qual os testes serao gerados.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=None,
        help="Diretorio de destino para salvar `test_<nome>.py` (padrao: mesma pasta do arquivo).",
    )
    parser.add_argument(
        "--module-import",
        type=str,
        default=None,
        help="Caminho de importacao explicito (ex.: examples.calculadora). Se omitido, e inferido.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do agente gerador de testes pytest."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    agent = PytestGeneratorAgent()
    try:
        output_file = agent.generate_tests_for_file(
            source_path=args.source_file,
            output_dir=args.output_dir,
            module_import_path=args.module_import,
        )
        print(f"Testes gerados em: {output_file}")
        return 0
    except Exception as exc:
        logger.error("Falha ao gerar testes pytest: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
