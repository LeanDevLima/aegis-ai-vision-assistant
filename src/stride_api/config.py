"""Configuracao tipada de acesso ao Azure OpenAI sem segredos hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv  # type: ignore[import-not-found]

    _ROOT = Path(__file__).resolve().parent.parent.parent
    load_dotenv(_ROOT / ".env")
except ImportError:
    pass


@dataclass(frozen=True)
class AzureOpenAISettings:
    """Parametros de conexao com o Azure OpenAI carregados exclusivamente via variaveis de ambiente."""

    endpoint: str
    api_key: str
    deployment_name: str
    api_version: str = "2024-06-01"
    timeout_seconds: float = 60.0

    @classmethod
    def from_env(cls) -> "AzureOpenAISettings":
        """Carrega configuracoes a partir do ambiente / arquivo `.env`."""
        return cls(
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip(),
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip(),
            deployment_name=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "").strip(),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01").strip() or "2024-06-01",
        )

    @property
    def is_configured(self) -> bool:
        """Indica se todas as credenciais obrigatorias do Azure OpenAI estao preenchidas."""
        return bool(self.endpoint and self.api_key and self.deployment_name)

    def missing_variables(self) -> list[str]:
        """Retorna os nomes das variaveis de ambiente obrigatorias que estao ausentes."""
        missing: list[str] = []
        if not self.endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.deployment_name:
            missing.append("AZURE_OPENAI_DEPLOYMENT_NAME")
        return missing

    def validate(self) -> None:
        """Valida se as credenciais existem e lanca erro descritivo caso faltem."""
        missing = self.missing_variables()
        if missing:
            raise ValueError(
                "Variaveis do Azure OpenAI ausentes no ambiente/.env: "
                + ", ".join(missing)
            )
