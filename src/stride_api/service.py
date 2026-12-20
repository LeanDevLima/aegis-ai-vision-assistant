"""Servico de analise STRIDE integrando processamento de imagem e Azure OpenAI."""

from __future__ import annotations

import base64
import json
import logging
import re
from pathlib import Path
from typing import Any

from .config import AzureOpenAISettings
from .prompts import STRIDE_SYSTEM_PROMPT, build_stride_user_prompt
from .schemas import StrideAnalysisResponse

logger = logging.getLogger("aegis_ai.stride_api")

ALLOWED_IMAGE_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
ALLOWED_MIME_TYPES: set[str] = set(ALLOWED_IMAGE_TYPES.values())
MAX_IMAGE_SIZE_BYTES: int = 10 * 1024 * 1024  # 10 MB


def detect_and_validate_image(
    filename: str | None,
    content_type: str | None,
    image_bytes: bytes,
) -> str:
    """Valida extensao, MIME type, assinatura basica e tamanho da imagem enviada."""
    if not image_bytes:
        raise ValueError("O arquivo de imagem enviado esta vazio.")
    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise ValueError(
            f"A imagem excede o limite maximo permitido de {MAX_IMAGE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    ext = Path(filename or "").suffix.lower()
    normalized_ct = (content_type or "").split(";")[0].strip().lower()

    if ext and ext not in ALLOWED_IMAGE_TYPES:
        raise ValueError(
            f"Extensao nao suportada: '{ext}'. Utilize PNG, JPG, JPEG ou WEBP."
        )

    if normalized_ct and normalized_ct not in ALLOWED_MIME_TYPES:
        # Aceita application/octet-stream apenas se a extensao for explicitamente valida
        if not (normalized_ct == "application/octet-stream" and ext in ALLOWED_IMAGE_TYPES):
            raise ValueError(
                f"Tipo de conteudo nao suportado: '{normalized_ct}'. Utilize image/png, image/jpeg ou image/webp."
            )

    if ext in ALLOWED_IMAGE_TYPES:
        return ALLOWED_IMAGE_TYPES[ext]
    if normalized_ct in ALLOWED_MIME_TYPES:
        return normalized_ct

    raise ValueError("Nao foi possivel determinar o formato da imagem. Envie PNG, JPG, JPEG ou WEBP.")


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Remove cercas markdown eventuais e converte a resposta do LLM em dicionario JSON."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif not cleaned.startswith("{"):
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"A resposta do modelo nao e um JSON valido: {exc}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("A resposta JSON do modelo deve ser um objeto na raiz.")
    return parsed


def render_stride_markdown(report: StrideAnalysisResponse) -> str:
    """Gera uma representacao Markdown limpa do relatorio STRIDE estruturado."""
    lines: list[str] = [
        "# Relatório de Modelagem de Ameaças (STRIDE)",
        "",
        "## Resumo da Arquitetura",
        report.arquitetura_resumo,
        "",
    ]

    if report.componentes_identificados:
        lines.append("## Componentes Identificados")
        lines.extend(f"- {comp}" for comp in report.componentes_identificados)
        lines.append("")

    if report.fronteiras_confianca:
        lines.append("## Fronteiras de Confiança (*Trust Boundaries*)")
        lines.extend(f"- {tb}" for tb in report.fronteiras_confianca)
        lines.append("")

    lines.append("## Análise STRIDE Detalhada")
    lines.append("")
    for category in report.analise_stride:
        lines.append(f"### {category.categoria}")
        lines.append(f"*{category.descricao_categoria}*")
        lines.append("")
        for threat in category.ameacas:
            comps = ", ".join(threat.componentes_afetados) or "Geral"
            lines.append(f"- **[{threat.severidade}] {threat.titulo}** (`{comps}`)")
            lines.append(f"  - **Cenário:** {threat.descricao}")
            if threat.mitigacoes:
                lines.append("  - **Mitigações:**")
                for mit in threat.mitigacoes:
                    lines.append(f"    - {mit}")
        lines.append("")

    if report.recomendacoes_prioritarias:
        lines.append("## Recomendações Prioritárias")
        for idx, rec in enumerate(report.recomendacoes_prioritarias, start=1):
            lines.append(f"{idx}. {rec}")

    return "\n".join(lines).strip()


class StrideAnalyzerService:
    """Orquestra a chamada multimodal ao Azure OpenAI para analise de diagramas STRIDE."""

    def __init__(
        self,
        settings: AzureOpenAISettings | None = None,
        client: Any | None = None,
    ) -> None:
        self.settings = settings or AzureOpenAISettings.from_env()
        self._client = client

    def _get_client(self) -> Any:
        """Inicializa o cliente oficial `AzureOpenAI` sob demanda."""
        if self._client is not None:
            return self._client

        self.settings.validate()
        try:
            from openai import AzureOpenAI  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Biblioteca 'openai' nao instalada. Instale com: pip install openai"
            ) from exc

        self._client = AzureOpenAI(
            azure_endpoint=self.settings.endpoint,
            api_key=self.settings.api_key,
            api_version=self.settings.api_version,
            timeout=self.settings.timeout_seconds,
        )
        return self._client

    def analyze_diagram(
        self,
        image_bytes: bytes,
        filename: str | None = None,
        content_type: str | None = None,
        context: str | None = None,
    ) -> StrideAnalysisResponse:
        """Recebe bytes da imagem de arquitetura e retorna a analise STRIDE validada."""
        mime_type = detect_and_validate_image(filename, content_type, image_bytes)
        encoded_b64 = base64.b64encode(image_bytes).decode("ascii")
        data_uri = f"data:{mime_type};base64,{encoded_b64}"

        client = self._get_client()
        user_prompt = build_stride_user_prompt(context=context)

        logger.info(
            "Enviando diagrama (%s, %d bytes) para analise STRIDE no deployment '%s'.",
            mime_type,
            len(image_bytes),
            self.settings.deployment_name,
        )

        completion = client.chat.completions.create(
            model=self.settings.deployment_name,
            temperature=0.2,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": STRIDE_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri, "detail": "high"},
                        },
                    ],
                },
            ],
        )

        raw_content = completion.choices[0].message.content or ""
        payload = extract_json_payload(raw_content)
        report = StrideAnalysisResponse.model_validate(payload)
        if not report.relatorio_markdown:
            report.relatorio_markdown = render_stride_markdown(report)
        return report
