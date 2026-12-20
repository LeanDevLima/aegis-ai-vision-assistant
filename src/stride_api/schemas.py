"""Esquemas Pydantic da API de Modelagem de Ameacas STRIDE."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SeverityLevel = Literal["Crítica", "Alta", "Média", "Baixa"]

STRIDE_CATEGORIES: tuple[str, ...] = (
    "Spoofing",
    "Tampering",
    "Repudiation",
    "Information Disclosure",
    "Denial of Service",
    "Elevation of Privilege",
)


class StrideThreatItem(BaseModel):
    """Representa uma ameaca especifica identificada dentro de uma categoria STRIDE."""

    titulo: str = Field(..., description="Titulo curto e objetivo da ameaca identificada.")
    componentes_afetados: list[str] = Field(
        default_factory=list,
        description="Componentes do diagrama impactados (ex.: API Gateway, Banco SQL, WAF).",
    )
    descricao: str = Field(..., description="Explicacao tecnica do cenario de ataque.")
    severidade: SeverityLevel = Field(..., description="Nivel de risco estimado.")
    mitigacoes: list[str] = Field(
        default_factory=list,
        description="Contramedidas concretas alinhadas a OWASP/Zero Trust/CIS.",
    )


class StrideCategoryReport(BaseModel):
    """Agrupamento de ameacas para uma das 6 categorias da metodologia STRIDE."""

    categoria: str = Field(..., description="Nome oficial da categoria STRIDE.")
    descricao_categoria: str = Field(
        ...,
        description="Resumo do objetivo de seguranca violado pela categoria.",
    )
    ameacas: list[StrideThreatItem] = Field(
        default_factory=list,
        description="Lista de ameacas identificadas para esta categoria.",
    )


class StrideAnalysisResponse(BaseModel):
    """Payload completo retornado pelo endpoint `POST /api/v1/analyze-stride`."""

    arquitetura_resumo: str = Field(
        ...,
        description="Visao geral da arquitetura extraida do diagrama enviado.",
    )
    componentes_identificados: list[str] = Field(
        default_factory=list,
        description="Lista de ativos, servicos e armazenamentos detectados na imagem.",
    )
    fronteiras_confianca: list[str] = Field(
        default_factory=list,
        description="Trust boundaries identificadas (ex.: Internet -> API Gateway -> VPC Privada).",
    )
    analise_stride: list[StrideCategoryReport] = Field(
        ...,
        description="Analise estruturada cobrindo todas as 6 categorias STRIDE.",
    )
    recomendacoes_prioritarias: list[str] = Field(
        default_factory=list,
        description="Top acoes imediatas recomendadas para reducao rapida de risco.",
    )
    relatorio_markdown: str = Field(
        default="",
        description="Versao formatada em Markdown pronta para anexar em PRs ou wikis de seguranca.",
    )


class HealthResponse(BaseModel):
    """Resposta do endpoint de health check sem expor segredos."""

    status: str
    service: str
    azure_openai_configured: bool
    missing_env_vars: list[str] = Field(default_factory=list)
