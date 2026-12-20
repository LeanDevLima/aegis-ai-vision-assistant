"""Aplicacao FastAPI para Modelagem de Ameacas STRIDE via Diagrama de Arquitetura.

Execucao local:
    uvicorn src.stride_api.app:app --reload --port 8000
Documentacao interativa (Swagger):
    http://localhost:8000/docs
"""

from __future__ import annotations

import logging
from typing import Annotated

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status

from .config import AzureOpenAISettings
from .schemas import HealthResponse, StrideAnalysisResponse
from .service import StrideAnalyzerService

logger = logging.getLogger("aegis_ai.stride_api")


def get_stride_service() -> StrideAnalyzerService:
    """Dependencia FastAPI que instancia o servico de analise STRIDE."""
    return StrideAnalyzerService(settings=AzureOpenAISettings.from_env())


def create_app() -> FastAPI:
    """Fabrica da aplicacao FastAPI para facilitar testes e extensao."""
    api = FastAPI(
        title="Aegis AI — STRIDE Threat Modeling API",
        description=(
            "API DevSecOps (Bootcamp BairesDev - Machine Learning Training / DIO) que recebe "
            "a imagem de um diagrama de arquitetura e gera automaticamente uma analise completa "
            "de ameacas baseada na metodologia STRIDE usando Azure OpenAI."
        ),
        version="1.0.0",
    )

    @api.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check() -> HealthResponse:
        """Verifica disponibilidade da API e presenca das variaveis do Azure OpenAI."""
        settings = AzureOpenAISettings.from_env()
        return HealthResponse(
            status="ok",
            service="aegis-stride-threat-modeling-api",
            azure_openai_configured=settings.is_configured,
            missing_env_vars=settings.missing_variables(),
        )

    @api.post(
        "/api/v1/analyze-stride",
        response_model=StrideAnalysisResponse,
        status_code=status.HTTP_200_OK,
        tags=["Threat Modeling"],
        summary="Analisa um diagrama de arquitetura com a metodologia STRIDE",
    )
    async def analyze_stride(
        diagram: Annotated[
            UploadFile,
            File(description="Imagem do diagrama de arquitetura (PNG, JPG, JPEG ou WEBP)."),
        ],
        context: Annotated[
            str | None,
            Form(
                description=(
                    "Contexto opcional sobre a aplicacao (ex.: stack, dados sensiveis, LGPD/PCI-DSS)."
                )
            ),
        ] = None,
        service: StrideAnalyzerService = Depends(get_stride_service),
    ) -> StrideAnalysisResponse:
        """Recebe uma imagem de diagrama de arquitetura e retorna a analise STRIDE completa."""
        image_bytes = await diagram.read()
        try:
            return service.analyze_diagram(
                image_bytes=image_bytes,
                filename=diagram.filename,
                content_type=diagram.content_type,
                context=context,
            )
        except ValueError as exc:
            message = str(exc)
            if "Variaveis do Azure OpenAI ausentes" in message:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=message,
                ) from exc
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=message,
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except Exception as exc:  # pragma: no cover - protecao contra erros externos de rede/API
            logger.exception("Erro inesperado ao processar analise STRIDE.")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"Falha ao comunicar com o Azure OpenAI: {exc}",
            ) from exc

    return api


app = create_app()
