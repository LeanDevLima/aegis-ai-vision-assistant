"""Modulo 3 (Desafio DIO): Calculo de Metricas de Avaliacao de Aprendizado."""

from .evaluation_metrics import (
    ClassificationMetrics,
    ConfusionMatrixCounts,
    calcular_acuracia,
    calcular_especificidade,
    calcular_f_score,
    calcular_precisao,
    calcular_sensibilidade,
    extrair_contagens_matriz_confusao,
    metrics_from_counts,
    metrics_from_matrix,
)

__all__ = [
    "ClassificationMetrics",
    "ConfusionMatrixCounts",
    "calcular_sensibilidade",
    "calcular_especificidade",
    "calcular_acuracia",
    "calcular_precisao",
    "calcular_f_score",
    "extrair_contagens_matriz_confusao",
    "metrics_from_counts",
    "metrics_from_matrix",
]
