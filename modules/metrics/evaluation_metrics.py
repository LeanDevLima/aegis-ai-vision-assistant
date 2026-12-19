"""Modulo 3 (Desafio DIO): Calculo de Metricas de Avaliacao de Aprendizado.

Implementa em Python puro (sem dependencias obrigatorias externas) o calculo de:
- Sensibilidade (Recall / Revocacao): VP / (VP + FN)
- Especificidade:                     VN / (FP + VN)
- Acuracia:                           (VP + VN) / N, onde N = VP + VN + FP + FN
- Precisao:                           VP / (VP + FP)
- F-score (F1-Score):                 2 * (precisao * sensibilidade) / (precisao + sensibilidade)

Aceita tanto valores explicitos de VP, VN, FP e FN quanto uma matriz de confusao
arbitraria 2x2 (padrao scikit-learn [[VN, FP], [FN, VP]] ou [[VP, FN], [FP, VN]])
ou matriz multiclasse NxN (calculando VP, VN, FP e FN por classe via One-vs-Rest).

Uso independente:
    python -m modules.metrics.evaluation_metrics
    python -m modules.metrics.evaluation_metrics --vp 85 --vn 90 --fp 10 --fn 15
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import OUTPUTS_DIR, ensure_directory, setup_logging

logger = setup_logging("aegis_ai.metrics")


@dataclass(frozen=True)
class ConfusionMatrixCounts:
    """Contagens fundamentais da matriz de confusao binaria."""

    vp: int
    vn: int
    fp: int
    fn: int

    def __post_init__(self) -> None:
        for field_name, value in (("vp", self.vp), ("vn", self.vn), ("fp", self.fp), ("fn", self.fn)):
            if value < 0:
                raise ValueError(f"O valor de '{field_name}' nao pode ser negativo (recebido: {value}).")

    @property
    def total(self) -> int:
        """Total de amostras N = VP + VN + FP + FN."""
        return self.vp + self.vn + self.fp + self.fn


@dataclass(frozen=True)
class ClassificationMetrics:
    """Conjunto completo de metricas de classificacao binaria."""

    vp: int
    vn: int
    fp: int
    fn: int
    total_amostras: int
    sensibilidade: float
    especificidade: float
    acuracia: float
    precisao: float
    f_score: float

    def to_dict(self) -> dict[str, int | float]:
        """Converte as metricas para dicionario serializavel em JSON."""
        return asdict(self)

    def format_report(self) -> str:
        """Formata um relatorio legivel para terminal/documentacao."""
        lines = [
            "============================================================",
            "        AEGIS AI - METRICAS DE AVALIACAO DE MODELO          ",
            "============================================================",
            f"  VP (Verdadeiros Positivos) : {self.vp}",
            f"  VN (Verdadeiros Negativos) : {self.vn}",
            f"  FP (Falsos Positivos)      : {self.fp}",
            f"  FN (Falsos Negativos)      : {self.fn}",
            f"  Total de Amostras (N)      : {self.total_amostras}",
            "------------------------------------------------------------",
            f"  Sensibilidade (Recall)     : {self.sensibilidade:.4f} ({self.sensibilidade * 100:.2f}%)",
            f"  Especificidade             : {self.especificidade:.4f} ({self.especificidade * 100:.2f}%)",
            f"  Acuracia                   : {self.acuracia:.4f} ({self.acuracia * 100:.2f}%)",
            f"  Precisao                   : {self.precisao:.4f} ({self.precisao * 100:.2f}%)",
            f"  F-score (F1)               : {self.f_score:.4f} ({self.f_score * 100:.2f}%)",
            "============================================================",
        ]
        return "\n".join(lines)


def _safe_divide(numerador: float, denominador: float, nome_metrica: str) -> float:
    """Realiza divisao tratando denominador zero de forma segura."""
    if denominador == 0:
        logger.warning(
            "Divisao por zero ao calcular '%s' (denominador=0). Retornando 0.0.",
            nome_metrica,
        )
        return 0.0
    return numerador / denominador


def _validate_non_negative_int(value: int, field_name: str) -> int:
    """Garante que contagens de matriz de confusao sejam inteiros nao negativos."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"O valor de '{field_name}' deve ser um numero inteiro (recebido: {value!r}).")
    if value < 0:
        raise ValueError(f"O valor de '{field_name}' nao pode ser negativo (recebido: {value}).")
    return value


def calcular_sensibilidade(vp: int, fn: int) -> float:
    """Calcula a Sensibilidade (Recall): VP / (VP + FN)."""
    _validate_non_negative_int(vp, "vp")
    _validate_non_negative_int(fn, "fn")
    return _safe_divide(float(vp), float(vp + fn), "sensibilidade")


def calcular_especificidade(vn: int, fp: int) -> float:
    """Calcula a Especificidade: VN / (FP + VN)."""
    _validate_non_negative_int(vn, "vn")
    _validate_non_negative_int(fp, "fp")
    return _safe_divide(float(vn), float(fp + vn), "especificidade")


def calcular_acuracia(vp: int, vn: int, fp: int, fn: int) -> float:
    """Calcula a Acuracia: (VP + VN) / N, onde N = VP + VN + FP + FN."""
    _validate_non_negative_int(vp, "vp")
    _validate_non_negative_int(vn, "vn")
    _validate_non_negative_int(fp, "fp")
    _validate_non_negative_int(fn, "fn")
    n = vp + vn + fp + fn
    return _safe_divide(float(vp + vn), float(n), "acuracia")


def calcular_precisao(vp: int, fp: int) -> float:
    """Calcula a Precisao: VP / (VP + FP)."""
    _validate_non_negative_int(vp, "vp")
    _validate_non_negative_int(fp, "fp")
    return _safe_divide(float(vp), float(vp + fp), "precisao")


def calcular_f_score(precisao: float, sensibilidade: float) -> float:
    """Calcula o F-score (F1): 2 * (precisao * sensibilidade) / (precisao + sensibilidade)."""
    return _safe_divide(
        2.0 * (precisao * sensibilidade),
        precisao + sensibilidade,
        "f_score",
    )


def extrair_contagens_matriz_confusao(
    matriz_confusao: Sequence[Sequence[int]],
    layout: str = "sklearn",
    classe_positiva: int = 1,
) -> ConfusionMatrixCounts:
    """Extrai VP, VN, FP e FN de uma matriz de confusao 2x2 ou multiclasse NxN.

    Args:
        matriz_confusao: Matriz quadrada NxN (linhas = classes reais, colunas = preditas).
        layout: Para matriz 2x2:
            - ``'sklearn'`` (padrao): ``[[VN, FP], [FN, VP]]``
            - ``'positivo_primeiro'``: ``[[VP, FN], [FP, VN]]``
        classe_positiva: Indice da classe considerada positiva em matrizes NxN (N > 2).
    """
    if isinstance(matriz_confusao, (str, bytes)) or not isinstance(matriz_confusao, Sequence):
        raise ValueError("A matriz de confusao deve ser uma sequencia bidimensional (NxN).")

    n_rows = len(matriz_confusao)
    if n_rows < 2:
        raise ValueError("A matriz de confusao deve ser quadrada com dimensao minima 2x2.")

    normalized_matrix: list[list[int]] = []
    for r_idx, row in enumerate(matriz_confusao):
        if isinstance(row, (str, bytes)) or not isinstance(row, Sequence) or len(row) != n_rows:
            raise ValueError("A matriz de confusao deve ser quadrada com dimensao minima 2x2.")
        normalized_row: list[int] = []
        for c_idx, val in enumerate(row):
            normalized_row.append(_validate_non_negative_int(val, f"matriz[{r_idx}][{c_idx}]"))
        normalized_matrix.append(normalized_row)

    if n_rows == 2:
        if layout == "sklearn":
            vn, fp = normalized_matrix[0][0], normalized_matrix[0][1]
            fn, vp = normalized_matrix[1][0], normalized_matrix[1][1]
            return ConfusionMatrixCounts(vp=vp, vn=vn, fp=fp, fn=fn)
        if layout == "positivo_primeiro":
            vp, fn = normalized_matrix[0][0], normalized_matrix[0][1]
            fp, vn = normalized_matrix[1][0], normalized_matrix[1][1]
            return ConfusionMatrixCounts(vp=vp, vn=vn, fp=fp, fn=fn)
        raise ValueError(f"Layout desconhecido: '{layout}'. Use 'sklearn' ou 'positivo_primeiro'.")

    if not 0 <= classe_positiva < n_rows:
        raise ValueError(f"Indice classe_positiva={classe_positiva} fora do intervalo [0, {n_rows - 1}].")

    total = sum(val for row in normalized_matrix for val in row)
    vp = normalized_matrix[classe_positiva][classe_positiva]
    fn = sum(normalized_matrix[classe_positiva]) - vp
    fp = sum(normalized_matrix[i][classe_positiva] for i in range(n_rows)) - vp
    vn = total - vp - fp - fn
    return ConfusionMatrixCounts(vp=vp, vn=vn, fp=fp, fn=fn)


def metrics_from_counts(vp: int, vn: int, fp: int, fn: int) -> ClassificationMetrics:
    """Calcula todas as metricas a partir dos valores explicitos de VP, VN, FP e FN."""
    counts = ConfusionMatrixCounts(vp=vp, vn=vn, fp=fp, fn=fn)
    sensibilidade = calcular_sensibilidade(counts.vp, counts.fn)
    especificidade = calcular_especificidade(counts.vn, counts.fp)
    acuracia = calcular_acuracia(counts.vp, counts.vn, counts.fp, counts.fn)
    precisao = calcular_precisao(counts.vp, counts.fp)
    f_score = calcular_f_score(precisao, sensibilidade)

    return ClassificationMetrics(
        vp=counts.vp,
        vn=counts.vn,
        fp=counts.fp,
        fn=counts.fn,
        total_amostras=counts.total,
        sensibilidade=sensibilidade,
        especificidade=especificidade,
        acuracia=acuracia,
        precisao=precisao,
        f_score=f_score,
    )


def metrics_from_matrix(
    matriz_confusao: Sequence[Sequence[int]],
    layout: str = "sklearn",
    classe_positiva: int = 1,
) -> ClassificationMetrics:
    """Calcula todas as metricas a partir de uma matriz de confusao arbitraria."""
    counts = extrair_contagens_matriz_confusao(
        matriz_confusao=matriz_confusao,
        layout=layout,
        classe_positiva=classe_positiva,
    )
    return metrics_from_counts(vp=counts.vp, vn=counts.vn, fp=counts.fp, fn=counts.fn)


def save_metrics_report(
    metrics: ClassificationMetrics,
    output_dir: Path | None = None,
    prefix: str = "evaluation",
) -> Path:
    """Salva o relatorio de metricas em JSON e, se Matplotlib estiver instalado, plota grafico."""
    target_dir = ensure_directory(output_dir or (OUTPUTS_DIR / "metrics"))
    json_path = target_dir / f"{prefix}_metrics.json"
    json_path.write_text(json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Metricas salvas em JSON: %s", json_path)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, (ax_cm, ax_bar) = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.suptitle("Aegis AI - Matriz de Confusao e Metricas", fontsize=13, fontweight="bold")

        cm = [[metrics.vn, metrics.fp], [metrics.fn, metrics.vp]]
        ax_cm.imshow(cm, cmap="Blues")
        ax_cm.set_xticks([0, 1])
        ax_cm.set_yticks([0, 1])
        ax_cm.set_xticklabels(["Pred. Negativo", "Pred. Positivo"])
        ax_cm.set_yticklabels(["Real Negativo", "Real Positivo"])
        ax_cm.set_title("Matriz de Confusao")
        labels = [[f"VN\n{metrics.vn}", f"FP\n{metrics.fp}"], [f"FN\n{metrics.fn}", f"VP\n{metrics.vp}"]]
        for i in range(2):
            for j in range(2):
                ax_cm.text(j, i, labels[i][j], ha="center", va="center", fontsize=11, fontweight="bold")

        metric_names = ["Sensibilidade", "Especificidade", "Acuracia", "Precisao", "F-score"]
        metric_vals = [
            metrics.sensibilidade,
            metrics.especificidade,
            metrics.acuracia,
            metrics.precisao,
            metrics.f_score,
        ]
        bars = ax_bar.bar(metric_names, metric_vals, color="#2563EB")
        ax_bar.set_ylim(0, 1.12)
        ax_bar.set_ylabel("Pontuacao (0 a 1)")
        ax_bar.set_title("Metricas de Desempenho")
        ax_bar.tick_params(axis="x", rotation=15)
        for bar, val in zip(bars, metric_vals):
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.02,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        plot_path = target_dir / f"{prefix}_summary.png"
        plt.tight_layout()
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Grafico de metricas salvo em: %s", plot_path)
    except ImportError:
        logger.debug("Matplotlib nao disponivel; grafico de metricas ignorado (JSON salvo com sucesso).")

    return json_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser de argumentos da CLI do modulo de metricas."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 3 DIO: Calculo de Metricas de Avaliacao."
    )
    parser.add_argument("--vp", type=int, default=85, help="Verdadeiros Positivos (padrao: 85).")
    parser.add_argument("--vn", type=int, default=90, help="Verdadeiros Negativos (padrao: 90).")
    parser.add_argument("--fp", type=int, default=10, help="Falsos Positivos (padrao: 10).")
    parser.add_argument("--fn", type=int, default=15, help="Falsos Negativos (padrao: 15).")
    parser.add_argument(
        "--matrix",
        type=str,
        default=None,
        help='Matriz JSON arbitraria, ex.: "[[90, 10], [15, 85]]" (sobrescreve --vp/--vn/--fp/--fn).',
    )
    parser.add_argument(
        "--layout",
        choices=["sklearn", "positivo_primeiro"],
        default="sklearn",
        help="Layout da matriz 2x2 (padrao: sklearn -> [[VN, FP], [FN, VP]]).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Salva o relatorio JSON (e grafico se Matplotlib estiver instalado) em outputs/metrics/.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Executa um exemplo completo de calculo de metricas no terminal."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        if args.matrix:
            parsed_matrix = json.loads(args.matrix)
            result = metrics_from_matrix(parsed_matrix, layout=args.layout)
        else:
            result = metrics_from_counts(vp=args.vp, vn=args.vn, fp=args.fp, fn=args.fn)

        print(result.format_report())

        if args.save:
            save_metrics_report(result)
        return 0
    except Exception as exc:
        logger.error("Erro ao calcular metricas: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
