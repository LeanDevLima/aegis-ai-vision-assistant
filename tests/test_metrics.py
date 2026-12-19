"""Testes unitarios e de borda para o Modulo 3 (Metricas de Avaliacao)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modules.metrics.evaluation_metrics import (
    calcular_acuracia,
    calcular_especificidade,
    calcular_f_score,
    calcular_precisao,
    calcular_sensibilidade,
    metrics_from_counts,
    metrics_from_matrix,
    save_metrics_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestEvaluationMetrics(unittest.TestCase):
    """Valida formulas matematicas, matrizes arbitrarias, CLI e edge cases."""

    def test_exact_math_formulas_from_counts_and_matrix(self) -> None:
        m_counts = metrics_from_counts(vp=85, vn=90, fp=10, fn=15)
        m_matrix = metrics_from_matrix([[90, 10], [15, 85]], layout="sklearn")
        m_pos_first = metrics_from_matrix([[85, 15], [10, 90]], layout="positivo_primeiro")

        self.assertEqual(m_counts, m_matrix)
        self.assertEqual(m_counts, m_pos_first)
        self.assertEqual(m_counts.total_amostras, 200)
        self.assertTrue(math.isclose(m_counts.sensibilidade, 85 / (85 + 15), rel_tol=1e-9))
        self.assertTrue(math.isclose(m_counts.especificidade, 90 / (10 + 90), rel_tol=1e-9))
        self.assertTrue(math.isclose(m_counts.acuracia, (85 + 90) / 200, rel_tol=1e-9))
        self.assertTrue(math.isclose(m_counts.precisao, 85 / (85 + 10), rel_tol=1e-9))

        expected_f1 = 2 * (m_counts.precisao * m_counts.sensibilidade) / (
            m_counts.precisao + m_counts.sensibilidade
        )
        self.assertTrue(math.isclose(m_counts.f_score, expected_f1, rel_tol=1e-9))

    def test_zero_division_edge_cases(self) -> None:
        # Todos zero -> nao lanca ZeroDivisionError
        all_zero = metrics_from_counts(vp=0, vn=0, fp=0, fn=0)
        self.assertEqual(all_zero.total_amostras, 0)
        self.assertEqual(all_zero.sensibilidade, 0.0)
        self.assertEqual(all_zero.especificidade, 0.0)
        self.assertEqual(all_zero.acuracia, 0.0)
        self.assertEqual(all_zero.precisao, 0.0)
        self.assertEqual(all_zero.f_score, 0.0)

        # Precisao indefinida (VP=0, FP=0)
        undef_prec = metrics_from_counts(vp=0, vn=50, fp=0, fn=10)
        self.assertEqual(undef_prec.precisao, 0.0)
        self.assertEqual(undef_prec.f_score, 0.0)
        self.assertEqual(undef_prec.especificidade, 1.0)

        # Sensibilidade indefinida (VP=0, FN=0)
        undef_sens = metrics_from_counts(vp=0, vn=40, fp=10, fn=0)
        self.assertEqual(undef_sens.sensibilidade, 0.0)
        self.assertEqual(undef_sens.f_score, 0.0)

        # F-score com precisao=0 e sensibilidade=0
        self.assertEqual(calcular_f_score(0.0, 0.0), 0.0)

    def test_negative_and_malformed_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            metrics_from_counts(vp=-1, vn=10, fp=2, fn=3)
        with self.assertRaises(ValueError):
            metrics_from_matrix([[-5, 10], [15, 85]])
        with self.assertRaises(ValueError):
            metrics_from_matrix([[10, -2, 0], [1, 20, 3], [0, 1, 15]], classe_positiva=0)
        with self.assertRaises(ValueError):
            metrics_from_matrix([1, 2])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            calcular_precisao(-1, 5)
        with self.assertRaises(ValueError):
            calcular_sensibilidade(5, -1)
        with self.assertRaises(ValueError):
            calcular_especificidade(-1, 0)
        with self.assertRaises(ValueError):
            calcular_acuracia(1, 1, -1, 1)

    def test_save_metrics_report_and_cli_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics = metrics_from_counts(vp=85, vn=90, fp=10, fn=15)
            json_path = save_metrics_report(metrics, output_dir=Path(tmp), prefix="qa_test")
            self.assertTrue(json_path.exists())
            saved = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_amostras"], 200)
            self.assertTrue(math.isclose(saved["acuracia"], 0.875, rel_tol=1e-9))

        res_matrix = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main.py"), "metrics", "--matrix", "[[90, 10], [15, 85]]"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res_matrix.returncode, 0)
        self.assertIn("0.8750", res_matrix.stdout)
        self.assertIn("0.8947", res_matrix.stdout)


if __name__ == "__main__":
    unittest.main()
