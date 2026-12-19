"""Testes funcionais e de borda para o Modulo 1 (Pre-processamento: Cinza e Binarizacao)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modules.preprocessing.image_converter import ImageConverter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HAS_NUMPY_PIL_MPL = all(
    importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "PIL", "matplotlib")
)


class TestPreprocessing(unittest.TestCase):
    """Testa conversao para niveis de cinza, binarizacao, limites e erros."""

    def test_nonexistent_file_fails_gracefully_without_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            converter = ImageConverter(output_dir=Path(tmp))
            with self.assertRaises(FileNotFoundError):
                converter.process_file(Path(tmp) / "nao_existe.png", threshold=127)

        res = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main.py"), "preprocess", "--input", "nao_existe_qa.png"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 1)
        self.assertNotIn("Traceback", res.stderr)

    @unittest.skipUnless(HAS_NUMPY_PIL_MPL, "Requer numpy, pillow e matplotlib instalados")
    def test_demo_pipeline_and_math_invariants(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            converter = ImageConverter(output_dir=out_dir)
            sample = converter.generate_synthetic_sample(size=128)
            result = converter.process_array(
                rgb_image=sample,
                stem="qa_demo",
                threshold=127,
                save_outputs=True,
                show=False,
            )

            # Cinza: 2D, 1 canal, intervalo [0, 255]
            self.assertEqual(result.grayscale.ndim, 2)
            self.assertEqual(result.grayscale.dtype, np.uint8)
            self.assertGreaterEqual(int(result.grayscale.min()), 0)
            self.assertLessEqual(int(result.grayscale.max()), 255)

            # Binaria: subconjunto estrito de {0, 255}
            unique_vals = set(np.unique(result.binary).tolist())
            self.assertTrue(unique_vals.issubset({0, 255}), f"Valores inesperados: {unique_vals}")

            # Arquivos gerados em disco
            self.assertIsNotNone(result.grayscale_path)
            self.assertIsNotNone(result.binary_path)
            self.assertIsNotNone(result.comparison_path)
            self.assertTrue(result.grayscale_path.exists())
            self.assertTrue(result.binary_path.exists())
            self.assertTrue(result.comparison_path.exists())

            # Edge cases: threshold=0 e threshold=255
            bin_zero = converter.to_binary(result.grayscale, threshold=0)
            self.assertEqual(set(np.unique(bin_zero).tolist()), {255})

            bin_255 = converter.to_binary(result.grayscale, threshold=255)
            self.assertTrue(set(np.unique(bin_255).tolist()).issubset({0, 255}))

            # Threshold fora do intervalo -> ValueError
            with self.assertRaises(ValueError):
                converter.to_binary(result.grayscale, threshold=-1)
            with self.assertRaises(ValueError):
                converter.to_binary(result.grayscale, threshold=256)

    @unittest.skipUnless(HAS_NUMPY_PIL_MPL, "Requer numpy, pillow e matplotlib instalados")
    def test_cli_preprocess_demo_generates_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = subprocess.run(
                [
                    sys.executable,
                    str(PROJECT_ROOT / "main.py"),
                    "preprocess",
                    "--demo",
                    "--threshold",
                    "127",
                    "--output-dir",
                    tmp,
                ],
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue((Path(tmp) / "synthetic_demo_gray.png").exists())
            self.assertTrue((Path(tmp) / "synthetic_demo_binary_t127.png").exists())
            self.assertTrue((Path(tmp) / "synthetic_demo_comparison_t127.png").exists())


if __name__ == "__main__":
    unittest.main()
