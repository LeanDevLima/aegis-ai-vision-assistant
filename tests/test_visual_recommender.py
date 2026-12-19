"""Testes unitarios e funcionais para o Modulo 6 (Recomendacao 100% Visual)."""

from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules.visual_recommender.recommender import VisualRecommender

HAS_SKLEARN_NP = all(
    importlib.util.find_spec(pkg) is not None for pkg in ("numpy", "sklearn", "PIL")
)


class _PurePythonCosineNN:
    """Mock leve de NearestNeighbors(metric='cosine') apenas para ambientes sem scikit-learn."""

    def __init__(self, **kwargs) -> None:
        self._vectors: list[list[float]] = []

    def fit(self, matrix) -> "_PurePythonCosineNN":
        self._vectors = [list(row) for row in matrix]
        return self

    def kneighbors(self, query_matrix, n_neighbors: int):
        q = list(query_matrix[0])
        q_norm = math.sqrt(sum(v * v for v in q)) or 1.0
        scored = []
        for idx, vec in enumerate(self._vectors):
            v_norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            cos_sim = sum(a * b for a, b in zip(q, vec)) / (q_norm * v_norm)
            scored.append((max(0.0, 1.0 - cos_sim), idx))
        scored.sort(key=lambda pair: pair[0])
        top = scored[:n_neighbors]
        return [[d for d, _ in top]], [[i for _, i in top]]


class TestVisualRecommender(unittest.TestCase):
    """Valida similaridade visual pura (sem texto) e edge cases de catalogo."""

    def test_invalid_backbone_and_edge_case_errors(self) -> None:
        with self.assertRaises(ValueError):
            VisualRecommender(backbone="backbone_invalido")

        with tempfile.TemporaryDirectory() as tmp:
            rec = VisualRecommender(backbone="mobilenetv2", output_dir=Path(tmp))

            # Catalogo inexistente
            with self.assertRaises(FileNotFoundError):
                rec.index_catalog(Path(tmp) / "nao_existe")

            # Catalogo vazio
            empty_dir = Path(tmp) / "empty_catalog"
            empty_dir.mkdir()
            with self.assertRaises(ValueError):
                rec.index_catalog(empty_dir)

            # Recommend sem indexar
            with self.assertRaises(RuntimeError):
                rec.recommend(Path(tmp) / "q.jpg", top_k=3)

            # top_k <= 0
            with self.assertRaises(ValueError):
                rec.recommend(Path(tmp) / "q.jpg", top_k=0)

            # Query inexistente
            with self.assertRaises(FileNotFoundError):
                rec.extract_embedding(Path(tmp) / "query_nao_existe.jpg")

    def test_pure_visual_similarity_ignores_textual_metadata_and_handles_large_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            catalog = Path(tmp) / "catalog"
            catalog.mkdir()

            # Nomes de arquivo propositalmente enganosos para provar que texto NAO entra no calculo
            img_a = catalog / "relogio_luxo_9999_reais_marca_X.jpg"
            img_b = catalog / "sapato_barato_10_reais_marca_Y.jpg"
            img_c = catalog / "relogio_luxo_9999_reais_marca_X_clone_texto.jpg"
            query = Path(tmp) / "relogio_luxo_consulta.jpg"
            for p in (img_a, img_b, img_c, query):
                p.write_bytes(b"\xff\xd8\xff\xd9")

            # Embeddings visuais sinteticos:
            # query e visualmente identica a img_b (apesar do nome de arquivo completamente oposto!)
            fake_embeddings = {
                img_a.resolve(): [0.0, 1.0, 0.0],
                img_b.resolve(): [1.0, 0.0, 0.0],
                img_c.resolve(): [0.0, 0.0, 1.0],
                query.resolve(): [1.0, 0.0, 0.0],
            }

            class _FakeVec(list):
                def reshape(self, *_args):
                    return [self]

            def fake_extract(path: Path):
                return _FakeVec(fake_embeddings[Path(path).resolve()])

            rec = VisualRecommender(backbone="mobilenetv2", output_dir=Path(tmp) / "out")

            if HAS_SKLEARN_NP:
                import numpy as np

                def real_np_extract(path: Path):
                    return np.array(fake_embeddings[Path(path).resolve()], dtype=np.float32)

                with patch.object(rec, "extract_embedding", side_effect=real_np_extract):
                    count = rec.index_catalog(catalog, use_cache=False)
                    self.assertEqual(count, 3)
                    # Edge case: top_k=10 maior que o catalogo (3 imagens)
                    results = rec.recommend(query, top_k=10)
            else:
                fake_np = type("FakeNP", (), {"vstack": staticmethod(lambda vecs: list(vecs))})
                with patch.object(
                    rec, "_import_index_dependencies", return_value=(fake_np, _PurePythonCosineNN)
                ), patch.object(rec, "extract_embedding", side_effect=fake_extract):
                    count = rec.index_catalog(catalog, use_cache=False)
                    self.assertEqual(count, 3)
                    results = rec.recommend(query, top_k=10)

            self.assertEqual(len(results), 3)
            # Item mais similar DEVE ser img_b (pela vetorizacao visual, ignorando o texto do nome)
            self.assertEqual(results[0].image_path.resolve(), img_b.resolve())
            self.assertTrue(math.isclose(results[0].similarity, 1.0, abs_tol=1e-5))


if __name__ == "__main__":
    unittest.main()
