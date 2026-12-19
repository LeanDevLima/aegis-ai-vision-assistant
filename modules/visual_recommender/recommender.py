"""Modulo 6 (Desafio DIO): Sistema de Recomendacao por Imagens (100% Visual).

Extrai embeddings visuais (formato, cor e textura) diretamente dos pixels das
imagens utilizando uma CNN pre-treinada do TensorFlow/Keras (`MobileNetV2` ou
`ResNet50` com `include_top=False, pooling='avg'`).

IMPORTANTE: Nenhum dado textual (preco, marca, modelo, loja ou nome de arquivo)
e utilizado no calculo da recomendacao — apenas a similaridade de cosseno entre
os vetores de caracteristicas visuais via `sklearn.neighbors.NearestNeighbors`.

Uso independente:
    python -m modules.visual_recommender.recommender \
        --catalog-dir data/datasets/catalog \
        --query data/sample_images/consulta.jpg \
        --top-k 5 \
        --backbone mobilenetv2
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import (
    DATASETS_DIR,
    OUTPUTS_DIR,
    SAMPLE_IMAGES_DIR,
    configure_tensorflow_device,
    ensure_directory,
    setup_logging,
)

logger = setup_logging("aegis_ai.visual_recommender")

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class RecommendationItem:
    """Item recomendado com sua pontuacao de similaridade visual (cosseno)."""

    image_path: Path
    similarity: float
    cosine_distance: float


class VisualRecommender:
    """Motor de recomendacao puramente visual baseado em embeddings de CNN + k-NN."""

    def __init__(
        self,
        backbone: str | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.backbone_name = (
            backbone or os.getenv("AEGIS_RECOMMENDER_BACKBONE", "mobilenetv2")
        ).strip().lower()
        if self.backbone_name not in {"mobilenetv2", "resnet50"}:
            raise ValueError(
                f"Backbone invalido: '{self.backbone_name}'. Escolha 'mobilenetv2' ou 'resnet50'."
            )

        self.output_dir = ensure_directory(output_dir or (OUTPUTS_DIR / "visual_recommender"))
        self.img_size: tuple[int, int] = (224, 224)

        self._model: Any = None
        self._preprocess_fn: Any = None
        self._catalog_paths: list[Path] = []
        self._embeddings: Any = None
        self._nn_index: Any = None

    @staticmethod
    def _import_index_dependencies():
        """Importa dependencias leves de indexacao/similaridade (NumPy + scikit-learn)."""
        try:
            import numpy as np
            from sklearn.neighbors import NearestNeighbors
        except ImportError as exc:
            raise ImportError(
                "Dependencias ausentes para indexacao de similaridade visual. "
                "Instale com: pip install numpy scikit-learn"
            ) from exc
        return np, NearestNeighbors

    @staticmethod
    def _import_dependencies():
        """Importa dependencias completas de extracao visual (NumPy, TensorFlow, Pillow, scikit-learn)."""
        try:
            import numpy as np
            import tensorflow as tf
            from PIL import Image
            from sklearn.neighbors import NearestNeighbors
        except ImportError as exc:
            raise ImportError(
                "Dependencias ausentes para o recomendador visual. "
                "Instale com: pip install tensorflow scikit-learn pillow numpy matplotlib"
            ) from exc
        return np, tf, Image, NearestNeighbors

    def _load_extractor(self) -> tuple[Any, Any]:
        """Inicializa o extrator de embeddings (CNN pre-treinada sem camada densa final)."""
        if self._model is not None:
            return self._model, self._preprocess_fn

        _, tf, _, _ = self._import_dependencies()
        configure_tensorflow_device()

        if self.backbone_name == "resnet50":
            self._model = tf.keras.applications.ResNet50(
                weights="imagenet",
                include_top=False,
                pooling="avg",
                input_shape=(*self.img_size, 3),
            )
            self._preprocess_fn = tf.keras.applications.resnet50.preprocess_input
        else:
            self._model = tf.keras.applications.MobileNetV2(
                weights="imagenet",
                include_top=False,
                pooling="avg",
                input_shape=(*self.img_size, 3),
            )
            self._preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input

        logger.info("Extrator visual '%s' carregado (include_top=False, pooling='avg').", self.backbone_name)
        return self._model, self._preprocess_fn

    def extract_embedding(self, image_path: Path) -> Any:
        """Extrai o vetor de caracteristicas visuais L2-normalizado de uma unica imagem."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Imagem nao encontrada: {path}")

        np, _, Image, _ = self._import_dependencies()
        model, preprocess_fn = self._load_extractor()

        with Image.open(path) as img:
            rgb = img.convert("RGB").resize(self.img_size)
            arr = np.asarray(rgb, dtype=np.float32)

        batch = np.expand_dims(arr, axis=0)
        preprocessed = preprocess_fn(batch)
        embedding = model.predict(preprocessed, verbose=0)[0].astype(np.float32)

        norm = float(np.linalg.norm(embedding))
        if norm > 0.0:
            embedding = embedding / norm
        return embedding

    def index_catalog(self, catalog_dir: Path, use_cache: bool = True) -> int:
        """Extrai e indexa os embeddings visuais de todas as imagens de um catalogo."""
        catalog_path = Path(catalog_dir)
        if not catalog_path.exists():
            raise FileNotFoundError(
                f"Diretorio de catalogo nao encontrado: {catalog_path}. "
                "Adicione imagens de itens em data/datasets/catalog/."
            )

        image_paths = sorted(
            p
            for p in catalog_path.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        if not image_paths:
            raise ValueError(f"Nenhuma imagem encontrada no catalogo: {catalog_path}")

        np, NearestNeighbors = self._import_index_dependencies()

        cache_file = self.output_dir / f"embeddings_{self.backbone_name}.npz"
        path_strings = [str(p.resolve()) for p in image_paths]

        embeddings_matrix = None
        if use_cache and cache_file.exists():
            try:
                cached = np.load(cache_file, allow_pickle=False)
                cached_paths = cached["paths"].tolist()
                if cached_paths == path_strings:
                    embeddings_matrix = cached["embeddings"]
                    logger.info(
                        "Embeddings carregados do cache local (%d itens): %s",
                        len(image_paths),
                        cache_file,
                    )
            except Exception as exc:
                logger.debug("Cache de embeddings ignorado (%s); recalculando.", exc)

        if embeddings_matrix is None:
            logger.info("Extraindo embeddings visuais de %d imagens do catalogo...", len(image_paths))
            vectors = [self.extract_embedding(p) for p in image_paths]
            embeddings_matrix = np.vstack(vectors)
            if use_cache:
                np.savez_compressed(
                    cache_file,
                    paths=np.array(path_strings),
                    embeddings=embeddings_matrix,
                )
                logger.info("Cache de embeddings salvo em: %s", cache_file)

        self._catalog_paths = image_paths
        self._embeddings = embeddings_matrix
        self._nn_index = NearestNeighbors(metric="cosine", algorithm="brute")
        self._nn_index.fit(self._embeddings)
        return len(self._catalog_paths)

    def recommend(
        self,
        query_image: Path,
        top_k: int = 5,
        exclude_exact_same_file: bool = True,
    ) -> list[RecommendationItem]:
        """Retorna os `top_k` itens visualmente mais similares a imagem de consulta."""
        if top_k <= 0:
            raise ValueError(f"top_k deve ser um inteiro positivo (>= 1), recebido: {top_k}.")
        if self._nn_index is None or not self._catalog_paths:
            raise RuntimeError("Catalogo nao indexado. Chame `index_catalog(catalog_dir)` primeiro.")

        query_path = Path(query_image).resolve()
        query_embedding = self.extract_embedding(query_path).reshape(1, -1)

        n_candidates = min(len(self._catalog_paths), top_k + (1 if exclude_exact_same_file else 0))
        distances, indices = self._nn_index.kneighbors(query_embedding, n_neighbors=n_candidates)

        recommendations: list[RecommendationItem] = []
        for dist, idx in zip(distances[0], indices[0]):
            candidate_path = self._catalog_paths[int(idx)]
            if exclude_exact_same_file and candidate_path.resolve() == query_path:
                continue
            cosine_dist = float(dist)
            similarity = max(0.0, min(1.0, 1.0 - cosine_dist))
            recommendations.append(
                RecommendationItem(
                    image_path=candidate_path,
                    similarity=similarity,
                    cosine_distance=cosine_dist,
                )
            )
            if len(recommendations) >= top_k:
                break

        return recommendations

    def save_recommendations_grid(
        self,
        query_image: Path,
        recommendations: list[RecommendationItem],
        output_path: Path | None = None,
        show: bool = False,
    ) -> Path:
        """Plota a imagem de consulta lado a lado com os itens mais similares encontrados."""
        try:
            import matplotlib

            if not show:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Matplotlib e Pillow sao necessarios para plotar as recomendacoes."
            ) from exc

        total_cols = 1 + len(recommendations)
        fig, axes = plt.subplots(1, total_cols, figsize=(3.4 * total_cols, 4.2))
        if total_cols == 1:
            axes = [axes]

        fig.suptitle(
            f"Aegis AI - Recomendacao por Similaridade Visual ({self.backbone_name.upper()})",
            fontsize=13,
            fontweight="bold",
        )

        with Image.open(query_image) as q_img:
            axes[0].imshow(q_img.convert("RGB"))
        axes[0].set_title("Imagem Consulta", fontweight="bold", color="#1D4ED8")
        axes[0].axis("off")

        for col_idx, item in enumerate(recommendations, start=1):
            with Image.open(item.image_path) as rec_img:
                axes[col_idx].imshow(rec_img.convert("RGB"))
            axes[col_idx].set_title(
                f"Top {col_idx}\nSim: {item.similarity * 100:.1f}%",
                fontsize=10,
            )
            axes[col_idx].axis("off")

        final_path = output_path or (self.output_dir / f"{Path(query_image).stem}_recommendations.png")
        ensure_directory(final_path.parent)
        plt.tight_layout()
        fig.savefig(final_path, dpi=150, bbox_inches="tight")
        logger.info("Grade de recomendacoes salva em: %s", final_path)

        if show:
            plt.show()
        plt.close(fig)
        return final_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do recomendador visual."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 6 DIO: Sistema de Recomendacao por Similaridade Visual."
    )
    parser.add_argument(
        "--catalog-dir",
        type=Path,
        default=Path(os.getenv("AEGIS_CATALOG_DIR", str(DATASETS_DIR / "catalog"))),
        help="Pasta contendo o catalogo de imagens para indexacao visual.",
    )
    parser.add_argument(
        "--query",
        "-q",
        type=Path,
        default=SAMPLE_IMAGES_DIR / "query.jpg",
        help="Caminho da imagem de consulta.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(os.getenv("AEGIS_RECOMMENDER_TOP_K", "5")),
        help="Quantidade de itens similares retornados (padrao: 5).",
    )
    parser.add_argument(
        "--backbone",
        choices=["mobilenetv2", "resnet50"],
        default=os.getenv("AEGIS_RECOMMENDER_BACKBONE", "mobilenetv2"),
        help="CNN extratora de embeddings visuais (padrao: mobilenetv2).",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Forca recalculo dos embeddings do catalogo sem usar cache local.",
    )
    parser.add_argument("--show", action="store_true", help="Exibe a grade visual em janela.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do recomendador visual."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    recommender = VisualRecommender(backbone=args.backbone)

    try:
        recommender.index_catalog(args.catalog_dir, use_cache=not args.no_cache)
        items = recommender.recommend(query_image=args.query, top_k=args.top_k)

        if not items:
            logger.info("Nenhum item similar encontrado no catalogo.")
            return 0

        for rank, item in enumerate(items, start=1):
            logger.info(
                "  [Top %d] similaridade=%.2f%% | arquivo=%s",
                rank,
                item.similarity * 100,
                item.image_path,
            )

        recommender.save_recommendations_grid(
            query_image=args.query,
            recommendations=items,
            show=args.show,
        )
        return 0
    except Exception as exc:
        logger.error("Erro no recomendador visual: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
