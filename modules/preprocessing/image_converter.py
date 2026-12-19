"""Modulo 1 (Desafio DIO): Conversao para Niveis de Cinza e Binarizacao (Lena).

Implementa a transformacao matematica explicita com NumPy de uma imagem colorida
RGB para:
1. Niveis de cinza (valores inteiros no intervalo [0, 255]) via formula de
   luminancia ITU-R BT.601: Y = 0.299*R + 0.587*G + 0.114*B.
2. Imagem binarizada / preto e branco (apenas valores 0 e 255) com limiar
   (threshold) configuravel.

Tambem salva as imagens individuais e um painel comparativo lado a lado
(Imagem Original, Imagem em Cinza e Imagem Binaria) usando Matplotlib.

Uso independente:
    python -m modules.preprocessing.image_converter --input data/sample_images/lena.png --threshold 127
    python -m modules.preprocessing.image_converter --demo
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

# Garante importacao limpa quando executado diretamente via `python modules/...`
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import OUTPUTS_DIR, SAMPLE_IMAGES_DIR, ensure_directory, setup_logging

if TYPE_CHECKING:
    import numpy as np

logger = setup_logging("aegis_ai.preprocessing")


@dataclass(frozen=True)
class PreprocessingResult:
    """Resultado completo do pipeline de conversao de imagem."""

    original_rgb: "np.ndarray"
    grayscale: "np.ndarray"
    binary: "np.ndarray"
    threshold: int
    grayscale_path: Path | None = None
    binary_path: Path | None = None
    comparison_path: Path | None = None


class ImageConverter:
    """Conversor de imagens coloridas para escala de cinza e binario usando NumPy."""

    # Pesos padrao de luminancia percebida pelo olho humano (ITU-R BT.601)
    LUMA_WEIGHTS: tuple[float, float, float] = (0.299, 0.587, 0.114)

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = ensure_directory(output_dir or (OUTPUTS_DIR / "preprocessing"))

    @staticmethod
    def _import_dependencies():
        """Importa dependencias graficas/numericas com mensagem amigavel caso ausentes."""
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            raise ImportError(
                "Dependencias ausentes para pre-processamento. "
                "Instale com: pip install numpy pillow matplotlib"
            ) from exc
        return np, Image

    def load_image(self, image_path: Path) -> "np.ndarray":
        """Carrega uma imagem do disco e retorna um array NumPy RGB (H, W, 3) uint8."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Imagem nao encontrada: {path}. Forneca um caminho valido ou use --demo."
            )

        np, Image = self._import_dependencies()
        with Image.open(path) as img:
            rgb_image = img.convert("RGB")
            array = np.asarray(rgb_image, dtype=np.uint8)

        logger.info("Imagem carregada: %s | shape=%s", path, array.shape)
        return array

    def generate_synthetic_sample(self, size: int = 512) -> "np.ndarray":
        """Gera uma imagem colorida sintetica em memoria para testes sem arquivo externo."""
        np, _ = self._import_dependencies()
        y, x = np.mgrid[0:size, 0:size]
        norm_x = x / float(size - 1)
        norm_y = y / float(size - 1)

        # Fundo com gradiente suave + formas geometricas de alto e medio contraste
        red = (norm_x * 220 + 25).astype(np.float32)
        green = (norm_y * 200 + 30).astype(np.float32)
        blue = (((1.0 - norm_x) * 0.5 + (1.0 - norm_y) * 0.5) * 230).astype(np.float32)

        image = np.stack([red, green, blue], axis=-1)

        # Circulo central brilhante (alvo visual)
        center = size // 2
        radius = size // 5
        mask_circle = (x - center) ** 2 + (y - center) ** 2 <= radius**2
        image[mask_circle] = [245.0, 210.0, 60.0]

        # Quadrado escuro no canto superior esquerdo
        sq = size // 4
        image[sq // 4 : sq, sq // 4 : sq] = [30.0, 40.0, 75.0]

        # Faixas verticais de teste no canto inferior direito
        for idx in range(4):
            start = center + idx * (size // 10)
            end = min(size - 20, start + size // 20)
            tone = 40 + idx * 65
            image[center + 40 : size - 20, start:end] = [tone, 255 - tone // 2, tone]

        return np.clip(image, 0, 255).astype(np.uint8)

    def to_grayscale(self, rgb_image: "np.ndarray") -> "np.ndarray":
        """Converte uma imagem RGB (H, W, 3) para niveis de cinza [0, 255] via NumPy.

        Formula matematica explicita (ITU-R BT.601):
            Gray(y, x) = 0.299 * R(y, x) + 0.587 * G(y, x) + 0.114 * B(y, x)
        """
        np, _ = self._import_dependencies()
        arr = np.asarray(rgb_image)
        if arr.ndim == 2:
            return arr.astype(np.uint8)
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"Formato de imagem invalido para RGB: shape={arr.shape}")

        r_weight, g_weight, b_weight = self.LUMA_WEIGHTS
        rgb_float = arr[..., :3].astype(np.float64)
        gray = (
            r_weight * rgb_float[..., 0]
            + g_weight * rgb_float[..., 1]
            + b_weight * rgb_float[..., 2]
        )
        return np.clip(np.rint(gray), 0, 255).astype(np.uint8)

    def to_binary(self, grayscale_image: "np.ndarray", threshold: int = 127) -> "np.ndarray":
        """Binariza uma imagem em niveis de cinza produzindo apenas valores 0 e 255.

        Formula matematica explicita:
            Bin(y, x) = 255 se Gray(y, x) >= threshold, senao 0
        """
        np, _ = self._import_dependencies()
        if not 0 <= threshold <= 255:
            raise ValueError(f"O threshold deve estar entre 0 e 255 (recebido: {threshold}).")

        gray = np.asarray(grayscale_image)
        if gray.ndim == 3:
            gray = self.to_grayscale(gray)

        binary = np.where(gray >= threshold, 255, 0).astype(np.uint8)
        return binary

    def save_comparison_figure(
        self,
        original_rgb: "np.ndarray",
        grayscale: "np.ndarray",
        binary: "np.ndarray",
        threshold: int,
        output_path: Path,
        show: bool = False,
    ) -> Path:
        """Salva (e opcionalmente exibe) os 3 estagios lado a lado usando Matplotlib."""
        try:
            import matplotlib

            if not show:
                matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise ImportError(
                "Matplotlib e necessario para gerar o comparativo visual. "
                "Instale com: pip install matplotlib"
            ) from exc

        ensure_directory(output_path.parent)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle(
            f"Aegis AI - Pre-processamento (Threshold = {threshold})",
            fontsize=14,
            fontweight="bold",
        )

        axes[0].imshow(original_rgb)
        axes[0].set_title("Imagem Original (RGB)")
        axes[0].axis("off")

        axes[1].imshow(grayscale, cmap="gray", vmin=0, vmax=255)
        axes[1].set_title("Imagem em Cinza (0-255)")
        axes[1].axis("off")

        axes[2].imshow(binary, cmap="gray", vmin=0, vmax=255)
        axes[2].set_title(f"Imagem Binaria (0 / 255, T={threshold})")
        axes[2].axis("off")

        plt.tight_layout()
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info("Comparativo lado a lado salvo em: %s", output_path)

        if show:
            plt.show()
        plt.close(fig)
        return output_path

    def process_array(
        self,
        rgb_image: "np.ndarray",
        stem: str = "sample",
        threshold: int = 127,
        save_outputs: bool = True,
        show: bool = False,
    ) -> PreprocessingResult:
        """Executa conversao completa (cinza + binaria) sobre um array RGB."""
        _, Image = self._import_dependencies()
        grayscale = self.to_grayscale(rgb_image)
        binary = self.to_binary(grayscale, threshold=threshold)

        gray_path: Path | None = None
        bin_path: Path | None = None
        comp_path: Path | None = None

        if save_outputs:
            gray_path = self.output_dir / f"{stem}_gray.png"
            bin_path = self.output_dir / f"{stem}_binary_t{threshold}.png"
            comp_path = self.output_dir / f"{stem}_comparison_t{threshold}.png"

            Image.fromarray(grayscale, mode="L").save(gray_path)
            Image.fromarray(binary, mode="L").save(bin_path)
            self.save_comparison_figure(
                original_rgb=rgb_image,
                grayscale=grayscale,
                binary=binary,
                threshold=threshold,
                output_path=comp_path,
                show=show,
            )
            logger.info("Arquivos salvos: cinza=%s | binaria=%s", gray_path, bin_path)

        return PreprocessingResult(
            original_rgb=rgb_image,
            grayscale=grayscale,
            binary=binary,
            threshold=threshold,
            grayscale_path=gray_path,
            binary_path=bin_path,
            comparison_path=comp_path,
        )

    def process_file(
        self,
        image_path: Path,
        threshold: int = 127,
        save_outputs: bool = True,
        show: bool = False,
    ) -> PreprocessingResult:
        """Carrega uma imagem do disco e executa o pipeline completo de conversao."""
        path = Path(image_path)
        rgb = self.load_image(path)
        return self.process_array(
            rgb_image=rgb,
            stem=path.stem,
            threshold=threshold,
            save_outputs=save_outputs,
            show=show,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser de argumentos da CLI do modulo."""
    default_threshold = int(os.getenv("AEGIS_DEFAULT_THRESHOLD", "127"))
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 1 DIO: Niveis de Cinza e Binarizacao de Imagens."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        default=SAMPLE_IMAGES_DIR / "lena.png",
        help="Caminho da imagem colorida de entrada (padrao: data/sample_images/lena.png).",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=int,
        default=default_threshold,
        help=f"Limiar de binarizacao entre 0 e 255 (padrao: {default_threshold}).",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        type=Path,
        default=OUTPUTS_DIR / "preprocessing",
        help="Diretorio de saida para salvar as imagens processadas.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe a janela interativa do Matplotlib alem de salvar em disco.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Gera uma imagem colorida sintetica em memoria caso nenhuma imagem exista.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do modulo de pre-processamento."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    converter = ImageConverter(output_dir=args.output_dir)

    try:
        if args.demo:
            synthetic = converter.generate_synthetic_sample(size=512)
            result = converter.process_array(
                rgb_image=synthetic,
                stem="synthetic_demo",
                threshold=args.threshold,
                save_outputs=True,
                show=args.show,
            )
        else:
            result = converter.process_file(
                image_path=args.input,
                threshold=args.threshold,
                save_outputs=True,
                show=args.show,
            )

        logger.info(
            "Concluido! Cinza min=%d max=%d | Binaria valores unicos=%s | Comparativo=%s",
            int(result.grayscale.min()),
            int(result.grayscale.max()),
            sorted(set(result.binary.ravel().tolist())),
            result.comparison_path,
        )
        return 0
    except Exception as exc:
        logger.error("Falha no pre-processamento: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
