"""Utilitario (Desafio 4 DIO): Conversor de anotacoes LabelMe (.json) para YOLO (.txt).

Converte arquivos JSON gerados no LabelMe (suportando formas `rectangle` e
`polygon` via caixa envolvente) para o formato normalizado do YOLO:
    <class_id> <x_center> <y_center> <width> <height>

Tambem organiza automaticamente as imagens e rotulos em split `train/` e `val/`
e gera o arquivo `data.yaml` pronto para o treinamento no Ultralytics YOLO.

Uso independente:
    python -m modules.object_detection.prepare_labelme_to_yolo \
        --labelme-dir data/datasets/labelme_raw \
        --output-dir data/datasets/yolo_custom \
        --val-ratio 0.2
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import DATASETS_DIR, ensure_directory, setup_logging

logger = setup_logging("aegis_ai.labelme_to_yolo")

SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


class LabelMeToYOLOConverter:
    """Converte datasets anotados no LabelMe para a estrutura esperada pelo YOLO."""

    def __init__(
        self,
        labelme_dir: Path,
        output_dir: Path,
        classes: list[str] | None = None,
        val_ratio: float = 0.2,
        seed: int = 42,
    ) -> None:
        self.labelme_dir = Path(labelme_dir)
        self.output_dir = Path(output_dir)
        self.classes: list[str] = list(classes) if classes else []
        self.val_ratio = val_ratio
        self.seed = seed

    @staticmethod
    def _shape_to_yolo_bbox(
        points: list[list[float]],
        img_width: int,
        img_height: int,
    ) -> tuple[float, float, float, float] | None:
        """Converte pontos de retangulo/poligono do LabelMe em (cx, cy, w, h) normalizados."""
        if not points or img_width <= 0 or img_height <= 0:
            return None

        try:
            xs = [float(p[0]) for p in points]
            ys = [float(p[1]) for p in points]
        except (IndexError, TypeError, ValueError):
            logger.warning("Pontos malformados em anotacao LabelMe; ignorando shape.")
            return None
        xmin = max(0.0, min(xs))
        xmax = min(float(img_width), max(xs))
        ymin = max(0.0, min(ys))
        ymax = min(float(img_height), max(ys))

        box_w = xmax - xmin
        box_h = ymax - ymin
        if box_w <= 0.0 or box_h <= 0.0:
            return None

        cx = (xmin + xmax) / 2.0 / float(img_width)
        cy = (ymin + ymax) / 2.0 / float(img_height)
        nw = box_w / float(img_width)
        nh = box_h / float(img_height)
        return (
            min(max(cx, 0.0), 1.0),
            min(max(cy, 0.0), 1.0),
            min(max(nw, 0.0), 1.0),
            min(max(nh, 0.0), 1.0),
        )

    @staticmethod
    def _find_corresponding_image(json_path: Path, data: dict[str, Any]) -> Path | None:
        """Localiza a imagem associada ao arquivo JSON do LabelMe."""
        image_path_field = data.get("imagePath")
        if image_path_field:
            candidate = (json_path.parent / Path(image_path_field).name).resolve()
            if candidate.exists():
                return candidate

        for ext in SUPPORTED_IMAGE_EXTS:
            candidate = json_path.with_suffix(ext)
            if candidate.exists():
                return candidate
        return None

    @staticmethod
    def _safe_load_json(json_path: Path) -> dict[str, Any] | None:
        """Carrega um arquivo JSON do LabelMe tratando arquivos corrompidos ou invalidos."""
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Arquivo JSON invalido ou corrompido '%s' (%s); pulando.", json_path.name, exc)
            return None
        if not isinstance(payload, dict):
            logger.warning("Estrutura JSON inesperada em '%s' (esperado objeto); pulando.", json_path.name)
            return None
        return payload

    def _discover_classes(self, json_files: list[Path]) -> list[str]:
        """Descobre automaticamente todas as classes presentes nos JSONs, se nao informadas."""
        if self.classes:
            return self.classes

        discovered: set[str] = set()
        for jf in json_files:
            data = self._safe_load_json(jf)
            if data is None:
                continue
            shapes = data.get("shapes", [])
            if not isinstance(shapes, list):
                continue
            for shape in shapes:
                if not isinstance(shape, dict):
                    continue
                label = str(shape.get("label", "")).strip()
                if label:
                    discovered.add(label)
        self.classes = sorted(discovered)
        return self.classes

    def convert(self) -> Path:
        """Converte todos os JSONs do LabelMe e gera a arvore YOLO + data.yaml."""
        if not self.labelme_dir.exists():
            raise FileNotFoundError(f"Diretorio LabelMe nao encontrado: {self.labelme_dir}")

        json_files = sorted(self.labelme_dir.rglob("*.json"))
        if not json_files:
            raise FileNotFoundError(
                f"Nenhum arquivo .json do LabelMe encontrado em: {self.labelme_dir}"
            )

        classes = self._discover_classes(json_files)
        if not classes:
            raise ValueError("Nenhuma classe/anotacao valida encontrada nos JSONs do LabelMe.")

        class_to_id = {name: idx for idx, name in enumerate(classes)}
        logger.info("Classes mapeadas (%d): %s", len(classes), class_to_id)

        # Cria diretorios de destino
        for split in ("train", "val"):
            ensure_directory(self.output_dir / "images" / split)
            ensure_directory(self.output_dir / "labels" / split)

        # Embaralha e divide em treino/validacao
        rng = random.Random(self.seed)
        shuffled = list(json_files)
        rng.shuffle(shuffled)
        val_count = max(1, int(len(shuffled) * self.val_ratio)) if len(shuffled) > 1 else 0
        val_set = set(shuffled[:val_count])

        converted_count = 0
        for json_path in shuffled:
            data = self._safe_load_json(json_path)
            if data is None:
                continue
            img_width = int(data.get("imageWidth", 0) or 0)
            img_height = int(data.get("imageHeight", 0) or 0)
            image_file = self._find_corresponding_image(json_path, data)

            if image_file is None:
                logger.warning("Imagem nao encontrada para %s; pulando.", json_path.name)
                continue

            if img_width <= 0 or img_height <= 0:
                try:
                    from PIL import Image

                    with Image.open(image_file) as im:
                        img_width, img_height = im.size
                except Exception:
                    logger.warning(
                        "Dimensoes ausentes em %s e Pillow indisponivel; pulando.", json_path.name
                    )
                    continue

            yolo_lines: list[str] = []
            shapes = data.get("shapes", [])
            if isinstance(shapes, list):
                for shape in shapes:
                    if not isinstance(shape, dict):
                        continue
                    label = str(shape.get("label", "")).strip()
                    if label not in class_to_id:
                        continue
                    bbox = self._shape_to_yolo_bbox(shape.get("points", []), img_width, img_height)
                    if bbox is None:
                        continue
                    cx, cy, nw, nh = bbox
                    yolo_lines.append(f"{class_to_id[label]} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

            split = "val" if json_path in val_set else "train"
            dest_img = self.output_dir / "images" / split / image_file.name
            dest_lbl = self.output_dir / "labels" / split / f"{image_file.stem}.txt"

            shutil.copy2(image_file, dest_img)
            dest_lbl.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
            converted_count += 1

        # Salva classes.txt e data.yaml
        (self.output_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")

        yaml_lines = [
            f"path: {self.output_dir.as_posix()}",
            "train: images/train",
            "val: images/val",
            "",
            "names:",
        ]
        for idx, name in enumerate(classes):
            yaml_lines.append(f"  {idx}: {name}")

        data_yaml_path = self.output_dir / "data.yaml"
        data_yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

        logger.info(
            "Conversao concluida! %d imagens processadas | data.yaml gerado em: %s",
            converted_count,
            data_yaml_path,
        )
        return data_yaml_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do conversor LabelMe -> YOLO."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Conversor de anotacoes LabelMe (.json) para formato YOLO (.txt)."
    )
    parser.add_argument(
        "--labelme-dir",
        type=Path,
        default=DATASETS_DIR / "labelme_raw",
        help="Pasta contendo imagens e arquivos .json exportados do LabelMe.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATASETS_DIR / "yolo_custom",
        help="Pasta de destino para a estrutura YOLO (images/train, labels/train, data.yaml).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Lista ordenada de nomes das classes (opcional; detecta automaticamente se omitido).",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.2,
        help="Proporcao do conjunto de validacao (padrao: 0.2).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do conversor LabelMe -> YOLO."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    converter = LabelMeToYOLOConverter(
        labelme_dir=args.labelme_dir,
        output_dir=args.output_dir,
        classes=args.classes,
        val_ratio=args.val_ratio,
    )
    try:
        converter.convert()
        return 0
    except Exception as exc:
        logger.error("Erro na conversao LabelMe -> YOLO: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
