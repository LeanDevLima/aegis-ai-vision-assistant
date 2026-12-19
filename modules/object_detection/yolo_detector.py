"""Modulo 4 (Desafio DIO): Deteccao de Objetos com Ultralytics YOLO.

Realiza inferencia em imagens ou webcam desenhando bounding boxes, rotulos
e pontuacao de confianca, alem de suportar retreinamento (fine-tuning) com
classes customizadas via `data.yaml`.

Detecta automaticamente GPU NVIDIA CUDA (ex.: RTX 5060) via PyTorch e aplica
fallback gracioso para CPU caso CUDA nao esteja disponivel.

Uso independente:
    python -m modules.object_detection.yolo_detector --image data/sample_images/cena.jpg
    python -m modules.object_detection.yolo_detector --webcam --model yolov8n.pt
    python -m modules.object_detection.yolo_detector --train --data modules/object_detection/data.yaml.example --epochs 30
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
    OUTPUTS_DIR,
    SAMPLE_IMAGES_DIR,
    ensure_directory,
    resolve_torch_device,
    setup_logging,
)

logger = setup_logging("aegis_ai.object_detection")


@dataclass(frozen=True)
class DetectionItem:
    """Representa uma unica deteccao de objeto retornada pelo YOLO."""

    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


class YOLODetector:
    """Wrapper modular do Ultralytics YOLO para inferencia e retreinamento."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        confidence: float | None = None,
        device: str | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.model_path = str(model_path or os.getenv("AEGIS_YOLO_MODEL", "yolov8n.pt"))
        self.confidence = (
            confidence
            if confidence is not None
            else float(os.getenv("AEGIS_YOLO_CONFIDENCE", "0.35"))
        )
        self.device = resolve_torch_device(device)
        self.output_dir = ensure_directory(output_dir or (OUTPUTS_DIR / "object_detection"))
        self._model: Any = None

    @staticmethod
    def _import_dependencies():
        try:
            import cv2
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Dependencias ausentes para YOLO. "
                "Instale com: pip install ultralytics opencv-python"
            ) from exc
        return cv2, YOLO

    def _load_model(self) -> Any:
        if self._model is None:
            _, YOLO = self._import_dependencies()
            logger.info("Carregando modelo YOLO '%s' no dispositivo '%s'...", self.model_path, self.device)
            self._model = YOLO(self.model_path)
        return self._model

    @staticmethod
    def _draw_detections(cv2: Any, frame: Any, detections: list[DetectionItem]) -> Any:
        """Desenha bounding boxes, rotulo e confianca sobre a imagem BGR."""
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            color = (36, 200, 90)  # Verde de alto contraste (BGR)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            label_text = f"{det.label} ({det.confidence * 100:.1f}%)"
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            label_y = max(y1 - 8, text_h + 6)
            cv2.rectangle(
                annotated,
                (x1, label_y - text_h - baseline - 4),
                (x1 + text_w + 6, label_y + 2),
                color,
                thickness=-1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 3, label_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
        return annotated

    def _extract_detections(self, result: Any) -> list[DetectionItem]:
        """Converte o objeto Results do Ultralytics em lista tipada de DetectionItem."""
        detections: list[DetectionItem] = []
        names: dict[int, str] = result.names
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
            detections.append(
                DetectionItem(
                    label=names.get(cls_id, str(cls_id)),
                    confidence=conf,
                    bbox_xyxy=(x1, y1, x2, y2),
                )
            )
        return detections

    def detect_image(
        self,
        image_path: Path,
        save_output: bool = True,
        show: bool = False,
    ) -> tuple[list[DetectionItem], Path | None]:
        """Executa deteccao de objetos em uma imagem estatica."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Imagem nao encontrada: {path}")

        cv2, _ = self._import_dependencies()
        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Nao foi possivel decodificar a imagem: {path}")

        model = self._load_model()
        results = model.predict(
            source=image_bgr,
            conf=self.confidence,
            device=self.device,
            verbose=False,
        )
        detections = self._extract_detections(results[0]) if results else []
        annotated = self._draw_detections(cv2, image_bgr, detections)

        saved_path: Path | None = None
        if save_output:
            saved_path = self.output_dir / f"{path.stem}_yolo_detected.jpg"
            cv2.imwrite(str(saved_path), annotated)
            logger.info("Imagem anotada salva em: %s (%d deteccoes)", saved_path, len(detections))

        if show:
            cv2.imshow("Aegis AI - YOLO Detection", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return detections, saved_path

    def detect_webcam(self, camera_index: int = 0) -> None:
        """Executa deteccao de objetos em tempo real via webcam (pressione 'q' para sair)."""
        cv2, _ = self._import_dependencies()
        model = self._load_model()

        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Nao foi possivel abrir a webcam (indice {camera_index}). "
                "Em WSL2, execute no Windows ou use --image para testar em arquivo."
            )

        logger.info("Webcam iniciada (camera=%d). Pressione 'q' na janela para encerrar.", camera_index)
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    logger.warning("Frame vazio recebido da webcam; encerrando captura.")
                    break

                results = model.predict(
                    source=frame,
                    conf=self.confidence,
                    device=self.device,
                    verbose=False,
                )
                detections = self._extract_detections(results[0]) if results else []
                annotated = self._draw_detections(cv2, frame, detections)

                cv2.imshow("Aegis AI - YOLO Webcam (pressione 'q' para sair)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()

    def train_custom(
        self,
        data_yaml: Path,
        epochs: int = 30,
        imgsz: int = 640,
        batch: int = 16,
    ) -> Any:
        """Retreina (fine-tuning) o modelo YOLO usando um arquivo data.yaml customizado."""
        yaml_path = Path(data_yaml)
        if not yaml_path.exists():
            raise FileNotFoundError(f"Arquivo data.yaml nao encontrado: {yaml_path}")

        model = self._load_model()
        logger.info(
            "Iniciando retreinamento YOLO | data=%s | epochs=%d | imgsz=%d | device=%s",
            yaml_path,
            epochs,
            imgsz,
            self.device,
        )
        return model.train(
            data=str(yaml_path),
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            device=self.device,
            project=str(self.output_dir / "runs"),
            name="aegis_custom_yolo",
        )


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do modulo de deteccao YOLO."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 4 DIO: Deteccao de Objetos com YOLO."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=os.getenv("AEGIS_YOLO_MODEL", "yolov8n.pt"),
        help="Pesos YOLO pre-treinados ou customizados (padrao: yolov8n.pt).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=float(os.getenv("AEGIS_YOLO_CONFIDENCE", "0.35")),
        help="Limiar minimo de confianca (padrao: 0.35).",
    )
    parser.add_argument(
        "--image",
        "-i",
        type=Path,
        default=SAMPLE_IMAGES_DIR / "scene.jpg",
        help="Caminho da imagem para inferencia.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Executa inferencia em tempo real usando a webcam.",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="Indice da webcam (padrao: 0).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Exibe a janela com a imagem anotada apos a inferencia.",
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="Executa retreinamento customizado com --data.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).resolve().parent / "data.yaml.example",
        help="Caminho do arquivo data.yaml para treinamento.",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Epocas de treino (padrao: 30).")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolucao de entrada YOLO.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do detector YOLO."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    detector = YOLODetector(model_path=args.model, confidence=args.conf)
    try:
        if args.train:
            detector.train_custom(data_yaml=args.data, epochs=args.epochs, imgsz=args.imgsz)
            return 0

        if args.webcam:
            detector.detect_webcam(camera_index=args.camera_index)
            return 0

        detections, output_path = detector.detect_image(
            image_path=args.image, save_output=True, show=args.show
        )
        if not detections:
            logger.info("Nenhum objeto detectado acima de confianca %.2f.", args.conf)
        else:
            for idx, det in enumerate(detections, start=1):
                logger.info(
                    "  [%d] %-18s | confianca=%.2f%% | bbox=%s",
                    idx,
                    det.label,
                    det.confidence * 100,
                    det.bbox_xyxy,
                )
        logger.info("Saida salva em: %s", output_path)
        return 0
    except Exception as exc:
        logger.error("Erro no modulo YOLO: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
