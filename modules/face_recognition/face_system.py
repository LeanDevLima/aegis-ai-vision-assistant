"""Modulo 5 (Desafio DIO): Sistema de Deteccao e Reconhecimento Facial em Duas Etapas.

Etapa 1 (OpenCV): Deteccao simultanea de multiplas faces utilizando Haar Cascade
                  (com fallback automatico entre classificadores cascata).
Etapa 2 (TensorFlow/Keras): Classificacao de cada face recortada para identificar
                            `nome` e `confianca`.

Desenha bounding boxes AZUIS (`BGR = (255, 0, 0)`) com rotulo `nome (confianca)`
sobre cada rosto detectado na imagem de saida.

Uso independente:
    python -m modules.face_recognition.face_system --image data/sample_images/grupo.jpg
    python -m modules.face_recognition.face_system --webcam
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import (
    OUTPUTS_DIR,
    SAMPLE_IMAGES_DIR,
    configure_tensorflow_device,
    ensure_directory,
    setup_logging,
)

logger = setup_logging("aegis_ai.face_system")

# Azul puro no espaco de cores BGR do OpenCV
BLUE_BBOX_BGR: tuple[int, int, int] = (255, 0, 0)

OPENCV_HAAR_DEFAULT_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)
OPENCV_YUNET_ONNX_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
    "face_detection_yunet_2023mar.onnx"
)


@dataclass(frozen=True)
class FaceDetectionResult:
    """Representa uma face detectada e classificada na cena."""

    name: str
    confidence: float
    bbox_xywh: tuple[int, int, int, int]


class FaceRecognitionSystem:
    """Pipeline em duas etapas: deteccao multiface (OpenCV) + classificacao (TensorFlow)."""

    def __init__(
        self,
        model_path: Path | None = None,
        labels_path: Path | None = None,
        confidence_threshold: float = 0.55,
        output_dir: Path | None = None,
    ) -> None:
        self.model_path = Path(
            model_path
            or os.getenv(
                "AEGIS_FACE_MODEL_PATH",
                str(OUTPUTS_DIR / "models" / "face_classifier.keras"),
            )
        )
        self.labels_path = Path(
            labels_path
            or os.getenv(
                "AEGIS_FACE_LABELS_PATH",
                str(OUTPUTS_DIR / "models" / "face_labels.json"),
            )
        )
        self.confidence_threshold = confidence_threshold
        self.output_dir = ensure_directory(output_dir or (OUTPUTS_DIR / "face_recognition"))

        self._cascade: Any = None
        self._yunet: Any = None
        self._detector_backend: str | None = None
        self._classifier: Any = None
        self._class_names: list[str] = []
        self._img_size: tuple[int, int] = (160, 160)
        self._classifier_attempted: bool = False

    @staticmethod
    def _import_cv_np():
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise ImportError(
                "OpenCV e NumPy sao necessarios para deteccao facial. "
                "Instale com: pip install opencv-python numpy"
            ) from exc
        return cv2, np

    def _load_yunet_detector(self, cv2: Any, allow_download: bool = True) -> Any | None:
        """Carrega o detector YuNet (`cv2.FaceDetectorYN`) para OpenCV 4.8+ / 5.x."""
        if self._yunet is not None:
            return self._yunet
        if not hasattr(cv2, "FaceDetectorYN"):
            return None

        local_model = ensure_directory(OUTPUTS_DIR / "models") / "face_detection_yunet_2023mar.onnx"
        if not local_model.exists() and allow_download:
            try:
                logger.info(
                    "Baixando detector facial YuNet oficial (OpenCV Zoo, gratuito) para %s...",
                    local_model,
                )
                with urllib.request.urlopen(OPENCV_YUNET_ONNX_URL, timeout=15) as resp:
                    local_model.write_bytes(resp.read())
            except Exception as exc:
                logger.warning("Nao foi possivel baixar o modelo YuNet (%s).", exc)
                return None

        if not local_model.exists():
            return None

        try:
            detector = cv2.FaceDetectorYN.create(
                str(local_model),
                "",
                (320, 320),
                score_threshold=0.6,
                nms_threshold=0.3,
                top_k=5000,
            )
            self._yunet = detector
            self._detector_backend = "yunet"
            logger.info("Detector facial YuNet (FaceDetectorYN) carregado: %s", local_model)
            return self._yunet
        except Exception as exc:
            logger.warning("Falha ao inicializar FaceDetectorYN (%s).", exc)
            return None

    def _load_face_detector(self, cv2: Any, allow_download: bool = True) -> Any:
        """Carrega o detector facial do OpenCV (Haar Cascade no OpenCV 4.x; YuNet no OpenCV 5.x)."""
        if self._cascade is not None:
            return self._cascade
        if self._yunet is not None:
            return self._yunet

        if hasattr(cv2, "CascadeClassifier"):
            cascade_names = (
                "haarcascade_frontalface_default.xml",
                "haarcascade_frontalface_alt2.xml",
                "haarcascade_frontalface_alt.xml",
            )
            search_dirs: list[Path] = []
            if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
                search_dirs.append(Path(cv2.data.haarcascades))
            search_dirs.extend(
                [
                    Path("/usr/share/opencv4/haarcascades"),
                    Path("/usr/share/opencv/haarcascades"),
                    OUTPUTS_DIR / "models",
                ]
            )

            for directory in search_dirs:
                for name in cascade_names:
                    candidate = directory / name
                    if candidate.exists():
                        detector = cv2.CascadeClassifier(str(candidate))
                        if not detector.empty():
                            self._cascade = detector
                            self._detector_backend = "haar"
                            logger.info("Detector facial Haar Cascade carregado: %s", candidate)
                            return self._cascade

            if allow_download:
                local_cache = ensure_directory(OUTPUTS_DIR / "models") / "haarcascade_frontalface_default.xml"
                try:
                    logger.info(
                        "XML Haar Cascade nao encontrado no pacote OpenCV; baixando versao oficial para %s...",
                        local_cache,
                    )
                    with urllib.request.urlopen(OPENCV_HAAR_DEFAULT_URL, timeout=15) as resp:
                        local_cache.write_bytes(resp.read())
                    detector = cv2.CascadeClassifier(str(local_cache))
                    if not detector.empty():
                        self._cascade = detector
                        self._detector_backend = "haar"
                        logger.info("Detector facial Haar Cascade baixado e carregado: %s", local_cache)
                        return self._cascade
                except Exception as exc:
                    logger.warning("Nao foi possivel baixar o Haar Cascade (%s).", exc)

        # Fallback moderno (obrigatorio no OpenCV 5.x, que removeu CascadeClassifier)
        yunet = self._load_yunet_detector(cv2, allow_download=allow_download)
        if yunet is not None:
            return yunet

        raise RuntimeError(
            "Nao foi possivel inicializar o detector facial do OpenCV (Haar Cascade ou FaceDetectorYN). "
            "Instale `opencv-python>=4.9.0.80,<5.0.0` ou verifique conexao para baixar o modelo YuNet."
        )

    def _load_classifier_if_available(self) -> None:
        """Carrega o classificador facial TensorFlow/Keras se ja tiver sido treinado."""
        if self._classifier_attempted:
            return
        self._classifier_attempted = True

        if not self.model_path.exists() or not self.labels_path.exists():
            logger.warning(
                "Classificador facial ainda nao treinado (esperado em %s). "
                "Operando em modo deteccao multiface apenas. Execute train_face_classifier.py para habilitar identificacao.",
                self.model_path,
            )
            return

        try:
            import tensorflow as tf

            configure_tensorflow_device()
            self._classifier = tf.keras.models.load_model(self.model_path)
            payload = json.loads(self.labels_path.read_text(encoding="utf-8"))
            self._class_names = list(payload.get("class_names", []))
            size = payload.get("img_size", [160, 160])
            self._img_size = (int(size[0]), int(size[1]))
            logger.info(
                "Classificador facial carregado (%d identidades): %s",
                len(self._class_names),
                self._class_names,
            )
        except Exception as exc:
            logger.warning(
                "Nao foi possivel carregar o classificador TensorFlow (%s). Continuando apenas com deteccao.",
                exc,
            )
            self._classifier = None

    def detect_faces(self, frame_bgr: Any) -> list[tuple[int, int, int, int]]:
        """Etapa 1: Detecta multiplas faces simultaneamente em um frame BGR."""
        cv2, _ = self._import_cv_np()
        detector = self._load_face_detector(cv2)

        if self._detector_backend == "yunet":
            img_h, img_w = frame_bgr.shape[:2]
            detector.setInputSize((img_w, img_h))
            _, raw_faces = detector.detect(frame_bgr)
            if raw_faces is None:
                return []
            bboxes: list[tuple[int, int, int, int]] = []
            for row in raw_faces:
                x = max(0, int(row[0]))
                y = max(0, int(row[1]))
                w = max(0, min(int(row[2]), img_w - x))
                h = max(0, min(int(row[3]), img_h - y))
                if w > 0 and h > 0:
                    bboxes.append((x, y, w, h))
            return bboxes

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray_eq = cv2.equalizeHist(gray)
        faces = detector.detectMultiScale(
            gray_eq,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(36, 36),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]

    def classify_face(self, face_bgr: Any) -> tuple[str, float]:
        """Etapa 2: Classifica um recorte facial usando a rede TensorFlow/Keras."""
        cv2, np = self._import_cv_np()
        self._load_classifier_if_available()

        if self._classifier is None or not self._class_names:
            return ("Face detectada", 1.0)

        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(face_rgb, self._img_size)
        batch = np.expand_dims(resized.astype(np.float32), axis=0)

        probs = self._classifier.predict(batch, verbose=0)[0]
        best_idx = int(np.argmax(probs))
        confidence = float(probs[best_idx])

        if confidence < self.confidence_threshold:
            return ("Desconhecido", confidence)
        return (self._class_names[best_idx], confidence)

    @staticmethod
    def draw_results(cv2: Any, frame_bgr: Any, results: list[FaceDetectionResult]) -> Any:
        """Desenha bounding boxes azuis com `nome (confianca)` sobre todas as faces."""
        annotated = frame_bgr.copy()
        for res in results:
            x, y, w, h = res.bbox_xywh
            cv2.rectangle(annotated, (x, y), (x + w, y + h), BLUE_BBOX_BGR, 2)

            label = f"{res.name} ({res.confidence * 100:.1f}%)"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            text_y = max(y - 8, th + 6)
            cv2.rectangle(
                annotated,
                (x, text_y - th - baseline - 4),
                (x + tw + 6, text_y + 2),
                BLUE_BBOX_BGR,
                thickness=-1,
            )
            cv2.putText(
                annotated,
                label,
                (x + 3, text_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return annotated

    def process_frame(self, frame_bgr: Any) -> tuple[list[FaceDetectionResult], Any]:
        """Executa deteccao multiface + classificacao e retorna o frame anotado."""
        cv2, _ = self._import_cv_np()
        bboxes = self.detect_faces(frame_bgr)

        results: list[FaceDetectionResult] = []
        for x, y, w, h in bboxes:
            if w <= 0 or h <= 0:
                continue
            face_roi = frame_bgr[y : y + h, x : x + w]
            if getattr(face_roi, "size", 0) == 0:
                continue
            name, conf = self.classify_face(face_roi)
            results.append(FaceDetectionResult(name=name, confidence=conf, bbox_xywh=(x, y, w, h)))

        annotated = self.draw_results(cv2, frame_bgr, results)
        return results, annotated

    def recognize_image(
        self,
        image_path: Path,
        save_output: bool = True,
        show: bool = False,
    ) -> tuple[list[FaceDetectionResult], Path | None]:
        """Processa uma imagem com uma ou multiplas pessoas e salva a saida anotada."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Imagem nao encontrada: {path}")

        cv2, _ = self._import_cv_np()
        image_bgr = cv2.imread(str(path))
        if image_bgr is None:
            raise ValueError(f"Nao foi possivel ler a imagem: {path}")

        results, annotated = self.process_frame(image_bgr)
        saved_path: Path | None = None
        if save_output:
            saved_path = self.output_dir / f"{path.stem}_faces_recognized.jpg"
            cv2.imwrite(str(saved_path), annotated)
            logger.info("Imagem salva em: %s (%d face(s) detectada(s))", saved_path, len(results))

        if show:
            cv2.imshow("Aegis AI - Reconhecimento Facial", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return results, saved_path

    def recognize_webcam(self, camera_index: int = 0) -> None:
        """Executa reconhecimento facial multiface em tempo real pela webcam."""
        cv2, _ = self._import_cv_np()
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            raise RuntimeError(
                f"Nao foi possivel abrir a webcam (indice {camera_index}). "
                "Em WSL2, execute no Windows ou utilize --image."
            )

        logger.info("Webcam ativa para reconhecimento facial. Pressione 'q' para encerrar.")
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                _, annotated = self.process_frame(frame)
                cv2.imshow("Aegis AI - Reconhecimento Facial (pressione 'q' para sair)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do sistema de reconhecimento facial."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 5 DIO: Reconhecimento Facial (OpenCV + TensorFlow)."
    )
    parser.add_argument(
        "--image",
        "-i",
        type=Path,
        default=SAMPLE_IMAGES_DIR / "group.jpg",
        help="Imagem de entrada contendo uma ou mais pessoas.",
    )
    parser.add_argument("--webcam", action="store_true", help="Ativa reconhecimento via webcam.")
    parser.add_argument("--camera-index", type=int, default=0, help="Indice da webcam.")
    parser.add_argument("--model", type=Path, default=None, help="Caminho do modelo .keras.")
    parser.add_argument("--labels", type=Path, default=None, help="Caminho do face_labels.json.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        help="Confianca minima para identificar uma pessoa conhecida (padrao: 0.55).",
    )
    parser.add_argument("--show", action="store_true", help="Exibe a imagem anotada em janela.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do sistema de reconhecimento facial."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    system = FaceRecognitionSystem(
        model_path=args.model,
        labels_path=args.labels,
        confidence_threshold=args.threshold,
    )

    try:
        if args.webcam:
            system.recognize_webcam(camera_index=args.camera_index)
            return 0

        results, output_path = system.recognize_image(
            image_path=args.image, save_output=True, show=args.show
        )
        for idx, res in enumerate(results, start=1):
            logger.info(
                "  [%d] %s (%.1f%%) | bbox=%s",
                idx,
                res.name,
                res.confidence * 100,
                res.bbox_xywh,
            )
        logger.info("Resultado salvo em: %s", output_path)
        return 0
    except Exception as exc:
        logger.error("Erro no reconhecimento facial: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
