"""Testes unitarios e funcionais para o Modulo 5 (Reconhecimento Facial)."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from modules.face_recognition.face_system import (
    BLUE_BBOX_BGR,
    FaceDetectionResult,
    FaceRecognitionSystem,
)
from modules.face_recognition.train_face_classifier import (
    FaceClassifierConfig,
    FaceClassifierTrainer,
)

HAS_CV2_NP = all(importlib.util.find_spec(pkg) is not None for pkg in ("cv2", "numpy"))


class TestFaceRecognition(unittest.TestCase):
    """Valida detector facial, desenho de bounding boxes azuis e fallbacks."""

    def test_blue_bbox_color_is_pure_blue_in_bgr(self) -> None:
        self.assertEqual(BLUE_BBOX_BGR, (255, 0, 0))

    def test_nonexistent_image_and_missing_dataset_errors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            system = FaceRecognitionSystem(output_dir=Path(tmp))
            with self.assertRaises(FileNotFoundError):
                system.recognize_image(Path(tmp) / "inexistente.jpg")

            trainer = FaceClassifierTrainer(
                FaceClassifierConfig(
                    dataset_dir=Path(tmp) / "faces_inexistente",
                    model_output_path=Path(tmp) / "model.keras",
                    labels_output_path=Path(tmp) / "labels.json",
                )
            )
            with self.assertRaises(FileNotFoundError):
                trainer.train()

    def test_draw_results_uses_blue_bbox_and_name_confidence_label_mock(self) -> None:
        fake_cv2 = MagicMock()
        fake_cv2.FONT_HERSHEY_SIMPLEX = 0
        fake_cv2.LINE_AA = 16
        fake_cv2.getTextSize.return_value = ((100, 14), 4)
        fake_frame = MagicMock()
        fake_frame.copy.return_value = MagicMock()

        results = [
            FaceDetectionResult(name="Ana", confidence=0.923, bbox_xywh=(10, 30, 80, 80)),
            FaceDetectionResult(name="Bruno", confidence=0.815, bbox_xywh=(120, 40, 75, 75)),
        ]
        FaceRecognitionSystem.draw_results(fake_cv2, fake_frame, results)

        # Verifica cor azul BGR=(255, 0, 0) e rotulos `nome (confianca)`
        rect_calls = fake_cv2.rectangle.call_args_list
        self.assertGreaterEqual(len(rect_calls), 4)
        self.assertEqual(rect_calls[0].args[3], (255, 0, 0))

        text_calls = [call.args[1] for call in fake_cv2.putText.call_args_list]
        self.assertIn("Ana (92.3%)", text_calls)
        self.assertIn("Bruno (81.5%)", text_calls)

    @unittest.skipUnless(HAS_CV2_NP, "Requer opencv-python e numpy instalados")
    def test_real_opencv_cascade_no_faces_and_missing_classifier_fallback(self) -> None:
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            system = FaceRecognitionSystem(
                model_path=Path(tmp) / "modelo_ausente.keras",
                labels_path=Path(tmp) / "labels_ausente.json",
                output_dir=Path(tmp),
            )
            # Imagem sintetica lisa (sem faces)
            blank = np.full((240, 320, 3), 200, dtype=np.uint8)
            results, annotated = system.process_frame(blank)
            self.assertEqual(results, [])
            self.assertEqual(annotated.shape, blank.shape)

            # Fallback quando o classificador .keras ainda nao foi treinado
            name, conf = system.classify_face(blank[0:60, 0:60])
            self.assertEqual(name, "Face detectada")
            self.assertEqual(conf, 1.0)

            # Verifica pixel azul real apos draw_results
            drawn = system.draw_results(
                cv2,
                blank,
                [FaceDetectionResult(name="Maria", confidence=0.95, bbox_xywh=(50, 50, 80, 80))],
            )
            self.assertEqual(tuple(drawn[50, 50].tolist()), (255, 0, 0))


if __name__ == "__main__":
    unittest.main()
