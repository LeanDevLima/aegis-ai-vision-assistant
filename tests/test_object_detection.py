"""Testes unitarios e de borda para o Modulo 4 (YOLO + Conversor LabelMe)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from modules import resolve_torch_device
from modules.object_detection.prepare_labelme_to_yolo import LabelMeToYOLOConverter
from modules.object_detection.yolo_detector import YOLODetector

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestObjectDetectionAndLabelMe(unittest.TestCase):
    """Valida conversao LabelMe -> YOLO, data.yaml.example e erros no detector."""

    def test_data_yaml_example_is_valid_with_custom_classes(self) -> None:
        yaml_path = PROJECT_ROOT / "modules/object_detection/data.yaml.example"
        parsed = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
        self.assertIsInstance(parsed, dict)
        self.assertIn("train", parsed)
        self.assertIn("val", parsed)
        self.assertIn("names", parsed)
        self.assertGreaterEqual(len(parsed["names"]), 2)

    def test_labelme_rectangle_and_polygon_conversion_normalized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "labelme_raw"
            out = Path(tmp) / "yolo_out"
            raw.mkdir()

            (raw / "cena1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            labelme_payload = {
                "imagePath": "cena1.jpg",
                "imageWidth": 200,
                "imageHeight": 100,
                "shapes": [
                    {
                        "label": "cracha_aegis",
                        "points": [[20, 10], [120, 60]],
                        "shape_type": "rectangle",
                    },
                    {
                        "label": "garrafa_termica",
                        "points": [[150, 20], [190, 20], [190, 80], [150, 80]],
                        "shape_type": "polygon",
                    },
                ],
            }
            (raw / "cena1.json").write_text(json.dumps(labelme_payload), encoding="utf-8")

            yaml_path = LabelMeToYOLOConverter(raw, out).convert()
            self.assertTrue(yaml_path.exists())
            self.assertTrue((out / "classes.txt").exists())

            lbl_files = list((out / "labels").rglob("*.txt"))
            self.assertEqual(len(lbl_files), 1)
            lines = lbl_files[0].read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)

            for line in lines:
                parts = line.split()
                self.assertEqual(len(parts), 5)
                cls_id = int(parts[0])
                coords = [float(v) for v in parts[1:]]
                self.assertIn(cls_id, (0, 1))
                for val in coords:
                    self.assertGreaterEqual(val, 0.0)
                    self.assertLessEqual(val, 1.0)

            self.assertEqual(lines[0], "0 0.350000 0.350000 0.500000 0.500000")
            self.assertEqual(lines[1], "1 0.850000 0.500000 0.200000 0.600000")

    def test_labelme_handles_corrupted_json_and_empty_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            out = Path(tmp) / "out"
            raw.mkdir()

            # JSON corrompido + JSON valido sem shapes (deve falhar com ValueError claro)
            (raw / "corrompido.json").write_text("{invalido", encoding="utf-8")
            (raw / "vazio.json").write_text(
                json.dumps({"imagePath": "x.jpg", "imageWidth": 100, "imageHeight": 100, "shapes": []}),
                encoding="utf-8",
            )

            with self.assertRaises(ValueError):
                LabelMeToYOLOConverter(raw, out).convert()

            # Adicionando um JSON valido com shape, o corrompido e ignorado com warning
            (raw / "valido.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            (raw / "valido.json").write_text(
                json.dumps(
                    {
                        "imagePath": "valido.jpg",
                        "imageWidth": 100,
                        "imageHeight": 100,
                        "shapes": [
                            {"label": "cracha_aegis", "points": [[10, 10], [50, 50]]},
                            {"label": "cracha_aegis", "points": [[10]]},  # ponto malformado
                        ],
                    }
                ),
                encoding="utf-8",
            )
            yaml_path = LabelMeToYOLOConverter(raw, out).convert()
            self.assertTrue(yaml_path.exists())

    def test_yolo_detector_nonexistent_image_and_cpu_fallback(self) -> None:
        self.assertEqual(resolve_torch_device("cpu"), "cpu")
        with tempfile.TemporaryDirectory() as tmp:
            detector = YOLODetector(output_dir=Path(tmp), device="cpu")
            with self.assertRaises(FileNotFoundError):
                detector.detect_image(Path(tmp) / "nao_existe.jpg")
            with self.assertRaises(FileNotFoundError):
                detector.train_custom(Path(tmp) / "nao_existe.yaml")


if __name__ == "__main__":
    unittest.main()
