"""Modulo 5 (Desafio DIO): Treinamento do Classificador Facial em TensorFlow/Keras.

Treina uma rede neural convolucional (CNN customizada ou backbone MobileNetV2)
em TensorFlow/Keras para classificar rostos recortados a partir de um dataset
organizado por pastas de pessoas:

    data/datasets/faces/
        ├── pessoa_a/
        │   ├── foto1.jpg
        │   └── foto2.jpg
        └── pessoa_b/
            ├── foto1.jpg
            └── foto2.jpg

Opcionalmente aplica deteccao facial com OpenCV Haar Cascade para recortar
automaticamente os rostos das fotos antes do treinamento (`--crop-faces`).

Uso independente:
    python -m modules.face_recognition.train_face_classifier --dataset-dir data/datasets/faces --epochs 15
"""

from __future__ import annotations

import argparse
import json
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
    configure_tensorflow_device,
    ensure_directory,
    setup_logging,
)

logger = setup_logging("aegis_ai.face_trainer")

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class FaceClassifierConfig:
    """Configuracoes de treinamento do classificador de rostos."""

    dataset_dir: Path = DATASETS_DIR / "faces"
    model_output_path: Path = OUTPUTS_DIR / "models" / "face_classifier.keras"
    labels_output_path: Path = OUTPUTS_DIR / "models" / "face_labels.json"
    img_size: tuple[int, int] = (160, 160)
    batch_size: int = 16
    epochs: int = 15
    learning_rate: float = 1e-3
    validation_split: float = 0.2
    architecture: str = "cnn"  # "cnn" (do zero) ou "mobilenetv2" (transfer learning)
    crop_faces: bool = False
    seed: int = 42


class FaceClassifierTrainer:
    """Treina o classificador de identidades faciais com TensorFlow/Keras."""

    def __init__(self, config: FaceClassifierConfig | None = None) -> None:
        self.config = config or FaceClassifierConfig()
        ensure_directory(self.config.model_output_path.parent)
        ensure_directory(self.config.labels_output_path.parent)

    @staticmethod
    def _import_dependencies():
        try:
            import cv2
            import numpy as np
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "Dependencias ausentes para treinamento facial. "
                "Instale com: pip install tensorflow opencv-python numpy"
            ) from exc
        return cv2, np, tf

    def _prepare_cropped_dataset(self, cv2: Any) -> Path:
        """Recorta faces com OpenCV (Haar Cascade / YuNet) para uma pasta auxiliar antes do treino."""
        from modules.face_recognition.face_system import FaceRecognitionSystem

        face_system = FaceRecognitionSystem()
        cropped_root = ensure_directory(OUTPUTS_DIR / "face_recognition" / "_cropped_cache")
        logger.info("Recortando faces automaticamente para %s...", cropped_root)

        total_saved = 0
        for person_dir in sorted(self.config.dataset_dir.iterdir()):
            if not person_dir.is_dir():
                continue
            target_person_dir = ensure_directory(cropped_root / person_dir.name)
            for img_path in sorted(person_dir.iterdir()):
                if img_path.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
                    continue
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is None:
                    continue
                faces = face_system.detect_faces(img_bgr)

                if len(faces) == 0:
                    # Fallback: mantem a imagem inteira caso o rosto ja esteja recortado
                    face_crop = img_bgr
                else:
                    # Seleciona a maior face detectada na foto de cadastro
                    x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
                    face_crop = img_bgr[y : y + h, x : x + w]

                resized = cv2.resize(face_crop, self.config.img_size)
                cv2.imwrite(str(target_person_dir / img_path.name), resized)
                total_saved += 1

        if total_saved == 0:
            raise ValueError(f"Nenhuma imagem valida encontrada em: {self.config.dataset_dir}")

        logger.info("Total de imagens preparadas para treino: %d", total_saved)
        return cropped_root

    def build_model(self, tf: Any, num_classes: int) -> Any:
        """Constroi a rede classificadora de faces (CNN do zero ou MobileNetV2)."""
        input_shape = (*self.config.img_size, 3)

        augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.08),
                tf.keras.layers.RandomContrast(0.15),
            ],
            name="face_augmentation",
        )

        inputs = tf.keras.Input(shape=input_shape, name="face_rgb_input")
        x = augmentation(inputs)

        if self.config.architecture.lower() == "mobilenetv2":
            x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
            backbone = tf.keras.applications.MobileNetV2(
                input_shape=input_shape,
                include_top=False,
                weights="imagenet",
            )
            backbone.trainable = False
            x = backbone(x, training=False)
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            x = tf.keras.layers.Dropout(0.3)(x)
            x = tf.keras.layers.Dense(128, activation="relu")(x)
        else:
            # CNN leve construida do zero em TensorFlow/Keras
            x = tf.keras.layers.Rescaling(1.0 / 255.0)(x)
            for filters in (32, 64, 128):
                x = tf.keras.layers.Conv2D(filters, (3, 3), padding="same", activation="relu")(x)
                x = tf.keras.layers.BatchNormalization()(x)
                x = tf.keras.layers.MaxPooling2D((2, 2))(x)
            x = tf.keras.layers.GlobalAveragePooling2D()(x)
            x = tf.keras.layers.Dropout(0.35)(x)
            x = tf.keras.layers.Dense(128, activation="relu")(x)

        outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="identity_probs")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="aegis_face_classifier")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        return model

    def train(self) -> dict[str, Any]:
        """Executa o treinamento completo e salva o modelo `.keras` + `face_labels.json`."""
        if not self.config.dataset_dir.exists():
            raise FileNotFoundError(
                f"Diretorio de faces nao encontrado: {self.config.dataset_dir}. "
                "Crie subpastas com o nome de cada pessoa (ex.: data/datasets/faces/maria/)."
            )

        cv2, _, tf = self._import_dependencies()
        device = configure_tensorflow_device()
        logger.info("Treinando classificador facial no dispositivo: %s", device)

        source_dir = (
            self._prepare_cropped_dataset(cv2)
            if self.config.crop_faces
            else self.config.dataset_dir
        )

        train_ds = tf.keras.utils.image_dataset_from_directory(
            source_dir,
            validation_split=self.config.validation_split,
            subset="training",
            seed=self.config.seed,
            image_size=self.config.img_size,
            batch_size=self.config.batch_size,
            label_mode="int",
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            source_dir,
            validation_split=self.config.validation_split,
            subset="validation",
            seed=self.config.seed,
            image_size=self.config.img_size,
            batch_size=self.config.batch_size,
            label_mode="int",
        )

        class_names: list[str] = list(train_ds.class_names)
        if len(class_names) < 2:
            raise ValueError(
                f"Sao necessarias pelo menos 2 pessoas (subpastas) para treinar o classificador (encontradas: {class_names})."
            )

        autotune = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(buffer_size=autotune)
        val_ds = val_ds.prefetch(buffer_size=autotune)

        model = self.build_model(tf, num_classes=len(class_names))
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=4,
                restore_best_weights=True,
            )
        ]

        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            callbacks=callbacks,
        )

        model.save(self.config.model_output_path)
        labels_payload = {
            "class_names": class_names,
            "img_size": list(self.config.img_size),
            "architecture": self.config.architecture,
        }
        self.config.labels_output_path.write_text(
            json.dumps(labels_payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        final_val_acc = float(history.history.get("val_accuracy", [0.0])[-1])
        logger.info(
            "Classificador salvo em %s | Labels em %s | val_accuracy=%.2f%%",
            self.config.model_output_path,
            self.config.labels_output_path,
            final_val_acc * 100,
        )
        return {
            "model_path": str(self.config.model_output_path),
            "labels_path": str(self.config.labels_output_path),
            "class_names": class_names,
            "val_accuracy": final_val_acc,
        }


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI para treinamento do classificador facial."""
    default_model = Path(
        os.getenv("AEGIS_FACE_MODEL_PATH", str(OUTPUTS_DIR / "models" / "face_classifier.keras"))
    )
    default_labels = Path(
        os.getenv("AEGIS_FACE_LABELS_PATH", str(OUTPUTS_DIR / "models" / "face_labels.json"))
    )
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 5 DIO: Treinamento de Classificador Facial (TensorFlow)."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=DATASETS_DIR / "faces",
        help="Pasta contendo subpastas por pessoa (padrao: data/datasets/faces).",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Numero de epocas (padrao: 15).")
    parser.add_argument("--batch-size", type=int, default=16, help="Tamanho do lote (padrao: 16).")
    parser.add_argument(
        "--architecture",
        choices=["cnn", "mobilenetv2"],
        default="cnn",
        help="Arquitetura da rede classificadora: 'cnn' (do zero) ou 'mobilenetv2'.",
    )
    parser.add_argument(
        "--crop-faces",
        action="store_true",
        help="Detecta e recorta rostos com OpenCV antes de iniciar o treino.",
    )
    parser.add_argument("--model-out", type=Path, default=default_model)
    parser.add_argument("--labels-out", type=Path, default=default_labels)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do treinamento facial."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = FaceClassifierConfig(
        dataset_dir=args.dataset_dir,
        model_output_path=args.model_out,
        labels_output_path=args.labels_out,
        epochs=args.epochs,
        batch_size=args.batch_size,
        architecture=args.architecture,
        crop_faces=args.crop_faces,
    )
    try:
        FaceClassifierTrainer(config).train()
        return 0
    except Exception as exc:
        logger.error("Erro no treinamento do classificador facial: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
