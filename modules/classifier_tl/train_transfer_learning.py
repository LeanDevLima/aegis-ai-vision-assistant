"""Modulo 2 (Desafio DIO): Transfer Learning com TensorFlow/Keras (MobileNetV2).

Pipeline completo para classificacao binaria de imagens com custo zero:
- Suporta download automatico do dataset publico `cats_vs_dogs` (filtered)
  ou qualquer dataset local organizado em 2 pastas de classes.
- Detecta GPU NVIDIA/CUDA automaticamente com memory_growth e fallback para CPU.
- Aplica Data Augmentation, extracao de caracteristicas (MobileNetV2 congelada)
  e Fine-Tuning opcional das camadas superiores.
- Integra com o Modulo 3 (`evaluation_metrics`) para reportar Sensibilidade,
  Especificidade, Acuracia, Precisao e F-score no conjunto de validacao.

Uso independente:
    python -m modules.classifier_tl.train_transfer_learning --dataset cats_vs_dogs --epochs 5
    python -m modules.classifier_tl.train_transfer_learning --dataset-dir data/datasets/meu_dataset --epochs 8 --fine-tune
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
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
from modules.metrics.evaluation_metrics import metrics_from_matrix, save_metrics_report

logger = setup_logging("aegis_ai.classifier_tl")

CATS_VS_DOGS_URL = (
    "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"
)


@dataclass
class TransferLearningConfig:
    """Hiperparametros e caminhos de treinamento para Transfer Learning."""

    dataset_name: str = "cats_vs_dogs"
    dataset_dir: Path | None = None
    output_dir: Path = OUTPUTS_DIR / "classifier_tl"
    img_size: tuple[int, int] = (224, 224)
    batch_size: int = 32
    epochs: int = 5
    fine_tune: bool = False
    fine_tune_epochs: int = 3
    fine_tune_at: int = 100
    learning_rate: float = 1e-3
    fine_tune_lr: float = 1e-5
    validation_split: float = 0.2
    seed: int = 42


class TransferLearningTrainer:
    """Treinador modular de classificacao binaria usando MobileNetV2 (ImageNet)."""

    def __init__(self, config: TransferLearningConfig | None = None) -> None:
        self.config = config or TransferLearningConfig()
        ensure_directory(self.config.output_dir)

    @staticmethod
    def _import_tf():
        try:
            import numpy as np
            import tensorflow as tf
        except ImportError as exc:
            raise ImportError(
                "TensorFlow e NumPy sao necessarios para o modulo classifier_tl. "
                "Instale com: pip install tensorflow numpy matplotlib"
            ) from exc
        return tf, np

    def _prepare_cats_vs_dogs(self, tf: Any) -> Path:
        """Baixa e extrai o dataset publico gratuito cats_and_dogs_filtered."""
        base_dir = ensure_directory(DATASETS_DIR)
        extracted_dir = base_dir / "cats_and_dogs_filtered"
        if (extracted_dir / "train").exists() and (extracted_dir / "validation").exists():
            logger.info("Dataset cats_and_dogs_filtered ja existe em: %s", extracted_dir)
            return extracted_dir

        logger.info("Baixando dataset gratuito cats_and_dogs_filtered...")
        zip_path = Path(
            tf.keras.utils.get_file(
                fname="cats_and_dogs_filtered.zip",
                origin=CATS_VS_DOGS_URL,
                cache_dir=str(base_dir),
                cache_subdir="",
                extract=False,
            )
        )
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base_dir)
        logger.info("Dataset extraido em: %s", extracted_dir)
        return extracted_dir

    def load_datasets(self, tf: Any) -> tuple[Any, Any, list[str]]:
        """Carrega conjuntos de treino e validacao a partir do dataset escolhido.

        Suporta dois formatos de diretorio:
        1) Diretorio contendo subpastas `train/` e `validation/` (cada uma com 2 classes).
        2) Diretorio unico contendo diretamente 2 subpastas de classes (split automatico).
        """
        if self.config.dataset_dir is not None:
            root_dir = Path(self.config.dataset_dir)
            if not root_dir.exists():
                raise FileNotFoundError(f"Diretorio do dataset nao encontrado: {root_dir}")
        elif self.config.dataset_name.lower() == "cats_vs_dogs":
            root_dir = self._prepare_cats_vs_dogs(tf)
        else:
            raise ValueError(
                "Informe --dataset cats_vs_dogs ou --dataset-dir <caminho_com_2_classes>."
            )

        train_dir = root_dir / "train"
        val_dir = root_dir / "validation"

        if train_dir.exists() and val_dir.exists():
            logger.info("Carregando split explicito train/ e validation/ de %s", root_dir)
            train_ds = tf.keras.utils.image_dataset_from_directory(
                train_dir,
                image_size=self.config.img_size,
                batch_size=self.config.batch_size,
                label_mode="binary",
                shuffle=True,
                seed=self.config.seed,
            )
            val_ds = tf.keras.utils.image_dataset_from_directory(
                val_dir,
                image_size=self.config.img_size,
                batch_size=self.config.batch_size,
                label_mode="binary",
                shuffle=False,
            )
        else:
            logger.info(
                "Carregando diretorio unico %s com split automatico (val=%.0f%%).",
                root_dir,
                self.config.validation_split * 100,
            )
            train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
                root_dir,
                validation_split=self.config.validation_split,
                subset="both",
                seed=self.config.seed,
                image_size=self.config.img_size,
                batch_size=self.config.batch_size,
                label_mode="binary",
                shuffle=True,
            )

        class_names: list[str] = list(train_ds.class_names)
        if len(class_names) != 2:
            raise ValueError(
                f"Este pipeline realiza classificacao binaria (esperadas 2 classes, encontradas {len(class_names)}: {class_names})."
            )

        autotune = tf.data.AUTOTUNE
        train_ds = train_ds.prefetch(buffer_size=autotune)
        val_ds = val_ds.prefetch(buffer_size=autotune)
        logger.info("Classes detectadas: %s (0=%s, 1=%s)", class_names, class_names[0], class_names[1])
        return train_ds, val_ds, class_names

    def build_model(self, tf: Any) -> tuple[Any, Any]:
        """Constroi o classificador binario baseado em MobileNetV2 pre-treinada."""
        input_shape = (*self.config.img_size, 3)

        data_augmentation = tf.keras.Sequential(
            [
                tf.keras.layers.RandomFlip("horizontal"),
                tf.keras.layers.RandomRotation(0.1),
                tf.keras.layers.RandomZoom(0.1),
            ],
            name="data_augmentation",
        )

        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights="imagenet",
        )
        base_model.trainable = False

        inputs = tf.keras.Input(shape=input_shape, name="rgb_input")
        x = data_augmentation(inputs)
        x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
        x = base_model(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
        x = tf.keras.layers.Dropout(0.25, name="dropout")(x)
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="binary_output")(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="aegis_mobilenetv2_binary")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss=tf.keras.losses.BinaryCrossentropy(),
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
            ],
        )
        return model, base_model

    def _save_training_curves(self, history_dict: dict[str, list[float]]) -> Path | None:
        """Salva grafico de evolucao da acuracia e perda durante o treino."""
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            logger.warning("Matplotlib ausente; graficos de treinamento nao foram salvos.")
            return None

        epochs_range = range(1, len(history_dict.get("loss", [])) + 1)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.suptitle("Aegis AI - Transfer Learning (MobileNetV2)", fontsize=13, fontweight="bold")

        ax1.plot(epochs_range, history_dict.get("accuracy", []), label="Treino")
        ax1.plot(epochs_range, history_dict.get("val_accuracy", []), label="Validacao")
        ax1.set_title("Acuracia")
        ax1.set_xlabel("Epoca")
        ax1.set_ylabel("Acuracia")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(epochs_range, history_dict.get("loss", []), label="Treino")
        ax2.plot(epochs_range, history_dict.get("val_loss", []), label="Validacao")
        ax2.set_title("Loss (Binary Cross-Entropy)")
        ax2.set_xlabel("Epoca")
        ax2.set_ylabel("Loss")
        ax2.legend()
        ax2.grid(alpha=0.3)

        plot_path = self.config.output_dir / "training_curves.png"
        plt.tight_layout()
        fig.savefig(plot_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Curvas de treinamento salvas em: %s", plot_path)
        return plot_path

    def train(self) -> dict[str, Any]:
        """Executa o pipeline completo: treino, fine-tuning opcional, avaliacao e salvamento."""
        if self.config.dataset_dir is not None and not Path(self.config.dataset_dir).exists():
            raise FileNotFoundError(f"Diretorio do dataset nao encontrado: {self.config.dataset_dir}")

        tf, np = self._import_tf()
        device = configure_tensorflow_device()
        logger.info("Iniciando Transfer Learning no dispositivo: %s", device)

        train_ds, val_ds, class_names = self.load_datasets(tf)
        model, base_model = self.build_model(tf)

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ]

        logger.info("Fase 1: Extracao de caracteristicas (%d epocas)...", self.config.epochs)
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.epochs,
            callbacks=callbacks,
        )
        merged_history: dict[str, list[float]] = {
            k: [float(v) for v in vals] for k, vals in history.history.items()
        }

        if self.config.fine_tune:
            logger.info(
                "Fase 2: Fine-Tuning a partir da camada %d (%d epocas)...",
                self.config.fine_tune_at,
                self.config.fine_tune_epochs,
            )
            base_model.trainable = True
            for layer in base_model.layers[: self.config.fine_tune_at]:
                layer.trainable = False

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.fine_tune_lr),
                loss=tf.keras.losses.BinaryCrossentropy(),
                metrics=[
                    tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                    tf.keras.metrics.Precision(name="precision"),
                    tf.keras.metrics.Recall(name="recall"),
                ],
            )
            ft_history = model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=self.config.fine_tune_epochs,
                callbacks=callbacks,
            )
            for key, vals in ft_history.history.items():
                merged_history.setdefault(key, []).extend(float(v) for v in vals)

        # Avaliacao detalhada usando o Modulo 3 (evaluation_metrics)
        y_true_batches = []
        y_prob_batches = []
        for images, labels in val_ds:
            probs = model.predict(images, verbose=0).ravel()
            y_true_batches.append(labels.numpy().ravel().astype(int))
            y_prob_batches.append(probs)

        y_true = np.concatenate(y_true_batches)
        y_pred = (np.concatenate(y_prob_batches) >= 0.5).astype(int)

        vn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        vp = int(np.sum((y_true == 1) & (y_pred == 1)))

        eval_metrics = metrics_from_matrix([[vn, fp], [fn, vp]], layout="sklearn")
        print(eval_metrics.format_report())

        # Salvar artefatos
        model_path = self.config.output_dir / "mobilenetv2_transfer_learning.keras"
        model.save(model_path)
        labels_path = self.config.output_dir / "class_names.json"
        labels_path.write_text(json.dumps(class_names, indent=2, ensure_ascii=False), encoding="utf-8")

        self._save_training_curves(merged_history)
        save_metrics_report(eval_metrics, output_dir=self.config.output_dir, prefix="validation")
        logger.info("Modelo salvo em: %s", model_path)

        return {
            "model_path": str(model_path),
            "class_names": class_names,
            "metrics": eval_metrics.to_dict(),
        }


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI para o modulo de Transfer Learning."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 2 DIO: Transfer Learning com MobileNetV2."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cats_vs_dogs",
        help="Dataset pre-configurado gratuito (padrao: cats_vs_dogs).",
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Caminho para dataset proprio com 2 classes (substitui --dataset).",
    )
    parser.add_argument("--epochs", type=int, default=5, help="Epocas da fase 1 (padrao: 5).")
    parser.add_argument("--batch-size", type=int, default=32, help="Tamanho do lote (padrao: 32).")
    parser.add_argument(
        "--fine-tune",
        action="store_true",
        help="Ativa fase 2 de Fine-Tuning das camadas superiores da MobileNetV2.",
    )
    parser.add_argument(
        "--fine-tune-epochs",
        type=int,
        default=3,
        help="Epocas da fase de Fine-Tuning (padrao: 3).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUTS_DIR / "classifier_tl",
        help="Diretorio de saida para modelo, graficos e metricas.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do modulo de Transfer Learning."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    config = TransferLearningConfig(
        dataset_name=args.dataset,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        fine_tune=args.fine_tune,
        fine_tune_epochs=args.fine_tune_epochs,
    )
    try:
        trainer = TransferLearningTrainer(config)
        trainer.train()
        return 0
    except Exception as exc:
        logger.error("Erro no treinamento de Transfer Learning: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
