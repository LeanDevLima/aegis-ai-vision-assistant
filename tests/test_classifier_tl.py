"""Testes unitarios para o Modulo 2 (Transfer Learning com TensorFlow/Keras)."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from modules import configure_tensorflow_device
from modules.classifier_tl.train_transfer_learning import (
    TransferLearningConfig,
    TransferLearningTrainer,
)


class _FakeDataset:
    def __init__(self, class_names: list[str]) -> None:
        self.class_names = class_names

    def prefetch(self, buffer_size=None):
        return self


class TestTransferLearning(unittest.TestCase):
    """Valida GPU memory_growth, suporte a dataset customizado e construcao do modelo."""

    def test_configure_tensorflow_device_enables_memory_growth_with_gpu(self) -> None:
        fake_gpu = MagicMock()
        fake_gpu.name = "/physical_device:GPU:0"
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.config = MagicMock()
        fake_tf.config.list_physical_devices.return_value = [fake_gpu]

        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            device = configure_tensorflow_device(preferred="auto")
            self.assertEqual(device, "GPU:1")
            fake_tf.config.experimental.set_memory_growth.assert_called_once_with(fake_gpu, True)

    def test_configure_tensorflow_device_cpu_fallback(self) -> None:
        fake_tf = types.ModuleType("tensorflow")
        fake_tf.config = MagicMock()
        fake_tf.config.list_physical_devices.return_value = []

        with patch.dict(sys.modules, {"tensorflow": fake_tf}):
            device = configure_tensorflow_device(preferred="auto")
            self.assertEqual(device, "CPU")

    def test_load_custom_two_class_dataset_without_cats_vs_dogs_hardcode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "meu_dataset_custom"
            (custom_dir / "capacete").mkdir(parents=True)
            (custom_dir / "sem_capacete").mkdir(parents=True)

            fake_tf = MagicMock()
            fake_tf.data.AUTOTUNE = -1
            fake_tf.keras.utils.image_dataset_from_directory.return_value = (
                _FakeDataset(["capacete", "sem_capacete"]),
                _FakeDataset(["capacete", "sem_capacete"]),
            )

            trainer = TransferLearningTrainer(
                TransferLearningConfig(dataset_dir=custom_dir, output_dir=Path(tmp) / "out")
            )
            train_ds, val_ds, class_names = trainer.load_datasets(fake_tf)

            self.assertEqual(class_names, ["capacete", "sem_capacete"])
            self.assertIsNotNone(train_ds)
            self.assertIsNotNone(val_ds)
            call_kwargs = fake_tf.keras.utils.image_dataset_from_directory.call_args.kwargs
            self.assertEqual(call_kwargs["subset"], "both")
            self.assertTrue(call_kwargs["shuffle"])

    def test_load_dataset_rejects_non_binary_class_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            custom_dir = Path(tmp) / "tres_classes"
            custom_dir.mkdir()
            fake_tf = MagicMock()
            fake_tf.keras.utils.image_dataset_from_directory.return_value = (
                _FakeDataset(["a", "b", "c"]),
                _FakeDataset(["a", "b", "c"]),
            )
            trainer = TransferLearningTrainer(
                TransferLearningConfig(dataset_dir=custom_dir, output_dir=Path(tmp) / "out")
            )
            with self.assertRaises(ValueError):
                trainer.load_datasets(fake_tf)

    def test_build_model_uses_mobilenetv2_imagenet_and_sigmoid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_tf = MagicMock()
            fake_base = MagicMock()
            fake_tf.keras.applications.MobileNetV2.return_value = fake_base

            trainer = TransferLearningTrainer(
                TransferLearningConfig(output_dir=Path(tmp) / "out")
            )
            model, base = trainer.build_model(fake_tf)

            self.assertIs(base, fake_base)
            self.assertFalse(fake_base.trainable)
            fake_tf.keras.applications.MobileNetV2.assert_called_once_with(
                input_shape=(224, 224, 3),
                include_top=False,
                weights="imagenet",
            )
            fake_tf.keras.layers.Dense.assert_called_once_with(
                1, activation="sigmoid", name="binary_output"
            )
            model.compile.assert_called_once()

    def test_missing_custom_dataset_dir_raises_file_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            trainer = TransferLearningTrainer(
                TransferLearningConfig(
                    dataset_dir=Path(tmp) / "inexistente",
                    output_dir=Path(tmp) / "out",
                )
            )
            with self.assertRaises(FileNotFoundError):
                trainer.train()


if __name__ == "__main__":
    unittest.main()
