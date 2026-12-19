"""Pacote principal de modulos do projeto Aegis AI.

Centraliza utilitarios leves de caminhos relativos a raiz do repositorio,
configuracao de logging e deteccao automatica de GPU/CUDA com fallback
gracioso para CPU (compativel com TensorFlow e PyTorch/Ultralytics).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / os.getenv("AEGIS_DATA_DIR", "data")
SAMPLE_IMAGES_DIR: Path = DATA_DIR / "sample_images"
DATASETS_DIR: Path = DATA_DIR / "datasets"
OUTPUTS_DIR: Path = PROJECT_ROOT / os.getenv("AEGIS_OUTPUT_DIR", "outputs")


def setup_logging(name: str = "aegis_ai", level: str | None = None) -> logging.Logger:
    """Configura e retorna um logger padronizado para os modulos do Aegis AI."""
    env_level = (level or os.getenv("AEGIS_LOG_LEVEL", "INFO")).upper()
    numeric_level = getattr(logging, env_level, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    logger = logging.getLogger(name)
    logger.setLevel(numeric_level)
    return logger


def ensure_directory(path: Path) -> Path:
    """Garante que o diretorio exista e retorna o objeto Path."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_torch_device(preferred: str | None = None) -> str:
    """Detecta automaticamente GPU CUDA via PyTorch com fallback para CPU.

    Retorna ``'cuda:0'`` se CUDA estiver disponivel e nao houver restricao para CPU,
    caso contrario retorna ``'cpu'``.
    """
    logger = setup_logging("aegis_ai.device")
    choice = (preferred or os.getenv("AEGIS_DEVICE", "auto")).strip().lower()
    if choice == "cpu":
        logger.info("Dispositivo PyTorch configurado manualmente: CPU.")
        return "cpu"

    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info("GPU CUDA detectada (PyTorch): %s (%.1f GB VRAM).", gpu_name, vram_gb)
            return "cuda:0"
    except Exception as exc:  # pragma: no cover - fallback defensivo
        logger.debug("Fallback para CPU no PyTorch: %s", exc)

    logger.info("CUDA indisponivel no PyTorch; usando CPU (fallback gracioso).")
    return "cpu"


def configure_tensorflow_device(preferred: str | None = None) -> str:
    """Configura GPU/CUDA no TensorFlow com memory growth e fallback para CPU.

    Em GPUs com 8 GB de VRAM (ex.: NVIDIA RTX 5060), habilitar ``memory_growth``
    evita alocacao total imediata de VRAM e previne erros de OOM.
    """
    logger = setup_logging("aegis_ai.device")
    choice = (preferred or os.getenv("AEGIS_DEVICE", "auto")).strip().lower()

    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError:
        logger.warning("TensorFlow nao encontrado no ambiente atual.")
        return "CPU"

    if choice == "cpu":
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        logger.info("Dispositivo TensorFlow configurado manualmente: CPU.")
        return "CPU"

    try:
        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(gpu, True)
                except RuntimeError as exc:
                    logger.debug("Memory growth ja inicializado: %s", exc)
            logger.info("GPU detectada no TensorFlow (%d dispositivo(s)): %s", len(gpus), gpus[0].name)
            return f"GPU:{len(gpus)}"
    except Exception as exc:  # pragma: no cover - fallback defensivo
        logger.warning("Erro ao inicializar GPU no TensorFlow (%s); usando CPU.", exc)

    logger.info("Nenhuma GPU disponivel para TensorFlow; usando CPU (fallback gracioso).")
    return "CPU"


__all__ = [
    "PROJECT_ROOT",
    "DATA_DIR",
    "SAMPLE_IMAGES_DIR",
    "DATASETS_DIR",
    "OUTPUTS_DIR",
    "setup_logging",
    "ensure_directory",
    "resolve_torch_device",
    "configure_tensorflow_device",
]
