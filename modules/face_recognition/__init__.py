"""Modulo 5 (Desafio DIO): Sistema de Reconhecimento Facial do Zero (TensorFlow + OpenCV)."""

from .face_system import FaceDetectionResult, FaceRecognitionSystem
from .train_face_classifier import FaceClassifierConfig, FaceClassifierTrainer

__all__ = [
    "FaceRecognitionSystem",
    "FaceDetectionResult",
    "FaceClassifierConfig",
    "FaceClassifierTrainer",
]
