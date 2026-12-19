"""Modulo 7 (Desafio DIO): Assistente Virtual (PLN: STT + TTS + Comandos)."""

from .commands import CommandRouter, VoiceAssistantApp
from .stt_module import SpeechToTextEngine
from .tts_module import TextToSpeechEngine

__all__ = ["TextToSpeechEngine", "SpeechToTextEngine", "CommandRouter", "VoiceAssistantApp"]
