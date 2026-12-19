"""Modulo 7 (Desafio DIO): Speech-to-Text (STT) Gratuito com Fallback para Texto.

Utiliza a biblioteca `SpeechRecognition` com o endpoint gratuito do Google Web
Speech (`recognize_google`, sem chave paga) em Portugues (`pt-BR`).

Trata erros de microfone ausente, PyAudio nao instalado, silencio/timeout e ruido
ambiente, realizando fallback automatico para entrada de texto via terminal —
ideal para uso no WSL2 sem dispositivo de audio configurado.

Uso independente:
    python -m modules.voice_assistant.stt_module
    python -m modules.voice_assistant.stt_module --text
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import setup_logging

logger = setup_logging("aegis_ai.stt")


class SpeechToTextEngine:
    """Reconhecedor de fala gratuito (SpeechRecognition) com fallback via terminal."""

    def __init__(
        self,
        language: str | None = None,
        force_text_input: bool | None = None,
        timeout: float = 6.0,
        phrase_time_limit: float = 8.0,
    ) -> None:
        self.language = (language or os.getenv("AEGIS_VOICE_LANG", "pt-BR")).strip()
        env_force_text = os.getenv("AEGIS_FORCE_TEXT_INPUT", "false").strip().lower() in {
            "1",
            "true",
            "yes",
            "sim",
        }
        self.force_text_input = env_force_text if force_text_input is None else force_text_input
        self.timeout = timeout
        self.phrase_time_limit = phrase_time_limit

    @staticmethod
    def _read_from_terminal(prompt: str = "Voce (texto)> ") -> str | None:
        """Fallback seguro para entrada de comandos pelo teclado/terminal."""
        try:
            text = input(prompt).strip()
            return text if text else None
        except (EOFError, KeyboardInterrupt):
            return "sair"

    def listen(self) -> str | None:
        """Captura um comando por voz ou faz fallback para entrada de texto."""
        if self.force_text_input:
            return self._read_from_terminal()

        try:
            import speech_recognition as sr  # type: ignore[import-not-found]
        except ImportError:
            logger.warning(
                "Biblioteca 'SpeechRecognition' nao instalada. Usando modo texto (fallback)."
            )
            self.force_text_input = True
            return self._read_from_terminal()

        recognizer = sr.Recognizer()
        try:
            with sr.Microphone() as source:
                logger.info("Calibrando ruido ambiente... fale apos o sinal.")
                recognizer.adjust_for_ambient_noise(source, duration=0.6)
                print("[Aegis AI]: Ouvindo... (fale seu comando)")
                audio = recognizer.listen(
                    source,
                    timeout=self.timeout,
                    phrase_time_limit=self.phrase_time_limit,
                )
        except sr.WaitTimeoutError:
            logger.info("Tempo limite atingido sem fala detectada.")
            return None
        except (OSError, AttributeError) as exc:
            logger.warning(
                "Microfone/PyAudio indisponivel (%s). Alternando para entrada via terminal (fallback WSL2/CPU).",
                exc,
            )
            self.force_text_input = True
            return self._read_from_terminal()
        except Exception as exc:
            logger.warning("Erro inesperado na captura de audio (%s). Usando modo texto.", exc)
            self.force_text_input = True
            return self._read_from_terminal()

        try:
            transcript = recognizer.recognize_google(audio, language=self.language)
            logger.info("Fala transcrita: '%s'", transcript)
            print(f"[Voce (voz)]: {transcript}")
            return str(transcript).strip()
        except sr.UnknownValueError:
            logger.info("Nao foi possivel compreender o audio (ruido ou fala baixa).")
            return None
        except sr.RequestError as exc:
            logger.warning(
                "Erro de conexao com o servico gratuito de STT (%s). Use entrada por texto.",
                exc,
            )
            return self._read_from_terminal("Voce (fallback texto)> ")


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do modulo STT."""
    parser = argparse.ArgumentParser(description="Aegis AI - Desafio 7 DIO: Modulo Speech-to-Text.")
    parser.add_argument(
        "--text",
        action="store_true",
        help="Forca entrada por texto via terminal (util em WSL2 sem microfone).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default=os.getenv("AEGIS_VOICE_LANG", "pt-BR"),
        help="Idioma para reconhecimento de fala (padrao: pt-BR).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para teste rapido do STT."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    stt = SpeechToTextEngine(language=args.lang, force_text_input=args.text)
    result = stt.listen()
    print(f"Resultado capturado: {result!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
