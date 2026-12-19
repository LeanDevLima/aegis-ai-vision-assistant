"""Modulo 7 (Desafio DIO): Text-to-Speech (TTS) 100% Gratuito.

Motor primario: `pyttsx3` (100% offline, custo zero) com selecao automatica
de voz em Portugues (quando instalada no Windows/Linux).
Fallback 1: `gTTS` (gratuito, sem chave de API) gerando audio `.mp3` local.
Fallback 2: Saida em texto no terminal caso nao haja dispositivo de audio
            disponivel (ex.: ambiente headless/WSL2 sem servidor de som).

Uso independente:
    python -m modules.voice_assistant.tts_module --text "Ola, eu sou o assistente Aegis AI."
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import OUTPUTS_DIR, ensure_directory, setup_logging

logger = setup_logging("aegis_ai.tts")


class TextToSpeechEngine:
    """Sintetizador de voz offline (pyttsx3) com fallback para gTTS e texto."""

    PORTUGUESE_HINTS = ("pt-br", "pt_br", "brazil", "brasil", "portuguese", "portugues", "maria", "luciana")

    def __init__(
        self,
        engine_preference: str | None = None,
        rate: int | None = None,
        lang: str | None = None,
        output_dir: Path | None = None,
    ) -> None:
        self.engine_preference = (
            engine_preference or os.getenv("AEGIS_TTS_ENGINE", "pyttsx3")
        ).strip().lower()
        self.rate = rate if rate is not None else int(os.getenv("AEGIS_TTS_RATE", "185"))
        self.lang = (lang or os.getenv("AEGIS_VOICE_LANG", "pt-BR")).strip()
        self.output_dir = ensure_directory(output_dir or (OUTPUTS_DIR / "voice_assistant"))
        self._pyttsx3_engine: Any = None
        self._pyttsx3_available: bool | None = None

    def _init_pyttsx3(self) -> Any | None:
        """Inicializa o motor offline pyttsx3 selecionando voz em Portugues se disponivel."""
        if self._pyttsx3_available is False:
            return None
        if self._pyttsx3_engine is not None:
            return self._pyttsx3_engine

        try:
            import pyttsx3  # type: ignore[import-not-found]

            engine = pyttsx3.init()
            engine.setProperty("rate", self.rate)

            voices = engine.getProperty("voices") or []
            selected_voice_id = None
            for voice in voices:
                descriptor = f"{getattr(voice, 'id', '')} {getattr(voice, 'name', '')}".lower()
                langs = " ".join(str(item).lower() for item in getattr(voice, "languages", []) or [])
                combined = f"{descriptor} {langs}"
                if any(hint in combined for hint in self.PORTUGUESE_HINTS):
                    selected_voice_id = voice.id
                    logger.info("Voz em Portugues selecionada no pyttsx3: %s", getattr(voice, "name", voice.id))
                    break

            if selected_voice_id:
                engine.setProperty("voice", selected_voice_id)

            self._pyttsx3_engine = engine
            self._pyttsx3_available = True
            return engine
        except Exception as exc:
            logger.warning("pyttsx3 indisponivel (%s). Ativando fallback para gTTS/texto.", exc)
            self._pyttsx3_available = False
            return None

    def _speak_gtts(self, text: str) -> bool:
        """Gera audio MP3 via gTTS (gratuito) como fallback quando pyttsx3 falha."""
        try:
            from gtts import gTTS  # type: ignore[import-not-found]

            lang_code = self.lang.split("-")[0].lower() or "pt"
            audio_path = self.output_dir / "aegis_last_reply.mp3"
            tts = gTTS(text=text, lang=lang_code, slow=False)
            tts.save(str(audio_path))
            logger.info("Audio gTTS salvo em: %s", audio_path)
            return True
        except Exception as exc:
            logger.debug("Fallback gTTS indisponivel: %s", exc)
            return False

    def speak(self, text: str) -> None:
        """Fala o texto informado usando pyttsx3, com fallback gracioso para gTTS e terminal."""
        cleaned = text.strip()
        if not cleaned:
            return

        print(f"[Aegis AI]: {cleaned}")

        if self.engine_preference == "gtts":
            self._speak_gtts(cleaned)
            return

        if self.engine_preference == "text":
            return

        engine = self._init_pyttsx3()
        if engine is not None:
            try:
                engine.say(cleaned)
                engine.runAndWait()
                return
            except Exception as exc:
                logger.warning("Erro ao reproduzir voz no pyttsx3 (%s); tentando fallback.", exc)

        self._speak_gtts(cleaned)


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do modulo TTS."""
    parser = argparse.ArgumentParser(description="Aegis AI - Desafio 7 DIO: Modulo Text-to-Speech.")
    parser.add_argument(
        "--text",
        "-t",
        type=str,
        default="Ola! Eu sou o Aegis AI, seu assistente de visao computacional.",
        help="Frase a ser sintetizada.",
    )
    parser.add_argument(
        "--engine",
        choices=["pyttsx3", "gtts", "text"],
        default=os.getenv("AEGIS_TTS_ENGINE", "pyttsx3"),
        help="Motor de sintese de voz (padrao: pyttsx3 offline).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI para teste rapido do TTS."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    tts = TextToSpeechEngine(engine_preference=args.engine)
    tts.speak(args.text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
