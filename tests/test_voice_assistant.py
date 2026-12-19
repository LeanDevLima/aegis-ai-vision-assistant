"""Testes unitarios para o Modulo 7 (Assistente Virtual: STT, TTS e Comandos)."""

from __future__ import annotations

import builtins
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from modules.voice_assistant.commands import CommandRouter
from modules.voice_assistant.stt_module import SpeechToTextEngine
from modules.voice_assistant.tts_module import TextToSpeechEngine


class TestVoiceAssistant(unittest.TestCase):
    """Valida comandos web gratuitos, gatilhos de visao e fallbacks de audio."""

    @patch("modules.voice_assistant.commands.webbrowser.open", return_value=True)
    def test_wikipedia_youtube_and_pharmacy_zero_cost_urls(self, mock_open) -> None:
        router = CommandRouter(open_browser=True, default_city="")

        # Wikipedia (ordem direta e inversa)
        r1 = router.handle("pesquisar na wikipedia sobre redes neurais")
        self.assertIsNotNone(r1.url_opened)
        self.assertIn("pt.wikipedia.org/wiki/Special:Search?search=redes+neurais", r1.url_opened)
        mock_open.assert_called_with(r1.url_opened)

        r1b = router.handle("pesquisar visao computacional na wikipedia")
        self.assertIsNotNone(r1b.url_opened)
        self.assertIn("pt.wikipedia.org/wiki/Special:Search?search=visao+computacional", r1b.url_opened)

        # YouTube (pagina inicial e busca)
        r2 = router.handle("abrir youtube")
        self.assertEqual(r2.url_opened, "https://www.youtube.com/")

        r2b = router.handle("abrir youtube tutorial python")
        self.assertIn("youtube.com/results?search_query=tutorial+python", r2b.url_opened)

        # Farmacia mais proxima (Google Maps direto sem API key paga)
        r3 = router.handle("localizar farmácia mais próxima")
        self.assertIsNotNone(r3.url_opened)
        self.assertIn("https://www.google.com/maps/search/farmacia+mais+proxima", r3.url_opened)
        self.assertNotIn("key=", r3.url_opened.lower())

    def test_vision_triggers_help_unknown_and_exit(self) -> None:
        router = CommandRouter(open_browser=False)

        buf = io.StringIO()
        with redirect_stdout(buf):
            r_metrics = router.handle("calcular metricas")
        self.assertIn("Acuracia", r_metrics.message)
        self.assertFalse(r_metrics.should_exit)

        r_help = router.handle("ajuda")
        self.assertIn("wikipedia", r_help.message.lower())

        r_unknown = router.handle("comando totalmente aleatorio xyz")
        self.assertIn("nao reconheci", r_unknown.message.lower())

        r_exit = router.handle("encerrar")
        self.assertTrue(r_exit.should_exit)

        # Acionamento de modulos de visao sem crash mesmo se libs opcionais faltarem
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            with patch("modules.preprocessing.image_converter.OUTPUTS_DIR", Path(tmp)):
                for phrase in ("binarizar imagem", "detectar objetos", "reconhecer rostos", "recomendar imagem"):
                    resp = router.handle(phrase)
                    self.assertIsInstance(resp.message, str)
                    self.assertTrue(len(resp.message) > 0)

    def test_tts_graceful_fallback_without_audio_engines(self) -> None:
        tts = TextToSpeechEngine(engine_preference="pyttsx3")
        real_import = builtins.__import__

        def block_audio_imports(name, *args, **kwargs):
            if name in ("pyttsx3", "gtts"):
                raise ImportError(f"Mocked missing {name}")
            return real_import(name, *args, **kwargs)

        buf = io.StringIO()
        with patch("builtins.__import__", side_effect=block_audio_imports), redirect_stdout(buf):
            tts.speak("Teste de fallback sem audio.")

        self.assertIn("[Aegis AI]: Teste de fallback sem audio.", buf.getvalue())

    def test_stt_graceful_fallback_to_terminal_input_and_eof(self) -> None:
        stt = SpeechToTextEngine(force_text_input=False)
        real_import = builtins.__import__

        def block_sr(name, *args, **kwargs):
            if name == "speech_recognition":
                raise ImportError("Mocked missing SpeechRecognition")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=block_sr), patch(
            "builtins.input", return_value="abrir youtube"
        ):
            captured = stt.listen()

        self.assertEqual(captured, "abrir youtube")
        self.assertTrue(stt.force_text_input)

        # EOFError no terminal deve retornar "sair" sem excecao
        with patch("builtins.input", side_effect=EOFError):
            self.assertEqual(stt.listen(), "sair")


if __name__ == "__main__":
    unittest.main()
