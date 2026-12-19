"""Modulo 7 (Desafio DIO): Roteador de Comandos e Assistente Virtual Aegis AI.

Integra comandos automatizados gratuitos (sem API keys pagas):
- Pesquisar na Wikipedia (`webbrowser.open`)
- Abrir o YouTube ou pesquisar videos (`webbrowser.open`)
- Localizar a farmacia mais proxima via busca direta no Google Maps (`webbrowser.open`)
- Acionar todos os modulos de Visao Computacional e Metricas do Aegis AI:
  * preprocessing (niveis de cinza e binarizacao)
  * object_detection (YOLO)
  * face_recognition (deteccao e reconhecimento facial)
  * visual_recommender (recomendacao visual por embeddings)
  * metrics (calculo de metricas de avaliacao)

Uso independente:
    python -m modules.voice_assistant.commands
    python -m modules.voice_assistant.commands --text
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import unicodedata
import urllib.parse
import webbrowser
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from modules import DATASETS_DIR, SAMPLE_IMAGES_DIR, setup_logging
from modules.voice_assistant.stt_module import SpeechToTextEngine
from modules.voice_assistant.tts_module import TextToSpeechEngine

logger = setup_logging("aegis_ai.commands")


@dataclass(frozen=True)
class CommandResponse:
    """Resposta estruturada apos o processamento de um comando do usuario."""

    message: str
    should_exit: bool = False
    url_opened: str | None = None


class CommandRouter:
    """Interpreta comandos em linguagem natural (PT-BR) e executa acoes locais/web."""

    def __init__(self, open_browser: bool = True, default_city: str | None = None) -> None:
        self.open_browser = open_browser
        self.default_city = (default_city or os.getenv("AEGIS_DEFAULT_CITY", "")).strip()

    @staticmethod
    def _normalize(text: str) -> str:
        """Remove acentos e normaliza espacos para facilitar correspondencia de intencoes."""
        decomposed = unicodedata.normalize("NFKD", text.lower().strip())
        without_accents = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        return re.sub(r"\s+", " ", without_accents)

    def _launch_url(self, url: str) -> bool:
        """Abre uma URL no navegador padrao sem interromper o fluxo em ambientes headless."""
        if not self.open_browser:
            logger.info("Modo sem navegador ativo. URL gerada: %s", url)
            return False
        try:
            opened = webbrowser.open(url)
            logger.info("URL acionada (%s): %s", "ok" if opened else "fallback", url)
            return opened
        except Exception as exc:
            logger.warning("Nao foi possivel abrir o navegador (%s). Acesse manualmente: %s", exc, url)
            return False

    def _extract_after_keywords(self, raw_text: str, patterns: tuple[str, ...]) -> str:
        """Extrai o termo de busca apos palavras-chave (ex.: 'pesquisar na wikipedia sobre ...')."""
        norm = self._normalize(raw_text)
        for pat in patterns:
            match = re.search(pat, norm)
            if match:
                extracted = norm[match.end() :].strip(" :,-")
                if extracted:
                    return extracted
        return ""

    def _run_preprocessing(self) -> CommandResponse:
        try:
            from modules.preprocessing.image_converter import ImageConverter

            converter = ImageConverter()
            lena_path = SAMPLE_IMAGES_DIR / "lena.png"
            if lena_path.exists():
                result = converter.process_file(lena_path, threshold=127, save_outputs=True, show=False)
                return CommandResponse(
                    message=f"Pre-processamento concluido para lena.png! Comparativo salvo em {result.comparison_path}."
                )

            sample = converter.generate_synthetic_sample()
            result = converter.process_array(sample, stem="voice_demo", threshold=127, save_outputs=True)
            return CommandResponse(
                message=(
                    "Imagem lena.png nao encontrada; gerei uma imagem sintetica de demonstracao. "
                    f"Comparativo salvo em {result.comparison_path}."
                )
            )
        except Exception as exc:
            return CommandResponse(message=f"Nao foi possivel executar o pre-processamento: {exc}")

    def _run_metrics(self) -> CommandResponse:
        try:
            from modules.metrics.evaluation_metrics import metrics_from_counts

            metrics = metrics_from_counts(vp=85, vn=90, fp=10, fn=15)
            print(metrics.format_report())
            return CommandResponse(
                message=(
                    f"Metricas calculadas! Acuracia de {metrics.acuracia * 100:.1f} por cento, "
                    f"precisao de {metrics.precisao * 100:.1f} por cento e F-score de {metrics.f_score * 100:.1f} por cento."
                )
            )
        except Exception as exc:
            return CommandResponse(message=f"Erro ao calcular metricas: {exc}")

    def _run_object_detection(self) -> CommandResponse:
        try:
            from modules.object_detection.yolo_detector import YOLODetector

            detector = YOLODetector()
            candidates = sorted(
                p for p in SAMPLE_IMAGES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if not candidates:
                return CommandResponse(
                    message=(
                        "Adicione uma imagem em data/sample_images/ ou execute "
                        "`python -m modules.object_detection.yolo_detector --webcam`."
                    )
                )
            detections, out_path = detector.detect_image(candidates[0], save_output=True)
            labels = ", ".join(sorted({d.label for d in detections})) or "nenhum objeto"
            return CommandResponse(
                message=f"Deteccao YOLO concluida em {candidates[0].name}: {len(detections)} objeto(s) ({labels}). Salvo em {out_path}."
            )
        except Exception as exc:
            return CommandResponse(message=f"Nao foi possivel executar o detector YOLO: {exc}")

    def _run_face_recognition(self) -> CommandResponse:
        try:
            from modules.face_recognition.face_system import FaceRecognitionSystem

            system = FaceRecognitionSystem()
            candidates = sorted(
                p for p in SAMPLE_IMAGES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if not candidates:
                return CommandResponse(
                    message=(
                        "Adicione uma foto em data/sample_images/ ou execute "
                        "`python -m modules.face_recognition.face_system --webcam`."
                    )
                )
            faces, out_path = system.recognize_image(candidates[0], save_output=True)
            names = ", ".join(f"{f.name} ({f.confidence * 100:.0f}%)" for f in faces) or "nenhuma face"
            return CommandResponse(
                message=f"Reconhecimento facial concluido em {candidates[0].name}: {len(faces)} face(s) ({names}). Salvo em {out_path}."
            )
        except Exception as exc:
            return CommandResponse(message=f"Nao foi possivel executar o reconhecimento facial: {exc}")

    def _run_visual_recommender(self) -> CommandResponse:
        try:
            from modules.visual_recommender.recommender import VisualRecommender

            catalog_dir = Path(os.getenv("AEGIS_CATALOG_DIR", str(DATASETS_DIR / "catalog")))
            candidates = sorted(
                p for p in SAMPLE_IMAGES_DIR.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
            )
            if not catalog_dir.exists() or not candidates:
                return CommandResponse(
                    message=(
                        "Para recomendacao visual, adicione imagens do catalogo em data/datasets/catalog/ "
                        "e uma imagem de consulta em data/sample_images/."
                    )
                )
            recommender = VisualRecommender()
            recommender.index_catalog(catalog_dir)
            recs = recommender.recommend(candidates[0], top_k=3)
            grid_path = recommender.save_recommendations_grid(candidates[0], recs)
            return CommandResponse(
                message=f"Encontrei {len(recs)} itens visualmente similares! Grade salva em {grid_path}."
            )
        except Exception as exc:
            return CommandResponse(message=f"Nao foi possivel executar o recomendador visual: {exc}")

    def handle(self, raw_command: str) -> CommandResponse:
        """Processa um comando falado/digitado e retorna a acao executada."""
        norm = self._normalize(raw_command)
        if not norm:
            return CommandResponse(message="Nao recebi nenhum comando. Pode repetir?")

        # 1. Encerrar assistente
        if any(word in norm.split() for word in ("sair", "encerrar", "tchau", "fechar", "parar")):
            return CommandResponse(message="Ate logo! Encerrando o assistente Aegis AI.", should_exit=True)

        # 2. Ajuda / listar comandos
        if "ajuda" in norm or "comandos" in norm or "o que voce faz" in norm:
            help_text = (
                "Comandos disponiveis: "
                "'pesquisar na wikipedia <tema>', "
                "'abrir youtube <opcional: busca>', "
                "'farmacia mais proxima', "
                "'binarizar imagem', "
                "'detectar objetos', "
                "'reconhecer rostos', "
                "'recomendar imagem', "
                "'calcular metricas' ou 'sair'."
            )
            return CommandResponse(message=help_text)

        # 3. Wikipedia (custo zero via navegador)
        if "wikipedia" in norm or "wikiped" in norm:
            query = self._extract_after_keywords(
                raw_command,
                (
                    r"wikipedia\s+(?:sobre|por)?",
                    r"pesquisar\s+(?:na\s+)?wikipedia\s*(?:sobre)?",
                ),
            )
            if not query:
                before_match = re.search(r"(?:pesquisar|buscar|procurar)\s+(?:sobre\s+)?(.+?)\s+(?:na\s+)?wikipedia", norm)
                if before_match:
                    query = before_match.group(1).strip(" :,-")
            if query:
                encoded = urllib.parse.quote_plus(query)
                url = f"https://pt.wikipedia.org/wiki/Special:Search?search={encoded}"
                self._launch_url(url)
                return CommandResponse(
                    message=f"Pesquisando '{query}' na Wikipedia.",
                    url_opened=url,
                )
            url = "https://pt.wikipedia.org/"
            self._launch_url(url)
            return CommandResponse(message="Abrindo a pagina inicial da Wikipedia.", url_opened=url)

        # 4. YouTube (custo zero via navegador)
        if "youtube" in norm:
            query = self._extract_after_keywords(
                raw_command,
                (
                    r"youtube\s+(?:sobre|por|buscar|pesquisar)?",
                    r"abrir\s+(?:o\s+)?youtube\s*",
                ),
            )
            if not query:
                before_match = re.search(r"(?:pesquisar|buscar|tocar|ver)\s+(.+?)\s+(?:no\s+)?youtube", norm)
                if before_match:
                    query = before_match.group(1).strip(" :,-")
            if query:
                encoded = urllib.parse.quote_plus(query)
                url = f"https://www.youtube.com/results?search_query={encoded}"
                self._launch_url(url)
                return CommandResponse(
                    message=f"Abrindo busca no YouTube por '{query}'.",
                    url_opened=url,
                )
            url = "https://www.youtube.com/"
            self._launch_url(url)
            return CommandResponse(message="Abrindo o YouTube no navegador.", url_opened=url)

        # 5. Farmacia mais proxima (Google Maps direto sem API key paga)
        if "farmacia" in norm or "drogaria" in norm:
            search_term = "farmacia mais proxima"
            if self.default_city:
                search_term = f"farmacia mais proxima {self.default_city}"
            encoded = urllib.parse.quote_plus(search_term)
            url = f"https://www.google.com/maps/search/{encoded}"
            self._launch_url(url)
            return CommandResponse(
                message="Abrindo a localizacao da farmacia mais proxima no Google Maps.",
                url_opened=url,
            )

        # 6. Gatilhos dos modulos de Visao Computacional e Metricas do Aegis AI
        if any(k in norm for k in ("binariz", "cinza", "lena", "pre-process", "preprocess")):
            return self._run_preprocessing()

        if any(k in norm for k in ("yolo", "objeto", "detectar", "deteccao")):
            return self._run_object_detection()

        if any(k in norm for k in ("rosto", "face", "facial", "reconhecer")):
            return self._run_face_recognition()

        if any(k in norm for k in ("recomend", "similar", "catalogo")):
            return self._run_visual_recommender()

        if any(k in norm for k in ("metrica", "confusao", "acuracia", "f-score", "fscore")):
            return self._run_metrics()

        return CommandResponse(
            message="Desculpe, nao reconheci esse comando. Diga 'ajuda' para listar os comandos disponiveis."
        )


class VoiceAssistantApp:
    """Loop interativo completo unindo STT, CommandRouter e TTS."""

    def __init__(
        self,
        force_text: bool = False,
        tts_engine: str | None = None,
        open_browser: bool = True,
    ) -> None:
        self.tts = TextToSpeechEngine(engine_preference=tts_engine)
        self.stt = SpeechToTextEngine(force_text_input=force_text)
        self.router = CommandRouter(open_browser=open_browser)

    def run(self) -> None:
        """Executa o loop principal do assistente ate o usuario dizer 'sair'."""
        self.tts.speak(
            "Ola! Aegis AI iniciado. Diga um comando como 'pesquisar na wikipedia inteligencia artificial', "
            "'abrir youtube', 'farmacia mais proxima', 'detectar objetos' ou 'ajuda'."
        )
        while True:
            command = self.stt.listen()
            if command is None:
                continue
            response = self.router.handle(command)
            self.tts.speak(response.message)
            if response.should_exit:
                break


def build_arg_parser() -> argparse.ArgumentParser:
    """Constroi o parser CLI do assistente virtual."""
    parser = argparse.ArgumentParser(
        description="Aegis AI - Desafio 7 DIO: Assistente Virtual de Voz (STT + TTS + Visao)."
    )
    parser.add_argument(
        "--text",
        action="store_true",
        help="Usa entrada por texto no terminal em vez de microfone (ideal para WSL2).",
    )
    parser.add_argument(
        "--tts",
        choices=["pyttsx3", "gtts", "text"],
        default=os.getenv("AEGIS_TTS_ENGINE", "pyttsx3"),
        help="Motor de sintese de voz (padrao: pyttsx3).",
    )
    parser.add_argument(
        "--command",
        "-c",
        type=str,
        default=None,
        help="Executa um unico comando e encerra (modo nao interativo).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Nao abre abas do navegador (apenas registra a URL gerada).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada CLI do assistente virtual."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command:
        router = CommandRouter(open_browser=not args.no_browser)
        tts = TextToSpeechEngine(engine_preference=args.tts)
        response = router.handle(args.command)
        tts.speak(response.message)
        return 0

    app = VoiceAssistantApp(
        force_text=args.text,
        tts_engine=args.tts,
        open_browser=not args.no_browser,
    )
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
