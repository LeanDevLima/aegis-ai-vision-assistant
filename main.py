"""Aegis AI — Orquestrador Principal (CLI Unificada).

Integra o Assistente Virtual de Voz (Desafio 7) a todos os modulos de Visao
Computacional, Deep Learning e Metricas (Desafios 1 a 6 da DIO) em um unico
ponto de entrada modular e 100% open-source (custo zero).

Exemplos de uso:
    python main.py assistant --text
    python main.py preprocess --demo --threshold 127
    python main.py metrics --vp 85 --vn 90 --fp 10 --fn 15 --save
    python main.py train-tl --dataset cats_vs_dogs --epochs 5
    python main.py detect --image data/sample_images/cena.jpg
    python main.py labelme-to-yolo --labelme-dir data/datasets/labelme_raw
    python main.py train-faces --dataset-dir data/datasets/faces
    python main.py recognize-faces --image data/sample_images/grupo.jpg
    python main.py recommend --catalog-dir data/datasets/catalog --query data/sample_images/consulta.jpg
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from modules import PROJECT_ROOT, setup_logging

# Carrega .env se python-dotenv estiver instalado (opcional, sem falhar se ausente)
try:
    from dotenv import load_dotenv  # type: ignore[import-not-found]

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

logger = setup_logging("aegis_ai.main")


def _dispatch_module(module_main, module_args: list[str]) -> int:
    """Repassa argumentos especificos diretamente ao `main(argv)` do modulo escolhido."""
    return int(module_main(module_args))


def build_root_parser() -> argparse.ArgumentParser:
    """Constroi o parser principal do Aegis AI."""
    parser = argparse.ArgumentParser(
        prog="aegis-ai",
        description=(
            "Aegis AI - Assistente Inteligente de Monitoramento e Catalogacao Pessoal.\n"
            "Unifica os 7 desafios de Visao Computacional, Deep Learning e PLN da DIO."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="subcommand", metavar="<modulo>")

    subparsers.add_parser(
        "assistant",
        help="Desafio 7: Inicia o assistente virtual de voz/texto integrado aos modulos de visao.",
        add_help=False,
    )
    subparsers.add_parser(
        "preprocess",
        help="Desafio 1: Conversao de imagens para niveis de cinza e binarizacao (Lena).",
        add_help=False,
    )
    subparsers.add_parser(
        "train-tl",
        help="Desafio 2: Treinamento binario via Transfer Learning (MobileNetV2).",
        add_help=False,
    )
    subparsers.add_parser(
        "metrics",
        help="Desafio 3: Calculo de metricas (Sensibilidade, Especificidade, Acuracia, Precisao, F-score).",
        add_help=False,
    )
    subparsers.add_parser(
        "detect",
        help="Desafio 4: Deteccao de objetos em imagem/webcam ou treino customizado com YOLO.",
        add_help=False,
    )
    subparsers.add_parser(
        "labelme-to-yolo",
        help="Desafio 4 (Utilitario): Converte anotacoes JSON do LabelMe para formato YOLO.",
        add_help=False,
    )
    subparsers.add_parser(
        "train-faces",
        help="Desafio 5: Treina o classificador facial em TensorFlow/Keras.",
        add_help=False,
    )
    subparsers.add_parser(
        "recognize-faces",
        help="Desafio 5: Deteccao multiface (OpenCV) + reconhecimento facial (TensorFlow).",
        add_help=False,
    )
    subparsers.add_parser(
        "recommend",
        help="Desafio 6: Recomendacao 100%% visual por embeddings de CNN + similaridade de cosseno.",
        add_help=False,
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Ponto de entrada unificado do monorepo Aegis AI."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    parser = build_root_parser()

    if not args_list or args_list[0] in {"-h", "--help"}:
        parser.print_help()
        print("\nDica: passe `--help` apos qualquer subcomando, ex.: `python main.py metrics --help`")
        return 0

    subcommand = args_list[0]
    remaining = args_list[1:]

    if subcommand == "assistant":
        from modules.voice_assistant.commands import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "preprocess":
        from modules.preprocessing.image_converter import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "train-tl":
        from modules.classifier_tl.train_transfer_learning import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "metrics":
        from modules.metrics.evaluation_metrics import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "detect":
        from modules.object_detection.yolo_detector import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "labelme-to-yolo":
        from modules.object_detection.prepare_labelme_to_yolo import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "train-faces":
        from modules.face_recognition.train_face_classifier import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "recognize-faces":
        from modules.face_recognition.face_system import main as mod_main

        return _dispatch_module(mod_main, remaining)

    if subcommand == "recommend":
        from modules.visual_recommender.recommender import main as mod_main

        return _dispatch_module(mod_main, remaining)

    logger.error("Subcomando desconhecido: '%s'. Execute `python main.py --help`.", subcommand)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
