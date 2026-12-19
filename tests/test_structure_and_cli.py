"""Testes de estrutura do repositorio, configuracoes, notebook Colab e CLI principal."""

from __future__ import annotations

import compileall
import json
import re
import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestRepositoryStructureAndConfig(unittest.TestCase):
    """Valida arquivos documentados, sintaxe, notebook, requirements e .gitignore."""

    def test_all_readme_local_links_and_expected_files_exist(self) -> None:
        readme_text = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme_text)
        for link in links:
            if link.startswith(("http://", "https://", "#")):
                continue
            self.assertTrue(
                (PROJECT_ROOT / link).exists(),
                f"Link local no README.md nao encontrado: {link}",
            )

        required_files = [
            "README.md",
            "requirements.txt",
            ".env.example",
            ".gitignore",
            "main.py",
            "data/sample_images",
            "data/datasets",
            "outputs",
            "images",
            "modules/__init__.py",
            "modules/preprocessing/image_converter.py",
            "modules/preprocessing/README.md",
            "modules/classifier_tl/train_transfer_learning.py",
            "modules/classifier_tl/transfer_learning_colab.ipynb",
            "modules/classifier_tl/README.md",
            "modules/metrics/evaluation_metrics.py",
            "modules/metrics/README.md",
            "modules/object_detection/yolo_detector.py",
            "modules/object_detection/prepare_labelme_to_yolo.py",
            "modules/object_detection/data.yaml.example",
            "modules/object_detection/README.md",
            "modules/face_recognition/face_system.py",
            "modules/face_recognition/train_face_classifier.py",
            "modules/face_recognition/README.md",
            "modules/visual_recommender/recommender.py",
            "modules/visual_recommender/README.md",
            "modules/voice_assistant/tts_module.py",
            "modules/voice_assistant/stt_module.py",
            "modules/voice_assistant/commands.py",
            "modules/voice_assistant/README.md",
        ]
        for rel in required_files:
            self.assertTrue((PROJECT_ROOT / rel).exists(), f"Caminho ausente: {rel}")

    def test_compileall_project_sources(self) -> None:
        ok_main = compileall.compile_file(str(PROJECT_ROOT / "main.py"), quiet=1)
        ok_mods = compileall.compile_dir(str(PROJECT_ROOT / "modules"), quiet=1)
        self.assertTrue(ok_main)
        self.assertTrue(ok_mods)

    def test_colab_notebook_valid_nbformat_and_code_syntax(self) -> None:
        nb_path = PROJECT_ROOT / "modules/classifier_tl/transfer_learning_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertIsInstance(nb.get("cells"), list)
        self.assertGreaterEqual(len(nb["cells"]), 6)

        for idx, cell in enumerate(nb["cells"]):
            self.assertIn(cell["cell_type"], ("markdown", "code", "raw"))
            self.assertIsInstance(cell["source"], list)
            if cell["cell_type"] == "code":
                self.assertIn("execution_count", cell)
                self.assertIn("outputs", cell)
                compile("".join(cell["source"]), f"colab_cell_{idx}.py", "exec")

    def test_requirements_no_duplicates_and_gitignore_rules(self) -> None:
        reqs = [
            line.strip()
            for line in (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        names = [re.split(r"[<>=!~;\[]", r)[0].strip().lower() for r in reqs]
        self.assertEqual(len(names), len(set(names)), f"Duplicatas em requirements.txt: {names}")

        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        for rule in (".env", ".venv/", "*.pt", "*.h5", "*.keras", "data/datasets/*"):
            self.assertIn(rule, gitignore, f"Regra obrigatoria ausente no .gitignore: {rule}")


class TestMainCLI(unittest.TestCase):
    """Testa a CLI unificada `main.py` e todos os subcomandos."""

    SUBCOMMANDS = (
        "preprocess",
        "train-tl",
        "metrics",
        "labelme-to-yolo",
        "detect",
        "train-faces",
        "recognize-faces",
        "recommend",
        "assistant",
    )

    @staticmethod
    def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main.py"), *args],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
        )

    def test_main_and_all_subcommands_help(self) -> None:
        root = self._run_cli("--help")
        self.assertEqual(root.returncode, 0)
        self.assertIn("aegis-ai", root.stdout)

        for sub in self.SUBCOMMANDS:
            res = self._run_cli(sub, "--help")
            self.assertEqual(res.returncode, 0, f"Falha em `main.py {sub} --help`: {res.stderr}")
            self.assertNotIn("Traceback", res.stderr)

    def test_invalid_subcommand_and_invalid_args_return_clean_error(self) -> None:
        bad_sub = self._run_cli("modulo_invalido")
        self.assertEqual(bad_sub.returncode, 2)
        self.assertNotIn("Traceback", bad_sub.stderr)

        bad_arg = self._run_cli("metrics", "--vp", "abc")
        self.assertEqual(bad_arg.returncode, 2)
        self.assertNotIn("Traceback", bad_arg.stderr)


if __name__ == "__main__":
    unittest.main()
