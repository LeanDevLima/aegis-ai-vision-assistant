"""Testes automatizados para o Desafio 1: STRIDE Threat Modeling API (FastAPI + Azure OpenAI)."""

from __future__ import annotations

import importlib.util
import json
import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from src.stride_api.config import AzureOpenAISettings
from src.stride_api.prompts import STRIDE_SYSTEM_PROMPT, build_stride_user_prompt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_JSON_PATH = PROJECT_ROOT / "docs/stride/sample_stride_output.json"

HAS_FASTAPI = all(
    importlib.util.find_spec(pkg) is not None for pkg in ("fastapi", "pydantic", "httpx", "multipart")
)


class TestStrideConfigAndPrompts(unittest.TestCase):
    """Valida configuracao sem segredos hardcoded e cobertura das 6 categorias STRIDE."""

    def test_azure_settings_missing_vars_and_validation(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            settings = AzureOpenAISettings.from_env()
            self.assertFalse(settings.is_configured)
            self.assertEqual(
                settings.missing_variables(),
                ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT_NAME"],
            )
            with self.assertRaises(ValueError):
                settings.validate()

    def test_prompt_covers_all_six_stride_categories(self) -> None:
        for category in (
            "Spoofing",
            "Tampering",
            "Repudiation",
            "Information Disclosure",
            "Denial of Service",
            "Elevation of Privilege",
        ):
            self.assertIn(category, STRIDE_SYSTEM_PROMPT)

        user_prompt = build_stride_user_prompt("Sistema bancario sujeito a LGPD")
        self.assertIn("LGPD", user_prompt)

    def test_sample_stride_output_json_covers_all_categories(self) -> None:
        payload = json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))
        categories = [item["categoria"] for item in payload["analise_stride"]]
        self.assertEqual(
            categories,
            [
                "Spoofing",
                "Tampering",
                "Repudiation",
                "Information Disclosure",
                "Denial of Service",
                "Elevation of Privilege",
            ],
        )


@unittest.skipUnless(HAS_FASTAPI, "Requer fastapi, pydantic, httpx e python-multipart instalados")
class TestStrideFastAPIEndpoints(unittest.TestCase):
    """Testa validacoes de imagem, servico Azure OpenAI (mock) e endpoints FastAPI."""

    def test_image_validation_and_json_extraction(self) -> None:
        from src.stride_api.service import (
            MAX_IMAGE_SIZE_BYTES,
            detect_and_validate_image,
            extract_json_payload,
        )

        self.assertEqual(detect_and_validate_image("arch.png", "image/png", b"\x89PNG\r\n"), "image/png")
        self.assertEqual(detect_and_validate_image("arch.webp", "image/webp", b"RIFF"), "image/webp")
        self.assertEqual(detect_and_validate_image("arch.jpg", "image/jpeg", b"\xff\xd8"), "image/jpeg")

        with self.assertRaises(ValueError):
            detect_and_validate_image("arch.png", "image/png", b"")
        with self.assertRaises(ValueError):
            detect_and_validate_image("doc.txt", "text/plain", b"hello")
        with self.assertRaises(ValueError):
            detect_and_validate_image("big.png", "image/png", b"x" * (MAX_IMAGE_SIZE_BYTES + 1))

        fenced = '```json\n{"arquitetura_resumo": "ok"}\n```'
        self.assertEqual(extract_json_payload(fenced), {"arquitetura_resumo": "ok"})
        with self.assertRaises(ValueError):
            extract_json_payload("nao e json")

    def test_fastapi_health_and_analyze_stride_endpoints(self) -> None:
        from fastapi.testclient import TestClient

        from src.stride_api.app import create_app, get_stride_service
        from src.stride_api.service import StrideAnalyzerService

        sample_payload = json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))
        sample_payload["relatorio_markdown"] = ""  # força renderizacao automatica

        fake_completion = MagicMock()
        fake_completion.choices = [
            MagicMock(message=MagicMock(content=json.dumps(sample_payload, ensure_ascii=False)))
        ]
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = fake_completion

        fake_settings = AzureOpenAISettings(
            endpoint="https://mock.openai.azure.com/",
            api_key="mock-key",
            deployment_name="gpt-4o",
        )
        fake_service = StrideAnalyzerService(settings=fake_settings, client=fake_client)

        app = create_app()
        app.dependency_overrides[get_stride_service] = lambda: fake_service
        client = TestClient(app)

        # GET /health
        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        # POST /api/v1/analyze-stride com imagem PNG valida
        resp = client.post(
            "/api/v1/analyze-stride",
            files={"diagram": ("arquitetura.png", b"\x89PNG\r\n\x1a\nfake", "image/png")},
            data={"context": "App financeiro"},
        )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertEqual(len(body["analise_stride"]), 6)
        self.assertIn("# Relatório de Modelagem de Ameaças (STRIDE)", body["relatorio_markdown"])
        fake_client.chat.completions.create.assert_called_once()

        # POST com extensao invalida -> 400 Bad Request
        bad_resp = client.post(
            "/api/v1/analyze-stride",
            files={"diagram": ("notas.txt", b"texto simples", "text/plain")},
        )
        self.assertEqual(bad_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
