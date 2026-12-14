"""API and web route integration tests for HealthTrack AI."""

from __future__ import annotations

import unittest
from pathlib import Path

import httpx

from app.main import EMPTY_SYMPTOMS_MESSAGE, create_app
from ml.predictor import UNABLE_TO_PREDICT_MESSAGE


class TestHealthTrackAPI(unittest.IsolatedAsyncioTestCase):
    """End-to-end async HTTP tests using httpx.ASGITransport."""

    async def asyncSetUp(self) -> None:
        self.app = create_app()
        self._lifespan = self.app.router.lifespan_context(self.app)
        await self._lifespan.__aenter__()
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app),
            base_url="http://testserver",
        )

    async def asyncTearDown(self) -> None:
        await self.client.aclose()
        await self._lifespan.__aexit__(None, None, None)

    async def test_pages_render_with_security_headers(self) -> None:
        home = await self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("HealthTrack AI", home.text)
        self.assertIn('id="symptom-form"', home.text)
        self.assertEqual(home.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(home.headers.get("X-Frame-Options"), "DENY")

        results = await self.client.get("/results")
        self.assertEqual(results.status_code, 200)
        self.assertIn('id="save-result-btn"', results.text)

    async def test_health_and_symptoms_catalog(self) -> None:
        health = await self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        data = health.json()
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["model_loaded"])

        catalog = await self.client.get("/api/symptoms")
        self.assertEqual(catalog.status_code, 200)
        items = catalog.json()
        self.assertGreaterEqual(len(items), 40)
        self.assertIn({"key": "fever", "label": "Fever"}, items)

    async def test_empty_symptoms_returns_exact_validation_message(self) -> None:
        response = await self.client.post(
            "/api/predict",
            json={"symptoms_text": "   ", "selected_symptoms": []},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], EMPTY_SYMPTOMS_MESSAGE)

    async def test_valid_symptoms_returns_at_least_three_predictions(self) -> None:
        response = await self.client.post(
            "/api/predict",
            json={
                "symptoms_text": "burning urination, frequent urination",
                "selected_symptoms": ["abdominal_pain"],
                "duration": "1-3 days",
                "severity": "Moderate",
            },
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertGreaterEqual(len(payload["predictions"]), 3)
        self.assertEqual(
            payload["predictions"][0]["condition"],
            "Urinary Tract Infection (UTI)",
        )
        self.assertIn("disclaimer", payload)

    async def test_unrecognized_symptoms_returns_fallback_error_message(self) -> None:
        response = await self.client.post(
            "/api/predict",
            json={"symptoms_text": "qwertyuiop, asdfghjkl"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["detail"], UNABLE_TO_PREDICT_MESSAGE)

    async def test_unavailable_model_returns_503_with_exact_error_message(self) -> None:
        degraded_app = create_app(model_path=Path("missing/model_pipeline.joblib"))
        async with degraded_app.router.lifespan_context(degraded_app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=degraded_app),
                base_url="http://testserver",
            ) as degraded_client:
                health = await degraded_client.get("/api/health")
                self.assertEqual(health.status_code, 200)
                self.assertFalse(health.json()["model_loaded"])

                response = await degraded_client.post(
                    "/api/predict",
                    json={"symptoms_text": "fever, cough"},
                )
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.json()["detail"], UNABLE_TO_PREDICT_MESSAGE)

    async def test_oversized_input_is_rejected(self) -> None:
        response = await self.client.post(
            "/api/predict",
            json={"symptoms_text": "fever, " * 300},
        )
        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()
