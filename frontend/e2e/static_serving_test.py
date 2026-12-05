"""Focused checks for additive FastAPI SPA packaging; no answer model is loaded."""
from pathlib import Path
from unittest.mock import patch
import unittest

from fastapi.testclient import TestClient

import api


class StaticServingTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(api.app)

    def test_root_and_deep_links_serve_the_built_app(self):
        for path in ("/", "/results/senior-citizens"):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn("text/html", response.headers["content-type"])
                self.assertIn('<div id="root"></div>', response.text)

    def test_existing_static_asset_is_served(self):
        assets = list((api.FRONTEND_DIST / "assets").glob("*.js"))
        self.assertTrue(assets, "Build the frontend before running static-serving checks")
        response = self.client.get(f"/assets/{assets[0].name}")
        self.assertEqual(response.status_code, 200)
        self.assertIn("javascript", response.headers["content-type"])

    def test_api_routes_are_not_replaced_by_spa_fallback(self):
        missing = self.client.get("/api/not-a-route")
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(missing.headers["content-type"], "application/json")

        with patch("api.get_app_service") as get_service:
            invalid = self.client.post("/api/answers", json={})
        self.assertEqual(invalid.status_code, 422)
        self.assertEqual(invalid.json()["error"]["code"], "invalid_request")
        get_service.assert_not_called()

    def test_missing_build_has_a_safe_useful_message(self):
        missing = Path(api.FRONTEND_DIST).with_name("definitely-no-frontend-build")
        with patch.object(api, "FRONTEND_DIST", missing):
            response = self.client.get("/")
        self.assertEqual(response.status_code, 503)
        self.assertIn("text/html", response.headers["content-type"])
        self.assertIn("<h1>The React frontend is not built</h1>", response.text)
        self.assertFalse(response.text.startswith('"'))
        self.assertIn("npm run build", response.text)
        self.assertIn("start_frontend.py", response.text)
        self.assertNotIn(str(missing.parent), response.text)


if __name__ == "__main__":
    unittest.main()
