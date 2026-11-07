"""API surface smoke tests."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from mimichost.server.app import app


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(app)


class TestApi:
    def test_health(self, client: TestClient) -> None:
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["ok"] is True

    def test_personas(self, client: TestClient) -> None:
        payload = client.get("/api/personas").json()
        assert len(payload["personas"]) >= 2
        assert "display_name" in payload["personas"][0]

    def test_simulate_and_score(self, client: TestClient) -> None:
        sim = client.post("/api/simulate", json={"hours": 0.5, "seed": 1})
        assert sim.status_code == 200
        body = sim.json()
        assert body["run"]["inputs"] > 0

        score = client.post("/api/score", json={"run_id": body["run"]["run_id"], "baseline_hours": 0.5})
        assert score.status_code == 200
        assert 0 <= score.json()["report"]["turing_score"] <= 100

    def test_unknown_run(self, client: TestClient) -> None:
        response = client.post("/api/score", json={"run_id": "does-not-exist"})
        assert response.status_code == 404

    def test_dashboard_served(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        assert "MimicHost" in response.text
