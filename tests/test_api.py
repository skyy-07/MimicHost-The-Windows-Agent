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

    def test_score_custom_seed_after_persona_cache_clear(self, client: TestClient) -> None:
        import importlib

        server_app = importlib.import_module("mimichost.server.app")

        custom_seed = 987654321
        personas = client.get(f"/api/personas?seed={custom_seed}&count=3").json()["personas"]
        persona_id = personas[1]["persona_id"]
        sim = client.post(
            "/api/simulate",
            json={"persona_id": persona_id, "seed": custom_seed, "hours": 0.5},
        )
        assert sim.status_code == 200
        run_id = sim.json()["run"]["run_id"]

        # Simulate _PERSONAS eviction while the run remains cached.
        with server_app._STATE_LOCK:
            server_app._PERSONAS.clear()

        score = client.post("/api/score", json={"run_id": run_id, "baseline_hours": 0.5})
        assert score.status_code == 200
        assert 0 <= score.json()["report"]["turing_score"] <= 100

    def test_store_run_enforces_lru_cap(self) -> None:
        import importlib
<<<<<<< HEAD
        from datetime import datetime, timezone

        from mimichost.models import RunPlan
        from mimichost.persona import PersonaFactory
=======
>>>>>>> b202980d3b03d26afea2c83c7396a4798aba7066

        server_app = importlib.import_module("mimichost.server.app")

        with server_app._STATE_LOCK:
            saved_runs = server_app._RUNS.copy()
            saved_run_personas = server_app._RUN_PERSONAS.copy()
            saved_max = server_app.MAX_RUNS_IN_MEMORY
            try:
                server_app._RUNS.clear()
                server_app._RUN_PERSONAS.clear()
                server_app.MAX_RUNS_IN_MEMORY = 2
<<<<<<< HEAD
=======
                from datetime import datetime, timezone

                from mimichost.models import RunPlan
                from mimichost.persona import PersonaFactory
>>>>>>> b202980d3b03d26afea2c83c7396a4798aba7066

                persona = PersonaFactory(seed=11).create(persona_id="P-LRU", display_name="LRU")
                now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
                for idx in range(4):
                    plan = RunPlan(
                        run_id=f"lru-{idx}",
                        persona_id=persona.persona_id,
                        started_at=now,
                        finished_at=now,
                        inputs=(),
                        events=(),
                        seed=idx,
                    )
                    server_app._store_run(plan, persona)
                assert list(server_app._RUNS.keys()) == ["lru-2", "lru-3"]
                assert list(server_app._RUN_PERSONAS.keys()) == ["lru-2", "lru-3"]
            finally:
                server_app.MAX_RUNS_IN_MEMORY = saved_max
                server_app._RUNS.clear()
                server_app._RUNS.update(saved_runs)
                server_app._RUN_PERSONAS.clear()
                server_app._RUN_PERSONAS.update(saved_run_personas)
