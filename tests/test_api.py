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
        from datetime import datetime, timezone

        from mimichost.models import RunPlan
        from mimichost.persona import PersonaFactory

        server_app = importlib.import_module("mimichost.server.app")

        with server_app._STATE_LOCK:
            saved_runs = server_app._RUNS.copy()
            saved_run_personas = server_app._RUN_PERSONAS.copy()
            saved_max = server_app.MAX_RUNS_IN_MEMORY
            try:
                server_app._RUNS.clear()
                server_app._RUN_PERSONAS.clear()
                server_app.MAX_RUNS_IN_MEMORY = 2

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


class TestApiSecurityAndValidation:
    def test_rejects_disallowed_host_and_cross_origin_requests(self, client: TestClient) -> None:
        bad_host = client.get("/api/settings", headers={"host": "evil.example"})
        assert bad_host.status_code == 403

        cross_origin = client.patch(
            "/api/settings",
            headers={"origin": "https://evil.example"},
            json={"values": {"general.default_seed": 1}},
        )
        assert cross_origin.status_code == 403

        null_origin = client.post(
            "/api/settings/reset",
            headers={"origin": "null"},
            json={"scope": "user"},
        )
        assert null_origin.status_code == 403

        cross_site = client.post(
            "/api/simulate",
            headers={"sec-fetch-site": "cross-site"},
            json={"hours": 0.5},
        )
        assert cross_site.status_code == 403

        same_origin = client.get("/api/health", headers={"origin": "http://testserver"})
        assert same_origin.status_code == 200

    def test_optional_api_token_protects_api_except_health(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MIMICHOST_API_TOKEN", "test-secret")
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/settings").status_code == 401
        assert client.patch(
            "/api/settings",
            headers={"Authorization": "Bearer wrong"},
            json={"values": {"general.default_seed": 2}},
        ).status_code == 401
        assert client.get(
            "/api/settings", headers={"Authorization": "Bearer test-secret"}
        ).status_code == 200
        assert client.get(
            "/api/settings", headers={"X-MimicHost-Token": "test-secret"}
        ).status_code == 200

    @pytest.mark.parametrize("bad_hours", [0, -1, 10.5])
    def test_demo_validates_hours_bounds(self, client: TestClient, bad_hours: float) -> None:
        res = client.get(f"/api/demo?hours={bad_hours}")
        assert res.status_code == 422

    @pytest.mark.parametrize("bad_day", ["not-a-date", ""])
    def test_simulate_rejects_invalid_day_with_400(self, client: TestClient, bad_day: str) -> None:
        res = client.post("/api/simulate", json={"day": bad_day, "hours": 0.5})
        assert res.status_code == 400

    def test_unhandled_error_sanitizes_exception_message(self) -> None:
        import asyncio
        import importlib

        server_app = importlib.import_module("mimichost.server.app")
        resp = asyncio.run(server_app.unhandled(None, RuntimeError("secret db path /foo")))
        assert resp.status_code == 500
        assert resp.body == b'{"error":"internal server error"}'
