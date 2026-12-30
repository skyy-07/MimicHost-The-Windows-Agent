"""Tests for layered user/project settings, safety exclusions, CLI, and API."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mimichost.cli import app
from mimichost.mining import load_mined_bundle
from mimichost.settings import (
    MimicHostSettings,
    SettingsError,
    SettingsSecurityError,
    discover_project_config,
    dump_toml,
    get_setting_value,
    load_settings,
    parse_setting_value,
    reset_settings,
    save_settings,
    set_setting_value,
    unset_setting_value,
    validate_settings_file,
)

FIXTURE_TRACE = Path(__file__).parent / "fixtures" / "invoice_session.json"


class TestSettingsModelAndPrecedence:
    def test_builtin_defaults_and_redact_text_safe_default(self, tmp_path: Path) -> None:
        resolved = load_settings(
            user_path=tmp_path / "missing_user.toml",
            project_path=tmp_path / "missing_proj.toml",
        )
        s = resolved.settings
        assert isinstance(s, MimicHostSettings)
        assert s.schema_version == 1
        assert s.general.default_seed == 20260101
        assert s.general.default_hours == 2.0
        assert s.general.include_distractions is True
        assert s.mining.redact_text is True
        assert s.office.pace is False
        assert s.server.host == "127.0.0.1"
        assert s.server.port == 8000
        assert s.agent.port == 8787
        assert resolved.user_exists is False
        assert resolved.project_exists is False
        assert resolved.sources["mining.redact_text"] == "default"

    def test_strict_precedence_override_gt_project_gt_user_gt_default(
        self, tmp_path: Path
    ) -> None:
        user_file = tmp_path / "user.toml"
        proj_file = tmp_path / ".mimichost.toml"
        save_settings(
            {
                "general": {"default_seed": 111, "default_hours": 3.0, "baseline_seed": 222},
                "mining": {"redact_text": False},
            },
            scope="user",
            path=user_file,
        )
        save_settings(
            {
                "general": {"default_hours": 5.0},
                "office": {"pace": True},
            },
            scope="project",
            path=proj_file,
        )

        resolved = load_settings(
            user_path=user_file,
            project_path=proj_file,
            overrides={"general.default_hours": 1.25},
        )
        assert resolved.settings.general.default_hours == 1.25
        assert resolved.sources["general.default_hours"] == "override"
        assert resolved.settings.office.pace is True
        assert resolved.sources["office.pace"] == "project"
        assert resolved.settings.general.default_seed == 111
        assert resolved.sources["general.default_seed"] == "user"
        assert resolved.settings.mining.redact_text is False
        assert resolved.sources["mining.redact_text"] == "user"
        assert resolved.settings.agent.port == 8787
        assert resolved.sources["agent.port"] == "default"

    def test_discover_project_config_stops_at_git_root(self, tmp_path: Path) -> None:
        # Parent config outside git repo must not leak inside repo.
        outer_cfg = tmp_path / ".mimichost.toml"
        outer_cfg.write_text("[general]\ndefault_seed = 999\n", encoding="utf-8")
        repo = tmp_path / "repo"
        (repo / ".git").mkdir(parents=True)
        nested = repo / "a" / "b"
        nested.mkdir(parents=True)

        assert discover_project_config(nested) is None

        # Config inside repo is found from nested subdirectory.
        inner_cfg = repo / ".mimichost.toml"
        inner_cfg.write_text("[general]\ndefault_seed = 42\n", encoding="utf-8")
        assert discover_project_config(nested) == inner_cfg.resolve()

    def test_toml_roundtrip_and_user_file_permissions(self, tmp_path: Path) -> None:
        user_file = tmp_path / "cfg" / "config.toml"
        full = MimicHostSettings()
        saved = save_settings(full, scope="user", path=user_file)
        assert saved == user_file
        if os.name == "posix":
            mode = stat.S_IMODE(user_file.stat().st_mode)
            assert mode == 0o600
        loaded = validate_settings_file(user_file)
        assert loaded == full
        # Deterministic serialisation.
        assert dump_toml(full.model_dump()) == dump_toml(loaded.model_dump())


class TestSettingsSecurityAndValidation:
    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"token": "secret"},
            {"agent": {"token": "secret"}},
            {"perception": {"api_key": "sk-123"}},
            {"perception": {"extra_headers": {"Authorization": "Bearer x"}}},
            {"agent": {"arm": True}},
            {"agent": {"live": True}},
            {"agent": {"allow_launch": True}},
            {"agent": {"allowed_executables": ["cmd.exe"]}},
            {"office": {"kill_switch": "/tmp/stop"}},
            {"calibration": {"consent_ref": "C-1"}},
            {"calibration": {"acknowledge_consent": True}},
            {"mining": {"require_authorised": False}},
            {"mining": {"auto_approve": True}},
            {"general": {"pre_approved": True}},
            {"perception": {"vision_url": "https://user:pass@example.com/v1"}},
            {"perception": {"vision_url": "https://example.com/v1?api_key=abc"}},
            {"perception": {"vision_url": "https://example.com/v1?token=xyz"}},
        ],
    )
    def test_forbidden_keys_and_sensitive_urls_rejected(
        self, tmp_path: Path, bad_payload: dict[str, object]
    ) -> None:
        with pytest.raises(SettingsSecurityError):
            save_settings(bad_payload, scope="user", path=tmp_path / "bad.toml")

    def test_forbidden_toml_file_rejected_on_load(self, tmp_path: Path) -> None:
        bad_file = tmp_path / ".mimichost.toml"
        bad_file.write_text('[agent]\ntoken = "nope"\n', encoding="utf-8")
        with pytest.raises(SettingsSecurityError):
            load_settings(project_path=bad_file, user_path=tmp_path / "none.toml")

    def test_unknown_key_and_bad_schema_version_rejected(self, tmp_path: Path) -> None:
        unknown = tmp_path / "unknown.toml"
        unknown.write_text("[general]\nunknown_option = 1\n", encoding="utf-8")
        with pytest.raises(SettingsError, match=r"unknown_option|extra"):
            validate_settings_file(unknown)

        bad_ver = tmp_path / "ver.toml"
        bad_ver.write_text("schema_version = 99\n", encoding="utf-8")
        with pytest.raises(SettingsError, match="schema_version"):
            validate_settings_file(bad_ver)

    def test_set_unset_reset_and_parse(self, tmp_path: Path) -> None:
        cfg = tmp_path / "config.toml"
        set_setting_value("mining.redact_text", parse_setting_value("mining.redact_text", "false"), path=cfg)
        set_setting_value("general.default_hours", parse_setting_value("general.default_hours", "1.5"), path=cfg)
        resolved = load_settings(user_path=cfg, project_path=tmp_path / "no_proj.toml")
        assert get_setting_value(resolved.settings, "mining.redact_text") is False
        assert get_setting_value(resolved.settings, "general.default_hours") == 1.5

        _, removed = unset_setting_value("mining.redact_text", path=cfg)
        assert removed is True
        resolved_after = load_settings(user_path=cfg, project_path=tmp_path / "no_proj.toml")
        assert resolved_after.settings.mining.redact_text is True

        _, deleted = reset_settings(path=cfg)
        assert deleted is True
        assert not cfg.exists()


class TestSettingsCli:
    def _isolate(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
        xdg = tmp_path / "xdg"
        proj = tmp_path / "proj"
        (proj / ".git").mkdir(parents=True)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
        monkeypatch.chdir(proj)
        return xdg / "mimichost" / "config.toml", proj / ".mimichost.toml"

    def test_settings_subcommands_roundtrip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user_path, proj_path = self._isolate(tmp_path, monkeypatch)
        runner = CliRunner()

        res_set_user = runner.invoke(app, ["settings", "set", "general.default_hours", "3.5"])
        assert res_set_user.exit_code == 0, res_set_user.output
        assert user_path.exists()

        res_set_proj = runner.invoke(
            app, ["settings", "set", "general.default_hours", "1.25", "--scope", "project"]
        )
        assert res_set_proj.exit_code == 0, res_set_proj.output
        assert proj_path.exists()

        res_get = runner.invoke(app, ["settings", "get", "general.default_hours"])
        assert res_get.exit_code == 0
        assert res_get.output.strip() == "1.25"

        res_show = runner.invoke(app, ["settings", "show", "--json", "--sources"])
        assert res_show.exit_code == 0
        data = json.loads(res_show.output)
        assert data["settings"]["general"]["default_hours"] == 1.25
        assert data["sources"]["general.default_hours"] == "project"

        res_path = runner.invoke(app, ["settings", "path"])
        assert res_path.exit_code == 0
        assert str(user_path) in "".join(res_path.output.splitlines())
        assert str(proj_path) in "".join(res_path.output.splitlines())

        res_val = runner.invoke(app, ["settings", "validate"])
        assert res_val.exit_code == 0

        res_forbid = runner.invoke(app, ["settings", "set", "agent.arm", "true"])
        assert res_forbid.exit_code == 2

        res_unset = runner.invoke(
            app, ["settings", "unset", "general.default_hours", "--scope", "project"]
        )
        assert res_unset.exit_code == 0
        assert runner.invoke(app, ["settings", "get", "general.default_hours"]).output.strip() == "3.5"

        res_reset = runner.invoke(app, ["settings", "reset", "--scope", "user", "--yes"])
        assert res_reset.exit_code == 0
        assert not user_path.exists()

    def test_existing_commands_honor_defaults_and_cli_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._isolate(tmp_path, monkeypatch)
        runner = CliRunner()

        # Default mining.redact_text is True.
        mined_redacted = tmp_path / "mined_default"
        res_m1 = runner.invoke(
            app, ["mine", "--trace", str(FIXTURE_TRACE), "--out-dir", str(mined_redacted)]
        )
        assert res_m1.exit_code == 0, res_m1.output
        b1 = load_mined_bundle(mined_redacted)
        typed_default = [
            a.params.get("text")
            for n in b1.workflows[0].template.nodes
            for a in n.actions
            if a.kind.value == "type_text"
        ]
        assert typed_default and all(t == "{input_text}" for t in typed_default)

        # Explicit --no-redact-text overrides the built-in True default.
        mined_raw = tmp_path / "mined_raw"
        res_m2 = runner.invoke(
            app,
            [
                "mine",
                "--trace",
                str(FIXTURE_TRACE),
                "--out-dir",
                str(mined_raw),
                "--no-redact-text",
            ],
        )
        assert res_m2.exit_code == 0, res_m2.output
        b2 = load_mined_bundle(mined_raw)
        typed_raw = [
            a.params.get("text")
            for n in b2.workflows[0].template.nodes
            for a in n.actions
            if a.kind.value == "type_text"
        ]
        assert typed_raw and any(t != "{input_text}" for t in typed_raw)

        # Project setting sets simulate out_dir & hours; explicit --hours overrides it.
        assert runner.invoke(
            app, ["settings", "set", "general.default_out_dir", "custom_runs", "--scope", "project"]
        ).exit_code == 0
        assert runner.invoke(
            app, ["settings", "set", "general.default_hours", "0.25", "--scope", "project"]
        ).exit_code == 0
        res_sim = runner.invoke(app, ["simulate"])
        assert res_sim.exit_code == 0, res_sim.output
        assert (Path.cwd() / "custom_runs" / "plan.json").exists()

        # Safety interlocks stay enforced regardless of settings.
        res_live = runner.invoke(app, ["simulate", "--live", "--speed", "1"])
        assert res_live.exit_code == 2


class TestSettingsApi:
    def test_api_settings_get_patch_reset_and_route_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("fastapi")
        pytest.importorskip("httpx")
        from fastapi.testclient import TestClient

        from mimichost.server.app import app as api_app

        xdg = tmp_path / "xdg"
        proj = tmp_path / "proj"
        (proj / ".git").mkdir(parents=True)
        monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
        monkeypatch.chdir(proj)

        client = TestClient(api_app)
        res_get = client.get("/api/settings")
        assert res_get.status_code == 200
        body = res_get.json()
        assert body["settings"]["mining"]["redact_text"] is True
        assert body["sources"]["general.default_seed"] == "default"

        # Patch user scope (default).
        res_patch = client.patch(
            "/api/settings",
            json={"values": {"general.default_seed": 4242, "general.default_hours": 0.25}},
        )
        assert res_patch.status_code == 200
        assert res_patch.json()["settings"]["general"]["default_seed"] == 4242
        assert res_patch.json()["sources"]["general.default_seed"] == "user"

        # Patch project scope overrides user scope.
        res_proj = client.patch(
            "/api/settings",
            json={"scope": "project", "values": {"general.default_seed": 5555}},
        )
        assert res_proj.status_code == 200
        assert res_proj.json()["settings"]["general"]["default_seed"] == 5555
        assert res_proj.json()["sources"]["general.default_seed"] == "project"

        # Forbidden keys are rejected with 400.
        res_bad = client.patch(
            "/api/settings",
            json={"values": {"agent.token": "secret", "agent.arm": True}},
        )
        assert res_bad.status_code == 400

        # /api/simulate honors settings defaults when fields are omitted.
        sim_default = client.post("/api/simulate", json={})
        assert sim_default.status_code == 200
        assert sim_default.json()["run"]["duration_h"] <= 0.4

        # Explicit request field overrides settings default.
        sim_override = client.post("/api/simulate", json={"hours": 0.5, "seed": 123})
        assert sim_override.status_code == 200
        assert sim_override.json()["run"]["duration_h"] >= 0.4

        # Reset project layer reveals user layer again.
        res_reset = client.post("/api/settings/reset", json={"scope": "project"})
        assert res_reset.status_code == 200
        assert res_reset.json()["settings"]["general"]["default_seed"] == 4242
        assert res_reset.json()["sources"]["general.default_seed"] == "user"
