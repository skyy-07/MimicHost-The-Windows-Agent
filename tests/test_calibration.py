"""Tests for persona calibration: consent, privacy, fitting, degradation, and held-out gain."""

from __future__ import annotations

import json
import logging
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from mimichost.cli import app
from mimichost.kinematics import KeyboardModel, PointerModel
from mimichost.models import (
    Channel,
    Chronotype,
    InputEvent,
    InputKind,
    Persona,
    Role,
    RunPlan,
    TelemetryEvent,
    TimelineEvent,
)
from mimichost.persona import (
    CALIBRATION_BOUNDS,
    FALLBACK_DEFAULTS,
    FORBIDDEN_CONTENT_KEYS,
    SCHEMA_VERSION,
    ConsentRequiredError,
    DigraphSample,
    ExtractedFeatures,
    FittsPoint,
    PersonaFactory,
    PersonaProfile,
    ProfileVersionError,
    TremorEstimate,
    extract_plan_features,
    fit_persona,
    fit_persona_from_features,
    fit_persona_from_paths,
    load_profile,
    save_profile,
    validate_no_raw_content_keys,
)
from mimichost.runner import SimulationRunner
from mimichost.telemetry import extract_run_features, save_plan, score_plans

WEDNESDAY = date(2026, 3, 4)
THURSDAY = date(2026, 3, 5)


def _target_human_persona() -> Persona:
    """Distinct synthetic 'observed human' persona far from default seeds."""
    return Persona(
        persona_id="HUMAN-FIXTURE",
        display_name="CANARY_PERSON_NAME_ZZ9",
        role=Role.ENGINEERING,
        chronotype=Chronotype.OWL,
        absence_probability=0.0,
        baseline_wpm=92.0,
        digraph_sigma=0.39,
        typo_rate=0.048,
        typo_detection_rate=0.58,
        fitts_a_ms=72.0,
        fitts_b_ms=88.0,
        tremor_amplitude=1.35,
        tremor_frequency_hz=11.1,
        overshoot_rate=0.36,
        click_dwell_ms=(38.0, 68.0),
        distraction_rate_per_hour=5.2,
        attention_span_minutes=12.0,
    )


def _discriminator_accuracy(
    ref_feats: dict[str, list[float]],
    cand_feats: dict[str, list[float]],
    *,
    feature_names: tuple[str, ...] = ("key_interval_ms", "pointer_speed_px_s", "click_dwell_ms"),
) -> float:
    """Turing-style 1-D/multi-feature balanced discriminator accuracy.

    Uses a held-out 50/50 split of the samples and evaluates a standardised
    nearest-centroid classifier (plus log-transform for right-skewed timings).
    Score 0.50 means indistinguishable; 1.00 means trivially separable.
    """
    accs: list[float] = []
    for name in feature_names:
        r = np.asarray(ref_feats.get(name, []), dtype=np.float64)
        c = np.asarray(cand_feats.get(name, []), dtype=np.float64)
        r = r[np.isfinite(r) & (r > 0)]
        c = c[np.isfinite(c) & (c > 0)]
        if r.size < 16 or c.size < 16:
            continue
        lr = np.log(r)
        lc = np.log(c)
        nr = lr.size // 2
        nc = lc.size // 2
        # Fit Gaussian log-likelihood discriminator on first half, evaluate on second.
        mu_r, sd_r = float(np.mean(lr[:nr])), max(1e-6, float(np.std(lr[:nr])))
        mu_c, sd_c = float(np.mean(lc[:nc])), max(1e-6, float(np.std(lc[:nc])))

        def logpdf(x: np.ndarray, mu: float, sd: float) -> np.ndarray:
            return -np.log(sd) - 0.5 * ((x - mu) / sd) ** 2

        test_r = lr[nr:]
        test_c = lc[nc:]
        acc_r = float(np.mean(logpdf(test_r, mu_r, sd_r) >= logpdf(test_r, mu_c, sd_c)))
        acc_c = float(np.mean(logpdf(test_c, mu_c, sd_c) > logpdf(test_c, mu_r, sd_r)))
        accs.append(0.5 * (acc_r + acc_c))
    return float(np.mean(accs)) if accs else 1.0


def _collect_keys(obj: object) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys.update(_collect_keys(v))
    elif isinstance(obj, list):
        for item in obj:
            keys.update(_collect_keys(item))
    return keys


class TestConsentGate:
    def test_requires_consent_ref(self) -> None:
        empty = RunPlan(
            run_id="r1",
            persona_id="p1",
            started_at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
        )
        with pytest.raises(ConsentRequiredError, match="consent_ref"):
            fit_persona(empty, consent_ref=None, acknowledge_consent=True)
        with pytest.raises(ConsentRequiredError, match="consent_ref"):
            fit_persona(empty, consent_ref="   ", acknowledge_consent=True)

    def test_requires_acknowledgement(self) -> None:
        empty = RunPlan(
            run_id="r1",
            persona_id="p1",
            started_at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
        )
        with pytest.raises(ConsentRequiredError, match="acknowledge_consent"):
            fit_persona(empty, consent_ref="CONSENT-1", acknowledge_consent=False)

    def test_path_loader_checks_consent_before_reading_file(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.json"
        with pytest.raises(ConsentRequiredError):
            fit_persona_from_paths(missing, consent_ref="", acknowledge_consent=False)

    def test_cli_blocks_without_consent(self, tmp_path: Path) -> None:
        plan = RunPlan(
            run_id="r-cli",
            persona_id="p-cli",
            started_at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
        )
        in_path = tmp_path / "plan.json"
        out_path = tmp_path / "persona.json"
        save_plan(plan, in_path)

        runner = CliRunner()
        res_no_ref = runner.invoke(
            app, ["fit-persona", "--input", str(in_path), "--out", str(out_path), "--acknowledge-consent"]
        )
        assert res_no_ref.exit_code == 2
        assert "RESPONSIBLE_USE.md" in res_no_ref.output
        assert not out_path.exists()

        res_no_ack = runner.invoke(
            app, ["fit-persona", "--input", str(in_path), "--out", str(out_path), "--consent-ref", "AUTH-42"]
        )
        assert res_no_ack.exit_code == 2
        assert "RESPONSIBLE_USE.md" in res_no_ack.output
        assert not out_path.exists()


class TestPersistenceAndVersioning:
    def test_roundtrip_and_provenance(self, tmp_path: Path) -> None:
        target = _target_human_persona()
        plan = SimulationRunner(target, seed=101).run(day=WEDNESDAY, duration_s=3600)
        profile = fit_persona(
            plan,
            consent_ref="TICKET-2026-99",
            acknowledge_consent=True,
            source_id="fixture-session-a",
        )
        out_path = tmp_path / "persona.json"
        save_profile(profile, out_path)
        loaded = load_profile(out_path)

        assert loaded.schema_version == SCHEMA_VERSION
        assert loaded.provenance.source_id == "fixture-session-a"
        assert loaded.provenance.consent.consent_ref == "TICKET-2026-99"
        assert loaded.provenance.consent.acknowledged_responsible_use is True
        assert loaded.provenance.consent.policy_ref == "docs/RESPONSIBLE_USE.md"
        assert loaded.provenance.sample_counts["key_interval_ms"] > 0
        assert loaded.kinematics == profile.kinematics
        assert loaded.temporal == profile.temporal
        assert loaded.diagnostics == profile.diagnostics

    @pytest.mark.parametrize("bad_version", ["2.0.0", "0.9.0", "v1.0", "latest", ""])
    def test_rejects_incompatible_schema_version(self, tmp_path: Path, bad_version: str) -> None:
        plan = RunPlan(
            run_id="r",
            persona_id="p",
            started_at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
        )
        profile = fit_persona(plan, consent_ref="C-1", acknowledge_consent=True)
        payload = json.loads(profile.model_dump_json())
        payload["schema_version"] = bad_version
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(payload), encoding="utf-8")

        with pytest.raises(ProfileVersionError):
            load_profile(path)

    def test_rejects_missing_and_non_string_version(self, tmp_path: Path) -> None:
        plan = RunPlan(
            run_id="r",
            persona_id="p",
            started_at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
        )
        profile = fit_persona(plan, consent_ref="C-1", acknowledge_consent=True)
        payload = json.loads(profile.model_dump_json())
        del payload["schema_version"]
        path = tmp_path / "missing.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ProfileVersionError, match="missing schema_version"):
            load_profile(path)

        payload["schema_version"] = 1
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ProfileVersionError, match="non-string"):
            load_profile(path)

    def test_rejects_extra_forbidden_fields(self, tmp_path: Path) -> None:
        plan = RunPlan(
            run_id="r",
            persona_id="p",
            started_at=datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 3, 4, 10, 0, tzinfo=timezone.utc),
        )
        profile = fit_persona(plan, consent_ref="C-1", acknowledge_consent=True)
        payload = json.loads(profile.model_dump_json())
        payload["raw_text"] = "should be rejected"
        path = tmp_path / "forbidden.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="forbidden"):
            load_profile(path)


class TestPrivacyGuarantees:
    def test_no_raw_content_or_canaries_in_serialized_profile(self, tmp_path: Path) -> None:
        canaries = [
            "SECRET_TYPED_PASSWORD_123",
            "WINDOW_TITLE_Q4_BOARD_DECK",
            "https://private.internal.example/payroll?token=xyz987",
            "secret_corp_user_alice",
            "WORKSTATION-ALICE-LAPTOP",
            "custom_secret_app_xyz.exe",
            "cmd_secret_arg_flag",
            "SENSITIVE_TYPO_DETAIL_PAIR",
        ]
        now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
        inputs = tuple(
            [
                InputEvent(t_ms=float(i * 140), kind=InputKind.KEY_DOWN, key="a", text=canaries[0])
                for i in range(40)
            ]
            + [
                InputEvent(t_ms=float(i * 140 + 70), kind=InputKind.KEY_UP, key="a", text=canaries[0])
                for i in range(40)
            ]
        )
        events = (
            TimelineEvent(t_ms=100.0, kind="typo", detail=canaries[7], payload={"detected": True, "corrected": True}),
            TimelineEvent(t_ms=200.0, kind="app_launch", detail=canaries[1], payload={"app": "browser"}),
            TimelineEvent(t_ms=5000.0, kind="task_start", detail=canaries[2], payload={"template": "secret_task_name_abc"}),
            TimelineEvent(t_ms=55000.0, kind="task_end", detail=canaries[2], payload={"template": "secret_task_name_abc"}),
        )
        plan = RunPlan(
            run_id="privacy-plan",
            persona_id=canaries[3],
            started_at=now,
            finished_at=now + timedelta(hours=2),
            inputs=inputs,
            events=events,
        )
        profile_from_plan = fit_persona(plan, consent_ref="PRIV-1", acknowledge_consent=True)
        plan_json_path = tmp_path / "plan_profile.json"
        save_profile(profile_from_plan, plan_json_path)
        plan_text = plan_json_path.read_text(encoding="utf-8")
        persona_text = profile_from_plan.to_persona().model_dump_json()

        for canary in (*canaries, "secret_task_name_abc"):
            assert canary not in plan_text
            assert canary not in persona_text
        assert not (_collect_keys(json.loads(plan_text)) & FORBIDDEN_CONTENT_KEYS)
        validate_no_raw_content_keys(json.loads(plan_text))

        # Now test EVTX/JSONL-style telemetry containing user, host, URL, cmdline, window title, unknown exe.
        tel_path = tmp_path / "alice_private_capture.jsonl"
        rows = []
        for i in range(20):
            rows.append(
                {
                    "EventID": 1 if i % 2 == 0 else 3,
                    "Channel": "Microsoft-Windows-Sysmon/Operational",
                    "UtcTime": (now + timedelta(minutes=i * 15)).isoformat(),
                    "Computer": canaries[4],
                    "User": canaries[3],
                    "Image": rf"C:\Users\{canaries[3]}\AppData\{canaries[5]}",
                    "CommandLine": f"app.exe --secret {canaries[6]}",
                    "DestinationHostname": canaries[2],
                    "WindowTitle": canaries[1],
                }
            )
        tel_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

        profile_from_tel = fit_persona_from_paths(tel_path, consent_ref="PRIV-2", acknowledge_consent=True)
        tel_out = tmp_path / "tel_profile.json"
        save_profile(profile_from_tel, tel_out)
        tel_text = tel_out.read_text(encoding="utf-8")

        assert profile_from_tel.provenance.source_id.startswith("sha256:")
        assert "alice_private_capture" not in tel_text
        for canary in canaries:
            assert canary not in tel_text
        assert not (_collect_keys(json.loads(tel_text)) & FORBIDDEN_CONTENT_KEYS)


class TestFallbackAndDegradation:
    def test_empty_streams_degrade_safely(self, caplog: pytest.LogCaptureFixture) -> None:
        now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
        empty_plan = RunPlan(run_id="empty", persona_id="p", started_at=now, finished_at=now)
        with caplog.at_level(logging.WARNING, logger="mimichost.persona.calibrate"):
            profile = fit_persona(empty_plan, consent_ref="FB-1", acknowledge_consent=True)

        assert profile.kinematics.baseline_wpm == FALLBACK_DEFAULTS["baseline_wpm"]
        assert profile.kinematics.digraph_sigma == FALLBACK_DEFAULTS["digraph_sigma"]
        assert profile.kinematics.fitts_a_ms == FALLBACK_DEFAULTS["fitts_a_ms"]
        assert profile.kinematics.fitts_b_ms == FALLBACK_DEFAULTS["fitts_b_ms"]
        assert profile.kinematics.tremor_amplitude == FALLBACK_DEFAULTS["tremor_amplitude"]
        assert profile.kinematics.tremor_frequency_hz == FALLBACK_DEFAULTS["tremor_frequency_hz"]
        assert profile.warnings
        assert caplog.records
        for name in ("keyboard_intercept_ms", "digraph_sigma", "fitts_a_ms", "fitts_b_ms", "tremor_amplitude"):
            diag = profile.diagnostics[name]
            assert diag.used_fallback is True
            assert diag.confidence == 0.0

        empty_tel_profile = fit_persona(
            [], consent_ref="FB-2", acknowledge_consent=True
        )
        assert empty_tel_profile.provenance.session_count == 0
        assert empty_tel_profile.diagnostics["fitts_a_ms"].used_fallback is True

    def test_nans_infs_outliers_and_degenerate_inputs_degrade_safely(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        feats = ExtractedFeatures(
            session_count=1,
            source_formats=["synthetic_dirty"],
            key_interval_ms=[float("nan"), float("inf"), -50.0, 1e9, 120.0],
            digraph_samples=[
                DigraphSample(extra_ms=float("nan"), pause_ms=0.0, interval_ms=100.0),
                DigraphSample(extra_ms=10.0, pause_ms=float("inf"), interval_ms=100.0),
                DigraphSample(extra_ms=10.0, pause_ms=0.0, interval_ms=float("nan")),
            ],
            click_dwell_ms=[float("nan"), float("-inf"), 1e7],
            fitts_points=[
                # Constant distance => zero variance in ID => degenerate slope.
                FittsPoint(distance_px=100.0, target_width_px=24.0, duration_ms=300.0 + i)
                for i in range(15)
            ]
            + [FittsPoint(distance_px=float("nan"), target_width_px=24.0, duration_ms=200.0)],
            tremor_estimates=[TremorEstimate(amplitude_px=0.9, frequency_hz=10.0, snr=0.4) for _ in range(5)],
            attention_span_minutes=[float("nan"), 1e8],
        )
        with caplog.at_level(logging.WARNING, logger="mimichost.persona.calibrate"):
            profile = fit_persona_from_features(feats, consent_ref="DIRTY-1", acknowledge_consent=True)

        assert profile.diagnostics["keyboard_intercept_ms"].used_fallback is True
        assert profile.diagnostics["click_dwell_ms"].used_fallback is True
        assert profile.diagnostics["fitts_a_ms"].fallback_reason == "degenerate_variance"
        assert profile.diagnostics["tremor_amplitude"].fallback_reason == "low_snr"
        assert profile.diagnostics["attention_span_minutes"].used_fallback is True
        assert caplog.records
        # Serialises cleanly with zero NaN/Inf.
        parsed = json.loads(profile.model_dump_json())
        assert isinstance(parsed, dict)

    def test_outliers_are_trimmed_and_bounds_are_enforced(self) -> None:
        # Extreme values should clamp cleanly into CALIBRATION_BOUNDS.
        feats = ExtractedFeatures(
            session_count=1,
            source_formats=["plan"],
            digraph_samples=[DigraphSample(extra_ms=0.0, pause_ms=0.0, interval_ms=22.0) for _ in range(60)]
            + [DigraphSample(extra_ms=0.0, pause_ms=0.0, interval_ms=2300.0) for _ in range(3)],
            click_dwell_ms=[55.0 + (i % 5) for i in range(30)] + [799.0, 795.0],
            fitts_points=[
                FittsPoint(distance_px=float(40 + i * 20), target_width_px=24.0, duration_ms=10.0 + 400.0 * math.log2(2.0 * (40 + i * 20) / 24.0 + 1.0))
                for i in range(25)
            ],
            tremor_estimates=[TremorEstimate(amplitude_px=25.0, frequency_hz=19.0, snr=5.0) for _ in range(8)],
        )
        profile = fit_persona_from_features(feats, consent_ref="BND-1", acknowledge_consent=True)
        assert CALIBRATION_BOUNDS["keyboard_intercept_ms"].low <= profile.kinematics.keyboard_intercept_ms <= CALIBRATION_BOUNDS["keyboard_intercept_ms"].high
        assert CALIBRATION_BOUNDS["fitts_b_ms"].low <= profile.kinematics.fitts_b_ms <= CALIBRATION_BOUNDS["fitts_b_ms"].high
        assert profile.kinematics.tremor_amplitude == CALIBRATION_BOUNDS["tremor_amplitude"].high
        assert profile.kinematics.tremor_frequency_hz == CALIBRATION_BOUNDS["tremor_frequency_hz"].high
        assert profile.diagnostics["tremor_amplitude"].clamped is True
        assert profile.diagnostics["click_dwell_ms"].dropped_count >= 2


class TestKinematicsAndRunnerIntegration:
    def test_keyboard_and_pointer_honor_fitted_parameters(self) -> None:
        import random

        p = Persona(
            persona_id="FIT-KIN",
            display_name="Calibrated",
            baseline_wpm=52.0,
            keyboard_intercept_ms=92.5,
            digraph_sigma=0.35,
            click_dwell_ms=(35.0, 50.0),
        )
        kb = KeyboardModel(p, random.Random(1))
        assert kb._mu0 == pytest.approx(92.5)

        ptr = PointerModel(p, random.Random(2))
        dwells = []
        for _ in range(40):
            ev = ptr.click((500.0, 500.0), t_ms=0.0)
            dwells.append(ev[1].t_ms - ev[0].t_ms)
        assert all(35.0 <= d <= 50.0 for d in dwells)

    def test_backspace_proxy_estimates_typo_rate(self) -> None:
        now = datetime(2026, 3, 4, 9, 0, tzinfo=timezone.utc)
        inputs: list[InputEvent] = []
        t = 0.0
        for i in range(100):
            inputs.append(InputEvent(t_ms=t, kind=InputKind.KEY_DOWN, key="e"))
            t += 120.0
            if i in (20, 50, 80):
                inputs.append(InputEvent(t_ms=t, kind=InputKind.KEY_DOWN, key="backspace"))
                t += 120.0
                inputs.append(InputEvent(t_ms=t, kind=InputKind.KEY_DOWN, key="backspace"))
                t += 120.0
        plan = RunPlan(
            run_id="bksp",
            persona_id="p",
            started_at=now,
            finished_at=now + timedelta(minutes=2),
            inputs=tuple(inputs),
        )
        feats = extract_plan_features(plan)
        assert feats.typo_source == "backspace_proxy"
        assert feats.backspace_runs == 3
        profile = fit_persona_from_features(feats, consent_ref="BK-1", acknowledge_consent=True)
        assert profile.kinematics.typo_rate == pytest.approx(0.03, abs=0.005)
        assert profile.diagnostics["typo_rate"].method == "backspace_proxy"

    def test_runner_and_cli_load_profile(self, tmp_path: Path) -> None:
        target = _target_human_persona()
        train = SimulationRunner(target, seed=77).run(day=WEDNESDAY, duration_s=3600)
        plan_path = tmp_path / "train.json"
        profile_path = tmp_path / "profile.json"
        sim_out = tmp_path / "sim.json"
        save_plan(train, plan_path)

        cli = CliRunner()
        fit_res = cli.invoke(
            app,
            [
                "fit-persona",
                "--input",
                str(plan_path),
                "--out",
                str(profile_path),
                "--consent-ref",
                "CLI-OK-1",
                "--acknowledge-consent",
            ],
        )
        assert fit_res.exit_code == 0, fit_res.output
        assert profile_path.exists()

        # SimulationRunner accepts both PersonaProfile object and file path.
        loaded = load_profile(profile_path)
        run_obj = SimulationRunner(loaded, seed=123).run(day=THURSDAY, duration_s=900)
        run_path = SimulationRunner(profile_path, seed=123).run(day=THURSDAY, duration_s=900)
        run_cls = SimulationRunner.from_profile(profile_path, seed=123).run(day=THURSDAY, duration_s=900)
        assert [e.t_ms for e in run_obj.inputs[:100]] == [e.t_ms for e in run_path.inputs[:100]]
        assert [e.t_ms for e in run_obj.inputs[:100]] == [e.t_ms for e in run_cls.inputs[:100]]

        # CLI simulate --profile works end-to-end.
        sim_res = cli.invoke(
            app,
            ["simulate", "--profile", str(profile_path), "--hours", "0.25", "--out", str(sim_out)],
        )
        assert sim_res.exit_code == 0, sim_res.output
        assert sim_out.exists()

        # Mutually exclusive flags rejected.
        bad_mix = cli.invoke(
            app,
            ["simulate", "--profile", str(profile_path), "--persona", "P-123"],
        )
        assert bad_mix.exit_code != 0

        # Incompatible schema version rejected with exit code 2.
        bad_prof = tmp_path / "bad_profile.json"
        payload = json.loads(profile_path.read_text(encoding="utf-8"))
        payload["schema_version"] = "9.0.0"
        bad_prof.write_text(json.dumps(payload), encoding="utf-8")
        bad_res = cli.invoke(app, ["simulate", "--profile", str(bad_prof)])
        assert bad_res.exit_code == 2

    def test_telemetry_extraction_and_observed_traffic(self) -> None:
        base = datetime(2026, 3, 4, 8, 0, tzinfo=timezone.utc)
        events = [
            TelemetryEvent(
                ts=base + timedelta(minutes=i * 20),
                channel=Channel.SYSMON,
                event_id=1 if i % 3 != 0 else 3,
                image=r"C:\Program Files\Google\Chrome\Application\chrome.exe"
                if i % 2 == 0
                else r"C:\Program Files\Microsoft Office\root\Office16\EXCEL.EXE",
            )
            for i in range(24)
        ]
        profile = fit_persona(events, consent_ref="TEL-1", acknowledge_consent=True)
        assert profile.traffic.process_interval_s is not None
        assert profile.traffic.process_interval_s.source_kind == "observed"
        assert profile.traffic.network_interval_s is not None
        assert profile.traffic.processes_per_hour is not None
        assert sum(profile.temporal.circadian_curve_24h) == pytest.approx(1.0, abs=0.01)

    def test_aware_telemetry_timestamps_bucketed_in_utc(self) -> None:
        ist = timezone(timedelta(hours=5, minutes=30))
        # 2026-03-04 14:30+05:30 == 2026-03-04 09:00 UTC.
        base_ist = datetime(2026, 3, 4, 14, 30, tzinfo=ist)
        events = [
            TelemetryEvent(
                ts=base_ist + timedelta(minutes=i * 10),
                channel=Channel.SYSMON,
                event_id=1,
                image=r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            )
            for i in range(4)
        ]
        profile = fit_persona(events, consent_ref="TZ-UTC-1", acknowledge_consent=True)
        assert profile.temporal.circadian_curve_24h[9] == pytest.approx(1.0, abs=1e-6)
        assert profile.temporal.circadian_curve_24h[14] == 0.0


class TestHeldOutEvaluation:
    def test_fitted_persona_beats_default_on_held_out_session(self) -> None:
        target = _target_human_persona()
        default_persona = PersonaFactory(seed=20260101).create().model_copy(
            update={"absence_probability": 0.0}
        )

        # Disjoint train and held-out sessions (different seeds & days).
        train_plan = SimulationRunner(target, seed=1001).run(day=WEDNESDAY, duration_s=5400)
        held_out_plan = SimulationRunner(target, seed=2002).run(day=THURSDAY, duration_s=5400)

        profile = fit_persona(
            train_plan,
            consent_ref="EVAL-CONSENT-001",
            acknowledge_consent=True,
            source_id="fixture-train-session",
        )
        assert isinstance(profile, PersonaProfile)
        fitted_persona = profile.to_persona().model_copy(update={"absence_probability": 0.0})

        fitted_run = SimulationRunner(fitted_persona, seed=3003).run(day=date(2026, 3, 6), duration_s=5400)
        default_run = SimulationRunner(default_persona, seed=3003).run(day=date(2026, 3, 6), duration_s=5400)

        fitted_report = score_plans(fitted_run, held_out_plan, baseline_source="held-out")
        default_report = score_plans(default_run, held_out_plan, baseline_source="held-out")

        fitted_by_feat = {c.feature: c for c in fitted_report.comparisons}
        default_by_feat = {c.feature: c for c in default_report.comparisons}

        common = [f for f in ("key_interval_ms", "pointer_speed_px_s", "click_dwell_ms") if f in fitted_by_feat and f in default_by_feat]
        assert len(common) == 3

        fitted_mean_ks = float(np.mean([fitted_by_feat[f].ks_statistic for f in common]))
        default_mean_ks = float(np.mean([default_by_feat[f].ks_statistic for f in common]))
        fitted_mean_w = float(np.mean([fitted_by_feat[f].wasserstein_scaled for f in common]))
        default_mean_w = float(np.mean([default_by_feat[f].wasserstein_scaled for f in common]))

        held_feats = extract_run_features(held_out_plan)
        fitted_disc = _discriminator_accuracy(held_feats, extract_run_features(fitted_run))
        default_disc = _discriminator_accuracy(held_feats, extract_run_features(default_run))

        print(
            f"\nHeld-out evaluation (common={common}):\n"
            f"  mean KS        : fitted={fitted_mean_ks:.4f} vs default={default_mean_ks:.4f}\n"
            f"  mean W_scaled  : fitted={fitted_mean_w:.4f} vs default={default_mean_w:.4f}\n"
            f"  Turing score   : fitted={fitted_report.turing_score:.2f} vs default={default_report.turing_score:.2f}\n"
            f"  Discriminator  : fitted={fitted_disc:.4f} vs default={default_disc:.4f} (0.50=ideal)\n"
            f"  key_interval_ms: KS {fitted_by_feat['key_interval_ms'].ks_statistic:.3f} vs {default_by_feat['key_interval_ms'].ks_statistic:.3f}, "
            f"W {fitted_by_feat['key_interval_ms'].wasserstein_scaled:.3f} vs {default_by_feat['key_interval_ms'].wasserstein_scaled:.3f}\n"
            f"  click_dwell_ms : KS {fitted_by_feat['click_dwell_ms'].ks_statistic:.3f} vs {default_by_feat['click_dwell_ms'].ks_statistic:.3f}, "
            f"W {fitted_by_feat['click_dwell_ms'].wasserstein_scaled:.3f} vs {default_by_feat['click_dwell_ms'].wasserstein_scaled:.3f}\n"
            f"  ptr_speed_px_s : KS {fitted_by_feat['pointer_speed_px_s'].ks_statistic:.3f} vs {default_by_feat['pointer_speed_px_s'].ks_statistic:.3f}, "
            f"W {fitted_by_feat['pointer_speed_px_s'].wasserstein_scaled:.3f} vs {default_by_feat['pointer_speed_px_s'].wasserstein_scaled:.3f}\n"
            f"  fitted params  : wpm={profile.kinematics.baseline_wpm} (true 92), "
            f"mu0={profile.kinematics.keyboard_intercept_ms}, sigma={profile.kinematics.digraph_sigma} (true 0.39), "
            f"dwell={profile.kinematics.click_dwell_ms} (true 38-68), "
            f"fitts=({profile.kinematics.fitts_a_ms}, {profile.kinematics.fitts_b_ms}) (true 72, 88), "
            f"tremor=({profile.kinematics.tremor_amplitude}, {profile.kinematics.tremor_frequency_hz} Hz) (true 1.35, 11.1)"
        )

        assert fitted_mean_ks < default_mean_ks
        assert fitted_mean_w < default_mean_w
        assert fitted_report.turing_score > default_report.turing_score
        assert fitted_disc < default_disc
        assert abs(fitted_disc - 0.5) < abs(default_disc - 0.5)
        assert fitted_by_feat["key_interval_ms"].ks_statistic < default_by_feat["key_interval_ms"].ks_statistic
        assert fitted_by_feat["click_dwell_ms"].ks_statistic < default_by_feat["click_dwell_ms"].ks_statistic
