"""L0/L1 metrics must separate a plausible recording from the failure modes."""
from __future__ import annotations

import json

from engine.tests.motion_eval import synthetic
from engine.tests.motion_eval.kpi import (
    KPI,
    compare_samples,
    evaluate_kpis,
    summarize,
)
from engine.tests.motion_eval.metrics import evaluate, motion_series
from engine.tests.motion_eval.package import load_package
from engine.tests.motion_eval.report import render_markdown


def _metrics(tmp_path, spec) -> dict:
    root = synthetic.build_package(tmp_path / spec.arm, spec)
    return evaluate(load_package(root))


def test_frame_series_tracks_the_scripted_motion(tmp_path):
    package = load_package(synthetic.build_package(tmp_path / "good", synthetic.good_spec()))
    series = motion_series(package)
    assert len(series) == len(package.frames) - 1
    inside_reply = sorted(value for at, value in series if 5.2 <= at < 7.6)
    during_pause = sorted(value for at, value in series if 8.8 <= at < 9.4)
    assert inside_reply and during_pause
    assert inside_reply[len(inside_reply) // 2] > 5.0
    assert during_pause[len(during_pause) // 2] < 8.0


def test_good_recording_clears_every_metrics_kpi(tmp_path):
    metrics = _metrics(tmp_path, synthetic.good_spec())
    results = evaluate_kpis(metrics)
    measured = {
        name: item for name, item in results.items() if item["source"] == "metrics"
    }
    assert measured, "expected metrics-source KPIs"
    failures = {name: item for name, item in measured.items() if item["ok"] is not True}
    assert failures == {}
    assert metrics["duplicates"] == {
        "frames": metrics["frames"],
        "repeated_index": 0,
        "repeated_content": 0,
    }
    assert metrics["speak_tail_ratio"] is not None and metrics["speak_tail_ratio"] >= 1.5


def test_broken_recording_fails_the_matching_kpis(tmp_path):
    metrics = _metrics(tmp_path, synthetic.broken_spec())
    results = evaluate_kpis(metrics)
    failed = {name for name, item in results.items() if item["ok"] is False}
    assert "cues.listen.in_user_ratio" in failed
    assert "cues.listen.in_reply_ratio" in failed
    assert "motion.all.frozen_ratio" in failed
    assert "duplicates.repeated_content" in failed
    assert "pose.speak_pose_ratio" in failed
    assert "gestures.gestures_per_turn" in failed
    # A frozen stretch is content duplication, not a repeated index.
    assert metrics["duplicates"]["repeated_index"] == 0
    assert metrics["duplicates"]["repeated_content"] > 0


def test_pause_response_measures_the_gap_after_each_pause(tmp_path):
    metrics = _metrics(tmp_path, synthetic.good_spec())
    pause = metrics["pause_response"]
    assert pause["pauses"] == 2
    assert pause["hits"] == 2
    assert pause["hit_ratio"] == 1.0

    late = synthetic.good_spec(
        arm="late",
        cues=[
            {"t": 6.0, "hold": 0.8, "source": "listen", "prompt": "one small nod"},
            {"t": 13.4, "hold": 0.8, "source": "listen", "prompt": "one slow breath"},
        ],
    )
    late_metrics = _metrics(tmp_path, late)
    assert late_metrics["pause_response"]["hits"] == 0


def test_judge_and_compare_kpis_stay_unmeasured(tmp_path):
    metrics = _metrics(tmp_path, synthetic.good_spec())
    results = evaluate_kpis(metrics)
    assert results["samples.stage_elapsed_rel"]["ok"] is None
    summary = summarize(results)
    assert summary["complete"] is False
    assert "samples.stage_elapsed_rel" in summary["unmeasured"]
    # The visual judge is advisory: it is not part of the acceptance set any
    # more, because the model flips on row position and repeats (2026-10-10).
    assert not any(name.startswith("judge.") for name in results)


def test_head_path_separates_a_slide_from_a_sway(tmp_path):
    """Talking motion has to come back: a one-way slide must fail the KPI.

    Measured on gpu2 2026-10-10: the speaking pose drifted 46-57 px with a
    time correlation of 0.47/0.61, i.e. the head slid to one side instead of
    swaying.
    """
    sway = _metrics(tmp_path, synthetic.good_spec(arm="sway"))
    slide = _metrics(tmp_path, synthetic.good_spec(arm="slide", drift_mode="linear"))

    assert sway["head"]["speaking"]["drift_monotonicity"] <= 0.35
    assert sway["head"]["speaking"]["reversals_per_sec"] >= 1.0
    # Comfortably above the 0.35 gate even after per-window averaging.
    assert slide["head"]["speaking"]["drift_monotonicity"] >= 0.6

    results = evaluate_kpis(slide)
    assert results["head.speaking.drift_monotonicity"]["ok"] is False
    assert evaluate_kpis(sway)["head.speaking.drift_monotonicity"]["ok"] is True


def test_collapsed_recording_is_not_judged(tmp_path):
    """A package whose script fired in a burst must fail the validity KPI.

    gpu2 2026-10-10: a slow warm-up collapsed the first scripted steps, two
    replies landed 0.35 s apart, and every other KPI still passed on the
    resulting recording.
    """
    spec = synthetic.good_spec(
        arm="collapsed", extra_meta={"valid": False, "script_drift_ms": 4200.0}
    )
    metrics = _metrics(tmp_path, spec)
    assert metrics["valid"] is False
    results = evaluate_kpis(metrics)
    assert results["valid"]["ok"] is False
    assert "valid" in summarize(results)["failed"]

    ok = evaluate_kpis(_metrics(tmp_path, synthetic.good_spec(arm="ok")))
    assert ok["valid"]["ok"] is True


def test_compare_samples_reports_relative_change():
    base = {"stage_elapsed": 0.80, "early_step0": 0.25}
    candidate = {"stage_elapsed": 0.84, "early_step0": 0.25}
    relative = compare_samples(candidate, base)
    assert relative["stage_elapsed_rel"] == 0.05
    assert relative["early_step0_rel"] == 0.0
    results = evaluate_kpis(
        {"arm": "candidate", "samples": candidate},
        baseline_metrics={"samples": base},
    )
    assert results["samples.stage_elapsed_rel"]["ok"] is True
    slower = evaluate_kpis(
        {"arm": "candidate", "samples": {"stage_elapsed": 0.9}},
        baseline_metrics={"samples": base},
    )
    assert slower["samples.stage_elapsed_rel"]["ok"] is False


def test_report_renders_a_baseline_comparison(tmp_path):
    baseline = _metrics(tmp_path, synthetic.good_spec(arm="baseline"))
    candidate = _metrics(tmp_path, synthetic.broken_spec(arm="candidate"))
    text = render_markdown(
        candidate, baseline_metrics=baseline, judge={"pairwise_win_rate": 0.42}
    )
    assert "KPI" in text
    assert "与基线对比" in text
    assert "本地裁判" in text
    assert "未达标" in text
