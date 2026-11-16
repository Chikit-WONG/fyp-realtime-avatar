import argparse
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from engine.tests import hindi_multiturn_probe as probe


def manifest_for_scenarios():
    cases = []
    for scenario in probe.SCENARIOS:
        for case_id in scenario["cases"]:
            cases.append({
                "id": case_id,
                "text": case_id,
                "text_zh": f"zh:{case_id}",
                **scenario["speaker"],
            })
    return {"schema_version": 1, "corpus_id": "test", "cases": cases}


def test_scenarios_never_mix_speakers():
    resolved = probe.resolve_scenarios(manifest_for_scenarios())

    assert [len(item["turns"]) for item in resolved] == [7, 4, 5, 3]
    for scenario in resolved:
        for case in scenario["turns"]:
            assert all(str(case.get(key)) == str(value) for key, value in scenario["speaker"].items())


def test_scenario_rejects_mismatched_speaker():
    manifest = manifest_for_scenarios()
    manifest["cases"][0]["speaker_role"] = "Speaker A"

    with pytest.raises(ValueError, match="mixes speaker identity"):
        probe.resolve_scenarios(manifest)


def test_assessment_keeps_metrics_per_turn():
    scenario = probe.resolve_scenarios(manifest_for_scenarios(), {"monsoon-speaker-23497411"})[0]
    run = {
        "errors": [],
        "per_utterance": [{
            "asr_finals": [f"asr-{index}"],
            "reply_texts": [f"reply-{index}"],
            "client_audio_ms": 100 + index,
            "client_video_ms": 200 + index,
            "client_max_gap_ms": 20,
            "asr_before_end": False,
            "reply_before_end": False,
        } for index in range(3)],
    }

    result = probe.assess_scenario(scenario, run)

    assert result["passed"]
    assert [turn["reply_texts"] for turn in result["turns"]] == [
        ["reply-0"], ["reply-1"], ["reply-2"]
    ]


def test_busy_retries_the_whole_same_speaker_scenario(tmp_path, monkeypatch):
    scenario = probe.resolve_scenarios(manifest_for_scenarios(), {"monsoon-speaker-23497411"})[0]
    for case in scenario["turns"]:
        (tmp_path / f"{case['id']}.wav").touch()
    calls = 0

    async def fake_session(_options, audio):
        nonlocal calls
        calls += 1
        assert len(audio) == 3
        if calls == 1:
            raise RuntimeError("busy")
        return {"errors": [], "per_utterance": [
            {"asr_finals": ["a"], "reply_texts": ["b"]} for _ in audio
        ]}

    fake_latency_probe = SimpleNamespace(
        read_wav=lambda _path: np.zeros(1, dtype=np.int16),
        one_session=fake_session,
    )
    monkeypatch.setattr(probe, "_latency_probe", lambda: fake_latency_probe)
    monkeypatch.setattr(probe, "_is_busy", lambda error: str(error) == "busy")
    options = argparse.Namespace(
        url="ws://test", voice="voice", key="key", lead_ms=0, tail_ms=0,
        wait=0, audio_threshold=0.1, scripted=False, busy_retries=1,
        busy_retry_delay=0,
    )

    result = asyncio.run(probe.run_scenario(options, scenario, tmp_path))

    assert calls == 2
    assert result["retry_count"] == 1
    assert result["passed"]


def test_resume_skips_completed_scenario_and_writes_checkpoint(tmp_path, monkeypatch):
    manifest = manifest_for_scenarios()
    report_path = tmp_path / "report.json"
    report_path.write_text(json.dumps({"results": [{"id": "humyn-hi1-speaker-b", "passed": True}]}))
    called = []

    async def fake_run(_options, scenario, _corpus_dir):
        called.append(scenario["id"])
        return {"id": scenario["id"], "passed": True}

    monkeypatch.setattr(probe, "load_manifest", lambda _path: manifest)
    monkeypatch.setattr(probe, "run_scenario", fake_run)
    options = argparse.Namespace(
        manifest=tmp_path / "manifest.json", corpus_dir=tmp_path,
        scenario=[], resume=True, report=report_path, between=0,
    )

    result = asyncio.run(probe.run_suite(options))

    assert called == [item["id"] for item in probe.SCENARIOS[1:]]
    assert result["complete"] and result["passed"]
    assert json.loads(report_path.read_text())["complete"] is True
