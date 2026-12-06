import json

from engine.tests.hindi_native_asr_score import score


def test_scores_only_recorded_legacy_browser_cases(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": 1, "corpus_id": "test-hi", "cases": [
            {"id": "legacy-1", "text": "नमस्ते", "lattice": [["नमस्ते"]]},
            {"id": "legacy-2", "text": "हैलो"},
        ],
    }))
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "legacy-1.json").write_text(json.dumps({
        "case_id": "legacy-1", "status": "recorded", "browser_connected": True,
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone"},
        "turn": {"events": [{"type": "asr_final", "text": "नमस्ते"},
                            {"type": "bot_done"}]},
    }))
    (evidence / "legacy-2.json").write_text(json.dumps({
        "case_id": "legacy-2", "status": "failed", "browser_connected": True,
        "mode": {"language": "hi", "transport": "native", "session": "platform",
                 "receiver": "browser", "input": "natural_microphone"},
        "turns": [{"events": [{"type": "asr_final", "text": "हैलो"}]}],
    }))
    (evidence / "snorbyte-hi-001-turn-001.json").write_text("{}")
    report = score(manifest, evidence)
    assert report["coverage"]["expected_cases"] == 2
    assert report["coverage"]["nonempty_asr_cases"] == 1
    assert report["coverage"]["single_asr_final_cases"] == 1
    assert report["coverage"]["completed_turn_cases"] == 1
    assert report["coverage"]["single_completed_turn_cases"] == 1
    assert report["scores"]["cer_mean"] == 0
    assert report["scores"]["oiwer_mean"] == 0
    assert report["results"][1]["status"] == "invalid_evidence"
