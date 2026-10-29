import json
from pathlib import Path

from engine.tests.hindi_native_sync_stats import analyze


def poll(audio, video):
    return {"streams": [
        {"kind": "audio", "estimatedPlayoutTimestamp": audio},
        {"kind": "video", "estimatedPlayoutTimestamp": video},
    ]}


def test_direction_percentile_extreme_and_coverage():
    result = analyze([poll(110, 100), poll(95, 100), poll(80, 100),
                      poll(None, 100)])
    assert result["status"] == "not_verified"
    assert result["paired_polls"] == 3
    assert result["coverage"] == 0.75
    assert result["signed_offset_ms"] == {"p50": -5, "min": -20, "max": 10}
    assert result["audio_lead_ms"] == {"p95": 9, "max": 10}
    assert result["video_lead_ms"] == {"p95": 18.5, "max": 20}


def test_missing_ambiguous_and_nonfinite_polls_are_not_paired():
    duplicate = poll(100, 100)
    duplicate["streams"].append({"kind": "video", "estimatedPlayoutTimestamp": 100})
    result = analyze([poll(None, None), poll(float("nan"), 100), duplicate,
                      {"streams": []}])
    assert result["coverage"] == 0
    assert result["paired_polls"] == 0
    assert result["audio_lead_ms"]["p95"] is None
    assert result["video_lead_ms"]["max"] is None


def test_real_native_smoke_sample():
    path = Path("/data/cache/hindi-benchmark/gpu1-20261014/browser-next-smoke/evidence/humyn-hi1-007.session.json")
    if not path.exists():
        return
    samples = json.loads(path.read_text())["browser"]["syncStats"]
    result = analyze(samples)
    assert result["polls"] == 97
    assert result["paired_polls"] == 61
    assert result["signed_offset_ms"]["min"] == -52
    assert result["signed_offset_ms"]["max"] == -27
    assert result["status"] == "not_verified"
