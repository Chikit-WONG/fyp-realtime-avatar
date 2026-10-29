"""Validate pinned recordings without loading speech models during pytest."""
import hashlib
import json
from pathlib import Path
import wave

from engine.tests.duplexconv_pauses import speech_spans


def test_speech_spans_preserve_internal_silence_and_ignore_single_frame_noise():
    assert speech_spans([0.0, 0.9, 0.9, 0.0, 0.0, 0.8, 0.8, 0.0, 0.9]) == [
        (80, 240), (400, 560),
    ]
    assert speech_spans([0.5, 0.5]) == [(0, 160)]
    assert speech_spans([]) == []


def test_duplexconv_fixtures_match_pinned_checksums_and_metadata():
    root = Path(__file__).parent / "fixtures" / "duplexconv"
    manifest = json.loads((root / "manifest.json").read_text())
    assert len(manifest["files"]) == 10
    assert sum(row["split"] == "validation" for row in manifest["files"]) == 2
    for row in manifest["files"]:
        path = root / row["name"]
        assert path.stat().st_size == row["size"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
        annotation_path = path.with_suffix(".json")
        assert hashlib.sha256(annotation_path.read_bytes()).hexdigest() == row["annotation_sha256"]
        annotation = json.loads(annotation_path.read_text())
        with wave.open(str(path)) as source:
            assert source.getnchannels() == row["channels"] == annotation["nTrack"]
            assert source.getframerate() == row["sample_rate"] == annotation["fs"]
            assert source.getsampwidth() == 2
            assert source.getnframes() / source.getframerate() == row["duration_sec"]
