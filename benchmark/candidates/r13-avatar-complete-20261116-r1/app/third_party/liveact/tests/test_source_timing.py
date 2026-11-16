import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from liveact_experiments.events import RunRecord, RunRegistry
from liveact_experiments.source_timing import trace


def test_trace_is_opt_in_and_carries_clock_anchor(monkeypatch, capsys):
    monkeypatch.delenv("LIVEACT_SOURCE_TIMING", raising=False)
    trace("audio_available", run_id="run", stage_index=4,
          first_index=40, last_index=43, fps=20)
    assert capsys.readouterr().out == ""

    monkeypatch.setenv("LIVEACT_SOURCE_TIMING", "1")
    trace("audio_available", run_id="run", stage_index=4,
          first_index=40, last_index=43, fps=20, wait_ms=12.5)
    line = capsys.readouterr().out.strip()
    event = json.loads(line.removeprefix("LIVEACT_SOURCE_TIMING "))
    assert {key: event[key] for key in (
        "stage", "run", "stage_index", "first_index", "last_index",
        "first_pts_ms", "last_pts_ms", "wait_ms",
    )} == {
        "stage": "audio_available", "run": "run", "stage_index": 4,
        "first_index": 40, "last_index": 43,
        "first_pts_ms": 2000, "last_pts_ms": 2150, "wait_ms": 12.5,
    }
    assert event["mono_ns"] > 0
    assert event["wall_ns"] > 0
    assert event["clock_error_ns"] >= 0


def test_jpeg_push_trace_follows_encoded_records(monkeypatch, capsys, tmp_path):
    pytest.importorskip("flask")
    from liveact_experiments.web_api import ExperimentApi
    monkeypatch.setenv("LIVEACT_SOURCE_TIMING", "1")
    api = object.__new__(ExperimentApi)
    api.runs = RunRegistry()
    record = RunRecord("run", tmp_path / "run", "V", (2, 2))
    api.runs.add(record)
    api._frame_encoder = ThreadPoolExecutor(max_workers=1)
    try:
        rgb = np.zeros((2, 2, 2, 3), dtype=np.uint8)
        api.publish_frames("run", rgb, first_frame_index=12, fps=20,
                           stage_index=3)
    finally:
        api._frame_encoder.shutdown(wait=True)
    events = [json.loads(line.removeprefix("LIVEACT_SOURCE_TIMING "))
              for line in capsys.readouterr().out.splitlines()]
    assert len(events) == 1
    assert events[0]["stage"] == "jpeg_push_complete"
    assert (events[0]["first_index"], events[0]["last_index"]) == (12, 13)
    assert events[0]["frame_count"] == 2
    assert record.frames.count == 2
