"""Tests for the disposable AVF1-to-browser trace marker."""

import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from engine.av_trace import read_stamp, run_code, stamp
from engine.media import AvatarVideoTrack
from engine.tests.av_trace_report import analyze


def test_stamp_survives_resize_and_lossy_encoding():
    source = np.full((416, 256, 3), 125, dtype=np.uint8)
    marked = stamp(source, "run-one", 1234567)
    encoded = io.BytesIO()
    Image.fromarray(marked).resize((480, 854)).save(
        encoded, format="JPEG", quality=65
    )
    decoded = np.asarray(Image.open(io.BytesIO(encoded.getvalue())).convert("RGB"))
    assert read_stamp(decoded, source_size=(256, 416)) == (
        run_code("run-one"), 1234567
    )
    assert np.array_equal(source[32:], marked[32:])


@pytest.mark.asyncio
async def test_source_identity_survives_track_emission(monkeypatch, caplog):
    monkeypatch.setenv("DH_AV_TRACE", "1")
    caplog.set_level("INFO", logger="engine.av_trace")
    poster = Path(__file__).resolve().parents[1] / "assets" / "avatar.jpeg"
    video = AvatarVideoTrack(poster)
    video.set_run_id("run-two")
    payload = io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(payload, format="JPEG")
    video.put_jpeg(payload.getvalue(), 350, 7)
    frame = await video.recv()
    assert read_stamp(frame.to_ndarray(format="rgb24")) == (run_code("run-two"), 7)
    assert video.trace_identity_for_pts(frame.pts) == ("run-two", 7)
    events = [json.loads(record.message.removeprefix("avtrace "))
              for record in caplog.records if record.message.startswith("avtrace ")]
    events = [event for event in events if event["stage"] in {"source", "selected", "emitted"}]
    assert [(event["stage"], event["run"], event["index"])
            for event in events] == [
                ("source", "run-two", 7),
                ("selected", "run-two", 7),
                ("emitted", "run-two", 7),
            ]
    assert events[-1]["rtp_pts"] == frame.pts


def test_trace_report_requires_unique_source_frames_through_browser():
    events = [
        {"stage": "source", "run": "run-one", "index": 3},
        {"stage": "emitted", "run": "run-one", "index": 3, "rtp_pts": 4500},
        {"stage": "agora_send", "run": "run-one", "index": 3,
         "rtp_pts": 4500, "send_code": 0},
    ]
    frame = {"atMs": 100, "marker": {"runCode": run_code("run-one"), "index": 3}}
    assert analyze(events, [frame])["missing_agora_send"] == 0
    assert analyze(events, [frame, frame])["duplicate_displayed"] == 1
    events[-1]["run"] = "another-run"
    assert analyze(events, [frame])["missing_agora_send"] == 1
