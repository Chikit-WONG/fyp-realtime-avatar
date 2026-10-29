"""Mock service coverage for the opt-in GPU validation client (no network/GPU)."""
import json
import wave
from pathlib import Path

import pytest

from liveact_experiments.flex_plan import resolve_chunk_plan
from scripts.validate_chunk_gpu import (
    FRAME_HEADER, SCHEDULES, file_sha256, validate_frames, validate_service, validate_trace,
)


def successful_events(schedule):
    plan = resolve_chunk_plan(schedule)
    events = [{"event": "queued", "sequence": 1}, {"event": "first_frame", "sequence": 2}]
    for index in range(100):
        stage = plan.stage(index)
        events.append({"event": "chunk", "sequence": len(events) + 1, "index": index,
                       "latent_count": stage.latent_count, "frames": stage.frame_count,
                       "generated_latents": stage.generated_latents.to_dict(),
                       "compress_before": stage.compress_before,
                       "denoise_steps": 1 if index == 0 and tuple(schedule) == SCHEDULES[0] else 2})
        if stage.output_frames.end >= 200:
            break
    events.append({"event": "completed", "sequence": len(events) + 1})
    return events


class FakeClient:
    base_url = "http://unused.test:5010"

    def __init__(self, audio, fail_run=None):
        self.audio_hash = file_sha256(audio)
        self.runs = []
        self.fail_run = fail_run

    def url(self, path):
        return self.base_url + path

    def upload(self, path, field, source):
        if field == "image":
            return {"status_url": "/api/avatars/avatar"}
        return {"audio": {"audio_id": self.audio_hash, "sha256": self.audio_hash}}

    def json(self, method, path, payload=None):
        if path == "/api/health":
            return {"engine_world_size": 1, "queued_or_live_runs": 0, "engine_resolution": [256, 416]}
        if path == "/api/avatars/avatar":
            return {"avatar": {"avatar_id": "avatar", "revision": 1, "status": "ready"}}
        if path == "/api/preparations":
            return {"status_url": "/api/preparations/prep"}
        if path == "/api/preparations/prep":
            return {"status": "ready", "static_only": True}
        if method == "POST" and path == "/api/runs":
            self.runs.append(dict(payload))
            return {"run_id": str(len(self.runs))}
        if "/events.json" in path:
            number = int(path.split("/")[3])
            events = successful_events(self.runs[number - 1]["chunk_schedule"])
            if number == self.fail_run:
                events[-1].update(event="failed", error="mock OOM")
            return {"run": {"run_id": str(number), "status": events[-1]["event"]}, "events": events}
        raise AssertionError((method, path))

    def download(self, path, destination):
        destination = Path(destination)
        number = int(path.split("/")[3])
        request = self.runs[number - 1]
        name = path.rsplit("/", 1)[-1]
        if name == "config.json":
            destination.write_text(json.dumps({**request, "audio_sha256": self.audio_hash}))
        elif name == "metrics.json":
            destination.write_text(json.dumps({"metadata": {"precompute": {"cache_hit": True}}}))
        elif name == "manifest.json":
            destination.write_text("{}")
        elif name == "frames":
            events = successful_events(request["chunk_schedule"])
            frames = sum(event.get("frames", 0) for event in events)
            data = b"".join(FRAME_HEADER.pack(b"AVF1", i, i * 50, 256, 416, 1) + b"j" for i in range(frames))
            destination.write_bytes(data + FRAME_HEADER.pack(b"AVF1", 0xFFFFFFFF, 0, 0, 0, 0))
        else:
            destination.write_bytes(b"mock-media")
        return destination


@pytest.fixture
def inputs(tmp_path):
    image, audio = tmp_path / "avatar.png", tmp_path / "audio.wav"
    image.write_bytes(b"mock-image")
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(24000)
        stream.writeframes(b"\0" * 24000 * 2 * 10)
    return image, audio


def test_client_runs_all_schedules_and_keeps_review_artifacts(tmp_path, inputs):
    image, audio = inputs
    client = FakeClient(audio)
    output = tmp_path / "validation"
    summary = validate_service(client, image, audio, output, seed=77, poll_interval=0)
    assert summary["status"] == "passed"
    assert [tuple(run["chunk_schedule"]) for run in client.runs] == list(SCHEDULES)
    assert {run["seed"] for run in client.runs} == {77}
    assert {run["audio_id"] for run in client.runs} == {file_sha256(audio)}
    for entry in summary["runs"]:
        assert entry["checks"]["compressions"] >= 3
        assert entry["checks"]["frame_transport"]["contiguous_indices"]
        directory = Path(entry["output_dir"])
        assert (directory / "video.mp4").read_bytes() == b"mock-media"
        assert (directory / "first-frame.jpg").exists()
        assert (directory / "checks.json").exists()
        assert not (directory / "frames.avf").exists()


def test_failed_run_preserves_trace_and_stops_before_next_schedule(tmp_path, inputs):
    image, audio = inputs
    client = FakeClient(audio, fail_run=2)
    output = tmp_path / "validation"
    with pytest.raises(ValueError, match="mock OOM"):
        validate_service(client, image, audio, output, poll_interval=0)
    assert len(client.runs) == 2
    summary = json.loads((output / "review-summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["runs"][0]["status"] == "passed"
    assert summary["runs"][1]["status"] == "failed"
    assert (output / "chunk-1-2" / "config.json").exists()
    assert (output / "chunk-1-2" / "trace.json").exists()


@pytest.mark.parametrize("field,value,match", [
    ("latent_count", 4, "latent count"),
    ("denoise_steps", 1, "denoising"),
    ("frames", 9, "output frames"),
])
def test_trace_rejects_wrong_block_contract(field, value, match):
    events = successful_events((1, 2))
    events[3][field] = value
    with pytest.raises(ValueError, match=match):
        validate_trace(events, (1, 2))


def test_frame_validator_rejects_skipped_video_index(tmp_path):
    path = tmp_path / "frames.avf"
    path.write_bytes(FRAME_HEADER.pack(b"AVF1", 1, 50, 256, 416, 1) + b"j")
    with pytest.raises(ValueError, match="discontinuity"):
        validate_frames(path, 1)
