import io
import json
from pathlib import Path

import pytest

from liveact_experiments.artifacts import ArtifactCapacityExceeded
from scripts.gallery_matrix import (
    GalleryHttpClient,
    file_sha256,
    load_gallery_config,
    run_gallery_matrix,
)


ROOT = Path(__file__).parents[1]


class FakeGalleryClient:
    def __init__(self, *, prefix="run"):
        self.prefix = prefix
        self.upload_calls = []
        self.preparation_calls = []
        self.run_calls = []
        self.verify_calls = []

    def health(self):
        return {
            "status": "ok",
            "engine_resolution": [256, 416],
            "engine_world_size": 1,
        }

    def upload_avatar(self, path):
        self.upload_calls.append(path)
        return {
            "status": "ready",
            "avatar_id": f"avatar-{path.stem}",
            "revision": 0,
            "image_sha256": file_sha256(path),
            "model_revision": "mask-model-revision",
        }

    def prepare_variant(self, payload):
        self.preparation_calls.append(dict(payload))
        return {
            "status": "ready",
            "preparation_id": f"prep-{len(self.preparation_calls)}",
        }

    def run_once_verified(self, payload, *, variant, resolution):
        self.run_calls.append(dict(payload))
        run_id = f"{self.prefix}-{len(self.run_calls)}"
        return {
            "run_id": run_id,
            "metrics": {
                "run_id": run_id,
                "variant_code": variant,
                "resolution": list(resolution),
                "timings": {"server_emit": {"samples": [250.0]}},
            },
            "artifacts": {
                "video_url": f"/api/runs/{run_id}/video.mp4",
                "first_frame_url": f"/api/runs/{run_id}/first-frame.jpg",
                "metrics_url": f"/api/runs/{run_id}/metrics.json",
                "video_size_bytes": 1234,
                "video_sha256": "a" * 64,
            },
        }

    def verify_entry(self, entry):
        self.verify_calls.append(entry["run_id"])
        return {
            "run_id": entry["run_id"],
            "metrics": entry["metrics"],
            "artifacts": entry["artifacts"],
        }


def _write_config(tmp_path, *, prompt_one="First canonical prompt", variants=("A", "B")):
    for index in (1, 2):
        (tmp_path / f"avatar-{index}.png").write_bytes(f"avatar-{index}".encode())
        (tmp_path / f"audio-{index}.wav").write_bytes(f"audio-{index}".encode())
    payload = {
        "schema_version": 1,
        "resolution": "256x416",
        "variants": list(variants),
        "samples": [
            {
                "sample_id": "sample-1",
                "sample_label": "Sample One",
                "avatar": "avatar-1.png",
                "audio": "audio-1.wav",
                "prompt": prompt_one,
                "seed": 42,
            },
            {
                "sample_id": "sample-2",
                "avatar": "avatar-2.png",
                "audio": "audio-2.wav",
                "prompt": "Second canonical prompt",
                "seed": 7,
            },
        ],
    }
    path = tmp_path / "gallery-config.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_gallery_matrix_runs_every_cell_and_resumes_verified_entries(tmp_path):
    config_path = _write_config(tmp_path)
    config = load_gallery_config(config_path)
    artifact_root = tmp_path / "experiment-runs"
    artifact_root.mkdir()
    output = tmp_path / "gallery.json"

    first = FakeGalleryClient(prefix="initial")
    result = run_gallery_matrix(
        first,
        config,
        output_path=output,
        artifact_root=artifact_root,
    )
    assert len(first.upload_calls) == 2
    assert len(first.preparation_calls) == 4
    assert len(first.run_calls) == 4
    assert len(result["entries"]) == 4
    assert {
        (entry["sample_id"], entry["resolution"], entry["variant"])
        for entry in result["entries"]
    } == {
        (sample, "256x416", variant)
        for sample in ("sample-1", "sample-2")
        for variant in ("A", "B")
    }
    assert all(entry["status"] == "completed" for entry in result["entries"])
    assert all(len(entry["configuration_sha256"]) == 64 for entry in result["entries"])
    assert result["progress"] == {
        "total": 4,
        "completed": 4,
        "failed": 0,
        "skipped_this_invocation": 0,
        "executed_this_invocation": 4,
    }

    resumed = FakeGalleryClient(prefix="should-not-run")
    resumed_result = run_gallery_matrix(
        resumed,
        config,
        output_path=output,
        artifact_root=artifact_root,
    )
    assert len(resumed.upload_calls) == 2
    assert len(resumed.verify_calls) == 4
    assert resumed.preparation_calls == []
    assert resumed.run_calls == []
    assert resumed_result["progress"]["skipped_this_invocation"] == 4


def test_gallery_matrix_reruns_only_cells_whose_configuration_changed(tmp_path):
    artifact_root = tmp_path / "experiment-runs"
    artifact_root.mkdir()
    output = tmp_path / "gallery.json"
    original = load_gallery_config(_write_config(tmp_path))
    run_gallery_matrix(
        FakeGalleryClient(prefix="first"),
        original,
        output_path=output,
        artifact_root=artifact_root,
    )

    changed = load_gallery_config(
        _write_config(tmp_path, prompt_one="A deliberately changed prompt")
    )
    client = FakeGalleryClient(prefix="changed")
    result = run_gallery_matrix(
        client,
        changed,
        output_path=output,
        artifact_root=artifact_root,
    )
    assert len(client.run_calls) == 2
    assert len(client.preparation_calls) == 2
    assert len(client.verify_calls) == 2
    assert result["progress"]["executed_this_invocation"] == 2
    assert result["progress"]["skipped_this_invocation"] == 2


def test_gallery_matrix_refuses_new_run_when_capacity_reservation_exceeds_cap(tmp_path):
    config = load_gallery_config(_write_config(tmp_path, variants=("A",)))
    artifact_root = tmp_path / "experiment-runs"
    artifact_root.mkdir()
    (artifact_root / "existing.bin").write_bytes(b"12345678")
    client = FakeGalleryClient()

    with pytest.raises(ArtifactCapacityExceeded):
        run_gallery_matrix(
            client,
            config,
            output_path=tmp_path / "gallery.json",
            artifact_root=artifact_root,
            capacity_bytes=10,
            reservation_bytes=3,
        )
    assert client.preparation_calls == []
    assert client.run_calls == []


def test_example_config_uses_four_repository_samples(tracked_gallery_config):
    config = load_gallery_config(
        tracked_gallery_config("gallery_matrix.example.json")
    )
    assert len(config.samples) == 4
    assert config.variants == ("A", "B", "C", "D", "E", "F", "G", "H", "I")
    assert config.resolution == (256, 416)
    assert all(sample.audio_path.name.endswith("-8s.wav") for sample in config.samples)


@pytest.mark.parametrize(
    ("filename", "resolution", "variants"),
    [
        (
            "gallery_matrix.416x720.json",
            (416, 720),
            ("A", "B", "C", "D", "E", "F", "G", "H", "I"),
        ),
        ("gallery_matrix.r-256x416.json", (256, 416), ("R",)),
        ("gallery_matrix.r-416x720.json", (416, 720), ("R",)),
    ],
)
def test_tracked_gallery_configs_use_four_cropped_samples(
    filename, resolution, variants, tracked_gallery_config
):
    config = load_gallery_config(tracked_gallery_config(filename))
    assert config.resolution == resolution
    assert config.variants == variants
    assert len(config.samples) == 4
    assert all(sample.audio_path.name.endswith("-8s.wav") for sample in config.samples)


def test_gallery_config_still_requires_real_input_files(tmp_path):
    config_path = _write_config(tmp_path)
    (tmp_path / "audio-1.wav").unlink()
    with pytest.raises(FileNotFoundError, match="audio-1.wav"):
        load_gallery_config(config_path)


def test_http_client_rejects_non_mp4_artifact(monkeypatch):
    client = GalleryHttpClient("http://127.0.0.1:5001")
    valid = b"\x00\x00\x00\x18ftypisom" + b"\x00" * 32
    monkeypatch.setattr(client, "_open", lambda _request: io.BytesIO(valid))
    artifact = client._verify_mp4("/video.mp4")
    assert artifact["size_bytes"] == len(valid)
    assert len(artifact["sha256"]) == 64

    monkeypatch.setattr(client, "_open", lambda _request: io.BytesIO(b"not an mp4 file"))
    with pytest.raises(ValueError, match="not a valid"):
        client._verify_mp4("/video.mp4")
