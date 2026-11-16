import json

import pytest

flask = pytest.importorskip("flask")
if not hasattr(flask, "Flask"):
    pytest.skip("real Flask is required for route integration", allow_module_level=True)

from liveact_experiments.artifacts import ArtifactManifest
from liveact_experiments.events import RunRecord
from liveact_experiments.metrics import RunMetrics
from liveact_experiments.web_api import ExperimentApi


def test_browser_metrics_refreshes_manifest_after_metrics_growth(tmp_path):
    run_id = "a-test-run"
    root = tmp_path / "runs"
    directory = root / run_id
    directory.mkdir(parents=True)
    gallery = tmp_path / "gallery"

    config_path = directory / "config.json"
    config_path.write_text(
        '{"variant":"A","browser_audio_mode":"uploaded_audio_master"}',
        encoding="utf-8",
    )
    metrics = RunMetrics(
        run_id=run_id,
        variant_code="A",
        resolution=(256, 416),
        metadata={"server_emit_epoch_ms": 1100.0},
    )
    metrics.add_timing("server_emit", 100.0)
    metrics_path = directory / "metrics.json"
    metrics_path.write_text(metrics.to_json(), encoding="utf-8")

    manifest = ArtifactManifest(run_id=run_id, variant_code="A", metadata={"kept": True})
    manifest.add_path(directory, "config.json", role="config", media_type="application/json")
    manifest.add_path(directory, "metrics.json", role="metrics", media_type="application/json")
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")
    original_created_at = manifest.created_at_utc
    original_metrics_size = metrics_path.stat().st_size

    api = ExperimentApi(
        root=root,
        gallery_root=gallery,
        mask_model_dir=tmp_path / "mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda payload: None,
    )
    api.runs.add(
        RunRecord(
            run_id=run_id,
            directory=directory,
            variant="A",
            resolution=(256, 416),
            status="completed",
        )
    )
    app = flask.Flask(__name__)
    app.register_blueprint(api.blueprint())

    response = app.test_client().post(
        f"/api/runs/{run_id}/browser-metrics",
        json={
            "click_epoch_ms": 1000.0,
            "jpeg_received_epoch_ms": 1200.0,
            "first_paint_epoch_ms": 1250.0,
            "run_request_to_accepted_ms": 80.0,
            "decode_ms": 20.0,
            "paint_ms": 30.0,
            "first_frame_transport": "sse_inline_base64",
            "first_frame_transport_bytes": 43210,
            "first_frame_transport_ms": 1.5,
            "first_frame_inline_base64_chars": 57616,
            "audio_mode": "uploaded_audio_master",
            "clock": {"offset_ms": 0.0, "uncertainty_ms": 1.0},
        },
    )

    assert response.status_code == 200
    assert metrics_path.stat().st_size > original_metrics_size
    persisted_metrics = RunMetrics.from_json(metrics_path.read_text(encoding="utf-8"))
    assert persisted_metrics.timings_ms["browser_ttff"] == [250.0]
    assert persisted_metrics.timings_ms["run_request_to_accepted"] == [80.0]
    assert persisted_metrics.timings_ms["network"] == [100.0]

    refreshed = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    entries = {item.path: item for item in refreshed.files}
    assert refreshed.created_at_utc == original_created_at
    assert refreshed.metadata == {"kept": True}
    assert entries["metrics.json"].size_bytes == metrics_path.stat().st_size
    browser_path = directory / "browser-metrics.json"
    assert entries["browser-metrics.json"].role == "browser_metrics"
    assert entries["browser-metrics.json"].size_bytes == browser_path.stat().st_size
    assert refreshed.total_bytes == sum(item.size_bytes for item in refreshed.files)
    persisted_browser = json.loads(browser_path.read_text(encoding="utf-8"))[0]
    assert persisted_browser["browser_ttff_ms"] == 250.0
    assert persisted_browser["run_request_to_accepted_ms"] == 80.0
    assert persisted_browser["first_frame_transport"] == "sse_inline_base64"
    assert persisted_browser["first_frame_transport_bytes"] == 43210
    assert api.capacity_ledger.committed_bytes == sum(
        path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    )
    before_mismatch = browser_path.read_bytes()
    mismatch = app.test_client().post(
        f"/api/runs/{run_id}/browser-metrics",
        json={
            "sample_id": "wrong-protocol",
            "click_epoch_ms": 2000.0,
            "first_paint_epoch_ms": 2250.0,
            "audio_mode": "silent_benchmark",
        },
    )
    assert mismatch.status_code == 400
    assert "audio_mode disagrees with run config" in mismatch.get_json()["error"]
    assert browser_path.read_bytes() == before_mismatch

    media_update = app.test_client().post(
        f"/api/runs/{run_id}/browser-metrics",
        json={
            "sample_id": "primary",
            "update_existing": True,
            "click_epoch_ms": 1000.0,
            "first_paint_epoch_ms": 1250.0,
            "audio_mode": "uploaded_audio_master",
            "audio_primed": True,
            "audio_playback_start_epoch_ms": 1300.0,
            "audio_playback_start_ms": 300.0,
            "audio_sensitive_segment_ready_epoch_ms": 1600.0,
            "audio_sensitive_segment_ready_ms": 600.0,
            "audio_sensitive_first_frame_excluded": True,
            "audio_sensitive_claim_scope": "first_continuous_audio_conditioned_chunk",
            "hls_initial_alignment_ms": 3342.678,
            "run_completed_epoch_ms": 6000.0,
            "first_complete_use_ms": 5000.0,
            "avatar_upload_to_ready_ms": 1400.0,
            "audio_upload_to_ready_ms": 320.0,
            "mask_model_prepare_ms": 900.0,
            "static_prepare_ms": 700.0,
            "variant_prepare_ms": 1100.0,
            "cold": False,
            "compile_shape_ms": {"1": 120.0, "5": 240.0},
        },
    )

    assert media_update.status_code == 200
    assert media_update.get_json()["updated"] is True
    assert media_update.get_json()["hls_initial_alignment_ms"] == pytest.approx(3342.678)
    assert media_update.get_json()["first_complete_use_ms"] == 5000.0
    samples = json.loads(browser_path.read_text(encoding="utf-8"))
    assert len(samples) == 1
    assert samples[0]["audio_playback_start_ms"] == 300.0
    assert samples[0]["audio_sensitive_first_frame_excluded"] is True
    assert samples[0]["hls_initial_alignment_ms"] == pytest.approx(3342.678)
    assert samples[0]["first_complete_use_ms"] == 5000.0
    assert samples[0]["audio_upload_to_ready_ms"] == 320.0
    assert samples[0]["static_prepare_ms"] == 700.0
    assert samples[0]["compile_shape_ms"] == {"1": 120.0, "5": 240.0}
    persisted_metrics = RunMetrics.from_json(metrics_path.read_text(encoding="utf-8"))
    assert persisted_metrics.timings_ms["browser_ttff"] == [250.0]
    assert persisted_metrics.timings_ms["audio_playback_start"] == [300.0]
    assert persisted_metrics.timings_ms["first_complete_use"] == [5000.0]
    assert persisted_metrics.metadata["preparation_costs"]["static_prepare_ms"] == 700.0
    assert persisted_metrics.metadata["preparation_costs"]["audio_upload_to_ready_ms"] == 320.0
    assert persisted_metrics.metadata["compile_shape_ms"] == {"1": 120.0, "5": 240.0}
    assert persisted_metrics.cold is False
    assert api.capacity_ledger.committed_bytes == sum(
        path.stat().st_size
        for path in root.rglob("*")
        if path.is_file() and not path.is_symlink()
    )


def test_late_browser_upsert_restores_timings_after_worker_metrics_race(tmp_path):
    run_id = "e-worker-race"
    root = tmp_path / "runs"
    directory = root / run_id
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        '{"variant":"E","browser_audio_mode":"silent_benchmark"}',
        encoding="utf-8",
    )
    metrics_path = directory / "metrics.json"
    worker_metrics = RunMetrics(
        run_id=run_id,
        variant_code="E",
        resolution=(256, 416),
    )
    worker_metrics.add_timing("server_emit", 160.0)
    metrics_path.write_text(worker_metrics.to_json(), encoding="utf-8")

    api = ExperimentApi(
        root=root,
        gallery_root=tmp_path / "gallery",
        mask_model_dir=tmp_path / "mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda payload: None,
    )
    api.runs.add(
        RunRecord(
            run_id=run_id,
            directory=directory,
            variant="E",
            resolution=(256, 416),
            status="completed",
        )
    )
    app = flask.Flask(__name__)
    app.register_blueprint(api.blueprint())
    client = app.test_client()
    initial = {
        "sample_id": "primary",
        "click_epoch_ms": 1000.0,
        "first_paint_epoch_ms": 1450.0,
        "run_request_to_accepted_ms": 190.0,
        "decode_ms": 12.0,
        "paint_ms": 8.0,
        "audio_mode": "silent_benchmark",
    }
    assert client.post(
        f"/api/runs/{run_id}/browser-metrics", json=initial
    ).status_code == 200

    # Reproduce the production race precisely: the worker finishes after the
    # first browser post and atomically replaces metrics.json.  Its completion
    # merge preserved the older browser timings but (before the fix) omitted
    # request-to-accepted.
    worker_metrics.add_timing("browser_ttff", 450.0)
    worker_metrics.add_timing("browser_decode", 12.0)
    worker_metrics.add_timing("browser_paint", 8.0)
    metrics_path.write_text(worker_metrics.to_json(), encoding="utf-8")
    overwritten = RunMetrics.from_json(metrics_path.read_text(encoding="utf-8"))
    assert overwritten.timings_ms["browser_ttff"] == [450.0]
    assert "run_request_to_accepted" not in overwritten.timings_ms

    late = {
        **initial,
        "update_existing": True,
        "run_completed_epoch_ms": 7000.0,
        "first_complete_use_ms": 6000.0,
    }
    response = client.post(f"/api/runs/{run_id}/browser-metrics", json=late)
    assert response.status_code == 200
    assert response.get_json()["updated"] is True
    restored = RunMetrics.from_json(metrics_path.read_text(encoding="utf-8"))
    assert restored.timings_ms["browser_ttff"] == [450.0]
    assert restored.timings_ms["browser_decode"] == [12.0]
    assert restored.timings_ms["browser_paint"] == [8.0]
    assert restored.timings_ms["run_request_to_accepted"] == [190.0]
    assert restored.timings_ms["first_complete_use"] == [6000.0]
