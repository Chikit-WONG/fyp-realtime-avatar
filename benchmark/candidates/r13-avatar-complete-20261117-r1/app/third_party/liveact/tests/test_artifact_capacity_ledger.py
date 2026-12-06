import io
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

import liveact_experiments.artifacts as artifacts
from liveact_experiments.artifacts import (
    ArtifactCapacityExceeded,
    ArtifactCapacityLedger,
)


def test_ledger_bootstraps_external_root_once_and_reconciles_without_double_count(
    tmp_path, monkeypatch
):
    root = tmp_path / "external-runs"
    old_run = root / "old-run"
    old_run.mkdir(parents=True)
    (old_run / "video.mp4").write_bytes(b"1234567")
    (root / "root-metadata.json").write_bytes(b"{}")

    real_scan = artifacts._artifact_root_usage
    scans = 0

    def counted_scan(path):
        nonlocal scans
        scans += 1
        return real_scan(path)

    monkeypatch.setattr(artifacts, "_artifact_root_usage", counted_scan)
    ledger = ArtifactCapacityLedger(root, capacity_bytes=100)
    assert scans == 1
    assert ledger.committed_bytes == 9

    (old_run / "video.mp4").write_bytes(b"123456789012")
    ledger.reconcile("old-run", old_run)
    assert ledger.committed_bytes == 14
    assert scans == 1


def test_reservation_settle_and_late_reconcile_replace_estimate_with_actual(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    ledger = ArtifactCapacityLedger(root, capacity_bytes=100)

    admission = ledger.reserve("run-1", 40)
    assert admission.projected_bytes == 40
    assert ledger.check().used_bytes == 40

    directory = root / "run-1"
    directory.mkdir()
    (directory / "result.bin").write_bytes(b"12345678")
    ledger.settle("run-1", directory)
    assert ledger.reservations == {}
    assert ledger.committed_bytes == 8

    # Terminal publication can retry without double-counting the directory.
    ledger.settle("run-1", directory)
    assert ledger.committed_bytes == 8

    (directory / "browser-metrics.json").write_bytes(b"abc")
    ledger.reconcile("run-1", directory)
    assert ledger.committed_bytes == 11


def test_reconcile_keeps_inflight_reservation_and_enlarges_it_conservatively(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    ledger = ArtifactCapacityLedger(root, capacity_bytes=100)
    ledger.reserve("run-1", 10)
    directory = root / "run-1"
    directory.mkdir()
    (directory / "growing.bin").write_bytes(b"x" * 15)

    ledger.reconcile("run-1", directory)
    assert ledger.reservations == {"run-1": 15}
    assert ledger.committed_bytes == 0

    ledger.settle("run-1", directory)
    assert ledger.reservations == {}
    assert ledger.committed_bytes == 15


def test_unmaterialized_failure_releases_reservation(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    ledger = ArtifactCapacityLedger(root, capacity_bytes=100)
    ledger.reserve("failed-before-mkdir", 80)

    assert ledger.release("failed-before-mkdir") == 80
    assert ledger.release("failed-before-mkdir") == 0
    assert ledger.check(requested_bytes=100).can_accept


def test_concurrent_reservations_never_overcommit_capacity(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    ledger = ArtifactCapacityLedger(root, capacity_bytes=100)
    barrier = threading.Barrier(20)

    def reserve(index):
        barrier.wait()
        try:
            ledger.reserve(f"run-{index}", 10)
            return True
        except ArtifactCapacityExceeded:
            return False

    with ThreadPoolExecutor(max_workers=20) as executor:
        accepted = list(executor.map(reserve, range(20)))

    assert sum(accepted) == 10
    assert ledger.reserved_bytes == 100
    assert ledger.check().used_bytes == 100
    with pytest.raises(ArtifactCapacityExceeded):
        ledger.reserve("one-too-many", 1)


def test_run_directory_must_match_reserved_run_id_and_root(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    ledger = ArtifactCapacityLedger(root, capacity_bytes=100)
    ledger.reserve("run-1", 20)
    wrong = tmp_path / "outside" / "run-1"
    wrong.mkdir(parents=True)

    with pytest.raises(ValueError, match="direct child"):
        ledger.settle("run-1", wrong)
    assert ledger.reservations == {"run-1": 20}


def test_experiment_api_admission_does_not_rescan_historical_runs(tmp_path, monkeypatch):
    flask = pytest.importorskip("flask")
    if not hasattr(flask, "Flask"):
        pytest.skip("real Flask is required for route integration")
    from liveact_experiments.masking import MaskRecord
    from liveact_experiments.web_api import ExperimentApi

    root = tmp_path / "runs"
    root.mkdir()
    historical = root / "historical-run"
    historical.mkdir()
    (historical / "video.mp4").write_bytes(b"historical")
    source = tmp_path / "avatar.png"
    mask = tmp_path / "mask.png"
    source.write_bytes(b"avatar")
    mask.write_bytes(b"mask")

    root_scan = artifacts._artifact_root_usage
    directory_scan = artifacts._directory_usage
    calls = {"root": 0, "directory": 0}

    def counted_root_scan(path):
        calls["root"] += 1
        return root_scan(path)

    def counted_directory_scan(path):
        calls["directory"] += 1
        return directory_scan(path)

    monkeypatch.setattr(artifacts, "_artifact_root_usage", counted_root_scan)
    monkeypatch.setattr(artifacts, "_directory_usage", counted_directory_scan)
    submitted = []
    api = ExperimentApi(
        root=root,
        gallery_root=tmp_path / "gallery",
        mask_model_dir=tmp_path / "mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=submitted.append,
        artifact_capacity_bytes=512 * 1024**2 + len(b"historical"),
    )
    record = MaskRecord(
        avatar_id="avatar-1",
        image_sha256="image-sha",
        model_id="model",
        model_revision="revision",
        method="test",
        status="ready",
        revision=1,
        width=256,
        height=416,
        coverage=1.0,
        prepare_ms=0.0,
        original_path=str(source),
        auto_mask_path=str(mask),
        edited_mask_path=str(mask),
        overlay_path=str(source),
    )
    monkeypatch.setattr(api.mask_manager, "get", lambda avatar_id: record)
    app = flask.Flask(__name__)
    app.register_blueprint(api.blueprint())

    def post_run():
        return app.test_client().post(
            "/api/runs",
            data={
                "audio": (io.BytesIO(b"RIFF-test-audio"), "input.wav"),
                "avatar_id": "avatar-1",
                "mask_revision": "1",
                "variant": "A",
                "resolution": "256x416",
            },
            content_type="multipart/form-data",
        )

    assert post_run().status_code == 202
    assert post_run().status_code == 202
    rejected = post_run()
    assert rejected.status_code == 507
    assert rejected.get_json()["auto_deleted"] is False
    assert len(submitted) == 2
    assert calls == {"root": 1, "directory": 0}
