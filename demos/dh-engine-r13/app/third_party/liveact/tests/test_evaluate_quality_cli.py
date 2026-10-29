import json
from pathlib import Path

import numpy as np

from scripts.evaluate_quality import (
    DEFAULT_LPIPS_BATCH_SIZE,
    QUALITY_METRICS,
    _batched_lpips_forward,
    bootstrap_boundary_frames,
    evaluate_quality_matrix,
    first_chunk_boundary_frame,
    representative_run_id,
    sanitize_metrics,
)


class FakeEvaluation:
    def __init__(self, score):
        self.score = score

    def to_dict(self, *, include_per_frame=True):
        metrics = {}
        for name in QUALITY_METRICS:
            metrics[name] = {
                "name": name,
                "status": "ok",
                "unit": "score",
                "mean": self.score,
                "p95": self.score,
                "per_frame": [self.score] if include_per_frame else [],
            }
        return {"schema_version": 1, "metrics": metrics}


def _make_run(root: Path, run_id: str):
    directory = root / run_id
    directory.mkdir()
    (directory / "video.mp4").write_bytes(b"fake")
    (directory / "mask-r1.png").write_bytes(b"fake")
    (directory / "config.json").write_text(
        json.dumps({"mask_snapshot": "mask-r1.png"}), encoding="utf-8"
    )


def _benchmark():
    return {
        "resolutions": {
            "4x3": {
                "resolution": [4, 3],
                "variants": {
                    "A": {"run_ids": ["a-hi-old", "a-hi"]},
                    "B": {"run_ids": ["b-hi"]},
                    "R": {"run_ids": ["r-hi"]},
                },
            },
            "2x2": {
                "resolution": [2, 2],
                "variants": {
                    "A": {"run_ids": ["a-low"]},
                    "B": {"run_ids": ["b-low"]},
                },
            },
        }
    }


def test_representative_run_prefers_explicit_then_last_nonempty():
    assert representative_run_id(
        {"representative_run_id": "chosen", "run_ids": ["old", "new"]}
    ) == "chosen"
    assert representative_run_id({"run_ids": ["old", None, ""]}) == "old"
    assert representative_run_id({"run_id": "single"}) == "single"
    assert representative_run_id({}) is None


def test_boundary_frame_tracks_native_and_micro_chunk_plans():
    assert {code: first_chunk_boundary_frame(code) for code in "RAC"} == {
        "R": 21,
        "A": 21,
        "C": 21,
    }
    assert all(first_chunk_boundary_frame(code) == 1 for code in "BDEFGHI")
    assert all(first_chunk_boundary_frame(code) == 1 for code in "JKLMNOPQ")
    assert all(
        bootstrap_boundary_frames(code) == (1, 5, 9, 13, 17, 21)
        for code in "JKLOPQ"
    )
    assert bootstrap_boundary_frames("A") == (21,)
    assert bootstrap_boundary_frames("M") == (1,)


def test_matrix_evaluates_and_labels_every_six_micro_boundary(tmp_path):
    for run_id in ("a-six", "j-six"):
        _make_run(tmp_path, run_id)
    benchmark = {
        "resolutions": {
            "4x3": {
                "resolution": [4, 3],
                "variants": {
                    "A": {"run_ids": ["a-six"]},
                    "J": {"run_ids": ["j-six"]},
                },
            }
        }
    }
    videos = {
        "a-six": np.zeros((30, 3, 4, 3), dtype=np.uint8),
        "j-six": np.ones((30, 3, 4, 3), dtype=np.uint8),
    }
    calls = {}

    class BootstrapEvaluation(FakeEvaluation):
        def to_dict(self, *, include_per_frame=True):
            payload = super().to_dict(include_per_frame=include_per_frame)
            payload["metrics"]["bootstrap_boundary_flicker"] = {
                "name": "bootstrap_boundary_flicker",
                "status": "ok",
                "unit": "normalized_mae_excess",
                "mean": 0.1,
                "p95": 0.2,
                "per_frame": [0.0] * 6 if include_per_frame else [],
                "details": {"boundary_frames": [1, 5, 9, 13, 17, 21]},
            }
            return payload

    def evaluator(_reference, _candidate, **kwargs):
        code = "J" if "boundary_frames" in kwargs else "A"
        calls[code] = kwargs
        return BootstrapEvaluation(1.0) if code == "J" else FakeEvaluation(1.0)

    result = evaluate_quality_matrix(
        benchmark,
        artifact_root=tmp_path,
        video_loader=lambda path: videos[path.parent.name],
        mask_loader=lambda _path: np.ones((1, 1), dtype=np.uint8) * 255,
        quality_evaluator=evaluator,
    )

    assert "boundary_frames" not in calls["A"]
    assert calls["J"]["boundary_frame"] == 1
    assert calls["J"]["boundary_frames"] == (1, 5, 9, 13, 17, 21)
    cell = result["resolutions"]["4x3"]["variants"]["J"]
    assert cell["bootstrap_boundaries"]["frames"] == [1, 5, 9, 13, 17, 21]
    assert cell["metrics"]["bootstrap_boundary_flicker"]["status"] == "ok"


def test_matrix_uses_separate_a_reference_and_crops_common_frames(tmp_path):
    for run_id in ("a-hi", "b-hi", "r-hi", "a-low", "b-low"):
        _make_run(tmp_path, run_id)
    videos = {
        "a-hi": np.zeros((5, 3, 4, 3), dtype=np.uint8),
        "b-hi": np.ones((3, 3, 4, 3), dtype=np.uint8),
        "r-hi": np.full((4, 3, 4, 3), 2, dtype=np.uint8),
        "a-low": np.full((6, 2, 2, 3), 10, dtype=np.uint8),
        "b-low": np.full((4, 2, 2, 3), 11, dtype=np.uint8),
    }
    calls = []

    def video_loader(path):
        return videos[path.parent.name]

    def mask_loader(_path):
        return np.ones((1, 1), dtype=np.uint8) * 255

    def evaluator(reference, candidate, **kwargs):
        calls.append((reference.shape, candidate.shape, float(reference.mean()), kwargs))
        return FakeEvaluation(float(reference.mean()))

    benchmark = _benchmark()
    provenance = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-revision",
    }
    high_group = benchmark["resolutions"]["4x3"]
    high_group["sample_id"] = "repo-sample-1"
    high_group["cohort_provenance"] = provenance
    high_group["variants"]["B"]["configuration_sha256"] = "b" * 64
    result = evaluate_quality_matrix(
        benchmark,
        artifact_root=tmp_path,
        video_loader=video_loader,
        mask_loader=mask_loader,
        quality_evaluator=evaluator,
    )

    high_b = result["resolutions"]["4x3"]["variants"]["B"]
    low_b = result["resolutions"]["2x2"]["variants"]["B"]
    assert high_b["reference"] == {
        "variant": "A",
        "run_id": "a-hi",
        "scope": "same resolution",
    }
    assert low_b["reference"]["run_id"] == "a-low"
    assert high_b["frames"] == {"candidate": 3, "reference": 5, "evaluated_common": 3}
    assert low_b["frames"]["evaluated_common"] == 4
    assert high_b["metrics"]["full_frame_ssim"]["mean"] == 0.0
    assert high_b["provenance"] == provenance
    assert high_b["configuration_sha256"] == "b" * 64
    assert result["resolutions"]["4x3"]["sample_id"] == "repo-sample-1"
    assert result["resolutions"]["4x3"]["cohort_provenance"] == provenance
    assert low_b["metrics"]["full_frame_ssim"]["mean"] == 10.0
    assert calls[1][0][0] == calls[1][1][0]
    # A/R use their native 21-frame first chunk; B uses the micro 1-frame join.
    assert calls[0][3]["boundary_frame"] == 21
    assert calls[1][3]["boundary_frame"] == 1
    assert calls[2][3]["boundary_frame"] == 21


def test_missing_and_nan_artifacts_only_mark_affected_cell_na(tmp_path):
    for run_id in ("a-hi", "b-hi", "r-hi", "a-low", "b-low"):
        _make_run(tmp_path, run_id)
    videos = {
        "a-hi": np.zeros((3, 3, 4, 3), dtype=np.float32),
        "r-hi": np.zeros((3, 3, 4, 3), dtype=np.float32),
        "a-low": np.zeros((3, 2, 2, 3), dtype=np.float32),
        "b-low": np.full((3, 2, 2, 3), np.nan, dtype=np.float32),
    }

    def loader(path):
        if path.parent.name == "b-hi":
            raise FileNotFoundError("simulated missing decode input")
        return videos[path.parent.name]

    result = evaluate_quality_matrix(
        _benchmark(),
        artifact_root=tmp_path,
        video_loader=loader,
        mask_loader=lambda _path: np.ones((1, 1), dtype=np.uint8),
        quality_evaluator=lambda *_args, **_kwargs: FakeEvaluation(1.0),
    )

    assert result["resolutions"]["4x3"]["variants"]["A"]["status"] == "ok"
    assert result["resolutions"]["4x3"]["variants"]["B"]["status"] == "N/A"
    assert "FileNotFoundError" in result["resolutions"]["4x3"]["variants"]["B"]["reason"]
    assert result["resolutions"]["4x3"]["variants"]["R"]["status"] == "ok"
    assert result["resolutions"]["2x2"]["variants"]["B"]["status"] == "N/A"
    assert "non-finite" in result["resolutions"]["2x2"]["variants"]["B"]["reason"]


def test_r_can_explicitly_use_its_own_reference(tmp_path):
    for run_id in ("a-hi", "b-hi", "r-hi", "a-low", "b-low"):
        _make_run(tmp_path, run_id)
    values = {"a-hi": 1, "b-hi": 2, "r-hi": 9, "a-low": 3, "b-low": 4}

    result = evaluate_quality_matrix(
        _benchmark(),
        artifact_root=tmp_path,
        r_reference="self",
        video_loader=lambda path: np.full(
            (3, 3, 4, 3) if "hi" in path.parent.name else (3, 2, 2, 3),
            values[path.parent.name],
            dtype=np.uint8,
        ),
        mask_loader=lambda _path: np.ones((1, 1), dtype=np.uint8),
        quality_evaluator=lambda ref, _candidate, **_kwargs: FakeEvaluation(float(ref.mean())),
    )

    r_cell = result["resolutions"]["4x3"]["variants"]["R"]
    assert r_cell["reference"]["variant"] == "R"
    assert r_cell["reference"]["run_id"] == "r-hi"
    assert r_cell["metrics"]["full_frame_ssim"]["mean"] == 9.0


def test_sanitize_metrics_turns_nan_metric_into_na_without_losing_others():
    metrics = {
        name: {"name": name, "status": "ok", "mean": 1.0, "p95": 1.0}
        for name in QUALITY_METRICS
    }
    metrics["lpips"]["mean"] = float("nan")
    result = sanitize_metrics(metrics)
    assert result["lpips"]["status"] == "N/A"
    assert result["full_frame_ssim"]["status"] == "ok"


def test_lpips_forward_transfers_only_small_frame_batches():
    transfers = []

    class FakeTensor:
        def __init__(self, values):
            self.values = np.asarray(values)

        @property
        def shape(self):
            return self.values.shape

        def __getitem__(self, item):
            return FakeTensor(self.values[item])

        def to(self, device):
            transfers.append((device, int(self.values.shape[0])))
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

    calls = []

    def model(reference, candidate):
        calls.append((reference.shape[0], candidate.shape[0]))
        return FakeTensor(np.zeros((reference.shape[0], 1, 1, 1), dtype=np.float32))

    def concatenate(parts, *, dim):
        return FakeTensor(np.concatenate([part.values for part in parts], axis=dim))

    result = _batched_lpips_forward(
        model,
        FakeTensor(np.zeros((5, 3, 4, 4), dtype=np.float32)),
        FakeTensor(np.ones((5, 3, 4, 4), dtype=np.float32)),
        device="cuda:0",
        batch_size=2,
        concatenate=concatenate,
    )

    assert DEFAULT_LPIPS_BATCH_SIZE == 2
    assert calls == [(2, 2), (2, 2), (1, 1)]
    assert transfers == [
        ("cuda:0", 2),
        ("cuda:0", 2),
        ("cuda:0", 2),
        ("cuda:0", 2),
        ("cuda:0", 1),
        ("cuda:0", 1),
    ]
    assert result.shape == (5, 1, 1, 1)


def test_matrix_records_lpips_batch_protocol_and_rejects_zero(tmp_path):
    for run_id in ("a-hi", "b-hi", "r-hi", "a-low", "b-low"):
        _make_run(tmp_path, run_id)

    class FakeModel:
        def __call__(self, reference, candidate):
            return reference

    videos = {
        run_id: np.zeros((3, 3, 4, 3), dtype=np.uint8)
        if "hi" in run_id
        else np.zeros((3, 2, 2, 3), dtype=np.uint8)
        for run_id in ("a-hi", "b-hi", "r-hi", "a-low", "b-low")
    }
    captured_models = []

    def evaluator(_reference, _candidate, **kwargs):
        captured_models.append(kwargs["lpips_model"])
        return FakeEvaluation(1.0)

    result = evaluate_quality_matrix(
        _benchmark(),
        artifact_root=tmp_path,
        enable_lpips=True,
        device="cuda:0",
        lpips_batch_size=3,
        video_loader=lambda path: videos[path.parent.name],
        mask_loader=lambda _path: np.ones((1, 1), dtype=np.uint8),
        quality_evaluator=evaluator,
        lpips_model=FakeModel(),
    )

    assert result["protocol"]["lpips_batch_size"] == 3
    assert captured_models
    assert all(model.batch_size == 3 for model in captured_models)

    import pytest

    with pytest.raises(ValueError, match="positive integer"):
        evaluate_quality_matrix(
            _benchmark(),
            artifact_root=tmp_path,
            lpips_batch_size=0,
            video_loader=lambda path: videos[path.parent.name],
            mask_loader=lambda _path: np.ones((1, 1), dtype=np.uint8),
            quality_evaluator=evaluator,
        )
