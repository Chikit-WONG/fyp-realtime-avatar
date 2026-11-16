import json
import hashlib
import io
import sys
import types

import pytest
from PIL import Image

try:
    import flask  # noqa: F401
except ModuleNotFoundError:
    flask_stub = types.ModuleType("flask")
    flask_stub.Blueprint = object
    flask_stub.Response = object
    flask_stub.jsonify = lambda *args, **kwargs: (args, kwargs)
    flask_stub.request = object()
    flask_stub.send_file = lambda *args, **kwargs: (args, kwargs)
    sys.modules["flask"] = flask_stub
    flask = flask_stub

from liveact_experiments.artifacts import ArtifactManifest
from liveact_experiments.web_api import (
    ExperimentApi,
    _automatic_quality_status,
    _first_frame_diff_jpeg,
    _refresh_artifact_manifest,
    build_browser_benchmark_summary,
    enrich_gallery_entries_with_quality,
    enrich_gallery_entries_with_runtime_diagnostics,
    gallery_entries_from_payload,
    parse_resolution,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [("352x608", (352, 608)), ("416x720", (416, 720)), ("256*416", (256, 416)), (" 256 X 416 ", (256, 416))],
)
def test_parse_resolution(text, expected):
    assert parse_resolution(text) == expected


@pytest.mark.parametrize("text", ["720x416", "256x256", "nope", "1x2x3"])
def test_parse_resolution_rejects_other_tracks(text):
    with pytest.raises((ValueError, TypeError)):
        parse_resolution(text)


def test_refresh_artifact_manifest_adds_late_browser_metrics_and_updates_sizes(tmp_path):
    (tmp_path / "metrics.json").write_text("{}", encoding="utf-8")
    manifest = ArtifactManifest("run-1", "A", metadata={"source": "preserved"})
    manifest.add_path(
        tmp_path,
        "metrics.json",
        role="metrics",
        media_type="application/json",
    )
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(manifest.to_json(), encoding="utf-8")

    (tmp_path / "metrics.json").write_text('{"browser_ttff":250}', encoding="utf-8")
    (tmp_path / "browser-metrics.json").write_text("[{\"browser_ttff_ms\":250}]", encoding="utf-8")

    assert _refresh_artifact_manifest(tmp_path) is True
    refreshed = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    entries = {item.path: item for item in refreshed.files}
    assert refreshed.metadata == {"source": "preserved"}
    assert entries["metrics.json"].size_bytes == (tmp_path / "metrics.json").stat().st_size
    assert entries["browser-metrics.json"].size_bytes == (
        tmp_path / "browser-metrics.json"
    ).stat().st_size
    assert refreshed.total_bytes == sum(item.size_bytes for item in refreshed.files)


def _browser_run(root, run_id, *, value, phase, index, seed=42):
    directory = root / run_id
    directory.mkdir()
    config = {
        "run_id": run_id,
        "variant": {"code": "E"},
        "resolution": [256, 416],
        "seed": seed,
        "prompt": "canonical prompt",
        "browser_audio_mode": "silent_benchmark",
        "kv_active_range": True,
        "browser_benchmark": {
            "client_id": "batch-client-1",
            "phase": phase,
            "index": index,
        },
        "mask_revision": {
            "avatar_id": "avatar-1",
            "revision": 3,
            "image_sha256": "image-sha",
            "model_revision": "mask-model-revision",
        },
    }
    browser = [{
        "click_epoch_ms": 1000.0,
        "first_paint_epoch_ms": 1000.0 + value,
        "browser_ttff_ms": value,
        "run_completed_epoch_ms": 6000.0 + index,
        "first_complete_use_ms": 5000.0 + index,
        "avatar_upload_to_ready_ms": 1400.0,
        "mask_model_prepare_ms": 900.0,
        "static_prepare_ms": 700.0,
        "variant_prepare_ms": 1100.0,
        "cold": False,
        "compile_shape_ms": {"1": 120.0, "5": 240.0},
        "audio_mode": "silent_benchmark",
    }]
    metrics = {
        "run_id": run_id,
        "timings": {
            "browser_ttff": {"samples": [value]},
            "first_complete_use": {"samples": [5000.0 + index]},
        },
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (directory / "browser-metrics.json").write_text(json.dumps(browser), encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (directory / "input_audio.wav").write_bytes(b"canonical audio")


def _batch_payload(root):
    runs = []
    for phase, count in (("warmup", 2), ("measured", 20)):
        for index in range(count):
            run_id = f"{phase}-{index}"
            _browser_run(root, run_id, value=450.0 + index, phase=phase, index=index)
            runs.append({
                "run_id": run_id,
                "phase": phase,
                "index": index,
                "browser_ttff_ms": 1.0,
            })
    return {"runs": runs, "browser_ttff_ms": [1.0] * 20}


def test_browser_benchmark_recomputes_exact_two_plus_twenty_from_artifacts(tmp_path):
    summary = build_browser_benchmark_summary(_batch_payload(tmp_path), tmp_path)
    group = summary["resolutions"]["256x416"]
    audio_sha256 = hashlib.sha256(b"canonical audio").hexdigest()
    assert group["sample_id"] == f"avatar-1:{audio_sha256[:16]}"
    assert group["audio_sha256"] == audio_sha256
    cell = summary["resolutions"]["256x416"]["variants"]["E"]
    assert cell["sample_id"] == f"avatar-1:{audio_sha256[:16]}"
    assert cell["warmup_runs_discarded"] == 2
    assert cell["measured_run_count"] == 20
    assert len(cell["run_ids"]) == 20
    assert cell["metrics"]["browser_ttff"]["samples"] == [
        450.0 + index for index in range(20)
    ]
    assert cell["metrics"]["browser_ttff"]["summary"]["p95"] == pytest.approx(468.05)
    assert cell["latency_status"] == "pass"
    assert cell["first_complete_use_ms"] == 5000.0
    assert cell["preparation"]["avatar_upload_to_ready_ms"] == 1400.0
    assert cell["preparation"]["static_prepare_ms"] == 700.0
    assert cell["cold"] is False
    assert cell["compile_shape_ms"] == {"1": 120.0, "5": 240.0}
    assert "first_complete_use_ms" in summary["protocol"]["visual_ttff_excludes"]
    assert summary["protocol"]["browser_audio_mode"] == "silent_benchmark"
    assert summary["protocol"]["kv_active_range"] is True


def test_browser_benchmark_rejects_mixed_chunk_schedules(tmp_path):
    payload = _batch_payload(tmp_path)
    for entry in payload["runs"]:
        path = tmp_path / entry["run_id"] / "config.json"
        config = json.loads(path.read_text())
        config["chunk_schedule"] = [1, 2]
        if entry["run_id"] == "measured-19":
            config["chunk_schedule"] = [1, 2, 4]
        path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="chunk_schedule"):
        build_browser_benchmark_summary(payload, tmp_path)


def test_gallery_entries_share_explicit_sample_and_resolution_group():
    payload = {
        "configuration": {"avatar_id": "configuration-avatar"},
        "resolutions": {
            "416x720": {
                "sample_id": "sample-2",
                "sample_label": "仓库样例 2",
                "variants": {
                    "A": {"run_ids": ["a-run"]},
                    "B": {"run_ids": ["b-run"]},
                },
            }
        },
    }
    entries = gallery_entries_from_payload(payload, source_name="matrix.json")
    assert {(entry["sample_id"], entry["resolution"]) for entry in entries} == {
        ("sample-2", "416x720")
    }
    assert {entry["sample_label"] for entry in entries} == {"仓库样例 2"}
    assert {entry["video_url"] for entry in entries} == {
        "/api/runs/a-run/video.mp4",
        "/api/runs/b-run/video.mp4",
    }


def test_gallery_custom_entries_keep_samples_separate():
    payload = {
        "entries": [
            {"variant": "A", "sample_id": "sample-1", "resolution": "256x416"},
            {"variant": "A", "sample_id": "sample-2", "resolution": "256x416"},
        ]
    }
    entries = gallery_entries_from_payload(payload, source_name="custom.json")
    assert [entry["sample_id"] for entry in entries] == ["sample-1", "sample-2"]


def test_gallery_runtime_diagnostics_expose_identity_precompute_and_compact_kv(tmp_path):
    rows = []
    for variant, run_id, tokens, full_tokens, prepare_ms in (
        ("F", "f-run", 416, 416, 739.25),
        ("H", "h-run", 273, 416, 10052.5),
        ("I", "i-run", 260, 416, 800.0),
    ):
        directory = tmp_path / run_id
        directory.mkdir()
        (directory / "input_audio.wav").write_bytes(b"strictly shared audio")
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "variant": {"code": variant},
                    "resolution": [256, 416],
                    "seed": 42,
                    "prompt": "A person is speaking naturally to the camera",
                    "mask_revision": {
                        "avatar_id": "avatar-1",
                        "image_sha256": "a" * 64,
                        "model_revision": "mask-revision",
                        "revision": 3,
                    },
                }
            ),
            encoding="utf-8",
        )
        (directory / "metrics.json").write_text(
            json.dumps(
                {
                    "variant_code": variant,
                    "metadata": {
                        "git_revision": "f" * 40,
                        "git_dirty": False,
                        "model_revision": "liveact-revision",
                        "wav2vec_revision": "wav2vec-revision",
                        "lightx2v_revision": "lightx2v-revision",
                        "precompute": {
                            "prepare_ms": prepare_ms,
                            "cache_hit": True,
                        }
                    },
                    "counters": {
                        "tokens_per_latent": tokens,
                        "full_tokens_per_latent": full_tokens,
                        "kv_bytes_allocated": tokens * 1024,
                        "roi_coverage_ppm": 656250,
                    },
                }
            ),
            encoding="utf-8",
        )
        rows.append({"variant": variant, "run_id": run_id})
    rows.append({"variant": "A", "run_id": "missing-a-run"})

    enriched = enrich_gallery_entries_with_runtime_diagnostics(rows, tmp_path)
    by_variant = {row["variant"]: row for row in enriched}
    assert by_variant["F"]["runtime_diagnostics"] == {
        "scope": "gallery_representative_run",
        "run_id": "f-run",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "liveact_model_revision": "liveact-revision",
        "wav2vec_revision": "wav2vec-revision",
        "lightx2v_revision": "lightx2v-revision",
        "resolution": "256x416",
        "seed": 42,
        "prompt": "A person is speaking naturally to the camera",
        "avatar_id": "avatar-1",
        "avatar_image_sha256": "a" * 64,
        "mask_model_revision": "mask-revision",
        "mask_revision": 3,
        "audio_sha256": hashlib.sha256(b"strictly shared audio").hexdigest(),
        "precompute_prepare_ms": 739.25,
        "precompute_cache_hit": True,
        "tokens_per_latent": 416,
        "full_tokens_per_latent": 416,
        "kv_bytes_allocated": 416 * 1024,
        "roi_coverage_ppm": 656250,
    }
    assert by_variant["H"]["runtime_diagnostics"]["tokens_per_latent"] == 273
    assert by_variant["H"]["runtime_diagnostics"]["full_tokens_per_latent"] == 416
    assert by_variant["I"]["runtime_diagnostics"]["tokens_per_latent"] == 260
    assert "runtime_diagnostics" not in by_variant["A"]


def test_gallery_runtime_diagnostics_expose_p_post_stage_fallback_scope(tmp_path):
    directory = tmp_path / "p-run"
    directory.mkdir()
    (directory / "input_audio.wav").write_bytes(b"p audio")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "variant": {"code": "P"},
                "resolution": [256, 416],
                "seed": 42,
                "prompt": "canonical prompt",
                "mask_revision": {
                    "avatar_id": "avatar-p",
                    "image_sha256": "a" * 64,
                    "model_revision": "mask-revision",
                    "revision": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                "variant_code": "P",
                "metadata": {
                    "roi_selection": {
                        "strategy": "border_strip_v3",
                        "fallback": True,
                        "fallback_reason": "candidate_savings_below_12.5_percent",
                    }
                },
                "counters": {
                    "tokens_per_latent": 416,
                    "full_tokens_per_latent": 416,
                    "stage0_tokens_per_latent": 416,
                    "post_stage0_tokens_per_latent": 416,
                    "post_stage0_token_reduction_ppm": 0,
                    "roi_selector_fallback_count": 1,
                },
            }
        ),
        encoding="utf-8",
    )

    result = enrich_gallery_entries_with_runtime_diagnostics(
        [{"variant": "P", "run_id": "p-run"}], tmp_path
    )[0]["runtime_diagnostics"]
    assert result["stage0_tokens_per_latent"] == 416
    assert result["post_stage0_tokens_per_latent"] == 416
    assert result["post_stage0_token_reduction_ppm"] == 0
    assert result["roi_selector_fallback_count"] == 1
    assert result["roi_selection"]["fallback_reason"] == (
        "candidate_savings_below_12.5_percent"
    )


def test_gallery_runtime_diagnostics_expose_q_required_bucket_and_padding(tmp_path):
    directory = tmp_path / "q-run"
    directory.mkdir()
    (directory / "input_audio.wav").write_bytes(b"q audio")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "variant": {"code": "Q"},
                "resolution": [256, 416],
                "seed": 42,
                "prompt": "canonical prompt",
                "mask_revision": {
                    "avatar_id": "avatar-q",
                    "image_sha256": "a" * 64,
                    "model_revision": "mask-revision",
                    "revision": 0,
                },
            }
        ),
        encoding="utf-8",
    )
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                "variant_code": "Q",
                "metadata": {
                    "indexed_token_selection": {
                        "strategy": "indexed_token_v4",
                        "required_active_tokens_per_latent": 310,
                        "active_tokens_per_latent": 352,
                        "bucket_padding_tokens_per_latent": 42,
                        "fallback": False,
                        "fallback_reason": None,
                    }
                },
                "counters": {
                    "full_tokens_per_latent": 416,
                    "stage0_tokens_per_latent": 416,
                    "post_stage0_tokens_per_latent": 352,
                    "post_stage0_token_reduction_ppm": 153846,
                    "roi_selector_fallback_count": 0,
                    "indexed_required_tokens_per_latent": 310,
                    "indexed_bucket_padding_tokens_per_latent": 42,
                },
            }
        ),
        encoding="utf-8",
    )
    result = enrich_gallery_entries_with_runtime_diagnostics(
        [{"variant": "Q", "run_id": "q-run"}], tmp_path
    )[0]["runtime_diagnostics"]
    assert result["indexed_required_tokens_per_latent"] == 310
    assert result["post_stage0_tokens_per_latent"] == 352
    assert result["indexed_bucket_padding_tokens_per_latent"] == 42
    assert result["indexed_token_selection"]["strategy"] == "indexed_token_v4"


def _quality_metrics(*, ssim=0.95, lpips=0.02, drift=0.01, edge=0.01, flicker=0.01):
    def metric(value, unit="score"):
        return {"status": "ok", "mean": value, "p95": value, "unit": unit}

    return {
        "full_frame_ssim": metric(ssim),
        "lpips": metric(lpips, "distance"),
        "outside_roi_drift": metric(drift, "normalized_mae"),
        "edge_ring_difference": metric(edge, "normalized_mae"),
        "first_completion_boundary_flicker": metric(flicker, "normalized_mae_excess"),
    }


def test_six_micro_quality_fails_closed_on_every_bootstrap_boundary():
    metrics = _quality_metrics()
    assert _automatic_quality_status(metrics, variant_code="J") == "pending"
    metrics["bootstrap_boundary_flicker"] = {
        "status": "ok",
        "mean": 0.005,
        "p95": 0.03,
        "unit": "normalized_mae_excess",
    }
    assert _automatic_quality_status(metrics, variant_code="J") == "fail"
    metrics["bootstrap_boundary_flicker"]["p95"] = 0.01
    assert _automatic_quality_status(metrics, variant_code="J") == "pass"
    assert _automatic_quality_status(_quality_metrics(), variant_code="B") == "pass"


def test_background_v2_quality_requires_uploaded_static_background_metric():
    metrics = _quality_metrics()
    assert _automatic_quality_status(metrics, variant_code="M") == "pending"
    metrics["static_background_drift"] = {
        "status": "ok",
        "mean": 0.002,
        "p95": 0.02,
        "unit": "normalized_mae",
    }
    assert _automatic_quality_status(metrics, variant_code="M") == "fail"
    metrics["static_background_drift"]["p95"] = 0.005
    assert _automatic_quality_status(metrics, variant_code="M") == "pass"


def _canonical_quality_payload():
    return {
        "resolutions": {
            "repo-sample-1@256x416": {
                "resolution": [256, 416],
                "reference": {"run_id": "a-run-1", "variant": "A"},
                "variants": {
                    "A": {
                        "run_id": "a-run-1",
                        "status": "ok",
                        "metrics": _quality_metrics(),
                    },
                    "B": {
                        "run_id": "b-run-1",
                        "status": "ok",
                        "metrics": _quality_metrics(ssim=0.60, lpips=0.18),
                    },
                },
            },
            "repo-sample-2@256x416": {
                "resolution": [256, 416],
                "reference": {"run_id": "a-run-2", "variant": "A"},
                "variants": {
                    "A": {
                        "run_id": "a-run-2",
                        "status": "ok",
                        "metrics": _quality_metrics(ssim=0.93),
                    },
                    "B": {
                        "run_id": "b-run-2",
                        "status": "ok",
                        "metrics": _quality_metrics(ssim=0.58, lpips=0.20),
                    },
                },
            },
        }
    }


def _followup_quality_payload(*, run_id="j-run", provenance=None):
    clean = provenance or {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-followup",
    }
    metrics = _quality_metrics()
    metrics["bootstrap_boundary_flicker"] = {
        "status": "ok",
        "mean": 0.004,
        "p95": 0.008,
        "unit": "normalized_mae_excess",
    }
    return {
        "resolutions": {
            "repo-sample-1@256x416": {
                "sample_id": "repo-sample-1",
                "resolution": [256, 416],
                "cohort_provenance": clean,
                "reference": {"run_id": "a-followup", "variant": "A"},
                "variants": {
                    "J": {
                        "run_id": run_id,
                        "status": "ok",
                        "provenance": clean,
                        "metrics": metrics,
                    },
                    # Follow-up reports retain paired controls for evaluation,
                    # but must never relabel the historical R-I gallery.
                    "B": {
                        "run_id": "b-followup",
                        "status": "ok",
                        "provenance": clean,
                        "metrics": _quality_metrics(ssim=0.1, lpips=0.9),
                    },
                },
            }
        }
    }


def _transition_quality_payload(*, run_id="o-run", provenance=None):
    clean = provenance or {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition",
    }
    metrics = _quality_metrics()
    metrics["bootstrap_boundary_flicker"] = {
        "status": "ok",
        "mean": 0.003,
        "p95": 0.006,
        "unit": "normalized_mae_excess",
    }
    metrics["static_background_drift"] = {
        "status": "ok",
        "mean": 0.002,
        "p95": 0.004,
        "unit": "normalized_mae",
    }
    return {
        "resolutions": {
            "repo-sample-1@256x416": {
                "sample_id": "repo-sample-1",
                "resolution": [256, 416],
                "cohort_provenance": clean,
                "reference": {"run_id": "a-transition", "variant": "A"},
                "variants": {
                    "O": {
                        "run_id": run_id,
                        "status": "ok",
                        "provenance": clean,
                        "metrics": metrics,
                    },
                    # Transition controls are evaluator inputs only.  This
                    # report may enrich the independent O card and nothing else.
                    "N": {
                        "run_id": "n-transition",
                        "status": "ok",
                        "provenance": clean,
                        "metrics": _quality_metrics(ssim=0.1, lpips=0.9),
                    },
                },
            }
        }
    }


def _transition_v2_quality_payload(*, run_id="p-run", provenance=None):
    clean = provenance or {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v2",
    }
    metrics = _quality_metrics()
    metrics["bootstrap_boundary_flicker"] = {
        "status": "ok",
        "mean": 0.003,
        "p95": 0.006,
        "unit": "normalized_mae_excess",
    }
    metrics["static_background_drift"] = {
        "status": "ok",
        "mean": 0.002,
        "p95": 0.004,
        "unit": "normalized_mae",
    }
    return {
        "resolutions": {
            "repo-sample-1@256x416": {
                "sample_id": "repo-sample-1",
                "resolution": [256, 416],
                "cohort_provenance": clean,
                "reference": {"run_id": "a-transition-v2", "variant": "A"},
                "variants": {
                    "P": {
                        "run_id": run_id,
                        "status": "ok",
                        "provenance": clean,
                        "metrics": metrics,
                    },
                    # Fresh O is a strict comparison control but this report is
                    # allowed to enrich only the independent P card.
                    "O": {
                        "run_id": "o-transition-v2",
                        "status": "ok",
                        "provenance": clean,
                        "metrics": metrics,
                    },
                },
            }
        }
    }


def _transition_v3_quality_payload(*, run_id="q-run", provenance=None):
    clean = provenance or {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v3",
    }
    metrics = _quality_metrics()
    metrics["bootstrap_boundary_flicker"] = {
        "status": "ok", "mean": 0.003, "p95": 0.006,
        "unit": "normalized_mae_excess",
    }
    metrics["static_background_drift"] = {
        "status": "ok", "mean": 0.002, "p95": 0.004,
        "unit": "normalized_mae",
    }
    return {
        "resolutions": {
            "repo-sample-1@256x416": {
                "sample_id": "repo-sample-1",
                "resolution": [256, 416],
                "cohort_provenance": clean,
                "reference": {"run_id": "a-transition-v3", "variant": "A"},
                "variants": {
                    "Q": {
                        "run_id": run_id,
                        "status": "ok",
                        "provenance": clean,
                        "metrics": metrics,
                    },
                    "P": {
                        "run_id": "p-transition-v3",
                        "status": "ok",
                        "provenance": clean,
                        "metrics": metrics,
                    },
                },
            }
        }
    }


def test_followup_quality_requires_exact_run_and_clean_provenance():
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-followup",
    }
    base = {
        "variant": "J",
        "resolution": "256x416",
        "sample_id": "repo-sample-1",
        "run_id": "j-run",
        "metrics": {"provenance": clean},
        "quality_status": "pending",
    }

    exact = enrich_gallery_entries_with_quality(
        [base],
        _followup_quality_payload(provenance=clean),
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert exact["quality_status"] == "pass"
    assert exact["quality"]["source"] == "canonical-quality-followup.json"

    wrong_run = enrich_gallery_entries_with_quality(
        [{**base, "run_id": "j-other"}],
        _followup_quality_payload(provenance=clean),
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert "quality" not in wrong_run

    wrong_provenance = {
        **base,
        "metrics": {
            "provenance": {
                **clean,
                "git_revision": "e" * 40,
            }
        },
    }
    mismatched = enrich_gallery_entries_with_quality(
        [wrong_provenance],
        _followup_quality_payload(provenance=clean),
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert "quality" not in mismatched


def test_followup_quality_accepts_only_an_unambiguous_exact_run_id_sample_alias():
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-followup",
    }
    payload = _followup_quality_payload(provenance=clean)
    group = payload["resolutions"]["repo-sample-1@256x416"]
    # Older evaluator output omitted provenance and used a repository sample
    # alias, while the browser report derived sample_id from avatar/audio.  The
    # exact run remains the immutable shared identity.
    group.pop("cohort_provenance")
    group["variants"]["J"].pop("provenance")
    browser_entry = {
        "variant": "J",
        "resolution": "256x416",
        "sample_id": "avatar-1:audio-sha-prefix",
        "run_id": "j-run",
        "metrics": {"provenance": clean},
        "quality_status": "pending",
    }

    exact_run = enrich_gallery_entries_with_quality(
        [browser_entry],
        payload,
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert exact_run["quality_status"] == "pass"
    assert exact_run["quality"]["identity_match"] == (
        "resolution+variant+exact_run_id"
    )
    assert exact_run["quality"]["sample_id_alias"] == {
        "gallery": "avatar-1:audio-sha-prefix",
        "quality_report": "repo-sample-1",
    }

    wrong_run = enrich_gallery_entries_with_quality(
        [{**browser_entry, "run_id": "j-other"}],
        payload,
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert "quality" not in wrong_run

    missing_gallery_provenance = enrich_gallery_entries_with_quality(
        [{**browser_entry, "metrics": {}}],
        payload,
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert "quality" not in missing_gallery_provenance


def test_followup_quality_rejects_ambiguous_exact_run_aliases():
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-followup",
    }
    payload = _followup_quality_payload(provenance=clean)
    original = payload["resolutions"]["repo-sample-1@256x416"]
    payload["resolutions"]["repo-sample-2@256x416"] = {
        **original,
        "sample_id": "repo-sample-2",
        "variants": {
            **original["variants"],
            "J": {**original["variants"]["J"], "run_id": "j-run"},
        },
    }
    entry = {
        "variant": "J",
        "resolution": "256x416",
        "sample_id": "browser-derived-sample",
        "run_id": "j-run",
        "metrics": {"provenance": clean},
        "quality_status": "pending",
    }
    result = enrich_gallery_entries_with_quality(
        [entry],
        payload,
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert "quality" not in result


def test_followup_quality_variant_filter_cannot_overwrite_legacy_controls():
    legacy = {
        "variant": "B",
        "resolution": "256x416",
        "sample_id": "repo-sample-1",
        "run_id": "b-run-1",
        "quality_status": "pass",
        "quality": {"source": "canonical-quality.json", "marker": "legacy"},
    }
    enriched = enrich_gallery_entries_with_quality(
        [legacy],
        _followup_quality_payload(),
        source_name="canonical-quality-followup.json",
        allowed_variants=frozenset("JKLMN"),
        strict_identity=True,
    )[0]
    assert enriched["quality"] == {
        "source": "canonical-quality.json",
        "marker": "legacy",
    }


def test_canonical_quality_enriches_exact_rows_and_scoped_latency_rows():
    entries = [
        {
            "variant": "A",
            "resolution": "256x416",
            "sample_id": "repo-sample-1",
            "run_id": "a-run-1",
            "quality_status": "pending",
        },
        {
            "variant": "B",
            "resolution": "256x416",
            "sample_id": "repo-sample-1",
            "run_id": "b-run-1",
            "quality_status": "unreviewed",
        },
        {
            "variant": "B",
            "resolution": "256x416",
            "sample_id": "avatar:ttff-audio",
            "run_id": "b-measured-20",
            "quality_status": "pending",
        },
    ]
    enriched = enrich_gallery_entries_with_quality(
        entries,
        _canonical_quality_payload(),
    )

    assert enriched[0]["quality_status"] == "pass"
    assert enriched[0]["quality"]["review_scope"] == "automatic_only"
    assert enriched[0]["quality"]["manual_status"] == "pending"
    assert enriched[0]["quality"]["metrics"]["full_frame_ssim"]["mean"] == 0.95
    assert enriched[1]["quality_status"] == "fail"
    assert enriched[1]["diff_url"] == (
        "/api/runs/b-run-1/first-frame-diff.jpg?reference=a-run-1"
    )
    assert enriched[1]["diff_scope"] == "first_frame_absolute_rgb"
    assert enriched[2]["quality_status"] == "fail"
    assert enriched[2]["quality"]["review_scope"] == "canonical_resolution_aggregate"
    assert enriched[2]["quality"]["sample_count"] == 2
    assert "diff_url" not in enriched[2]


def test_first_frame_diff_is_generated_in_memory_without_artifacts(tmp_path):
    candidate = tmp_path / "candidate.jpg"
    reference = tmp_path / "reference.jpg"
    Image.new("RGB", (8, 6), (20, 30, 40)).save(candidate)
    Image.new("RGB", (8, 6), (10, 30, 40)).save(reference)

    payload = _first_frame_diff_jpeg(candidate, reference)

    assert payload.startswith(b"\xff\xd8")
    assert set(path.name for path in tmp_path.iterdir()) == {
        "candidate.jpg",
        "reference.jpg",
    }


@pytest.mark.skipif(not hasattr(flask, "Flask"), reason="real Flask is unavailable")
def test_gallery_loads_sibling_quality_report_and_diff_endpoint(tmp_path):
    repository = tmp_path / "repository"
    artifact_root = repository / "experiment_runs"
    gallery_root = repository / "gallery"
    reports = repository / "experiment-reports"
    gallery_root.mkdir(parents=True)
    reports.mkdir()
    for run_id, color in (("a-run-1", (10, 20, 30)), ("b-run-1", (40, 20, 30))):
        directory = artifact_root / run_id
        directory.mkdir(parents=True)
        Image.new("RGB", (8, 6), color).save(directory / "first-frame.jpg")
    (gallery_root / "canonical-single.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "variant": "B",
                        "resolution": "256x416",
                        "sample_id": "repo-sample-1",
                        "run_id": "b-run-1",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (reports / "canonical-quality.json").write_text(
        json.dumps(_canonical_quality_payload()), encoding="utf-8"
    )
    experiment_api = ExperimentApi(
        root=artifact_root,
        gallery_root=gallery_root,
        mask_model_dir=repository / "missing-mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda _payload: None,
    )
    app = flask.Flask(__name__)
    app.register_blueprint(experiment_api.blueprint())
    client = app.test_client()

    gallery_response = client.get("/api/gallery")
    assert gallery_response.status_code == 200
    entry = gallery_response.get_json()["entries"][0]
    assert entry["quality_status"] == "fail"
    assert entry["quality"]["metrics"]["lpips"]["mean"] == 0.18
    assert entry["diff_url"].endswith("?reference=a-run-1")

    diff_response = client.get(entry["diff_url"])
    assert diff_response.status_code == 200
    assert diff_response.mimetype == "image/jpeg"
    assert diff_response.headers["X-LiveAct-Diff-Scope"] == "first-frame-absolute-rgb"
    assert diff_response.headers["X-LiveAct-Diff-Gain"] == "4"


@pytest.mark.skipif(not hasattr(flask, "Flask"), reason="real Flask is unavailable")
def test_gallery_loads_independent_followup_quality_without_replacing_legacy(tmp_path):
    repository = tmp_path / "repository"
    artifact_root = repository / "experiment_runs"
    gallery_root = repository / "gallery"
    reports = repository / "experiment-reports"
    gallery_root.mkdir(parents=True)
    reports.mkdir()
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-followup",
    }
    for run_id, color in (("a-followup", (10, 20, 30)), ("j-run", (30, 20, 10))):
        directory = artifact_root / run_id
        directory.mkdir(parents=True)
        Image.new("RGB", (8, 6), color).save(directory / "first-frame.jpg")
    (gallery_root / "benchmark-browser-followup-256x416.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "variant": "J",
                        "resolution": "256x416",
                        "sample_id": "repo-sample-1",
                        "run_id": "j-run",
                        "metrics": {"provenance": clean},
                        "quality_status": "pending",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (reports / "canonical-quality-followup.json").write_text(
        json.dumps(_followup_quality_payload(provenance=clean)), encoding="utf-8"
    )
    experiment_api = ExperimentApi(
        root=artifact_root,
        gallery_root=gallery_root,
        mask_model_dir=repository / "missing-mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda _payload: None,
    )
    assert {path.name for path in experiment_api.quality_report_paths} == {
        "canonical-quality.json",
        "canonical-quality-followup.json",
        "canonical-quality-transition.json",
        "canonical-quality-transition-v2.json",
        "canonical-quality-transition-v3.json",
    }
    app = flask.Flask(__name__)
    app.register_blueprint(experiment_api.blueprint())
    entry = app.test_client().get("/api/gallery").get_json()["entries"][0]

    assert entry["source"] == "benchmark-browser-followup-256x416.json"
    assert entry["quality_status"] == "pass"
    assert entry["quality"]["source"] == "canonical-quality-followup.json"
    assert entry["quality"]["run_id"] == "j-run"
    assert entry["quality"]["provenance"] == {
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-followup",
    }


@pytest.mark.skipif(not hasattr(flask, "Flask"), reason="real Flask is unavailable")
def test_gallery_loads_o_quality_only_from_independent_transition_report(tmp_path):
    repository = tmp_path / "repository"
    artifact_root = repository / "experiment_runs"
    gallery_root = repository / "gallery"
    reports = repository / "experiment-reports"
    gallery_root.mkdir(parents=True)
    reports.mkdir()
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition",
    }
    (gallery_root / "benchmark-browser-transition-256x416.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "variant": "O",
                        "resolution": "256x416",
                        "sample_id": "repo-sample-1",
                        "run_id": "o-run",
                        "metrics": {"provenance": clean},
                        "quality_status": "pending",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (reports / "canonical-quality-transition.json").write_text(
        json.dumps(_transition_quality_payload(provenance=clean)), encoding="utf-8"
    )
    experiment_api = ExperimentApi(
        root=artifact_root,
        gallery_root=gallery_root,
        mask_model_dir=repository / "missing-mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda _payload: None,
    )
    app = flask.Flask(__name__)
    app.register_blueprint(experiment_api.blueprint())
    entry = app.test_client().get("/api/gallery").get_json()["entries"][0]

    assert entry["quality_status"] == "pass"
    assert entry["quality"]["source"] == "canonical-quality-transition.json"
    assert entry["quality"]["run_id"] == "o-run"
    assert entry["quality"]["metrics"]["bootstrap_boundary_flicker"] == {
        "status": "ok",
        "mean": 0.003,
        "p95": 0.006,
        "unit": "normalized_mae_excess",
    }
    assert entry["quality"]["metrics"]["static_background_drift"] == {
        "status": "ok",
        "mean": 0.002,
        "p95": 0.004,
        "unit": "normalized_mae",
    }


@pytest.mark.skipif(not hasattr(flask, "Flask"), reason="real Flask is unavailable")
def test_gallery_loads_p_quality_only_from_transition_v2_report(tmp_path):
    repository = tmp_path / "repository"
    artifact_root = repository / "experiment_runs"
    gallery_root = repository / "gallery"
    reports = repository / "experiment-reports"
    gallery_root.mkdir(parents=True)
    reports.mkdir()
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v2",
    }
    (gallery_root / "benchmark-browser-transition-v2-256x416.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "variant": "P",
                        "resolution": "256x416",
                        "sample_id": "repo-sample-1",
                        "run_id": "p-run",
                        "metrics": {"provenance": clean},
                        "quality_status": "pending",
                    },
                    {
                        "variant": "O",
                        "resolution": "256x416",
                        "sample_id": "repo-sample-1",
                        "run_id": "o-transition-v2",
                        "metrics": {"provenance": clean},
                        "quality_status": "pending",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    (reports / "canonical-quality-transition-v2.json").write_text(
        json.dumps(_transition_v2_quality_payload(provenance=clean)),
        encoding="utf-8",
    )
    experiment_api = ExperimentApi(
        root=artifact_root,
        gallery_root=gallery_root,
        mask_model_dir=repository / "missing-mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda _payload: None,
    )
    app = flask.Flask(__name__)
    app.register_blueprint(experiment_api.blueprint())
    entries = app.test_client().get("/api/gallery").get_json()["entries"]
    by_variant = {entry["variant"]: entry for entry in entries}

    assert by_variant["P"]["quality_status"] == "pass"
    assert by_variant["P"]["quality"]["source"] == (
        "canonical-quality-transition-v2.json"
    )
    assert by_variant["P"]["quality"]["run_id"] == "p-run"
    assert "quality" not in by_variant["O"]


@pytest.mark.skipif(not hasattr(flask, "Flask"), reason="real Flask is unavailable")
def test_gallery_loads_q_quality_only_from_transition_v3_report(tmp_path):
    repository = tmp_path / "repository"
    artifact_root = repository / "experiment_runs"
    gallery_root = repository / "gallery"
    reports = repository / "experiment-reports"
    gallery_root.mkdir(parents=True)
    reports.mkdir()
    clean = {
        "status": "ok",
        "git_revision": "f" * 40,
        "git_dirty": False,
        "model_revision": "liveact-transition-v3",
    }
    (gallery_root / "benchmark-browser-transition-v3-256x416.json").write_text(
        json.dumps(
            {
                "entries": [
                    {
                        "variant": variant,
                        "resolution": "256x416",
                        "sample_id": "repo-sample-1",
                        "run_id": run_id,
                        "metrics": {"provenance": clean},
                        "quality_status": "pending",
                    }
                    for variant, run_id in (
                        ("Q", "q-run"),
                        ("P", "p-transition-v3"),
                    )
                ]
            }
        ),
        encoding="utf-8",
    )
    (reports / "canonical-quality-transition-v3.json").write_text(
        json.dumps(_transition_v3_quality_payload(provenance=clean)),
        encoding="utf-8",
    )
    experiment_api = ExperimentApi(
        root=artifact_root,
        gallery_root=gallery_root,
        mask_model_dir=repository / "missing-mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=lambda _payload: None,
    )
    app = flask.Flask(__name__)
    app.register_blueprint(experiment_api.blueprint())
    entries = app.test_client().get("/api/gallery").get_json()["entries"]
    by_variant = {entry["variant"]: entry for entry in entries}
    assert by_variant["Q"]["quality_status"] == "pass"
    assert by_variant["Q"]["quality"]["source"] == (
        "canonical-quality-transition-v3.json"
    )
    assert "quality" not in by_variant["P"]


def test_browser_benchmark_rejects_mixed_config_and_missing_sample(tmp_path):
    payload = _batch_payload(tmp_path)
    config_path = tmp_path / "measured-19" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["seed"] = 7
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="same variant/resolution/seed/mask/prompt"):
        build_browser_benchmark_summary(payload, tmp_path)

    config["seed"] = 42
    config_path.write_text(json.dumps(config), encoding="utf-8")
    (tmp_path / "measured-19" / "browser-metrics.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one browser-metrics"):
        build_browser_benchmark_summary(payload, tmp_path)


def test_browser_benchmark_rejects_mixed_audio(tmp_path):
    payload = _batch_payload(tmp_path)
    (tmp_path / "measured-19" / "input_audio.wav").write_bytes(b"different audio")
    with pytest.raises(ValueError, match="same variant/resolution/seed/mask/prompt/audio"):
        build_browser_benchmark_summary(payload, tmp_path)


def test_browser_benchmark_requires_every_measured_run_to_be_hot(tmp_path):
    payload = _batch_payload(tmp_path)
    browser_path = tmp_path / "measured-0" / "browser-metrics.json"
    browser = json.loads(browser_path.read_text(encoding="utf-8"))
    browser[0]["cold"] = True
    browser_path.write_text(json.dumps(browser), encoding="utf-8")
    with pytest.raises(ValueError, match="20 measured browser runs.*cold=false"):
        build_browser_benchmark_summary(payload, tmp_path)


def test_browser_benchmark_groups_and_validates_first_frame_audio_mode(tmp_path):
    payload = _batch_payload(tmp_path)
    for run in payload["runs"]:
        config_path = tmp_path / run["run_id"] / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["first_frame_audio_mode"] = "unmuted-short-lookahead"
        config_path.write_text(json.dumps(config), encoding="utf-8")

    summary = build_browser_benchmark_summary(payload, tmp_path)
    group = summary["resolutions"]["256x416"]
    cell = group["variants"]["E"]
    assert summary["protocol"]["aggregation_key"] == [
        "variant",
        "first_frame_audio_mode",
        "browser_audio_mode",
        "kv_active_range",
        "chunk_schedule",
    ]
    assert group["benchmark_key"] == (
        "E:unmuted-short-lookahead:silent_benchmark:kv_active_range=true"
    )
    assert cell["first_frame_audio_mode"] == "unmuted-short-lookahead"
    assert cell["browser_audio_mode"] == "silent_benchmark"
    assert cell["kv_active_range"] is True

    config_path = tmp_path / "measured-19" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["first_frame_audio_mode"] = "unmuted-lookahead4"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="first-frame audio mode"):
        build_browser_benchmark_summary(payload, tmp_path)


def test_browser_benchmark_rejects_non_silent_mixed_audio_mode_and_mixed_kv(tmp_path):
    payload = _batch_payload(tmp_path)
    config_path = tmp_path / "measured-19" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["browser_audio_mode"] = "uploaded_audio_master"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="require browser_audio_mode=silent_benchmark"):
        build_browser_benchmark_summary(payload, tmp_path)

    config["browser_audio_mode"] = "silent_benchmark"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    browser_path = tmp_path / "measured-19" / "browser-metrics.json"
    browser = json.loads(browser_path.read_text(encoding="utf-8"))
    browser[0]["audio_mode"] = "uploaded_audio_master"
    browser_path.write_text(json.dumps(browser), encoding="utf-8")
    with pytest.raises(ValueError, match="sample audio_mode disagrees"):
        build_browser_benchmark_summary(payload, tmp_path)

    browser[0]["audio_mode"] = "silent_benchmark"
    browser_path.write_text(json.dumps(browser), encoding="utf-8")
    config["kv_active_range"] = False
    config_path.write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="kv_active_range"):
        build_browser_benchmark_summary(payload, tmp_path)


def test_run_route_requires_silent_mode_only_for_formal_browser_batch(
    tmp_path, monkeypatch
):
    if not hasattr(flask, "Flask"):
        pytest.skip("real Flask is required for route integration")
    from liveact_experiments.masking import MaskRecord

    root = tmp_path / "runs"
    root.mkdir()
    avatar = tmp_path / "avatar.png"
    mask = tmp_path / "mask.png"
    avatar.write_bytes(b"avatar")
    mask.write_bytes(b"mask")
    submitted = []
    api = ExperimentApi(
        root=root,
        gallery_root=tmp_path / "gallery",
        mask_model_dir=tmp_path / "mask-model",
        engine_resolution=(256, 416),
        engine_world_size=1,
        submit_run=submitted.append,
    )
    mask_record = MaskRecord(
        avatar_id="avatar-1",
        image_sha256="avatar-sha",
        model_id="model",
        model_revision="revision",
        method="test",
        status="ready",
        revision=1,
        width=256,
        height=416,
        coverage=1.0,
        prepare_ms=0.0,
        original_path=str(avatar),
        auto_mask_path=str(mask),
        edited_mask_path=str(mask),
        overlay_path=str(avatar),
    )
    monkeypatch.setattr(api.mask_manager, "get", lambda _avatar_id: mask_record)
    app = flask.Flask(__name__)
    app.register_blueprint(api.blueprint())
    client = app.test_client()

    audio_payload = b"RIFF-test-audio"
    prepared = client.post(
        "/api/audios",
        data={"audio": (io.BytesIO(audio_payload), "input.wav")},
        content_type="multipart/form-data",
    )
    assert prepared.status_code == 201
    prepared_audio = prepared.get_json()["audio"]
    audio_id = prepared_audio["audio_id"]
    assert prepared_audio["sha256"] == hashlib.sha256(audio_payload).hexdigest()
    duplicate = client.post(
        "/api/audios",
        data={"audio": (io.BytesIO(audio_payload), "renamed.wav")},
        content_type="multipart/form-data",
    )
    assert duplicate.status_code == 200
    assert duplicate.get_json()["created"] is False
    assert duplicate.get_json()["audio"]["audio_id"] == audio_id

    def post_run(
        *,
        batch_id=None,
        audio_mode="uploaded_audio_master",
        use_audio_id=False,
    ):
        data = {
            "avatar_id": "avatar-1",
            "mask_revision": "1",
            "variant": "A",
            "resolution": "256x416",
            "browser_audio_mode": audio_mode,
            "kv_active_range": "true",
        }
        if use_audio_id:
            data["audio_id"] = audio_id
        else:
            data["audio"] = (io.BytesIO(audio_payload), "input.wav")
        if batch_id is not None:
            data.update(
                {
                    "browser_benchmark_id": batch_id,
                    "browser_benchmark_phase": "warmup",
                    "browser_benchmark_index": "0",
                }
            )
        return client.post("/api/runs", data=data, content_type="multipart/form-data")

    rejected = post_run(batch_id="formal-batch")
    assert rejected.status_code == 400
    assert "prepared audio_id" in rejected.get_json()["error"]
    assert not submitted

    live = post_run()
    assert live.status_code == 202
    live_config = json.loads(
        (root / live.get_json()["run_id"] / "config.json").read_text(encoding="utf-8")
    )
    assert live_config["browser_benchmark"] is None
    assert live_config["browser_audio_mode"] == "uploaded_audio_master"

    formal = post_run(
        batch_id="formal-batch",
        audio_mode="silent_benchmark",
        use_audio_id=True,
    )
    assert formal.status_code == 202
    formal_config = json.loads(
        (root / formal.get_json()["run_id"] / "config.json").read_text(encoding="utf-8")
    )
    assert formal_config["browser_benchmark"]["client_id"] == "formal-batch"
    assert formal_config["browser_audio_mode"] == "silent_benchmark"
    assert formal_config["audio_id"] == audio_id
    assert formal_config["audio_sha256"] == audio_id
    assert (root / formal.get_json()["run_id"] / "input_audio.wav").read_bytes() == audio_payload

    missing = client.post(
        "/api/runs",
        data={
            "audio_id": "0" * 64,
            "avatar_id": "avatar-1",
            "mask_revision": "1",
            "variant": "A",
            "resolution": "256x416",
        },
    )
    assert missing.status_code == 404

    ambiguous = client.post(
        "/api/runs",
        data={
            "audio_id": audio_id,
            "audio": (io.BytesIO(audio_payload), "input.wav"),
            "avatar_id": "avatar-1",
            "mask_revision": "1",
            "variant": "A",
            "resolution": "256x416",
        },
        content_type="multipart/form-data",
    )
    assert ambiguous.status_code == 400
    assert "mutually exclusive" in ambiguous.get_json()["error"]


def test_browser_benchmark_rejects_tampered_hls_alignment_artifact(tmp_path):
    payload = _batch_payload(tmp_path)
    browser_path = tmp_path / "measured-19" / "browser-metrics.json"
    browser = json.loads(browser_path.read_text(encoding="utf-8"))
    browser[0]["hls_initial_alignment_ms"] = -1
    browser_path.write_text(json.dumps(browser), encoding="utf-8")
    with pytest.raises(ValueError, match="persisted hls_initial_alignment_ms"):
        build_browser_benchmark_summary(payload, tmp_path)
