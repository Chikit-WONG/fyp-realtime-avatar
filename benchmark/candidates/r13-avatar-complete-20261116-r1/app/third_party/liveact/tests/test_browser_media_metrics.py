import pytest

flask = pytest.importorskip("flask")
if not hasattr(flask, "Flask"):
    pytest.skip("real Flask is required for web API helpers", allow_module_level=True)

from liveact_experiments.web_api import (
    normalize_browser_metric_sample,
    upsert_browser_metric_sample,
)


BASE = {
    "sample_id": "primary",
    "click_epoch_ms": 1000.0,
    "jpeg_received_epoch_ms": 1200.0,
    "first_paint_epoch_ms": 1250.0,
    "decode_ms": 20.0,
    "paint_ms": 30.0,
    "clock": {"offset_ms": 0.0, "uncertainty_ms": 2.0},
    "audio_mode": "uploaded_audio_master",
}


def test_late_audio_update_upserts_without_duplicating_ttff_sample():
    samples, updated = upsert_browser_metric_sample([], BASE)
    assert updated is False
    assert samples[0]["browser_ttff_ms"] == 250.0

    samples, updated = upsert_browser_metric_sample(samples, {
        "sample_id": "primary",
        "update_existing": True,
        "click_epoch_ms": 1000.0,
        "first_paint_epoch_ms": 1250.0,
        "audio_playback_start_epoch_ms": 1310.0,
        "audio_playback_start_ms": 310.0,
        "audio_sensitive_segment_ready_epoch_ms": 1700.0,
        "audio_sensitive_segment_ready_ms": 700.0,
        "audio_sensitive_first_frame_excluded": True,
        "audio_sensitive_claim_scope": "first_continuous_audio_conditioned_chunk",
        "hls_initial_alignment_ms": 3342.678,
    })

    assert updated is True
    assert len(samples) == 1
    assert samples[0]["browser_ttff_ms"] == 250.0
    assert samples[0]["audio_playback_start_ms"] == 310.0
    assert samples[0]["audio_sensitive_first_frame_excluded"] is True
    assert samples[0]["hls_initial_alignment_ms"] == pytest.approx(3342.678)


@pytest.mark.parametrize(
    "value",
    [True, -0.01, float("nan"), float("inf"), "not-a-number"],
)
def test_hls_initial_alignment_rejects_untrusted_values(value):
    previous = normalize_browser_metric_sample(BASE)
    with pytest.raises(ValueError, match="hls_initial_alignment_ms"):
        normalize_browser_metric_sample(
            {"hls_initial_alignment_ms": value},
            previous=previous,
        )


def test_hls_initial_alignment_is_late_uploaded_audio_evidence_and_immutable():
    with pytest.raises(ValueError, match="late media update"):
        normalize_browser_metric_sample({**BASE, "hls_initial_alignment_ms": 10.0})

    silent = normalize_browser_metric_sample({**BASE, "audio_mode": "silent_benchmark"})
    with pytest.raises(ValueError, match="uploaded_audio_master"):
        normalize_browser_metric_sample(
            {"hls_initial_alignment_ms": 10.0},
            previous=silent,
        )

    samples, _ = upsert_browser_metric_sample([], BASE)
    samples, updated = upsert_browser_metric_sample(samples, {
        "sample_id": "primary",
        "update_existing": True,
        "hls_initial_alignment_ms": 10.0,
    })
    assert updated is True
    assert samples[0]["hls_initial_alignment_ms"] == 10.0
    with pytest.raises(ValueError, match="cannot be cleared or rewritten"):
        upsert_browser_metric_sample(samples, {
            "sample_id": "primary",
            "update_existing": True,
            "hls_initial_alignment_ms": 20.0,
        })


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("audio_video_max_drift_ms", True),
        ("audio_video_max_drift_ms", -0.01),
        ("audio_video_max_drift_ms", float("nan")),
        ("audio_video_max_drift_ms", float("inf")),
        ("audio_video_hard_corrections", True),
        ("audio_video_hard_corrections", -1),
        ("audio_video_hard_corrections", 1.5),
        ("audio_video_hard_corrections", float("inf")),
    ],
)
def test_audio_video_sync_metrics_reject_untrusted_types(field, value):
    previous = normalize_browser_metric_sample(BASE)
    payload = {
        "hls_initial_alignment_ms": 10.0,
        "audio_video_max_drift_ms": 0.0,
        "audio_video_hard_corrections": 0,
    }
    payload[field] = value
    with pytest.raises(ValueError):
        normalize_browser_metric_sample(payload, previous=previous)


def test_audio_video_sync_metrics_are_nullable_and_require_successful_uploaded_hls():
    initial = normalize_browser_metric_sample(BASE)
    assert initial["audio_video_max_drift_ms"] is None
    assert initial["audio_video_hard_corrections"] is None

    aligned = normalize_browser_metric_sample(
        {
            "hls_initial_alignment_ms": 10.0,
            "audio_video_max_drift_ms": 12.5,
            "audio_video_hard_corrections": 1,
        },
        previous=initial,
    )
    assert aligned["audio_video_max_drift_ms"] == 12.5
    assert aligned["audio_video_hard_corrections"] == 1

    silent = normalize_browser_metric_sample({**BASE, "audio_mode": "silent_benchmark"})
    with pytest.raises(ValueError, match="aligned uploaded_audio_master"):
        normalize_browser_metric_sample(
            {
                "audio_video_max_drift_ms": 0.0,
                "audio_video_hard_corrections": 0,
            },
            previous=silent,
        )


def test_audio_start_is_derived_from_authoritative_timestamps():
    with pytest.raises(ValueError, match="disagrees"):
        normalize_browser_metric_sample({
            **BASE,
            "audio_playback_start_epoch_ms": 1300.0,
            "audio_playback_start_ms": 50.0,
        })


def test_media_update_requires_existing_primary_sample():
    with pytest.raises(ValueError, match="exactly one"):
        upsert_browser_metric_sample([], {
            **BASE,
            "update_existing": True,
        })


def test_first_frame_inline_transport_is_validated_and_persisted():
    sample = normalize_browser_metric_sample({
        **BASE,
        "first_frame_transport": "sse_inline_base64",
        "first_frame_transport_bytes": 12345,
        "first_frame_transport_ms": 1.25,
        "first_frame_inline_base64_chars": 16460,
    })
    assert sample["first_frame_transport"] == "sse_inline_base64"
    assert sample["first_frame_transport_bytes"] == 12345
    assert sample["first_frame_transport_ms"] == 1.25
    assert sample["first_frame_inline_base64_chars"] == 16460


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"first_frame_transport": "data_url"}, "unsupported"),
        (
            {
                "first_frame_transport": "sse_inline_base64",
                "first_frame_transport_ms": 1.0,
                "first_frame_inline_base64_chars": 20,
            },
            "byte count",
        ),
        (
            {
                "first_frame_transport": "sse_inline_base64",
                "first_frame_transport_bytes": 10,
                "first_frame_transport_ms": 1.0,
            },
            "base64 character count",
        ),
        (
            {
                "first_frame_transport": "url_fetch",
                "first_frame_transport_bytes": 10,
            },
            "duration",
        ),
    ],
)
def test_invalid_first_frame_transport_metrics_are_rejected(patch, message):
    with pytest.raises(ValueError, match=message):
        normalize_browser_metric_sample({**BASE, **patch})


def test_browser_metrics_explicitly_reject_the_inline_base64_payload():
    with pytest.raises(ValueError, match="must not be persisted"):
        normalize_browser_metric_sample({
            **BASE,
            "inline_jpeg_base64": "do-not-write-this",
        })


def test_complete_use_and_preparation_costs_are_late_persisted_without_changing_ttff():
    initial = normalize_browser_metric_sample(BASE)
    completed = normalize_browser_metric_sample(
        {
            "run_completed_epoch_ms": 6000.0,
            "first_complete_use_ms": 5000.0,
            "avatar_upload_to_ready_ms": 1400.0,
            "mask_model_prepare_ms": 900.0,
            "static_prepare_ms": 700.0,
            "variant_prepare_ms": 1100.0,
            "cold": False,
            "compile_shape_ms": {"1": 120.0, "5": 240.0},
        },
        previous=initial,
    )
    assert completed["browser_ttff_ms"] == 250.0
    assert completed["first_complete_use_ms"] == 5000.0
    assert completed["static_prepare_ms"] == 700.0
    assert completed["variant_prepare_ms"] == 1100.0
    assert completed["cold"] is False
    assert completed["compile_shape_ms"] == {"1": 120.0, "5": 240.0}

    with pytest.raises(ValueError, match="cannot be cleared or rewritten"):
        normalize_browser_metric_sample(
            {"run_completed_epoch_ms": 6100.0}, previous=completed
        )


@pytest.mark.parametrize(
    "patch",
    [
        {"run_completed_epoch_ms": 1200.0, "first_complete_use_ms": 200.0},
        {"run_completed_epoch_ms": 6000.0, "first_complete_use_ms": 10.0},
        {"first_complete_use_ms": 5000.0},
        {"cold": "false"},
        {"compile_shape_ms": []},
        {"compile_shape_ms": {"1": -1.0}},
        {"compile_shape_ms": {"1": None}},
    ],
)
def test_complete_use_and_preparation_schema_rejects_invalid_values(patch):
    with pytest.raises(ValueError):
        normalize_browser_metric_sample({**BASE, **patch})


def test_transport_failure_preserves_initial_alignment_but_removes_sync_claims():
    initial = normalize_browser_metric_sample(BASE)
    aligned = normalize_browser_metric_sample(
        {
            "hls_initial_alignment_ms": 10.0,
            "audio_video_max_drift_ms": 12.5,
            "audio_video_hard_corrections": 1,
        },
        previous=initial,
    )
    failed = normalize_browser_metric_sample(
        {
            "hls_transport_failed": True,
            "audio_video_max_drift_ms": None,
            "audio_video_hard_corrections": None,
        },
        previous=aligned,
    )
    assert failed["hls_initial_alignment_ms"] == 10.0
    assert failed["hls_transport_failed"] is True
    assert failed["audio_video_max_drift_ms"] is None
    assert failed["audio_video_hard_corrections"] is None

    with pytest.raises(ValueError, match="cannot be cleared"):
        normalize_browser_metric_sample(
            {"hls_transport_failed": False}, previous=failed
        )
    with pytest.raises(ValueError, match="aligned uploaded_audio_master"):
        normalize_browser_metric_sample(
            {
                "hls_transport_failed": True,
                "audio_video_max_drift_ms": 1.0,
                "audio_video_hard_corrections": 0,
            },
            previous=aligned,
        )
