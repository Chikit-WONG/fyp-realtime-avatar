import numpy as np
import pytest

from liveact_experiments.quality import (
    NOT_AVAILABLE,
    bootstrap_boundary_flicker,
    edge_ring_difference,
    evaluate_quality,
    first_completion_boundary_flicker,
    full_frame_ssim,
    mask_edge_ring,
    outside_roi_drift,
    static_background_drift,
)


def test_full_frame_ssim_is_per_frame_one_for_identical_and_lower_for_damage():
    reference = np.zeros((3, 16, 16, 3), dtype=np.uint8)
    reference[:, 4:12, 4:12] = 180
    identical = full_frame_ssim(reference, reference)
    assert identical.per_frame == pytest.approx((1.0, 1.0, 1.0))
    assert identical.mean == pytest.approx(1.0)

    damaged = reference.copy()
    damaged[1, :, :, :] = 255 - damaged[1, :, :, :]
    result = full_frame_ssim(reference, damaged)
    assert len(result.per_frame) == 3
    assert result.per_frame[0] == pytest.approx(1.0)
    assert result.per_frame[1] < 0.5
    assert result.mean < 1.0


def test_full_frame_ssim_rejects_cross_resolution_comparison():
    with pytest.raises(ValueError, match="shapes differ"):
        full_frame_ssim(np.zeros((8, 8, 3)), np.zeros((9, 8, 3)))


def test_outside_roi_drift_ignores_person_changes_but_detects_background_changes():
    reference = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    person_mask = np.zeros((8, 8), dtype=np.float32)
    person_mask[2:6, 2:6] = 1.0

    person_only = reference.copy()
    person_only[:, 2:6, 2:6] = 255
    assert outside_roi_drift(reference, person_only, person_mask).mean == pytest.approx(0.0)

    changed_background = person_only.copy()
    changed_background[:, 0, :] = 255
    assert outside_roi_drift(reference, changed_background, person_mask).mean > 0.0


def test_static_background_drift_uses_uploaded_frame_not_generated_baseline():
    uploaded = np.zeros((8, 8, 3), dtype=np.uint8)
    candidate = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    mask = np.zeros((8, 8), dtype=np.float32)
    mask[2:6, 2:6] = 1.0
    candidate[:, 2:6, 2:6] = 255
    assert static_background_drift(uploaded, candidate, mask).mean == pytest.approx(0.0)
    candidate[:, 0, :] = 64
    result = static_background_drift(uploaded, candidate, mask)
    assert result.mean > 0.0
    assert result.details["reference"] == "uploaded_avatar_after_inference_transform"


def test_all_white_mask_makes_outside_drift_explicitly_not_available():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    result = outside_roi_drift(frame, frame, np.ones((8, 8), dtype=np.float32))
    assert result.status == NOT_AVAILABLE
    assert result.mean is None
    assert "no outside-ROI" in result.reason

    ring_result = edge_ring_difference(frame, frame, np.ones((8, 8), dtype=np.float32))
    assert ring_result.status == NOT_AVAILABLE
    assert "no measurable edge ring" in ring_result.reason


def test_edge_ring_difference_only_scores_mask_boundary():
    reference = np.zeros((1, 12, 12, 3), dtype=np.uint8)
    mask = np.zeros((12, 12), dtype=np.float32)
    mask[3:9, 3:9] = 1.0
    ring = mask_edge_ring(mask, frames=1, height=12, width=12, radius=1)[0].astype(bool)

    away = reference.copy()
    away[:, 0, 0] = 255
    assert edge_ring_difference(reference, away, mask, radius=1).mean == pytest.approx(0.0)

    on_ring = reference.copy()
    on_ring[0, ring] = 255
    assert edge_ring_difference(reference, on_ring, mask, radius=1).mean == pytest.approx(1.0)


def test_boundary_flicker_is_zero_for_smooth_motion_and_detects_join_flash():
    smooth = np.stack(
        [np.full((8, 8, 3), value, dtype=np.uint8) for value in (0, 10, 20, 30, 40, 50)]
    )
    smooth_result = first_completion_boundary_flicker(smooth, boundary_frame=1)
    assert smooth_result.mean == pytest.approx(0.0)

    flashed = smooth.copy()
    flashed[1] = 255
    flashed_result = first_completion_boundary_flicker(flashed, boundary_frame=1)
    assert flashed_result.mean > 0.5
    assert flashed_result.details["boundary_transition"] > flashed_result.details["baseline_median"]


def test_bootstrap_boundary_flicker_checks_every_six_micro_join_without_cross_contamination():
    boundaries = (1, 5, 9, 13, 17, 21)
    values = [0]
    for frame in range(1, 30):
        values.append(values[-1] + (20 if frame in boundaries else 1))
    video = np.stack(
        [np.full((8, 8, 3), value, dtype=np.uint8) for value in values]
    )

    result = bootstrap_boundary_flicker(video, boundary_frames=boundaries)

    assert result.status == "ok"
    assert len(result.per_frame) == 6
    assert all(value > 0.0 for value in result.per_frame)
    assert result.details["boundary_frames"] == list(boundaries)
    assert result.details["boundary_count"] == 6
    for item in result.details["boundaries"]:
        assert item["boundary_frame"] in boundaries
        assert not set(item["baseline_frames"]).intersection(boundaries)
    assert result.details["boundaries"][0]["baseline_frames"] == [2, 3, 4]
    assert result.details["boundaries"][-1]["baseline_frames"] == [22, 23, 24, 25, 26]


def test_bootstrap_boundary_flicker_marks_truncated_video_unavailable():
    video = np.zeros((21, 8, 8, 3), dtype=np.uint8)
    result = bootstrap_boundary_flicker(
        video, boundary_frames=(1, 5, 9, 13, 17, 21)
    )
    assert result.status == NOT_AVAILABLE
    assert "21" in result.reason


def test_quality_evaluation_marks_optional_and_mask_metrics_na_when_not_requested():
    video = np.zeros((4, 8, 8, 3), dtype=np.uint8)
    result = evaluate_quality(video, video, enable_lpips=False, mask=None)
    payload = result.to_dict()
    assert payload["metrics"]["full_frame_ssim"]["status"] == "ok"
    assert payload["metrics"]["lpips"]["status"] == NOT_AVAILABLE
    assert payload["metrics"]["outside_roi_drift"]["status"] == NOT_AVAILABLE
    assert payload["metrics"]["edge_ring_difference"]["status"] == NOT_AVAILABLE
    assert "bootstrap_boundary_flicker" not in payload["metrics"]
    assert "static_background_drift" not in payload["metrics"]


def test_quality_evaluation_only_adds_bootstrap_metric_when_requested():
    video = np.zeros((30, 8, 8, 3), dtype=np.uint8)
    boundaries = (1, 5, 9, 13, 17, 21)
    result = evaluate_quality(
        video,
        video,
        enable_lpips=False,
        mask=None,
        boundary_frame=1,
        boundary_frames=boundaries,
    )
    payload = result.to_dict()
    assert payload["schema_version"] == 1
    metric = payload["metrics"]["bootstrap_boundary_flicker"]
    assert metric["details"]["boundary_frames"] == list(boundaries)
    assert len(metric["per_frame"]) == 6
    assert payload["metrics"]["first_completion_boundary_flicker"]["details"][
        "baseline_transition_count"
    ] == 3
