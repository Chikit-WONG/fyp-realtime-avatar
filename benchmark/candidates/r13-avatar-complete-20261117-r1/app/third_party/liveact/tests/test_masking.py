import time

import numpy as np
import pytest
from PIL import Image

from liveact_experiments.masking import (
    ROI_BUCKETS_V2,
    _primary_subject_alpha,
    build_mask_profiles,
    build_mask_profiles_with_diagnostics,
    choose_roi,
    mask_cache_key,
    mask_profile_diagnostics,
)


def test_primary_subject_opencv_matches_no_dependency_fallback():
    alpha = np.zeros((96, 80), dtype=np.float32)
    alpha[25:92, 4:74] = 0.85
    alpha[20:26, 37:43] = 0.3
    alpha[3:7, 68:72] = 1.0

    accelerated, accelerated_diagnostics = _primary_subject_alpha(
        alpha,
        prefer_cv2=True,
    )
    fallback, fallback_diagnostics = _primary_subject_alpha(
        alpha,
        prefer_cv2=False,
    )

    np.testing.assert_array_equal(accelerated, fallback)
    for field in (
        "status",
        "reason",
        "component_count",
        "removed_component_count",
        "retained_pixels",
        "removed_pixels",
        "subject_seed_pixels",
    ):
        assert accelerated_diagnostics[field] == fallback_diagnostics[field]
    assert fallback_diagnostics["component_backend"] == "python"


def test_primary_subject_retains_detached_confident_hand_but_removes_speckle():
    alpha = np.zeros((416, 256), dtype=np.float32)
    alpha[90:400, 35:220] = 0.9
    # A detached 12x12 component is large enough to be a hand/accessory.
    alpha[180:192, 226:238] = 0.9
    # A tiny high-confidence island remains noise.
    alpha[8:11, 120:123] = 1.0

    cleaned, diagnostics = _primary_subject_alpha(alpha, prefer_cv2=False)

    assert cleaned[180:192, 226:238].min() > 0.0
    assert cleaned[8:11, 120:123].max() == 0.0
    assert diagnostics["retained_component_count"] == 2
    assert diagnostics["removed_component_count"] == 1
    assert diagnostics["retained_component_pixels"] == [57350, 144]
    assert diagnostics["removed_component_pixels"] == [9]


def test_border_strip_profile_production_mask_uses_fast_component_path():
    pytest.importorskip("cv2")
    alpha = np.zeros((720, 416), dtype=np.float32)
    alpha[170:, 16:400] = 0.9
    alpha[10:14, 200:204] = 1.0

    started = time.perf_counter()
    profiles, diagnostics = build_mask_profiles_with_diagnostics(
        alpha,
        profile="border_strip_v3",
    )
    elapsed = time.perf_counter() - started

    assert diagnostics["component_backend"] == "opencv"
    assert diagnostics["removed_component_count"] == 1
    assert profiles["compute"].shape == alpha.shape
    # Native labeling/filtering is normally well below 100 ms; two seconds is
    # deliberately loose for busy shared CI while still catching the former
    # tens-of-seconds Python BFS regression.
    assert elapsed < 2.0


def test_v2_roi_buckets_are_curated_not_a_cartesian_graph_explosion():
    assert len(ROI_BUCKETS_V2[(416, 720)]) == 7
    assert len(ROI_BUCKETS_V2[(256, 416)]) == 7
    assert (39, 26) in ROI_BUCKETS_V2[(416, 720)]
    assert (24, 16) in ROI_BUCKETS_V2[(256, 416)]
    assert (25, 16) in ROI_BUCKETS_V2[(256, 416)]


def test_full_white_mask_is_the_safe_full_frame_fallback():
    roi = choose_roi(np.ones((720, 416), dtype=np.float32), width=416, height=720)
    assert roi.full_frame
    assert (roi.token_height, roi.token_width) == (45, 26)
    assert roi.coverage == 1.0


def test_small_person_chooses_smallest_bucket_with_two_cell_halo():
    alpha = np.zeros((416, 256), dtype=np.float32)
    alpha[130:240, 90:165] = 1.0
    roi = choose_roi(alpha, width=256, height=416)
    assert (roi.token_height, roi.token_width) in {
        (13, 8), (17, 11), (21, 13), (26, 16)
    }
    assert roi.x0 <= 90 - 32
    assert roi.y0 <= 130 - 32
    assert roi.x1 >= 165 + 32
    assert roi.y1 >= 240 + 32


def test_independent_buckets_can_remove_top_rows_without_shrinking_width():
    alpha = np.zeros((416, 256), dtype=np.float32)
    alpha[96:, :232] = 1.0
    legacy = choose_roi(
        alpha,
        width=256,
        height=416,
        halo_cells=1,
        strategy="paired_bucket_v1",
    )
    independent = choose_roi(
        alpha,
        width=256,
        height=416,
        halo_cells=1,
        strategy="independent_bucket_v2",
    )
    assert legacy.full_frame
    assert independent.token_width == 16
    assert independent.token_height == 21
    assert independent.y0 > 0
    assert independent.coverage == 21 / 26


def test_independent_bucket_keeps_one_row_saving_for_a_25_row_safe_envelope():
    alpha = np.zeros((416, 256), dtype=np.float32)
    # Token rows 2..25 plus one halo row require exactly 25 rows.  Skipping
    # this fixed shape would unnecessarily fall back to the full 26-row grid.
    alpha[32:, :] = 1.0
    roi = choose_roi(
        alpha,
        width=256,
        height=416,
        halo_cells=1,
        strategy="independent_bucket_v2",
    )
    assert (roi.token_height, roi.token_width) == (25, 16)
    assert roi.y0 == 16
    assert roi.y1 == 416
    assert not roi.full_frame
    assert roi.coverage == 25 / 26


def test_roi_origin_is_token_aligned_and_contains_the_full_safety_envelope():
    alpha = np.zeros((416, 256), dtype=np.float32)
    alpha[83:311, 51:199] = 1.0
    roi = choose_roi(
        alpha,
        width=256,
        height=416,
        halo_cells=1,
        strategy="independent_bucket_v2",
    )
    assert roi.x0 % 16 == roi.y0 % 16 == 0
    assert roi.x1 % 16 == roi.y1 % 16 == 0
    assert roi.x0 <= (51 // 16 - 1) * 16
    assert roi.y0 <= (83 // 16 - 1) * 16
    assert roi.x1 >= (198 // 16 + 2) * 16
    assert roi.y1 >= (310 // 16 + 2) * 16


def test_motion_safe_profile_separates_compute_and_composite_envelopes():
    alpha = np.zeros((160, 160), dtype=np.float32)
    alpha[64:96, 64:96] = 1.0
    profiles = build_mask_profiles(alpha, profile="motion_safe_v2")
    assert set(profiles) == {"semantic", "compute", "lock", "composite"}
    # The ROI selector adds a separate 16 px halo to compute; the raw latent
    # lock profile is deliberately wider than the pre-halo compute alpha.
    assert profiles["lock"].sum() > profiles["compute"].sum()
    assert profiles["compute"].sum() > profiles["composite"].sum()
    assert profiles["composite"].sum() > profiles["semantic"].sum()
    assert profiles["compute"][80, 80] == 1.0
    assert profiles["compute"][0, 0] == 0.0


def test_suspicious_tiny_mask_fails_closed_to_full_frame_generation():
    alpha = np.zeros((128, 128), dtype=np.float32)
    alpha[60:64, 60:64] = 1.0
    diagnostics = mask_profile_diagnostics(alpha)
    profiles = build_mask_profiles(alpha, profile="motion_safe_v2")
    assert diagnostics["status"] == "fallback_full_frame"
    assert "below 2%" in str(diagnostics["reason"])
    assert all(np.all(value == 1.0) for value in profiles.values())


def test_border_strip_v3_removes_island_and_crops_only_safe_top_rows():
    alpha = np.zeros((416, 256), dtype=np.float32)
    # The subject intentionally touches left/right/bottom.  Those edges must
    # keep full extent while the independently safe top strip can be removed.
    alpha[128:, :] = 1.0
    alpha[8:10, 120:122] = 1.0
    diagnostics = mask_profile_diagnostics(alpha, profile="border_strip_v3")
    profiles = build_mask_profiles(alpha, profile="border_strip_v3")
    roi = choose_roi(
        profiles["compute"],
        lock_alpha=profiles["lock"],
        mask_diagnostics=diagnostics,
        width=256,
        height=416,
        strategy="border_strip_v3",
    )

    assert diagnostics["status"] == "ready"
    assert diagnostics["removed_component_count"] == 1
    assert profiles["compute"][8:10, 120:122].max() == 0.0
    assert not roi.full_frame
    assert (roi.token_height, roi.token_width) == (21, 16)
    assert roi.y0 > 0 and roi.x0 == 0 and roi.x1 == 256 and roi.y1 == 416
    assert roi.coverage == 21 / 26
    assert roi.diagnostics["edge_touch"] == {
        "top": False,
        "bottom": True,
        "left": True,
        "right": True,
    }
    assert roi.diagnostics["lock_support_covered"] is True
    assert roi.diagnostics["selected_savings_ratio"] >= 0.125


def test_border_strip_v3_falls_back_when_fixed_bucket_saves_under_12_5_percent():
    alpha = np.zeros((416, 256), dtype=np.float32)
    alpha[48:, :] = 1.0
    diagnostics = mask_profile_diagnostics(alpha, profile="border_strip_v3")
    profiles = build_mask_profiles(alpha, profile="border_strip_v3")
    roi = choose_roi(
        profiles["compute"],
        lock_alpha=profiles["lock"],
        mask_diagnostics=diagnostics,
        width=256,
        height=416,
        strategy="border_strip_v3",
    )

    assert roi.full_frame
    assert roi.diagnostics["fallback"] is True
    assert roi.diagnostics["fallback_reason"] == (
        "candidate_savings_below_12.5_percent"
    )
    assert roi.diagnostics["selected_savings_ratio"] == 0.0


def test_border_strip_v3_abnormal_mask_fails_closed_with_explicit_reason():
    alpha = np.ones((416, 256), dtype=np.float32)
    diagnostics = mask_profile_diagnostics(alpha, profile="border_strip_v3")
    profiles = build_mask_profiles(alpha, profile="border_strip_v3")
    roi = choose_roi(
        profiles["compute"],
        lock_alpha=profiles["lock"],
        mask_diagnostics=diagnostics,
        width=256,
        height=416,
        strategy="border_strip_v3",
    )

    assert diagnostics["status"] == "fallback_full_frame"
    assert roi.full_frame
    assert str(roi.diagnostics["fallback_reason"]).startswith("abnormal_mask:")


def test_border_strip_v3_never_crops_independent_lock_support():
    compute = np.zeros((416, 256), dtype=np.float32)
    compute[128:, :] = 1.0
    lock = compute.copy()
    # Simulate a lock-only support island which the compute cleaner did not
    # select.  The selector must expand/fallback instead of cropping it away.
    lock[:16, 112:128] = 1.0
    roi = choose_roi(
        compute,
        lock_alpha=lock,
        mask_diagnostics={"status": "ready"},
        width=256,
        height=416,
        strategy="border_strip_v3",
    )

    assert roi.full_frame
    assert roi.diagnostics["lock_support_covered"] is True
    assert roi.diagnostics["fallback"] is True


def test_mask_cache_key_depends_on_pixels_not_image_container_metadata():
    first = Image.new("RGB", (8, 9), "white")
    second = first.copy()
    assert mask_cache_key(first) == mask_cache_key(second)
    second.putpixel((3, 4), (0, 0, 0))
    assert mask_cache_key(first) != mask_cache_key(second)
