import json
from pathlib import Path

import pytest

from scripts.gallery_matrix import load_gallery_config
from scripts.summarize_transition_generalization import (
    TRANSITION_COHORT,
    TRANSITION_V2_COHORT,
    TRANSITION_V3_COHORT,
    build_transition_generalization_summary,
    render_markdown,
)


ROOT = Path(__file__).parents[1]


def _entry(sample, variant, *, resolution="256x416", fallback=False):
    width, height = (int(piece) for piece in resolution.split("x"))
    full_tokens = (width // 16) * (height // 16)
    compact_tokens = full_tokens if fallback else full_tokens - 16
    is_transition = variant in {"O", "P", "Q"}
    if variant == "N":
        stage0_tokens = compact_tokens
        post_tokens = compact_tokens
    elif is_transition:
        stage0_tokens = full_tokens
        post_tokens = compact_tokens
    else:
        stage0_tokens = full_tokens
        post_tokens = full_tokens

    mask = {
        "avatar_id": f"avatar-{sample}",
        "revision": 0,
        "image_sha256": "c" * 64,
        "model_revision": "birefnet@fixed",
    }
    configuration = {
        "sample_id": sample,
        "audio_sha256": (str(int(sample[-1]) + 1) * 64)[:64],
        "avatar_sha256": (str(int(sample[-1]) + 5) * 64)[:64],
        "prompt": "A person is speaking naturally to the camera",
        "seed": 42,
        "resolution": [width, height],
        "mask": dict(mask),
    }
    execution = {
        "policy": "full_stage0_then_person_roi" if is_transition else "all_stages",
        "stage0_roi_mode": (
            "full" if is_transition else ("all" if variant == "N" else "full")
        ),
        "post_stage0_roi_mode": (
            "full"
            if fallback
            else ("indexed" if variant == "Q" else "all")
            if variant in {"N", "O", "P", "Q"}
            else "full"
        ),
        "transition_after_stage0": bool(is_transition and not fallback),
        "full_frame_mask_fallback": bool(is_transition and fallback),
        "fallback_reason": (
            "synthetic safety fallback" if fallback and variant in {"P", "Q"} else None
        ),
        "background_kv_retained_in_active_attention_after_transition": (
            False if is_transition and not fallback else None
        ),
        "inactive_full_cache_storage_retained_after_transition": (
            True if is_transition and not fallback else None
        ),
        "inactive_full_cache_used_after_transition": (
            False if is_transition and not fallback else None
        ),
    }
    counters = {
        "full_tokens_per_latent": full_tokens,
        "stage0_tokens_per_latent": stage0_tokens,
        "post_stage0_tokens_per_latent": post_tokens,
        "tokens_per_latent": post_tokens,
        "roi_coverage_ppm": round(post_tokens / full_tokens * 1_000_000),
        "mask_semantic_coverage_ppm": 480_000,
        "mask_compute_coverage_ppm": 540_000,
    }
    if is_transition and not fallback:
        counters["cache_transition_removed_tokens_per_latent"] = full_tokens - post_tokens
    if variant == "Q":
        required_tokens = max(1, post_tokens - 8)
        counters["indexed_required_tokens_per_latent"] = required_tokens
        counters["indexed_bucket_padding_tokens_per_latent"] = (
            post_tokens - required_tokens
        )

    run_id = f"run-{sample}-{resolution}-{variant}"
    return {
        "status": "completed",
        "sample_id": sample,
        "sample_label": f"Label {sample}",
        "resolution": resolution,
        "variant": variant,
        "run_id": run_id,
        "configuration_sha256": "d" * 64,
        "audio_sha256": configuration["audio_sha256"],
        "avatar_sha256": configuration["avatar_sha256"],
        "prompt": configuration["prompt"],
        "seed": 42,
        "mask": mask,
        "configuration": configuration,
        "metrics": {
            "run_id": run_id,
            "variant_code": variant,
            "resolution": [width, height],
            "counters": counters,
            "metadata": {
                "model_revision": "liveact@fixed",
                "git_revision": "e" * 40,
                "git_dirty": False,
                "mask_profile_diagnostics": {
                    "status": "ready",
                    "reason": None,
                    "coverage": 0.5,
                },
                "stage_scope_execution": execution,
                **(
                    {
                        "indexed_token_selection": {
                            "strategy": "indexed_token_v4",
                            "required_active_tokens_per_latent": required_tokens,
                            "active_tokens_per_latent": post_tokens,
                            "bucket_padding_tokens_per_latent": post_tokens
                            - required_tokens,
                            "fallback": fallback,
                            "fallback_reason": execution["fallback_reason"],
                        }
                    }
                    if variant == "Q"
                    else {}
                ),
            },
        },
    }


def _entries(
    *,
    fallback_sample=None,
    fallback_variant="O",
    resolutions=("256x416",),
    cohort=TRANSITION_COHORT,
):
    return [
        _entry(
            sample,
            variant,
            resolution=resolution,
            fallback=(sample == fallback_sample and variant == fallback_variant),
        )
        for resolution in resolutions
        for sample in ("sample-1", "sample-2", "sample-3", "sample-4")
        for variant in cohort
    ]


@pytest.mark.parametrize(
    ("filename", "resolution"),
    [
        ("gallery_matrix.transition-afkno-256x416.json", (256, 416)),
        ("gallery_matrix.transition-afkno-416x720.json", (416, 720)),
    ],
)
def test_transition_configs_use_four_strictly_matched_repository_samples(
    filename, resolution, tracked_gallery_config
):
    config = load_gallery_config(tracked_gallery_config(filename))
    assert config.resolution == resolution
    assert config.variants == TRANSITION_COHORT
    assert [sample.sample_id for sample in config.samples] == [
        "repo-sample-1",
        "repo-sample-2",
        "repo-sample-3",
        "repo-sample-4",
    ]
    assert {sample.prompt for sample in config.samples} == {
        "A person is speaking naturally to the camera"
    }
    assert {sample.seed for sample in config.samples} == {42}
    assert [sample.avatar_path.name for sample in config.samples] == [
        "1.png",
        "2.png",
        "3.png",
        "4.png",
    ]
    assert [sample.audio_path.name for sample in config.samples] == [
        "sample-1-8s.wav",
        "sample-2-8s.wav",
        "sample-3-8s.wav",
        "sample-4-8s.wav",
    ]


@pytest.mark.parametrize(
    ("filename", "resolution"),
    [
        ("gallery_matrix.transition-v2-afknop-256x416.json", (256, 416)),
        ("gallery_matrix.transition-v2-afknop-416x720.json", (416, 720)),
    ],
)
def test_transition_v2_configs_add_p_without_borrowing_old_cohort(filename, resolution, tracked_gallery_config):
    config = load_gallery_config(tracked_gallery_config(filename))
    assert config.resolution == resolution
    assert config.variants == TRANSITION_V2_COHORT
    assert [sample.sample_id for sample in config.samples] == [
        "repo-sample-1",
        "repo-sample-2",
        "repo-sample-3",
        "repo-sample-4",
    ]


def test_summary_reports_mask_roi_token_reduction_and_kv_transition():
    summary = build_transition_generalization_summary(_entries())
    group = summary["resolutions"]["256x416"]
    row = group["samples"][0]["variants"]["O"]
    assert row["mask_foreground_coverage"] == 0.5
    assert row["compute_mask_mean_coverage"] == 0.54
    assert row["full_tokens_per_latent"] == 416
    assert row["stage0_tokens_per_latent"] == 416
    assert row["post_stage0_tokens_per_latent"] == 400
    assert row["post_stage0_token_reduction"] == pytest.approx(16 / 416)
    assert row["full_frame_fallback"] is False
    assert row["transition_after_stage0"] is True
    assert row["background_kv_retained_after_transition"] is False
    assert group["o_generalization"]["transition_applied_count"] == 4
    assert group["o_generalization"]["background_kv_retained_count"] == 0
    markdown = render_markdown(summary)
    assert "原始人物 mask 覆盖率" in markdown
    assert "后续 token 减少" in markdown
    assert "全图回退：0/4" in markdown


def test_summary_counts_fail_closed_full_frame_fallback_without_false_transition():
    summary = build_transition_generalization_summary(
        _entries(fallback_sample="sample-2")
    )
    group = summary["resolutions"]["256x416"]
    row = next(
        sample["variants"]["O"]
        for sample in group["samples"]
        if sample["sample_id"] == "sample-2"
    )
    assert row["full_frame_fallback"] is True
    assert row["post_stage0_token_reduction"] == 0.0
    assert row["transition_after_stage0"] is False
    assert row["fallback_reason"] == "ROI selection resolved to the full-frame safety fallback"
    assert group["o_generalization"]["full_frame_fallback_count"] == 1
    assert group["o_generalization"]["transition_applied_count"] == 3


def test_transition_v2_summary_reports_o_and_p_independently():
    entries = _entries(
        cohort=TRANSITION_V2_COHORT,
        fallback_sample="sample-2",
        fallback_variant="P",
    )
    summary = build_transition_generalization_summary(
        entries, cohort="transition-v2"
    )
    group = summary["resolutions"]["256x416"]
    assert summary["protocol"]["required_variants"] == list(TRANSITION_V2_COHORT)
    assert group["o_generalization"]["transition_applied_count"] == 4
    assert group["p_generalization"]["transition_applied_count"] == 3
    assert group["p_generalization"]["full_frame_fallback_count"] == 1
    p_row = next(
        sample["variants"]["P"]
        for sample in group["samples"]
        if sample["sample_id"] == "sample-2"
    )
    assert p_row["fallback_reason"] == "synthetic safety fallback"
    assert len(group["p_vs_o"]["samples"]) == 4
    markdown = render_markdown(summary)
    assert "O / P 四样例" in markdown
    assert "P 相对 O" in markdown


def test_transition_v3_summary_reports_q_bucket_and_q_vs_p_o():
    entries = _entries(cohort=TRANSITION_V3_COHORT)
    summary = build_transition_generalization_summary(entries, cohort="transition-v3")
    group = summary["resolutions"]["256x416"]
    q_row = group["samples"][0]["variants"]["Q"]
    assert q_row["indexed_required_tokens_per_latent"] == 392
    assert q_row["indexed_bucket_tokens_per_latent"] == 400
    assert q_row["indexed_bucket_padding_tokens_per_latent"] == 8
    assert len(group["q_vs_p_and_o"]["samples"]) == 4
    assert group["q_generalization"]["transition_applied_count"] == 4
    markdown = render_markdown(summary)
    assert "O / P / Q 四样例" in markdown
    assert "required/bucket/padding" in markdown
    assert "Q 相对 P" in markdown
    assert "Q 相对 O" in markdown


def test_summary_rejects_cross_variant_input_mismatch_and_background_kv_reuse():
    entries = _entries()
    target = next(
        entry
        for entry in entries
        if entry["sample_id"] == "sample-1" and entry["variant"] == "O"
    )
    target["prompt"] = "different prompt"
    target["configuration"]["prompt"] = "different prompt"
    with pytest.raises(ValueError, match="not a strict matched cohort"):
        build_transition_generalization_summary(entries)

    entries = _entries()
    target = next(entry for entry in entries if entry["variant"] == "O")
    target["metrics"]["metadata"]["stage_scope_execution"][
        "background_kv_retained_in_active_attention_after_transition"
    ] = True
    with pytest.raises(ValueError, match="retained or reused background K/V"):
        build_transition_generalization_summary(entries)


def test_summary_keeps_resolution_tracks_separate_but_requires_the_same_samples():
    summary = build_transition_generalization_summary(
        _entries(resolutions=("256x416", "416x720"))
    )
    assert set(summary["resolutions"]) == {"256x416", "416x720"}
    assert all(
        group["o_generalization"]["sample_count"] == 4
        for group in summary["resolutions"].values()
    )

    entries = _entries(resolutions=("256x416", "416x720"))
    entries = [
        entry
        for entry in entries
        if not (
            entry["resolution"] == "416x720" and entry["sample_id"] == "sample-4"
        )
    ]
    with pytest.raises(ValueError, match="expected 4 samples"):
        build_transition_generalization_summary(entries)
