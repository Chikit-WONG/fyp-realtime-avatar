import json
from dataclasses import replace

import pytest

from liveact_experiments import (
    MICRO_CHUNK_PLAN,
    MICRO_STEADY1_CHUNK_PLAN,
    MICRO_STEADY2_CHUNK_PLAN,
    MICRO_STEADY4_CHUNK_PLAN,
    NATIVE_CHUNK_PLAN,
    SIX_MICRO_CHUNK_PLAN,
    VARIANTS,
    ArtifactCapacityExceeded,
    ArtifactFile,
    ArtifactManifest,
    PrecomputeCacheKey,
    RunMetrics,
    WARMUP_LATENT_SHAPES,
    check_artifact_capacity,
    ensure_artifact_capacity,
    p50,
    p95,
    prepared_step_cache_key,
    stable_cache_key,
)


def test_native_chunk_schedule_frames_cache_and_compression():
    stages = NATIVE_CHUNK_PLAN.stages(4)
    assert NATIVE_CHUNK_PLAN.latent_counts(4) == (6, 8, 8, 8)
    assert NATIVE_CHUNK_PLAN.frame_counts(4) == (21, 32, 32, 32)
    assert [(stage.output_frames.start, stage.output_frames.end) for stage in stages] == [
        (0, 21),
        (21, 53),
        (53, 85),
        (85, 117),
    ]
    assert [(stage.cache_write_range.start, stage.cache_write_range.end) for stage in stages] == [
        (0, 6),
        (6, 14),
        (6, 14),
        (6, 14),
    ]
    assert [stage.compress_before for stage in stages] == [False, False, True, True]
    assert NATIVE_CHUNK_PLAN.compression_start_stage_index == 2
    assert NATIVE_CHUNK_PLAN.compression_start_output_frame == 53


def test_micro_chunk_schedule_emits_one_then_twenty_and_delays_compression():
    stages = MICRO_CHUNK_PLAN.stages(5)
    assert MICRO_CHUNK_PLAN.latent_counts(5) == (1, 5, 8, 8, 8)
    assert MICRO_CHUNK_PLAN.frame_counts(5) == (1, 20, 32, 32, 32)
    assert stages[0].decoded_frame_count == 1
    assert stages[1].decoded_frame_count == 21
    assert stages[1].drop_decoded_frames == 1
    assert stages[1].output_frames.end == 21
    assert [(stage.cache_write_range.start, stage.cache_write_range.end) for stage in stages[:4]] == [
        (0, 1),
        (1, 6),
        (6, 14),
        (6, 14),
    ]
    assert [(stage.cache_valid_range.start, stage.cache_valid_range.end) for stage in stages[:3]] == [
        (0, 1),
        (0, 6),
        (0, 14),
    ]
    assert [stage.compress_before for stage in stages[:4]] == [False, False, False, True]
    assert MICRO_CHUNK_PLAN.compression_start_stage_index == 3
    assert MICRO_CHUNK_PLAN.compression_start_generated_latent == 14
    assert MICRO_CHUNK_PLAN.compression_start_output_frame == 53


def test_cache_ranges_convert_from_latents_to_model_token_metadata():
    stage = MICRO_CHUNK_PLAN.stage(1)
    assert stage.cache_write_tokens(1170).to_dict() == {
        "start": 1170,
        "end": 7020,
        "length": 5850,
    }
    assert stage.cache_valid_tokens(1170).end == 7020
    assert WARMUP_LATENT_SHAPES == (1, 2, 3, 4, 5, 6, 8)


def test_six_micro_bootstrap_emits_one_then_five_four_frame_stages():
    stages = SIX_MICRO_CHUNK_PLAN.stages(8)
    assert SIX_MICRO_CHUNK_PLAN.latent_counts(8) == (1, 1, 1, 1, 1, 1, 8, 8)
    assert SIX_MICRO_CHUNK_PLAN.frame_counts(8) == (1, 4, 4, 4, 4, 4, 32, 32)
    assert [stage.output_frames.end for stage in stages[:6]] == [1, 5, 9, 13, 17, 21]
    assert [stage.decode_context_latents for stage in stages[:6]] == [0, 1, 2, 3, 3, 3]
    assert [stage.decoded_frame_count for stage in stages[:6]] == [1, 5, 9, 13, 13, 13]
    assert [stage.drop_decoded_frames for stage in stages[:6]] == [0, 1, 5, 9, 9, 9]
    assert [
        (stage.cache_write_range.start, stage.cache_write_range.end)
        for stage in stages[:7]
    ] == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 14)]
    assert [stage.compress_before for stage in stages] == [
        False, False, False, False, False, False, False, True
    ]
    assert SIX_MICRO_CHUNK_PLAN.compression_start_stage_index == 7
    assert SIX_MICRO_CHUNK_PLAN.compression_start_output_frame == 53


def test_partial_tail_steady_plans_keep_fourteen_latent_cache_and_compress_once_per_cycle():
    stages = MICRO_STEADY4_CHUNK_PLAN.stages(8)
    assert MICRO_STEADY4_CHUNK_PLAN.cache_capacity_latents == 14
    assert MICRO_STEADY4_CHUNK_PLAN.steady_fills_per_cycle == 2
    assert MICRO_STEADY4_CHUNK_PLAN.latent_counts(8) == (1, 5, 4, 4, 4, 4, 4, 4)
    assert MICRO_STEADY4_CHUNK_PLAN.frame_counts(8) == (1, 20, 16, 16, 16, 16, 16, 16)
    assert [
        (stage.cache_write_range.start, stage.cache_write_range.end)
        for stage in stages
    ] == [(0, 1), (1, 6), (6, 10), (10, 14), (6, 10), (10, 14), (6, 10), (10, 14)]
    assert [stage.cache_valid_range.end for stage in stages] == [1, 6, 10, 14, 10, 14, 10, 14]
    assert [stage.compress_before for stage in stages] == [
        False, False, False, False, True, False, True, False
    ]
    # A compressing stage must see the full 14 frames it compresses even
    # though it only rewrites [6, 10) afterwards.
    assert [stage.cache_valid_before_latents for stage in stages] == [0, 1, 6, 10, 14, 10, 14, 10]
    assert [stage.output_frames.end for stage in stages] == [1, 21, 37, 53, 69, 85, 101, 117]
    assert [stage.decoded_frame_count for stage in stages[2:]] == [25] * 6
    assert MICRO_STEADY4_CHUNK_PLAN.compression_start_stage_index == 4
    assert MICRO_STEADY4_CHUNK_PLAN.compression_start_output_frame == 53

    stages2 = MICRO_STEADY2_CHUNK_PLAN.stages(8)
    assert MICRO_STEADY2_CHUNK_PLAN.steady_fills_per_cycle == 4
    assert MICRO_STEADY2_CHUNK_PLAN.frame_counts(8) == (1, 20, 8, 8, 8, 8, 8, 8)
    assert [
        (stage.cache_write_range.start, stage.cache_write_range.end)
        for stage in stages2[2:]
    ] == [(6, 8), (8, 10), (10, 12), (12, 14), (6, 8), (8, 10)]
    assert [stage.compress_before for stage in stages2] == [False] * 6 + [True, False]
    assert MICRO_STEADY2_CHUNK_PLAN.compression_start_stage_index == 6

    stages1 = MICRO_STEADY1_CHUNK_PLAN.stages(15)
    assert MICRO_STEADY1_CHUNK_PLAN.cache_capacity_latents == 14
    assert MICRO_STEADY1_CHUNK_PLAN.initialization_latents == (1, 1, 1, 1, 1, 1)
    assert MICRO_STEADY1_CHUNK_PLAN.steady_fills_per_cycle == 8
    assert MICRO_STEADY1_CHUNK_PLAN.latent_counts(15) == (1,) * 15
    assert MICRO_STEADY1_CHUNK_PLAN.frame_counts(15) == (1,) + (4,) * 14
    assert [
        (stage.cache_write_range.start, stage.cache_write_range.end)
        for stage in stages1
    ] == [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6),
        (6, 7), (7, 8), (8, 9), (9, 10), (10, 11), (11, 12), (12, 13), (13, 14),
        (6, 7),
    ]
    assert [stage.compress_before for stage in stages1] == [False] * 14 + [True]
    assert stages1[0].frame_count == 1
    assert stages1[1].frame_count == 4
    assert stages1[5].output_frames.end == 21
    assert MICRO_STEADY1_CHUNK_PLAN.compression_start_stage_index == 14
    assert MICRO_STEADY1_CHUNK_PLAN.compression_start_output_frame == 53

    # The legacy plans are unchanged by the generalized tail schedule.
    assert [stage.cache_valid_before_latents for stage in MICRO_CHUNK_PLAN.stages(4)] == [0, 1, 6, 14]
    assert MICRO_CHUNK_PLAN.steady_fills_per_cycle == 1
    assert {1, 2, 4} <= set(WARMUP_LATENT_SHAPES)


def test_steady_latents_must_tile_the_cache_tail():
    with pytest.raises(ValueError):
        replace(MICRO_CHUNK_PLAN, steady_latents=3)
    with pytest.raises(ValueError):
        replace(MICRO_CHUNK_PLAN, steady_latents=16)


def test_variant_matrix_is_complete_and_encodes_critical_ablation_differences():
    assert tuple(VARIANTS) == tuple("RABCDEFGHIJKLMNOPQSTUVW")
    assert VARIANTS["R"].world_size == 2
    assert VARIANTS["A"].chunk_plan == "native"
    assert VARIANTS["B"].chunk_plan == "micro"
    assert VARIANTS["C"].denoise_steps == 2
    assert VARIANTS["E"].denoise_steps == 1
    assert VARIANTS["E"].audio_step_indices == (0,)
    assert VARIANTS["E"].forces_audio_on_every_online_step
    assert VARIANTS["F"].online_steps == 1
    assert VARIANTS["F"].timesteps == VARIANTS["D"].timesteps
    assert VARIANTS["F"].audio_step_indices == VARIANTS["D"].audio_step_indices == (1,)
    assert VARIANTS["F"].chunk_plan == VARIANTS["D"].chunk_plan
    assert VARIANTS["G"].background_lock
    assert VARIANTS["H"].query_scope == "full" and VARIANTS["H"].kv_scope == "person_roi"
    assert VARIANTS["I"].query_scope == VARIANTS["I"].kv_scope == "person_roi"
    assert [VARIANTS[code].denoise_steps for code in "JKL"] == [1, 2, 3]
    assert all(VARIANTS[code].chunk_plan == "six_micro" for code in "JKL")
    assert VARIANTS["J"].audio_step_indices == (0,)
    assert VARIANTS["L"].audio_step_indices == (1, 2)
    assert VARIANTS["M"].roi_mode == "full"
    assert VARIANTS["M"].background_profile == "reference_video_v2"
    assert VARIANTS["N"].roi_mode == "all"
    assert VARIANTS["N"].roi_strategy == "independent_bucket_v2"
    assert VARIANTS["O"].chunk_plan == "six_micro"
    assert VARIANTS["O"].denoise_steps == 2
    assert VARIANTS["O"].precompute_steps == 1
    assert VARIANTS["O"].background_profile == "reference_video_v2"
    assert VARIANTS["O"].stage_scope_policy == "full_stage0_then_person_roi"
    assert VARIANTS["O"].roi_mode_for_stage(0) == "full"
    assert VARIANTS["O"].roi_mode_for_stage(1) == "all"
    assert VARIANTS["P"].chunk_plan == "six_micro"
    assert VARIANTS["P"].denoise_steps == 2
    assert VARIANTS["P"].precompute_steps == 1
    assert VARIANTS["P"].mask_profile == "border_strip_v3"
    assert VARIANTS["P"].roi_strategy == "border_strip_v3"
    assert VARIANTS["P"].stage_scope_policy == "full_stage0_then_person_roi"
    assert VARIANTS["P"].roi_mode_for_stage(0) == "full"
    assert VARIANTS["P"].roi_mode_for_stage(1) == "all"
    assert VARIANTS["Q"].roi_mode_for_stage(0) == "full"
    assert VARIANTS["Q"].roi_mode_for_stage(1) == "indexed"
    assert VARIANTS["Q"].spatial_token_layout == "indexed"


def test_variant_v_is_two_step_micro_steady2():
    variant = VARIANTS["V"]
    assert variant.chunk_plan == "micro_steady2"
    assert variant.denoise_steps == 2
    assert variant.precompute_steps == 1
    assert variant.audio_step_indices == (1,)
    assert variant.online_steps == 1
    assert VARIANTS["W"].chunk_plan == "micro_steady2"


def test_precompute_key_is_stable_order_independent_and_invalidates_each_input():
    first = stable_cache_key(prompt="hello", seed=42, resolution=(416, 720))
    reordered = stable_cache_key(resolution=[416, 720], seed=42, prompt="hello")
    assert first == reordered

    base = PrecomputeCacheKey(
        model_revision="model@abc",
        prompt="A person speaking",
        seed=42,
        resolution=(416, 720),
        mask_revision="mask-1",
        chunk_plan="micro",
    )
    changed = PrecomputeCacheKey(
        model_revision="model@abc",
        prompt="A person speaking",
        seed=42,
        resolution=(416, 720),
        mask_revision="mask-2",
        chunk_plan="micro",
    )
    assert len(base.digest) == 64
    assert base.digest != changed.digest
    assert prepared_step_cache_key(base, VARIANTS["F"]) != prepared_step_cache_key(
        base, VARIANTS["G"]
    )
    assert prepared_step_cache_key(base, VARIANTS["H"]) != prepared_step_cache_key(
        base, VARIANTS["I"]
    )
    assert prepared_step_cache_key(base, VARIANTS["N"]) != prepared_step_cache_key(
        base, VARIANTS["O"]
    )
    assert prepared_step_cache_key(base, VARIANTS["O"]) != prepared_step_cache_key(
        base, VARIANTS["P"]
    )
    uniform_o = replace(VARIANTS["O"], stage_scope_policy="uniform")
    assert prepared_step_cache_key(base, uniform_o) != prepared_step_cache_key(
        base, VARIANTS["O"]
    )
    assert prepared_step_cache_key(base, VARIANTS["F"]) != prepared_step_cache_key(
        changed, VARIANTS["F"]
    )


def test_percentiles_use_linear_interpolation_and_run_metrics_round_trip():
    samples = list(range(1, 21))
    assert p50(samples) == 10.5
    assert p95(samples) == pytest.approx(19.05)

    metrics = RunMetrics("run-1", "E", (256, 416), cold=False)
    metrics.extend_timing("browser_ttff", [500, 550, 575, 590])
    metrics.record_wan_step(0, 410)
    metrics.set_counter("token_count", 4320)
    metrics.metadata["git_revision"] = "ac8579b"

    assert metrics.browser_ttff_p50_ms == 562.5
    assert metrics.browser_ttff_p95_ms == pytest.approx(587.75)
    assert metrics.meets_ttff_target(600)
    payload = metrics.to_json()
    restored = RunMetrics.from_json(payload)
    assert restored.to_dict() == metrics.to_dict()
    assert json.loads(payload)["timings"]["browser_ttff"]["summary"]["count"] == 4


def test_artifact_manifest_round_trip_and_capacity_is_non_destructive(tmp_path):
    artifact_dir = tmp_path / "runs"
    artifact_dir.mkdir()
    video = artifact_dir / "video.mp4"
    video.write_bytes(b"video")

    manifest = ArtifactManifest("run-1", "E")
    manifest.add_path(artifact_dir, "video.mp4", role="video", media_type="video/mp4")
    manifest.add(ArtifactFile("metrics", "metrics.json", 128, "application/json"))
    restored = ArtifactManifest.from_json(manifest.to_json())
    assert restored.total_bytes == 133
    assert [item.path for item in restored.files] == ["metrics.json", "video.mp4"]

    check = check_artifact_capacity(artifact_dir, requested_bytes=4, capacity_bytes=10)
    assert check.used_bytes == 5
    assert check.file_count == 1
    assert check.can_accept
    assert video.exists()

    with pytest.raises(ArtifactCapacityExceeded):
        ensure_artifact_capacity(artifact_dir, requested_bytes=6, capacity_bytes=10)
    assert video.read_bytes() == b"video"


def test_artifact_paths_cannot_escape_run_directory():
    with pytest.raises(ValueError):
        ArtifactFile("video", "../outside.mp4", 1)
