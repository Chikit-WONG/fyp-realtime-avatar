from types import SimpleNamespace

import pytest

from liveact_experiments.chunk_plan import (
    MICRO_CHUNK_PLAN,
    NATIVE_CHUNK_PLAN,
    SIX_MICRO_CHUNK_PLAN,
)
from liveact_experiments.runtime import (
    DecodeHistory,
    advance_denoise_step,
    audio_window_start,
    first_audio_sensitive_segment_stage,
    first_usable_continuous_segment_stage,
    background_anchor,
    compact_full_frame_kv_prefix,
    composite_rgb,
    crop_latent_roi,
    keep_stream_pcm_bytes,
    lock_latent_background,
    rewind_stream_features,
    roi_latent_bounds,
    roi_token_bounds,
    restore_kv_prefix,
    resolve_stage_roi_mode,
    scatter_latent_roi,
    snapshot_kv_prefix,
    stage_noise_block,
    stage_count_for_audio,
)


def test_keep_stream_pcm_bytes_drops_only_the_ungenerated_tail():
    sr = 24000
    file_size = int(2.6 * sr) * 2
    keep = keep_stream_pcm_bytes(file_size, 2.05, sr)
    assert keep == int(2.05 * sr) * 2
    assert keep < file_size
    assert keep_stream_pcm_bytes(file_size, 9.0, sr) == file_size
    assert keep_stream_pcm_bytes(file_size, 0.0, sr) == 0
    assert keep_stream_pcm_bytes(7, 1.0, sr) == 6


def test_rewind_stream_features_trims_cached_pcm_when_file_shrinks():
    import numpy as np

    pcm = np.arange(100, dtype=np.int16)
    trimmed, offset, reset = rewind_stream_features(pcm, read_offset=200, file_bytes=80)
    assert trimmed.size == 40
    assert offset == 80
    assert reset is True
    same, offset, reset = rewind_stream_features(trimmed, read_offset=80, file_bytes=80)
    assert same.size == 40
    assert offset == 80
    assert reset is False


def test_audio_windows_preserve_bootstrap_alignment():
    assert [audio_window_start(MICRO_CHUNK_PLAN, i) for i in range(5)] == [0, 0, 0, 32, 64]
    assert [audio_window_start(NATIVE_CHUNK_PLAN, i) for i in range(4)] == [0, 0, 32, 64]
    assert [audio_window_start(SIX_MICRO_CHUNK_PLAN, i) for i in range(9)] == [
        0, 0, 0, 0, 0, 0, 0, 32, 64
    ]


def test_first_audio_sensitive_segment_excludes_micro_one_latent_frame():
    assert first_audio_sensitive_segment_stage(MICRO_CHUNK_PLAN) == 1
    assert MICRO_CHUNK_PLAN.stage(0).frame_count == 1
    assert MICRO_CHUNK_PLAN.stage(1).frame_count == 20
    assert first_audio_sensitive_segment_stage(NATIVE_CHUNK_PLAN) == 0
    assert NATIVE_CHUNK_PLAN.stage(0).frame_count == 21
    assert first_audio_sensitive_segment_stage(SIX_MICRO_CHUNK_PLAN) == 1
    assert SIX_MICRO_CHUNK_PLAN.stage(1).frame_count == 4


def test_six_micro_distinguishes_first_audio_subchunk_from_full_segment():
    assert first_usable_continuous_segment_stage(NATIVE_CHUNK_PLAN) == 0
    assert first_usable_continuous_segment_stage(MICRO_CHUNK_PLAN) == 1
    assert first_usable_continuous_segment_stage(SIX_MICRO_CHUNK_PLAN) == 5
    assert SIX_MICRO_CHUNK_PLAN.stage(5).output_frames.end == 21


def test_stage_count_matches_output_timeline():
    assert stage_count_for_audio(MICRO_CHUNK_PLAN, 0.01) == 1
    assert stage_count_for_audio(MICRO_CHUNK_PLAN, 1.0) == 2
    assert stage_count_for_audio(MICRO_CHUNK_PLAN, 2.0) == 3
    assert stage_count_for_audio(SIX_MICRO_CHUNK_PLAN, 1.0) == 6
    assert stage_count_for_audio(SIX_MICRO_CHUNK_PLAN, 2.0) == 7


def test_noise_block_is_chunk_plan_invariant_for_the_first_six_latents():
    native = [stage_noise_block(NATIVE_CHUNK_PLAN.stage(0), 42)]
    micro = [stage_noise_block(MICRO_CHUNK_PLAN.stage(index), 42) for index in range(2)]
    six_micro = [
        stage_noise_block(SIX_MICRO_CHUNK_PLAN.stage(index), 42)
        for index in range(6)
    ]
    assert native == [(42, 6, 0, 6)]
    assert micro == [(42, 6, 0, 1), (42, 6, 1, 6)]
    assert six_micro == [
        (42, 6, index, index + 1) for index in range(6)
    ]
    assert stage_noise_block(NATIVE_CHUNK_PLAN.stage(1), 42) == (
        42 + 6 * 104729,
        8,
        0,
        8,
    )


def test_decode_history_keeps_only_three_latents_across_all_six_micro_stages():
    import numpy as np

    history = DecodeHistory()
    shapes = []
    drops = []
    for stage_index in range(7):
        stage = SIX_MICRO_CHUNK_PLAN.stage(stage_index)
        latent = np.full((1, stage.latent_count, 1), stage_index, dtype=np.float32)
        decode_input, drop = history.decode_input(
            stage,
            latent,
            lambda values, dim: np.concatenate(values, axis=dim),
        )
        shapes.append(decode_input.shape[1])
        drops.append(drop)
    assert shapes == [1, 2, 3, 4, 4, 4, 11]
    assert drops == [0, 1, 5, 9, 9, 9, 9]


def test_partial_tail_steady_plans_align_audio_and_keep_rolling_decode_context():
    import numpy as np

    from liveact_experiments import MICRO_STEADY1_CHUNK_PLAN, MICRO_STEADY2_CHUNK_PLAN, MICRO_STEADY4_CHUNK_PLAN

    # Window slot 0 stays on the latent in cache slot 0: the start only moves
    # once the tail is full and compressed, then by 32 frames per cycle.
    assert [audio_window_start(MICRO_STEADY4_CHUNK_PLAN, i) for i in range(8)] == [
        0, 0, 0, 0, 32, 32, 64, 64
    ]
    assert [audio_window_start(MICRO_STEADY2_CHUNK_PLAN, i) for i in range(10)] == [
        0, 0, 0, 0, 0, 0, 32, 32, 32, 32
    ]
    assert [audio_window_start(MICRO_STEADY1_CHUNK_PLAN, i) for i in range(16)] == (
        [0] * 14 + [32, 32]
    )

    # A 2-latent steady stage cannot supply the three-latent VAE context on
    # its own; the history must roll across stages.
    history = DecodeHistory()
    shapes = []
    for stage_index in range(8):
        stage = MICRO_STEADY2_CHUNK_PLAN.stage(stage_index)
        latent = np.full((1, stage.latent_count, 1), stage_index, dtype=np.float32)
        decode_input, drop = history.decode_input(
            stage,
            latent,
            lambda values, dim: np.concatenate(values, axis=dim),
        )
        shapes.append(decode_input.shape[1])
        if stage.role == "steady":
            assert drop == 9
            assert decode_input.shape[1] == 3 + stage.latent_count
    assert shapes == [1, 6, 5, 5, 5, 5, 5, 5]
    # The context is the latest three latents, not a stale chunk.
    assert history.previous_steady[0, :, 0].tolist() == [6.0, 7.0, 7.0]


def test_roi_coordinate_conversion():
    roi = SimpleNamespace(x0=32, y0=48, token_height=13, token_width=8)
    assert roi_token_bounds(roi) == (3, 2, 16, 10)
    assert roi_latent_bounds(roi) == (6, 4, 32, 20)


def test_stage_scope_transition_is_full_only_for_stage_zero():
    assert resolve_stage_roi_mode(
        "all", "full_stage0_then_person_roi", 0
    ) == "full"
    assert resolve_stage_roi_mode(
        "all", "full_stage0_then_person_roi", 1
    ) == "all"
    assert resolve_stage_roi_mode("all", "uniform", 0) == "all"


def test_full_frame_roi_fallback_never_enters_the_compact_path():
    assert resolve_stage_roi_mode(
        "all",
        "full_stage0_then_person_roi",
        1,
        roi_full_frame=True,
    ) == "full"


def test_anchor_endpoints():
    assert background_anchor(2.0, 10.0, 0.0) == pytest.approx(2.0)
    assert background_anchor(2.0, 10.0, 1000.0) == pytest.approx(10.0)


def test_background_lock_and_final_composite_are_exact_outside_mask():
    import numpy as np

    generated = np.full((1, 3, 2, 4, 4), 9.0, dtype=np.float32)
    reference = np.full_like(generated, 2.0)
    alpha = np.zeros((1, 1, 2, 4, 4), dtype=np.float32)
    alpha[..., 1:3, 1:3] = 1.0
    composited = composite_rgb(generated, reference, alpha)
    assert np.all(composited[..., 0, :] == 2.0)
    assert np.all(composited[..., 1:3, 1:3] == 9.0)

    latent = np.full((16, 1, 2, 2), 5.0, dtype=np.float32)
    anchor = np.full_like(latent, -3.0)
    latent_alpha = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float32)[None, None]
    locked = lock_latent_background(latent, latent_alpha, anchor)
    assert np.all(locked[..., 0] == -3.0)
    assert np.all(locked[..., 1] == 5.0)


def test_roi_latent_crop_and_scatter_keep_channel_time_axes():
    import numpy as np

    full = np.arange(16 * 2 * 8 * 10, dtype=np.float32).reshape(16, 2, 8, 10)
    bounds = (2, 3, 6, 8)
    cropped = crop_latent_roi(full, bounds)
    assert cropped.shape == (16, 2, 4, 5)

    replacement = np.full_like(cropped, -7.0)
    scattered = scatter_latent_roi(full, replacement, bounds)
    assert scattered.shape == full.shape
    assert np.all(scattered[:, :, 2:6, 3:8] == -7.0)
    assert np.array_equal(scattered[:, :, :2], full[:, :, :2])
    assert np.array_equal(full, np.arange(full.size, dtype=np.float32).reshape(full.shape))


def test_advance_step_locks_background_after_euler_update():
    import numpy as np

    latent = np.full((1, 1, 2, 2), 10.0, dtype=np.float32)
    noise_pred = np.full_like(latent, 4.0)
    reference = np.full_like(latent, 2.0)
    fixed_noise = np.full_like(latent, 6.0)
    alpha = np.array([[[[1.0, 0.0], [1.0, 0.0]]]], dtype=np.float32)

    updated = advance_denoise_step(
        latent,
        noise_pred,
        0.25,
        alpha=alpha,
        reference_latent=reference,
        fixed_noise=fixed_noise,
        next_timestep=500.0,
    )
    # Euler foreground: 10 - 4 * .25 = 9; background anchor at t=500: 4.
    assert np.all(updated[..., 0] == 9.0)
    assert np.all(updated[..., 1] == 4.0)


def test_prepared_kv_snapshot_restores_only_the_valid_prefix():
    import numpy as np

    source = {
        0: {
            'k': np.arange(16, dtype=np.float32).reshape(1, 8, 2),
            'v': np.arange(16, 32, dtype=np.float32).reshape(1, 8, 2),
            'k_scale': np.arange(8, dtype=np.float32).reshape(1, 8, 1),
            'v_scale': np.arange(8, 16, dtype=np.float32).reshape(1, 8, 1),
            'valid_tokens': 3,
            'write_start': 0,
            'write_end': 3,
            'active_range_fp8': True,
        }
    }
    snapshot = snapshot_kv_prefix(source)
    source[0]['k'][:, :3] = -99

    destination = {
        0: {
            'k': np.zeros((1, 8, 2), dtype=np.float32),
            'v': np.zeros((1, 8, 2), dtype=np.float32),
            'k_scale': np.ones((1, 8, 1), dtype=np.float32),
            'v_scale': np.ones((1, 8, 1), dtype=np.float32),
        }
    }
    restore_kv_prefix(destination, snapshot)

    assert np.array_equal(destination[0]['k'][:, :3], snapshot[0]['k'])
    assert np.all(destination[0]['k'][:, 3:] == 0)
    assert destination[0]['valid_tokens'] == 3
    assert destination[0]['write_end'] == 3


def test_full_frame_kv_migration_gathers_raw_fp8_values_and_scales_exactly():
    import numpy as np

    # 3x4 full grid, ROI rows [1,3) and columns [1,3): 5, 6, 9, 10.
    source = {
        0: {
            'k': np.arange(24, dtype=np.uint8).reshape(1, 12, 2),
            'v': np.arange(24, 48, dtype=np.uint8).reshape(1, 12, 2),
            'k_scale': np.arange(12, dtype=np.float32).reshape(1, 12, 1),
            'v_scale': np.arange(12, 24, dtype=np.float32).reshape(1, 12, 1),
            'valid_tokens': 12,
            'write_start': 0,
            'write_end': 12,
            'active_range_fp8': True,
        }
    }
    destination = {
        0: {
            'k': np.zeros((1, 56, 2), dtype=np.uint8),
            'v': np.zeros((1, 56, 2), dtype=np.uint8),
            'k_scale': np.ones((1, 56, 1), dtype=np.float32),
            'v_scale': np.ones((1, 56, 1), dtype=np.float32),
        }
    }

    diagnostics = compact_full_frame_kv_prefix(
        source,
        destination,
        full_grid_size=(3, 4),
        roi_bounds=(1, 1, 3, 3),
    )
    expected = [5, 6, 9, 10]
    assert np.array_equal(destination[0]['k'][:, :4], source[0]['k'][:, expected])
    assert np.array_equal(destination[0]['v'][:, :4], source[0]['v'][:, expected])
    assert np.array_equal(
        destination[0]['k_scale'][:, :4], source[0]['k_scale'][:, expected]
    )
    assert np.array_equal(
        destination[0]['v_scale'][:, :4], source[0]['v_scale'][:, expected]
    )
    assert np.all(destination[0]['k'][:, 4:] == 0)
    assert destination[0]['valid_tokens'] == 4
    assert destination[0]['write_start'] == 0
    assert destination[0]['write_end'] == 4
    assert destination[0]['active_range_fp8'] is True
    assert diagnostics == {
        'layer_count': 1,
        'valid_latents': 1,
        'full_tokens_per_latent': 12,
        'compact_tokens_per_latent': 4,
        'full_valid_tokens': 12,
        'compact_valid_tokens': 4,
        'removed_tokens': 8,
    }


def test_full_frame_kv_migration_rejects_approximate_fp8_scale_semantics():
    import numpy as np

    source = {
        0: {
            'k': np.zeros((1, 4, 1), dtype=np.uint8),
            'v': np.zeros((1, 4, 1), dtype=np.uint8),
            'k_scale': np.ones((1, 4, 1), dtype=np.float32),
            'v_scale': np.ones((1, 4, 1), dtype=np.float32),
            'valid_tokens': 4,
            'write_start': 0,
            'write_end': 4,
        }
    }
    destination = {
        0: {
            'k': np.zeros((1, 14, 1), dtype=np.uint8),
            'v': np.zeros((1, 14, 1), dtype=np.uint8),
            'k_scale': None,
            'v_scale': None,
        }
    }
    with pytest.raises(ValueError, match='FP8 semantics do not match'):
        compact_full_frame_kv_prefix(
            source,
            destination,
            full_grid_size=(2, 2),
            roi_bounds=(0, 0, 1, 1),
        )


def test_migrated_prefix_stays_uniform_through_six_micro_convkv_boundary():
    roi_tokens = 4
    bootstrap = SIX_MICRO_CHUNK_PLAN.stages(8)
    assert [
        stage.cache_valid_tokens(roi_tokens).end for stage in bootstrap[:6]
    ] == [4, 8, 12, 16, 20, 24]
    first_steady = bootstrap[6]
    assert (
        first_steady.cache_write_tokens(roi_tokens).start,
        first_steady.cache_write_tokens(roi_tokens).end,
    ) == (24, 56)
    assert first_steady.cache_valid_tokens(roi_tokens).end == 56
    assert first_steady.compress_before is False
    second_steady = bootstrap[7]
    assert (
        second_steady.cache_write_tokens(roi_tokens).start,
        second_steady.cache_write_tokens(roi_tokens).end,
    ) == (24, 56)
    assert second_steady.cache_valid_tokens(roi_tokens).end == 56
    assert second_steady.compress_before is True
