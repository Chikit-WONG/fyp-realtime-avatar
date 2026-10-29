import ast
from pathlib import Path

import numpy as np
import pytest

from liveact_experiments.indexed_tokens import (
    INDEXED_TOKEN_BUCKETS,
    frame_major_indexed_token_indices,
    indexed_token_footprint,
    select_indexed_tokens,
)
from liveact_experiments.masking import build_mask_profiles_with_diagnostics
from liveact_experiments.runtime import (
    compact_full_frame_kv_prefix_indexed,
    resolve_stage_roi_mode,
)
from liveact_experiments.variants import VARIANTS


ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = (ROOT / "model_liveact" / "model_memory.py").read_text(encoding="utf-8")
DEMO_SOURCE = (ROOT / "demo.py").read_text(encoding="utf-8")


def _load_model_helpers(*names):
    # Most extracted helpers are pure shape/index contracts. Keep them usable
    # in the lightweight CPU suite; only the tensor scatter test needs Torch.
    try:
        import torch
    except ModuleNotFoundError:
        torch = None

    module = ast.parse(MODEL_SOURCE)
    nodes = [
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert {node.name for node in nodes} == set(names)
    namespace = {"torch": torch}
    ast.fix_missing_locations(module := ast.Module(body=nodes, type_ignores=[]))
    exec(compile(module, "model_memory.py", "exec"), namespace)
    return tuple(namespace[name] for name in names)


(
    resolve_roi_attention_plan,
    build_indexed_absolute_rope_plan,
    resolve_indexed_audio_shape,
    scatter_indexed_head_output,
) = _load_model_helpers(
    "resolve_roi_attention_plan",
    "build_indexed_absolute_rope_plan",
    "resolve_indexed_audio_shape",
    "scatter_indexed_head_output",
)


def test_q_is_independent_single_card_indexed_variant():
    q = VARIANTS["Q"]
    assert q.spatial_token_layout == "indexed"
    assert q.roi_mode_for_stage(0) == "full"
    assert q.roi_mode_for_stage(1) == "indexed"
    assert q.world_size == 1
    assert q.mask_profile == "indexed_compute_v4"
    assert q.background_lock is True


def test_256_selector_covers_lock_support_and_pads_to_one_fixed_bucket():
    support = np.zeros((26, 16), dtype=np.float32)
    support.reshape(-1)[30:350] = 1.0
    selection = select_indexed_tokens(
        support,
        lock_mask=support,
        full_grid_size=(26, 16),
        threshold=0.10,
        min_reduction=0.125,
    )
    assert INDEXED_TOKEN_BUCKETS[(26, 16)] == (352,)
    assert not selection.fallback
    assert selection.required_tokens == 320
    assert selection.active_tokens == 352
    assert selection.padded_tokens == 32
    assert set(np.flatnonzero(support.reshape(-1))).issubset(selection.spatial_indices)
    assert selection.diagnostics["cache_background_kv_tokens_retained"] == 0
    assert selection.diagnostics["support_threshold"] == 0.10


def test_256_selector_fails_closed_when_required_support_exceeds_bucket():
    support = np.zeros((26, 16), dtype=np.float32)
    support.reshape(-1)[:353] = 1.0
    selection = select_indexed_tokens(
        support,
        full_grid_size=(26, 16),
        threshold=0.10,
        min_reduction=0.125,
    )
    assert selection.fallback
    assert selection.active_tokens == 416
    assert selection.fallback_reason == (
        "no_fixed_bucket_meets_required_support_and_min_reduction"
    )
    assert resolve_stage_roi_mode(
        "indexed",
        "full_stage0_then_person_roi",
        1,
        roi_full_frame=selection.fallback,
    ) == "full"


def test_416_track_uses_one_aligned_bucket_and_truthful_12_percent_gate():
    support = np.zeros((45, 26), dtype=np.float32)
    support.reshape(-1)[:969] = 1.0
    selection = select_indexed_tokens(
        support,
        full_grid_size=(45, 26),
        threshold=0.10,
        min_reduction=0.12,
    )
    assert INDEXED_TOKEN_BUCKETS[(45, 26)] == (1024,)
    assert not selection.fallback
    assert selection.active_tokens == 1024
    assert selection.padded_tokens == 55
    assert selection.reduction == 1.0 - 1024 / 1170


def test_unsupported_world_size_and_grid_fail_closed_with_reason():
    support = np.ones((2, 2), dtype=np.float32)
    multi_card = select_indexed_tokens(
        support,
        full_grid_size=(2, 2),
        bucket_sizes=(2,),
        min_reduction=0.25,
        world_size=2,
    )
    assert multi_card.fallback_reason == "indexed_tokens_require_world_size_1"
    unsupported = select_indexed_tokens(
        support,
        full_grid_size=(2, 2),
        min_reduction=0.25,
    )
    assert unsupported.fallback_reason == "unsupported_compile_grid"


def test_frame_major_indices_repeat_exact_same_non_rectangular_layout():
    assert frame_major_indexed_token_indices(
        (0, 5, 11), full_grid_size=(3, 4), latent_frames=2
    ) == (0, 5, 11, 12, 17, 23)


def test_indexed_footprint_hard_excludes_every_inactive_latent_cell():
    footprint = indexed_token_footprint(
        (0, 5),
        full_grid_size=(2, 3),
        output_grid_size=(4, 6),
    )
    assert footprint.dtype == np.bool_
    assert footprint.shape == (4, 6)
    assert footprint[:2, :2].all()
    assert footprint[2:, 4:].all()
    assert not footprint[:2, 2:].any()
    assert not footprint[2:, :4].any()


def test_indexed_attention_plan_preserves_absolute_coordinates():
    plan = resolve_roi_attention_plan(
        roi_mode="indexed",
        input_grid_size=(2, 4, 5),
        full_grid_size=(4, 5),
        temporal_start=7,
        active_spatial_indices=(0, 7, 19),
    )
    assert plan["query_frame_tokens"] == plan["cache_frame_tokens"] == 3
    assert plan["gather_model_tokens"] is True
    rope = build_indexed_absolute_rope_plan(
        num_frames=2,
        temporal_start=7,
        spatial_indices=(0, 7, 19),
        full_grid_size=(4, 5),
    )
    assert rope["temporal_indices"] == (7, 8)
    assert rope["y_indices"] == (0, 1, 3)
    assert rope["x_indices"] == (0, 2, 4)
    assert rope["total_tokens"] == 6
    assert plan["input_grid_size"][0] * plan["query_frame_tokens"] == 6
    assert resolve_indexed_audio_shape(plan) == (2, 1, 3)


def test_indexed_head_scatter_zero_fills_every_inactive_patch():
    torch = pytest.importorskip("torch", reason="optional tensor-level check; runs in the GPU environment")
    scatter_indexed_head_output.__globals__["torch"] = torch

    active = torch.tensor([[[10.0], [20.0], [30.0]]])
    dense = scatter_indexed_head_output(
        active,
        torch.tensor([0, 3, 5], dtype=torch.long),
        6,
    )
    assert dense.shape == (1, 6, 1)
    assert dense.flatten().tolist() == [10.0, 0.0, 0.0, 20.0, 0.0, 30.0]


def test_indexed_head_scatter_avoids_value_extracting_item_calls():
    scatter_source = MODEL_SOURCE[
        MODEL_SOURCE.index("def scatter_indexed_head_output"):
        MODEL_SOURCE.index("def sinusoidal_embedding_1d")
    ]
    assert "dense_token_indices.min().item()" not in scatter_source
    assert "dense_token_indices.max().item()" not in scatter_source
    assert "torch._assert(" in scatter_source


def test_indexed_cache_migration_gathers_kv_and_fp8_scales_exactly():
    source = {
        0: {
            "k": np.arange(24, dtype=np.uint8).reshape(1, 12, 2),
            "v": np.arange(24, 48, dtype=np.uint8).reshape(1, 12, 2),
            "k_scale": np.arange(12, dtype=np.float32).reshape(1, 12, 1),
            "v_scale": np.arange(12, 24, dtype=np.float32).reshape(1, 12, 1),
            "valid_tokens": 12,
            "write_start": 0,
            "write_end": 12,
            "active_range_fp8": True,
        }
    }
    destination = {
        0: {
            "k": np.zeros((1, 42, 2), dtype=np.uint8),
            "v": np.zeros((1, 42, 2), dtype=np.uint8),
            "k_scale": np.ones((1, 42, 1), dtype=np.float32),
            "v_scale": np.ones((1, 42, 1), dtype=np.float32),
        }
    }
    diagnostics = compact_full_frame_kv_prefix_indexed(
        source,
        destination,
        full_grid_size=(3, 4),
        spatial_indices=(0, 5, 11),
    )
    assert np.array_equal(destination[0]["k"][:, :3], source[0]["k"][:, [0, 5, 11]])
    assert np.array_equal(
        destination[0]["k_scale"][:, :3], source[0]["k_scale"][:, [0, 5, 11]]
    )
    assert destination[0]["valid_tokens"] == 3
    assert diagnostics["background_kv_tokens_retained"] == 0


def test_indexed_compute_profile_is_explicitly_aggressive_but_keeps_wide_composite():
    alpha = np.zeros((416, 256), dtype=np.float32)
    alpha[90:400, 20:235] = 1.0
    profiles, diagnostics = build_mask_profiles_with_diagnostics(
        alpha, profile="indexed_compute_v4"
    )
    assert np.array_equal(profiles["compute"], profiles["lock"])
    assert diagnostics["experimental_edge_risk"] is True
    assert diagnostics["compute_dilation_pixels"] == 3
    assert (profiles["composite"] >= 0.10).sum() > (profiles["lock"] >= 0.10).sum()


def test_demo_wires_indexed_audio_dense_scatter_and_fail_closed_selection():
    assert "'active_spatial_indices': static['indexed_spatial_indices']" in DEMO_SOURCE
    assert "compact_full_frame_kv_prefix_indexed(" in DEMO_SOURCE
    assert "indexed stage reached without an active fail-closed selection" in DEMO_SOURCE
    assert "'indexed_required_tokens_per_latent'" in DEMO_SOURCE
    assert "audio_shape = resolve_indexed_audio_shape(roi_plan)" in MODEL_SOURCE
    assert "x = scatter_indexed_head_output(" in MODEL_SOURCE
    assert "indexed_token_footprint(" in DEMO_SOURCE
    assert "'indexed_lock_alpha_outside_active_hard_zeroed': True" in DEMO_SOURCE
    # Backend choice happens only after indexed absolute RoPE, so SageAttention
    # and SDPA consume the same Q/K/V layout contract.
    indexed_branch = MODEL_SOURCE.split('elif roi_mode == "indexed":', 1)[1]
    backend_branch = indexed_branch.split("self._store_kv_cache", 1)[0]
    assert "sageattn(" in backend_branch
    assert "sdpa_attention(" in backend_branch
