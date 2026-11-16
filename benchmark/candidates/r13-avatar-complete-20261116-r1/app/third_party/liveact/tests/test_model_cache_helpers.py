import ast
from pathlib import Path
import unittest


MODEL_MEMORY_PATH = (
    Path(__file__).resolve().parents[1] / "model_liveact" / "model_memory.py"
)


def load_helpers(*names):
    """Load only pure-Python helpers, without importing Torch/CUDA modules."""
    source = MODEL_MEMORY_PATH.read_text(encoding="utf-8")
    module = ast.parse(source, filename=str(MODEL_MEMORY_PATH))
    helper_nodes = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name in names
    ]
    if {node.name for node in helper_nodes} != set(names):
        raise AssertionError("one or more requested model cache helpers are missing")
    helper_module = ast.Module(body=helper_nodes, type_ignores=[])
    ast.fix_missing_locations(helper_module)
    namespace = {}
    exec(compile(helper_module, str(MODEL_MEMORY_PATH), "exec"), namespace)
    return tuple(namespace[name] for name in names)


(
    resolve_kv_cache_ranges,
    resolve_kv_cache_working_tokens,
    resolve_audio_projection,
    resolve_roi_attention_plan,
    build_rectangular_roi_token_indices,
    build_absolute_rope_index_plan,
) = load_helpers(
    "resolve_kv_cache_ranges",
    "resolve_kv_cache_working_tokens",
    "resolve_audio_projection",
    "resolve_roi_attention_plan",
    "build_rectangular_roi_token_indices",
    "build_absolute_rope_index_plan",
)


class ResolveKvCacheRangesTests(unittest.TestCase):
    def test_legacy_first_chunk_preserves_six_frame_prefix(self):
        self.assertEqual(
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=60,
                frame_seqlen=10,
                start_idx=0,
                end_idx=60,
            ),
            (0, 60, 60),
        )

    def test_legacy_second_chunk_preserves_eight_frame_suffix(self):
        self.assertEqual(
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=80,
                frame_seqlen=10,
                start_idx=60,
                end_idx=140,
            ),
            (60, 140, 140),
        )

    def test_dynamic_one_plus_five_plus_eight_ranges(self):
        stages = (
            (10, 10, 0, 10, (0, 10, 10)),
            (50, 60, 10, 60, (10, 60, 60)),
            (80, 140, 60, 140, (60, 140, 140)),
        )
        for current_tokens, valid_tokens, write_start, write_end, expected in stages:
            with self.subTest(expected=expected):
                self.assertEqual(
                    resolve_kv_cache_ranges(
                        cache_capacity=140,
                        current_tokens=current_tokens,
                        frame_seqlen=10,
                        start_idx=write_start,
                        end_idx=write_end,
                        valid_tokens=valid_tokens,
                        write_start=write_start,
                        write_end=write_end,
                    ),
                    expected,
                )

    def test_metadata_must_be_complete(self):
        with self.assertRaisesRegex(ValueError, "must be supplied together"):
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=10,
                frame_seqlen=10,
                valid_tokens=10,
                write_start=0,
            )

    def test_write_range_must_match_current_tokens(self):
        with self.assertRaisesRegex(ValueError, "current key/value token count"):
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=20,
                frame_seqlen=10,
                valid_tokens=10,
                write_start=0,
                write_end=10,
            )

    def test_valid_prefix_must_include_write_range(self):
        with self.assertRaisesRegex(ValueError, "complete write range"):
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=50,
                frame_seqlen=10,
                valid_tokens=50,
                write_start=10,
                write_end=60,
            )

    def test_valid_prefix_must_end_on_a_frame_boundary(self):
        with self.assertRaisesRegex(ValueError, "complete latent frames"):
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=10,
                frame_seqlen=10,
                valid_tokens=11,
                write_start=0,
                write_end=10,
            )

    def test_write_range_must_cover_whole_roi_frames(self):
        with self.assertRaisesRegex(ValueError, "complete latent frames"):
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=10,
                frame_seqlen=10,
                valid_tokens=20,
                write_start=5,
                write_end=15,
            )

    def test_rejects_ranges_past_capacity(self):
        with self.assertRaisesRegex(ValueError, "exceeds cache capacity"):
            resolve_kv_cache_ranges(
                cache_capacity=140,
                current_tokens=80,
                frame_seqlen=10,
                valid_tokens=150,
                write_start=70,
                write_end=150,
            )


class ResolveKvCacheWorkingTokensTests(unittest.TestCase):
    def test_active_range_materializes_only_valid_prefix(self):
        self.assertEqual(
            resolve_kv_cache_working_tokens(
                cache_capacity=140,
                valid_tokens=10,
                active_range_enabled=True,
            ),
            10,
        )

    def test_control_path_materializes_full_preallocated_cache(self):
        self.assertEqual(
            resolve_kv_cache_working_tokens(
                cache_capacity=140,
                valid_tokens=10,
                active_range_enabled=False,
            ),
            140,
        )

    def test_full_valid_prefix_is_identical_for_both_paths(self):
        active = resolve_kv_cache_working_tokens(140, 140, True)
        control = resolve_kv_cache_working_tokens(140, 140, False)
        self.assertEqual(active, control)

    def test_rejects_non_boolean_ab_switch(self):
        with self.assertRaisesRegex(TypeError, "must be bool"):
            resolve_kv_cache_working_tokens(140, 10, 1)

    def test_rejects_valid_prefix_past_capacity(self):
        with self.assertRaisesRegex(ValueError, "exceeds cache capacity"):
            resolve_kv_cache_working_tokens(140, 150, True)


class AudioProjectionContractTests(unittest.TestCase):
    def test_skip_audio_accepts_missing_audio_without_projection(self):
        self.assertFalse(resolve_audio_projection(False, True))

    def test_conditioned_forward_requires_audio(self):
        with self.assertRaisesRegex(ValueError, "audio is required"):
            resolve_audio_projection(False, False)

    def test_existing_audio_path_remains_enabled(self):
        self.assertTrue(resolve_audio_projection(True, False))
        self.assertTrue(resolve_audio_projection(True, True))


class RoiAttentionPlanTests(unittest.TestCase):
    def test_kv_mode_keeps_full_queries_and_compacts_cache_frames(self):
        plan = resolve_roi_attention_plan(
            roi_mode="kv",
            input_grid_size=(2, 4, 5),
            roi_bounds=(1, 1, 3, 4),
            full_grid_size=(4, 5),
            temporal_start=7,
        )
        self.assertEqual(plan["query_frame_tokens"], 20)
        self.assertEqual(plan["cache_frame_tokens"], 6)
        self.assertEqual(plan["query_spatial_bounds"], (0, 0, 4, 5))
        self.assertTrue(plan["gather_kv"])
        self.assertEqual(plan["temporal_start"], 7)

    def test_all_mode_requires_cropped_input_and_uses_absolute_bounds(self):
        plan = resolve_roi_attention_plan(
            roi_mode="all",
            input_grid_size=(2, 2, 3),
            roi_bounds=(1, 1, 3, 4),
            full_grid_size=(4, 5),
            temporal_start=7,
        )
        self.assertEqual(plan["query_frame_tokens"], 6)
        self.assertEqual(plan["cache_frame_tokens"], 6)
        self.assertEqual(plan["query_spatial_bounds"], (1, 1, 3, 4))
        self.assertFalse(plan["gather_kv"])

    def test_full_mode_retains_full_frame_cache_length(self):
        plan = resolve_roi_attention_plan(
            roi_mode="full",
            input_grid_size=(6, 4, 5),
        )
        self.assertEqual(plan["query_frame_tokens"], 20)
        self.assertEqual(plan["cache_frame_tokens"], 20)
        self.assertIsNone(plan["temporal_start"])

    def test_roi_modes_require_explicit_temporal_origin(self):
        with self.assertRaisesRegex(ValueError, "explicit temporal_start"):
            resolve_roi_attention_plan(
                roi_mode="kv",
                input_grid_size=(2, 4, 5),
                roi_bounds=(1, 1, 3, 4),
                full_grid_size=(4, 5),
            )

    def test_kv_mode_rejects_a_cropped_query_grid(self):
        with self.assertRaisesRegex(ValueError, "full-grid input"):
            resolve_roi_attention_plan(
                roi_mode="kv",
                input_grid_size=(2, 2, 3),
                roi_bounds=(1, 1, 3, 4),
                full_grid_size=(4, 5),
                temporal_start=0,
            )

    def test_all_mode_rejects_an_uncropped_query_grid(self):
        with self.assertRaisesRegex(ValueError, "cropped exactly"):
            resolve_roi_attention_plan(
                roi_mode="all",
                input_grid_size=(2, 4, 5),
                roi_bounds=(1, 1, 3, 4),
                full_grid_size=(4, 5),
                temporal_start=0,
            )

    def test_rectangle_token_gather_is_frame_major(self):
        indices = build_rectangular_roi_token_indices(
            num_frames=2,
            full_grid_size=(3, 4),
            roi_bounds=(1, 1, 3, 3),
        )
        self.assertEqual(indices, (5, 6, 9, 10, 17, 18, 21, 22))
        tokens = tuple(chr(ord("a") + index) for index in range(24))
        gathered = tuple(tokens[index] for index in indices)
        self.assertEqual(gathered, ("f", "g", "j", "k", "r", "s", "v", "w"))

    def test_absolute_rope_plan_preserves_original_spatial_coordinates(self):
        plan = build_absolute_rope_index_plan(
            num_frames=2,
            temporal_start=5,
            spatial_bounds=(1, 2, 3, 4),
            full_grid_size=(4, 5),
        )
        self.assertEqual(plan["temporal_indices"], (5, 6))
        self.assertEqual(plan["y_indices"], (1, 2))
        self.assertEqual(plan["x_indices"], (2, 3))
        self.assertEqual(plan["tokens_per_frame"], 4)
        self.assertEqual(plan["total_tokens"], 8)

    def test_stage0_migrated_keys_and_stage1_queries_share_absolute_roi_coordinates(self):
        bounds = (1, 2, 3, 4)
        full_grid = (4, 5)
        migrated_key_plan = build_absolute_rope_index_plan(
            num_frames=2,
            temporal_start=0,
            spatial_bounds=bounds,
            full_grid_size=full_grid,
        )
        stage1_query_plan = build_absolute_rope_index_plan(
            num_frames=1,
            temporal_start=1,
            spatial_bounds=bounds,
            full_grid_size=full_grid,
        )
        self.assertEqual(migrated_key_plan["temporal_indices"], (0, 1))
        self.assertEqual(stage1_query_plan["temporal_indices"], (1,))
        self.assertEqual(
            migrated_key_plan["y_indices"], stage1_query_plan["y_indices"]
        )
        self.assertEqual(
            migrated_key_plan["x_indices"], stage1_query_plan["x_indices"]
        )
        self.assertEqual(
            resolve_kv_cache_ranges(
                cache_capacity=14 * migrated_key_plan["tokens_per_frame"],
                current_tokens=stage1_query_plan["tokens_per_frame"],
                frame_seqlen=migrated_key_plan["tokens_per_frame"],
                valid_tokens=2 * migrated_key_plan["tokens_per_frame"],
                write_start=migrated_key_plan["tokens_per_frame"],
                write_end=2 * migrated_key_plan["tokens_per_frame"],
            ),
            (4, 8, 8),
        )


if __name__ == "__main__":
    unittest.main()
