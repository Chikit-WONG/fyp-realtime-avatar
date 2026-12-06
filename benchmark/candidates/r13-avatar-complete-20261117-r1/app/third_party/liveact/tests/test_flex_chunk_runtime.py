"""CPU tests of the same planning and KV mutation used by the GPU path."""
import unittest
import ast
import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import numpy as np

from liveact_experiments.chunk_plan import get_chunk_plan
from liveact_experiments.flex_plan import (
    RuntimeFlexChunkPlan, compact_kv_memory, noise_segments, normalize_chunk_schedule, resolve_chunk_plan,
    validate_flexible_variant,
)
from liveact_experiments.runtime import DecodeHistory, audio_window_start, stage_count_for_audio
from liveact_experiments.variants import get_variant


class FlexibleChunkRuntimeTests(unittest.TestCase):
    def test_runtime_two_two_burst_replaces_one_four_without_shifting_tail(self):
        for arm_at in range(3, 12):
            plan = RuntimeFlexChunkPlan(resolve_chunk_plan((1, 2, 4)))
            stages = []
            for index in range(20):
                if index == arm_at:
                    before = plan.generated_before(index)
                    plan.request_burst()
                stage = plan.stage(index)
                stages.append(stage)
                self.assertLessEqual(stage.cache_write_latents.end, 15)
            self.assertEqual(
                [stage.latent_count for stage in stages[arm_at:arm_at + 3]],
                [2, 2, 4],
            )
            self.assertEqual(stages[arm_at + 2].generated_latents.start, before + 4)
            self.assertEqual(stages[arm_at + 2].output_frames.start, 1 + (before + 3) * 4)

    def test_overlapping_runtime_bursts_keep_every_cache_phase_valid(self):
        for arm_at in range(3, 80):
            for overlap in (0, 1, 2, 3):
                plan = RuntimeFlexChunkPlan(resolve_chunk_plan((1, 2, 4)))
                previous_end = 0
                for index in range(arm_at + 24):
                    if index == arm_at or index == arm_at + overlap:
                        plan.request_burst()
                    stage = plan.stage(index)
                    self.assertEqual(stage.generated_latents.start, previous_end)
                    self.assertLessEqual(stage.cache_write_latents.end, 15)
                    if stage.compress_before:
                        self.assertGreaterEqual(stage.cache_valid_before_latents, 14)
                        self.assertLessEqual(stage.cache_valid_before_latents, 15)
                    previous_end = stage.generated_latents.end

    def test_runtime_one_four_burst_keeps_first_mouth_at_one_latent(self):
        for arm_at in range(3, 80):
            plan = RuntimeFlexChunkPlan(resolve_chunk_plan((1, 2, 4)))
            stages = []
            for index in range(arm_at + 16):
                if index == arm_at:
                    plan.request_burst((1, 4))
                stage = plan.stage(index)
                stages.append(stage)
                self.assertLessEqual(stage.cache_write_latents.end, 15)
                self.assertGreaterEqual(stage.output_frames.end, stage.output_frames.start)
            counts = [stage.latent_count for stage in stages[arm_at:arm_at + 4]]
            self.assertEqual(counts[0], 1)
            self.assertIn(counts[1], (2, 4))
            self.assertEqual(stages[arm_at].output_frames.end - stages[arm_at].output_frames.start, 4)

    def test_runtime_two_four_burst_bridges_unsafe_cache_phases(self):
        for arm_at in range(3, 80):
            plan = RuntimeFlexChunkPlan(resolve_chunk_plan((1, 2, 4)))
            stages = []
            for index in range(arm_at + 24):
                if index == arm_at:
                    plan.request_burst((2, 4))
                stage = plan.stage(index)
                stages.append(stage)
                self.assertLessEqual(stage.cache_write_latents.end, 15)
            counts = [stage.latent_count for stage in stages[arm_at:arm_at + 4]]
            self.assertEqual(counts[0], 2)
            self.assertTrue(counts[:2] == [2, 4] or counts[:3] == [2, 2, 4])

    def test_overlapping_two_four_requests_remain_cache_safe(self):
        for arm_at in range(3, 40):
            for overlap in (0, 1, 2, 3):
                plan = RuntimeFlexChunkPlan(resolve_chunk_plan((1, 2, 4)))
                previous_end = 0
                for index in range(arm_at + 20):
                    if index == arm_at or index == arm_at + overlap:
                        plan.request_burst((2, 4))
                    stage = plan.stage(index)
                    self.assertEqual(stage.generated_latents.start, previous_end)
                    self.assertLessEqual(stage.cache_write_latents.end, 15)
                    previous_end = stage.generated_latents.end

    def test_actual_pool_switch_releases_old_storage_before_allocation(self):
        # Execute just the production method with a CPU allocator/CUDA stub;
        # importing demo itself would initialize Torch and require GPU packages.
        source = Path(__file__).parents[1] / 'demo.py'
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'DistributedVideoEngine')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_select_kv_cache')
        calls = []
        namespace = {'gc': gc, 'torch': SimpleNamespace(cuda=SimpleNamespace(
            synchronize=lambda device: calls.append('sync'),
            empty_cache=lambda: calls.append('empty'),
        ))}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), 'exec'), namespace)
        select = namespace['_select_kv_cache']
        worker = SimpleNamespace(device=0, kv_cache_pool={})
        old_tensor = np.ones((1, 14, 2))
        retired_ref = weakref.ref(old_tensor)
        # Prepared snapshots own independent prefix copies and remain valid.
        prepared_prefix = old_tensor[:, :1].copy()
        worker.kv_cache_pool[7] = {'k': old_tensor}
        worker.kv_cache = worker.kv_cache_pool[7]
        del old_tensor
        roi = {'k': np.zeros((1, 14, 1))}
        worker.kv_cache_pool[3] = roi
        def allocate(tokens, capacity):
            self.assertIsNone(retired_ref(), 'allocation must not overlap the old capacity pool')
            self.assertEqual(calls, ['sync', 'empty'])
            return {'k': np.zeros((1, capacity, 2))}
        worker._allocate_kv_cache = allocate
        new = select(worker, 7, 15)
        self.assertEqual(set(worker.kv_cache_pool), {3, (7, 15)})
        self.assertIs(worker.kv_cache_pool[3], roi)
        np.testing.assert_array_equal(prepared_prefix, np.ones((1, 1, 2)))
        self.assertIs(select(worker, 7, 15), new)
        retired_ref = weakref.ref(new['k'])
        del new
        calls.clear()
        select(worker, 7, 14)
        self.assertEqual(set(worker.kv_cache_pool), {3, 7})

    def test_legacy_default_identity_and_canonical_parameters(self):
        legacy = get_chunk_plan('micro_steady2')
        self.assertIs(resolve_chunk_plan(None), legacy)
        for raw in ([1, 5, 2], '[1,5,2,2,2]', '1,5,2,2'):
            self.assertIs(resolve_chunk_plan(raw), legacy)
        self.assertEqual(normalize_chunk_schedule('1,2,4,4'), (1, 2, 4))
        self.assertEqual(normalize_chunk_schedule('1,1,2,4,4'), (1, 1, 2, 4))
        self.assertEqual(legacy.frame_counts(5), (1, 20, 8, 8, 8))
        for raw in ([], [True, 2], [1, 0], [1, 2.0], '1,no', '[1,2.0]', [1, 3]):
            with self.assertRaises(ValueError):
                normalize_chunk_schedule(raw)
        with self.assertRaises(ValueError):
            resolve_chunk_plan([1, 2], 'F')
        with self.assertRaises(ValueError):
            validate_flexible_variant(resolve_chunk_plan([1, 2]), get_variant('V'), 2)

    def test_real_blocks_cross_boundaries_without_splitting(self):
        for schedule, prefix in (
            ((1, 2), (1, 2, 2, 2)),
            ((1, 2, 4), (1, 2, 4, 4)),
            ((1, 1, 2, 4), (1, 1, 2, 4, 4, 2, 4)),
        ):
            plan = resolve_chunk_plan(schedule)
            self.assertEqual(plan.latent_counts(len(prefix)), prefix)
            generated = output = compressions = 0
            for stage in plan.stages(500):
                self.assertEqual(stage.generated_latents.start, generated)
                self.assertEqual(stage.output_frames.start, output)
                self.assertEqual(stage.cache_write_latents.length, stage.latent_count)
                self.assertLessEqual(stage.cache_valid_latents.end, 15)
                if stage.compress_before:
                    expected_valid = 14 if schedule == (1, 1, 2, 4) else 15
                    self.assertEqual(stage.cache_valid_before_latents, expected_valid)
                    expected_write = 6 if schedule == (1, 1, 2, 4) else 7
                    self.assertEqual(stage.cache_write_latents.start, expected_write)
                    compressions += 1
                self.assertEqual(audio_window_start(plan, stage.index), compressions * 32)
                generated += stage.latent_count
                output += stage.frame_count
                self.assertEqual(output, 1 + (generated - 1) * 4)
            self.assertGreater(compressions, 100)
            self.assertEqual(stage_count_for_audio(plan, output / 20), 500)

    def test_actual_compaction_preserves_spill_and_all_recent_tokens(self):
        for schedule in ((1, 2), (1, 2, 4), (1, 1, 2, 4)):
            plan = resolve_chunk_plan(schedule)
            for frame_tokens in (1, 3):
                # Two separate denoising caches: distinct values reveal any
                # accidental cross-step reuse. NaNs detect unwritten reads.
                for step in range(2):
                    k = np.full((1, 15 * frame_tokens, 2), np.nan)
                    v = np.full_like(k, np.nan)
                    def compress(a):
                        return a.reshape(1, 5, frame_tokens, 2).mean(axis=1)
                    for stage in plan.stages(80):
                        if stage.compress_before:
                            old_k, old_v = k.copy(), v.copy()
                            compact_kv_memory(k, v, frame_tokens, 15 * frame_tokens, compress, compress)
                            for actual, old in ((k, old_k), (v, old_v)):
                                np.testing.assert_array_equal(actual[:, :2 * frame_tokens], old[:, :2 * frame_tokens])
                                np.testing.assert_array_equal(actual[:, 2 * frame_tokens:3 * frame_tokens], compress(old[:, 2 * frame_tokens:7 * frame_tokens]))
                                np.testing.assert_array_equal(actual[:, 3 * frame_tokens:4 * frame_tokens], compress(old[:, 7 * frame_tokens:12 * frame_tokens]))
                                np.testing.assert_array_equal(actual[:, 4 * frame_tokens:7 * frame_tokens], old[:, 12 * frame_tokens:15 * frame_tokens])
                        write = stage.cache_write_tokens(frame_tokens)
                        absolute = np.repeat(np.arange(stage.generated_latents.start, stage.generated_latents.end), frame_tokens)
                        k[:, write.start:write.end] = absolute[None, :, None] + step * 10000
                        v[:, write.start:write.end] = absolute[None, :, None] + step * 10000 + 1000
                        self.assertFalse(np.isnan(k[:, :write.end]).any())
                        self.assertFalse(np.isnan(v[:, :write.end]).any())

    def test_noise_is_identical_across_groupings_and_boundary_crossings(self):
        def generate(start, count):
            arrays = []
            for seed, size, lo, hi in noise_segments(start, count, 42):
                arrays.append(np.random.default_rng(seed).normal(size=(16, size, 2))[:, lo:hi])
            return np.concatenate(arrays, axis=1)
        expected = generate(0, 200)
        for schedule in ((1, 2), (1, 2, 4), (1, 1, 2, 4)):
            plan = resolve_chunk_plan(schedule)
            stages = plan.stages(110)
            joined = np.concatenate([generate(s.generated_latents.start, s.latent_count) for s in stages], axis=1)
            np.testing.assert_array_equal(joined[:, :200], expected)
        self.assertEqual(list(noise_segments(5, 2, 42)), [(42, 6, 5, 6), (42 + 6 * 104729, 8, 0, 1)])

    def test_rolling_decode_context_preserves_latent_identity(self):
        for schedule in ((1, 2), (1, 2, 4), (1, 1, 2, 4)):
            plan, history = resolve_chunk_plan(schedule), DecodeHistory()
            for stage in plan.stages(100):
                start, end = stage.generated_latents.start, stage.generated_latents.end
                latent = np.arange(start, end).reshape(1, -1, 1)
                inputs, drop = history.decode_input(stage, latent, lambda xs, dim: np.concatenate(xs, axis=dim))
                np.testing.assert_array_equal(inputs.reshape(-1), np.arange(max(0, start - 3), end))
                self.assertEqual((inputs.shape[1] - 1) * 4 + 1 - drop, stage.frame_count)
                self.assertLessEqual(inputs.shape[1], 3 + stage.latent_count)


if __name__ == '__main__':
    unittest.main()
