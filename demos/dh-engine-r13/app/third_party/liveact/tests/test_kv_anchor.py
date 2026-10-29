"""KV anchor rebase: slot bookkeeping and cache copies (no CUDA needed)."""

import numpy as np
import pytest

from liveact_experiments.chunk_plan import get_chunk_plan
from liveact_experiments.flex_plan import FlexChunkPlan
from liveact_experiments.kv_anchor import (
    SlotTracker,
    apply_rebase,
    copies_preserve_compression,
    latent_for_frame,
    plan_for_anchor,
)


def test_latent_for_frame_matches_output_ranges():
    assert latent_for_frame(0) == 0
    assert latent_for_frame(1) == 1
    assert latent_for_frame(4) == 1
    assert latent_for_frame(5) == 2
    assert latent_for_frame(16) == 4
    assert latent_for_frame(17) == 5


def _track(plan, count):
    tracker = SlotTracker()
    stages = [plan.stage(index) for index in range(count)]
    for stage in stages:
        tracker.note_stage(stage)
    return tracker, stages


def test_tracker_follows_legacy_cycle_and_compression():
    plan = get_chunk_plan("micro_steady2")
    tracker, stages = _track(plan, plan.compression_start_stage_index + 1)
    compress_stage = stages[-1]
    assert compress_stage.compress_before
    # After compression the two raw short-term slots hold the last two
    # latents written before the compressing stage.
    before = sum(stage.latent_count for stage in stages[:-1])
    assert tracker.slot_latent[4] == before - 2
    assert tracker.slot_latent[5] == before - 1
    assert tracker.slot_latent[2] is None
    assert tracker.slot_latent[3] is None


def test_plan_rebase_copies_anchor_window_before_write():
    plan = get_chunk_plan("micro_steady2")
    tracker, stages = _track(plan, 8)
    stage = stages[-1]
    write_slot = stage.cache_write_latents.start
    latest = tracker.slot_latent[write_slot - 1]
    anchor = latest - 2
    # Latents older than the anchor pair were folded into the compressed
    # slots, so the resident window here is the anchor pair itself.
    rebase = tracker.plan_rebase(anchor, stage, window=2)
    assert rebase is not None
    assert rebase["latents"] == [anchor - 1, anchor]
    assert rebase["copies"] == [
        (tracker.latent_slot[anchor - 1], write_slot - 2),
        (tracker.latent_slot[anchor], write_slot - 1),
    ]
    tracker.commit_rebase(rebase, stage)
    assert tracker.slot_latent[write_slot - 1] == anchor
    assert tracker.slot_latent[write_slot - 2] == anchor - 1


def test_plan_rebase_is_empty_when_history_already_ends_at_anchor():
    plan = get_chunk_plan("micro_steady2")
    tracker, stages = _track(plan, 8)
    stage = stages[-1]
    latest = tracker.slot_latent[stage.cache_write_latents.start - 1]
    rebase = tracker.plan_rebase(latest, stage, window=4)
    assert rebase is not None
    assert rebase["copies"] == []


def test_plan_for_anchor_uses_the_raw_tail_not_the_stage():
    plan = FlexChunkPlan((1, 2, 4))
    tracker, stages = _track(plan, 10)
    stage = stages[-1]
    latest = tracker.slot_latent[stage.cache_write_latents.start - 1]
    # One latent behind the raw head is still in the tail; the plan covers
    # that pair only, not the whole 4-latent stage.
    resolved, rebase = plan_for_anchor(tracker, latest - 1, stage)
    assert rebase is not None
    assert resolved == latest - 1
    assert rebase["latents"][-1] == resolved
    assert len(rebase["latents"]) <= 2
    # Three latents back has already been summarised. Do not walk into the
    # permanent prefix slots to fake a hit.
    assert plan_for_anchor(tracker, latest - 3, stage) == (None, None)


def test_plan_for_anchor_gives_up_past_the_raw_tail():
    plan = get_chunk_plan("micro_steady2")
    tracker, stages = _track(plan, plan.compression_start_stage_index + 3)
    stage = stages[-1]
    resolved, rebase = plan_for_anchor(tracker, 3, stage)
    assert resolved is None and rebase is None


def test_plan_rebase_rejects_anchor_whose_raw_kv_is_gone():
    plan = get_chunk_plan("micro_steady2")
    tracker, stages = _track(plan, plan.compression_start_stage_index + 3)
    stage = stages[-1]
    # Latent 3 was folded into the compressed slots by the compression.
    assert tracker.plan_rebase(3, stage, window=4) is None


def test_plan_rebase_precompress_targets_last_raw_slots():
    plan = get_chunk_plan("micro_steady2")
    tracker = SlotTracker()
    stages = [plan.stage(index) for index in range(plan.compression_start_stage_index + 1)]
    for stage in stages[:-1]:
        tracker.note_stage(stage)
    pre_compression = dict(tracker.latent_slot)
    compress_stage = stages[-1]
    assert compress_stage.compress_before
    latest = max(pre_compression)
    rebase = tracker.plan_rebase_precompress(latest - 2, compress_stage, pre_compression)
    assert rebase is not None
    assert rebase["latents"] == [latest - 3, latest - 2]
    valid_before = compress_stage.cache_valid_before_latents
    assert [target for _s, target in rebase["copies"]] == [valid_before - 2, valid_before - 1]
    # A non-compressing stage has no pre-compression plan.
    assert tracker.plan_rebase_precompress(latest, stages[2], pre_compression) is None


def test_flex_plan_tracker_and_rebase():
    plan = FlexChunkPlan((1, 2))
    tracker, stages = _track(plan, 12)
    stage = stages[-1]
    write_slot = stage.cache_write_latents.start
    latest = tracker.slot_latent[write_slot - 1]
    rebase = tracker.plan_rebase(latest - 1, stage, window=3)
    assert rebase is not None
    assert rebase["latents"][-1] == latest - 1


def _layer(tokens, heads=2, dim=3, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "k": rng.normal(size=(1, tokens, heads, dim)).astype(np.float32),
        "v": rng.normal(size=(1, tokens, heads, dim)).astype(np.float32),
        "k_scale": rng.normal(size=(1, tokens, heads, 1)).astype(np.float32),
        "v_scale": rng.normal(size=(1, tokens, heads, 1)).astype(np.float32),
    }


def test_rebase_into_the_summary_band_is_deferred():
    # Slots 7-11 are the next fold's inputs. The logged copies landed here
    # and the following compression mixed the anchor with unrebased neighbors.
    assert copies_preserve_compression([(13, 11), (14, 12)], False) is False
    assert copies_preserve_compression([(11, 9), (12, 10)], False) is False
    assert copies_preserve_compression([(13, 14)], True) is True
    assert copies_preserve_compression([(10, 11)], True) is False
    # The pair a compressing stage moves intact onto slots 4-5 is safe.
    assert copies_preserve_compression([(10, 12), (11, 13)], True) is True
    # Post-fold raw tail, and an already-aligned history.
    assert copies_preserve_compression([(13, 4), (14, 5)], False) is True
    assert copies_preserve_compression([], False) is True


def test_apply_rebase_copies_slots_and_scales_in_every_step_and_layer():
    frame_len = 5
    cache = {
        step: {layer: _layer(14 * frame_len, seed=step * 10 + layer) for layer in range(2)}
        for step in range(2)
    }
    originals = {
        step: {layer: {name: value.copy() for name, value in cache[step][layer].items()}
               for layer in range(2)}
        for step in range(2)
    }
    updated = apply_rebase(cache, [(10, 4), (11, 5)], frame_len)
    assert updated == 4
    for step in range(2):
        for layer in range(2):
            for name in ("k", "v", "k_scale", "v_scale"):
                got = cache[step][layer][name]
                want = originals[step][layer][name]
                np.testing.assert_array_equal(got[:, 4 * frame_len:5 * frame_len],
                                              want[:, 10 * frame_len:11 * frame_len])
                np.testing.assert_array_equal(got[:, 5 * frame_len:6 * frame_len],
                                              want[:, 11 * frame_len:12 * frame_len])
                # Untouched slots stay identical.
                np.testing.assert_array_equal(got[:, :4 * frame_len],
                                              want[:, :4 * frame_len])


def test_apply_rebase_without_scales_or_copies():
    frame_len = 2
    layer = _layer(6 * frame_len)
    layer["k_scale"] = None
    layer["v_scale"] = None
    cache = {0: {0: layer}}
    assert apply_rebase(cache, [], frame_len) == 0
    assert apply_rebase(cache, [(3, 1)], frame_len) == 1


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


@pytest.mark.parametrize('copies', [[(4, 5), (5, 6)], [(4, 5), (5, 4)]])
def test_rebase_preserves_overlapping_sources(copies):
    layer = _layer(16)
    originals = {name: value.copy() for name, value in layer.items()}
    apply_rebase({0: {0: layer}}, copies, 1)
    for source, target in copies:
        for name, tensor in layer.items():
            np.testing.assert_array_equal(tensor[:, target:target + 1],
                                          originals[name][:, source:source + 1])


def test_anchor_does_not_read_the_current_stages_unwritten_slots():
    plan = FlexChunkPlan((1, 2, 4))
    tracker, stages = _track(plan, 10)
    stage = stages[-1]
    # note_stage has recorded these slots, but the forward has not run yet.
    anchor = stage.generated_latents.end - 1
    resolved, rebase = plan_for_anchor(tracker, anchor, stage)
    if rebase is not None:
        assert resolved < stage.generated_latents.start
        assert all(latent < stage.generated_latents.start for latent in rebase['latents'])


def test_producer_anchor_at_compression_uses_the_prefold_cache():
    from liveact_experiments.kv_anchor import prepare_stage_anchor
    plan = get_chunk_plan('micro_steady2')
    tracker = SlotTracker()
    stages = [plan.stage(i) for i in range(plan.compression_start_stage_index + 1)]
    for stage in stages[:-1]:
        tracker.note_stage(stage)
    anchor = max(tracker.latent_slot) - 2
    original_slots = dict(tracker.latent_slot)
    layer = _layer(16)
    originals = {name: value.copy() for name, value in layer.items()}
    status, rebase = prepare_stage_anchor(tracker, stages[-1], anchor, {0: {0: layer}}, 1)
    assert status == 'applied'
    assert rebase['latents'] == [anchor - 1, anchor]
    for latent, target in zip(rebase['latents'], (12, 13)):
        for name, tensor in layer.items():
            source = original_slots[latent]
            np.testing.assert_array_equal(tensor[:, target:target + 1],
                                          originals[name][:, source:source + 1])


def test_producer_defers_anchor_that_would_pollute_the_summary_band():
    from liveact_experiments.kv_anchor import prepare_stage_anchor
    plan = FlexChunkPlan((1, 2, 4))
    tracker = SlotTracker()
    checked = False
    for i in range(25):
        stage = plan.stage(i)
        if not tracker.latent_slot:
            tracker.note_stage(stage)
            continue
        anchor = max(tracker.latent_slot) - 1
        layer = _layer(20)
        before = {name: tensor.copy() for name, tensor in layer.items()}
        status, rebase = prepare_stage_anchor(tracker, stage, anchor, {0: {0: layer}}, 1)
        if status == 'deferred':
            checked = True
            assert not copies_preserve_compression(rebase['copies'], stage.compress_before)
            for name in layer:
                np.testing.assert_array_equal(layer[name], before[name])
            break
    assert checked


def test_dual_fence_failure_leaves_the_audio_ring_unchanged():
    from concurrent.futures import Future
    from liveact_experiments.kv_anchor import apply_dual_rebase
    layer = _layer(16)
    before = {name: value.copy() for name, value in layer.items()}

    class Producer:
        def rebase_kv_async(self, copies):
            done = Future()
            done.set_exception(RuntimeError('producer stopped'))
            return done

    with pytest.raises(RuntimeError, match='producer stopped'):
        apply_dual_rebase(Producer(), {1: {0: layer}}, [(10, 4), (11, 5)], 1)
    for name in layer:
        np.testing.assert_array_equal(layer[name], before[name])


def test_dual_rebase_waits_for_the_auxiliary_ring_and_never_uses_main_step0():
    from concurrent.futures import Future
    from liveact_experiments.kv_anchor import apply_dual_rebase
    main = {step: {0: _layer(16, seed=step)} for step in (0, 1)}
    before = {step: {name: value.copy() for name, value in main[step][0].items()}
              for step in main}
    class Producer:
        def rebase_kv_async(self, copies):
            # The main ring must still be untouched while the fence runs.
            for name in main[1][0]:
                np.testing.assert_array_equal(main[1][0][name], before[1][name])
            done = Future()
            done.set_result(None)
            return done
    apply_dual_rebase(Producer(), main, [(4, 5), (5, 6)], 1)
    for name in main[0][0]:
        np.testing.assert_array_equal(main[0][0][name], before[0][name])
        np.testing.assert_array_equal(main[1][0][name][:, 6:7], before[1][name][:, 5:6])


@pytest.mark.parametrize('prefetched,future,status', [(True, False, 'prefetched'),
                                                     (False, True, 'future')])
def test_dual_boundary_keeps_inflight_prediction_and_waits_for_future_anchor(prefetched, future, status):
    from liveact_experiments.kv_anchor import dual_anchor_at_boundary
    schedule = FlexChunkPlan((1, 2, 4))
    tracker, stages = _track(schedule, 5)
    pre_slots = dict(tracker.latent_slot)
    stage = schedule.stage(5)
    tracker.note_stage(stage)
    anchor = stage.generated_latents.start if future else stage.generated_latents.start - 2
    class Producer:
        def rebase_kv_async(self, copies):
            raise AssertionError('must not mutate an already produced or future stage')
    assert dual_anchor_at_boundary(tracker, stage, Producer(), {}, 1,
                                   anchor * 4, prefetched=prefetched,
                                   pre_slots=pre_slots) == (status, None, None)


@pytest.mark.parametrize('anchor,known,blocked', [(20, False, True), (20, True, True),
                                                 (24, True, False), (28, True, False),
                                                 (4, True, False)])
def test_pending_anchor_suppresses_only_future_prefetch(anchor, known, blocked):
    import ast
    from types import SimpleNamespace
    from pathlib import Path
    import os
    # Execute the real submission method without importing the model or CUDA.
    source = ast.parse((Path(__file__).parents[1] / 'demo.py').read_text())
    cls = next(node for node in source.body if isinstance(node, ast.ClassDef)
               and node.name == 'DistributedVideoEngine')
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == '_stream_prefetch_next')
    api = SimpleNamespace(_stream_kv_anchor={'run': anchor})
    from liveact_experiments.kv_anchor import anchor_prefetch_requires_fence
    namespace = {'kv_anchor_enabled': lambda: True, 'experiment_api': api, 'os': os,
                 'anchor_prefetch_requires_fence': anchor_prefetch_requires_fence}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<real-prefetch>', 'exec'), namespace)
    submitted = []
    engine = SimpleNamespace(
        args=SimpleNamespace(seed=42),
        _initial_noise=lambda *a, **kw: 'noise',
        stream_step0=SimpleNamespace(submit=lambda *a, **kw: submitted.append(a)))
    args = (engine, 3, FlexChunkPlan((1, 2, 4)), {'context': []},
            {'run_id': 'run'}, True, (1, 1), None, None, 0)
    tracker, _ = _track(args[2], 3)
    kwargs = {'kv_tracker': tracker} if known else {}
    result = namespace['_stream_prefetch_next'](*args, **kwargs)
    assert bool(result) is not blocked
    assert len(submitted) == (0 if blocked else 1)
    if blocked:
        api._stream_kv_anchor.clear()
        assert namespace['_stream_prefetch_next'](*args, **kwargs) is True
    assert submitted[0][0] == 3



@pytest.mark.parametrize('index,relative,blocked', [(3, 1, False), (3, 0, False),
                                                  (3, -5, False), (3, -1, True),
                                                  (4, -1, False)])
def test_prefetch_is_blocked_only_for_real_cache_mutations(index, relative, blocked):
    from liveact_experiments.kv_anchor import anchor_prefetch_requires_fence
    plan = FlexChunkPlan((1, 2, 4))
    tracker, _ = _track(plan, index)
    before = dict(tracker.latent_slot), dict(tracker.slot_latent)
    latest = max(tracker.latent_slot)
    assert anchor_prefetch_requires_fence(tracker, plan.stage(index),
                                         (latest + relative) * 4) is blocked
    assert (tracker.latent_slot, tracker.slot_latent) == before


def test_an_aligned_prefetched_stage_consumes_the_anchor_without_a_cuda_fence():
    from liveact_experiments.kv_anchor import dual_anchor_at_boundary
    plan = FlexChunkPlan((1, 2, 4))
    tracker, _ = _track(plan, 3)
    stage = plan.stage(3)
    tracker.note_stage(stage)
    class Producer:
        def rebase_kv_async(self, copies):
            raise AssertionError('already-aligned KV must not wait for a producer fence')
    status, resolved, rebase = dual_anchor_at_boundary(
        tracker, stage, Producer(), {}, 1, 6 * 4, prefetched=True)
    assert status == 'applied' and resolved == 6 and rebase['copies'] == []


def test_prefetch_prediction_matches_real_boundary_decisions_across_ring_phases():
    from liveact_experiments.kv_anchor import anchor_prefetch_requires_fence, dual_anchor_at_boundary
    for schedule in ((1, 2), (1, 2, 4), (1, 1, 2, 4, 4, 2, 4)):
        plan = FlexChunkPlan(schedule)
        tracker = SlotTracker()
        for index in range(60):
            stage = plan.stage(index)
            for relative in (-5, -2, -1, 0, 1, 5):
                anchor = max(0, stage.generated_latents.start - 1 + relative) * 4
                predicted = anchor_prefetch_requires_fence(tracker, stage, anchor)
                before = dict(tracker.latent_slot)
                actual = SlotTracker()
                actual.latent_slot = dict(tracker.latent_slot)
                actual.slot_latent = dict(tracker.slot_latent)
                actual.note_stage(stage)
                status, _, _ = dual_anchor_at_boundary(
                    actual, stage, None, {}, 1, anchor,
                    prefetched=True, pre_slots=before)
                assert predicted is (status == 'prefetched'), (schedule, index, relative, status)
            tracker.note_stage(stage)


def test_runtime_stage_preview_does_not_consume_a_burst():
    from liveact_experiments.flex_plan import RuntimeFlexChunkPlan
    plan = RuntimeFlexChunkPlan(FlexChunkPlan((1, 2, 4)))
    for index in range(5):
        plan.stage(index)
    plan.request_burst((1, 2))
    before = list(plan._counts), list(plan._burst)
    preview = plan.preview_stage(5)
    assert preview.latent_count == 1
    assert (plan._counts, plan._burst) == before
    assert plan.stage(5) == preview
    assert plan._burst == [2]


@pytest.mark.parametrize('consumed,expected', [(6.25, 124), (6.65, 132), (None, 136)])
def test_confirmed_anchor_uses_real_consumption_instead_of_longest_stage(consumed, expected):
    from liveact_experiments.kv_anchor import resolve_anchor_frame
    assert resolve_anchor_frame(136, 8, consumed_seconds=consumed,
                                min_frame=120, preferred_frame=120) == expected


def test_confirmed_anchor_is_a_full_retained_latent_and_never_drops_committed_frames():
    from liveact_experiments.kv_anchor import resolve_anchor_frame
    assert resolve_anchor_frame(136, 6.25, min_frame=120) == 124
    assert resolve_anchor_frame(123, 8, min_frame=120) == 124
    assert resolve_anchor_frame(136, 6.2, min_frame=120) == 120
    assert resolve_anchor_frame(136, 6.2, min_frame=121) is None
    assert resolve_anchor_frame(8, 0) is None


def test_exact_anchor_does_not_silently_rebase_to_an_older_picture():
    plan = FlexChunkPlan((1, 2, 4))
    tracker, stages = _track(plan, 4)
    stage = stages[-1]
    # The requested latent is not yet written. An older resident pair is
    # available, but belongs to a different picture than the player agreed.
    assert plan_for_anchor(tracker, stage.generated_latents.start, stage) == (None, None)


def test_anchor_is_rejected_when_retained_pcm_cannot_cover_consumed_history():
    from liveact_experiments.kv_anchor import resolve_anchor_frame
    assert resolve_anchor_frame(144, 6.25, consumed_seconds=7.05,
                                min_frame=120, preferred_frame=120) is None
