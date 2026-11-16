"""Burst cache phases must be compiled before they reach a real stream."""
import ast
from dataclasses import replace
from pathlib import Path
import random

from liveact_experiments.chunk_plan import HalfOpenRange
from liveact_experiments.flex_plan import RuntimeFlexChunkPlan, resolve_chunk_plan


def test_full_warmup_covers_overlapping_runtime_bursts():
    path = Path(__file__).resolve().parents[1] / 'liveact_experiments/dit_warmup.py'
    tree = ast.parse(path.read_text())
    tree.body = [item for item in tree.body
                 if isinstance(item, ast.FunctionDef) and item.name == 'runtime_shapes']
    namespace = dict(replace=replace, HalfOpenRange=HalfOpenRange)
    exec(compile(tree, str(path), 'exec'), namespace)
    plan = resolve_chunk_plan('1,2,4')

    def key(stage):
        return (stage.role, stage.cache_write_latents.start, stage.latent_count,
                stage.compress_before,
                stage.cache_valid_before_latents if stage.compress_before else None)

    covered = {key(stage) for stage in namespace['runtime_shapes'](plan)}
    rng = random.Random(42)
    for _ in range(100):
        runtime = RuntimeFlexChunkPlan(plan)
        for index in range(200):
            if rng.random() < .7:
                runtime.request_burst(rng.choice(((1, 2), (1, 4), (2, 2), (2, 4))))
            assert key(runtime.stage(index)) in covered


def test_priming_without_ref2_resets_the_auxiliary_run(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import pytest
    torch = pytest.importorskip('torch')
    from liveact_experiments.dit_warmup import prime
    monkeypatch.setattr(torch, 'autocast', lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **kw: None)
    resets, submitted, consumed = [], [], []
    producer = SimpleNamespace(submit=lambda index, *a, **kw: submitted.append(index),
                              take=lambda index, *a, **kw: consumed.append(index),
                              start_run=lambda *a, **kw: resets.append(kw))
    worker = SimpleNamespace(stream_step0=producer, height=32, width=32,
                             vae_stride=(4, 8, 8), device='cpu', frame_len=4, kv_cache={1: {}},
                             _configure_cache_stage=lambda *a, **kw: None,
                             wan_i2v_model=lambda *a, **kw: None)
    static = dict(context=[], clip_context=None, ref_target_masks=None,
                  y=torch.zeros(1, 20, 15, 4, 4))
    prime(worker, resolve_chunk_plan('1,2,4'), SimpleNamespace(timesteps=[1000, 500, 0]),
          static, None, [1000, 500, 0], True)
    assert submitted and submitted == consumed
    assert resets == [{'reference_bank': None}]
