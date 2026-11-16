import ast
import contextlib
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
torch = pytest.importorskip("torch")

from liveact_experiments.flex_plan import FlexChunkPlan
from liveact_experiments.step0_pipeline import configure_cache_stage, PrefetchSession


def test_producer_metadata_matches_serial_engine_through_compression_cycles():
    path = Path(__file__).resolve().parents[1] / 'demo.py'
    tree = ast.parse(path.read_text())
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'DistributedVideoEngine')
    method = next(x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == '_configure_cache_stage')
    namespace = {}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(path), 'exec'), namespace)
    engine = SimpleNamespace(kv_cache={0: {i: {} for i in range(2)}})
    candidate = {i: {} for i in range(2)}
    plan = FlexChunkPlan((1, 2, 4))
    for stage in plan.stages(24):
        namespace['_configure_cache_stage'](engine, 0, stage, 1170)
        configure_cache_stage(candidate, stage, 1170)
        assert candidate == engine.kv_cache[0]


def cpu_cuda_contexts(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'device', lambda *a, **kw: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **kw: None)
    monkeypatch.setattr(torch, 'autocast', lambda *a, **kw: contextlib.nullcontext())


def test_prefetch_retains_order_and_surfaces_producer_errors(monkeypatch):
    cpu_cuda_contexts(monkeypatch)
    def predict(stage, noise, static, timesteps):
        if stage == 2:
            raise ValueError('producer error')
        return noise * 2
    owner = SimpleNamespace(device=torch.device('cpu'), _predict=predict)
    session = PrefetchSession(owner, [(i, torch.tensor(i)) for i in range(4)], {}, [])
    try:
        assert session.get(0, 'cpu')[0].item() == 0
        assert session.get(1, 'cpu')[0].item() == 2
        with pytest.raises(RuntimeError, match='producer failed'):
            session.get(2, 'cpu')
    finally:
        session.close()
    assert not session.thread.is_alive()


def test_prefetch_can_cancel_when_bounded_queue_is_full(monkeypatch):
    cpu_cuda_contexts(monkeypatch)
    produced = threading.Event()
    def predict(stage, noise, static, timesteps):
        if stage == 2:
            produced.set()
        return noise
    owner = SimpleNamespace(device=torch.device('cpu'), _predict=predict)
    session = PrefetchSession(owner, [(i, torch.tensor(i)) for i in range(10)], {}, [], depth=2)
    assert produced.wait(timeout=2)
    assert session.queue.qsize() <= 2
    session.close()
    assert not session.thread.is_alive()
