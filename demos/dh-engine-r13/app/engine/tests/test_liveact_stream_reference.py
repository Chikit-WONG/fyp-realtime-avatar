"""CPU contracts for the isolated 720 worker (never import it into the gateway)."""
import contextlib
import importlib.util
import os
from pathlib import Path
import queue
import threading
from types import SimpleNamespace

import pytest

SOURCE = os.environ.get("DH_LIVEACT_TRIAL_SOURCE")
pytestmark = pytest.mark.skipif(not SOURCE, reason="requires patched isolated LiveAct source")


def load_worker(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(SOURCE)
    spec = importlib.util.spec_from_file_location(
        "liveact_experiments.step0_stream_under_test",
        Path(SOURCE) / "liveact_experiments/step0_stream.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("enabled", [False, True])
def test_producer_uses_reference_only_in_steady_stages(monkeypatch, enabled):
    module = load_worker(monkeypatch)
    torch = module.torch
    monkeypatch.setattr(module, "configure_cache_stage", lambda *a, **kw: None)
    monkeypatch.setattr(module, "y_latent_slice", lambda stage: slice(0, 1))
    monkeypatch.setattr(torch.cuda, "device", lambda *a: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: contextlib.nullcontext())
    producer = module.StreamingStepZero.__new__(module.StreamingStepZero)
    producer.device = torch.device("cpu")
    producer.cache, producer.capacity, producer.frame_len = {}, 4, 1
    producer.y = torch.zeros(1, 1, 1)
    producer.clip_context = producer.ref_target_masks = torch.zeros(1)
    key = torch.full((1, 2, 1), 7.)
    producer.reference_bank = {0: (key, key + 1)} if enabled else None
    producer.timestep_values = [1000, 500, 0]
    producer.stop, producer.decode_busy = threading.Event(), threading.Event()
    producer.queue, producer.result_lock = queue.Queue(), threading.Condition()
    producer.results, producer.error = {}, None
    producer.stages_done, producer.compute_ms = 0, []
    attention = SimpleNamespace()
    producer.raw_model = SimpleNamespace(blocks=[SimpleNamespace(self_attn=attention)])
    seen = []

    def forward(*args, **kwargs):
        seen.append(attention._speed_anchor_enabled)
        if enabled:
            torch.testing.assert_close(attention._speed_ref_k, key)
            torch.testing.assert_close(attention._speed_ref_v, key + 1)
        if len(seen) == 3:
            producer.stop.set()
        return args[0]

    producer.model = forward
    for index, role in enumerate(("initial", "steady", "initial_completion")):
        stage = SimpleNamespace(
            role=role, compress_before=False,
            cache_write_latents=SimpleNamespace(start=0),
            cache_write_tokens=lambda _: SimpleNamespace(start=0, end=1),
        )
        producer.queue.put((index, stage, torch.zeros(1), [], True))
    producer._produce()
    assert producer.error is None
    assert seen == ([False, True, False] if enabled else [False, False, False])
    assert set(producer.results) == {0, 1, 2}


def test_reference_rejects_graph_replay_without_reference_signature(monkeypatch):
    module = load_worker(monkeypatch)
    producer = module.StreamingStepZero.__new__(module.StreamingStepZero)
    producer.graph = True
    with pytest.raises(ValueError, match="GRAPH=0"):
        producer.start_run(None, None, None, None, [], reference_bank={})
