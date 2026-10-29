"""Ordered producer fences on CPU and, when available, two real CUDA devices."""
from contextlib import nullcontext
from concurrent.futures import Future
import queue
import threading
from types import SimpleNamespace

import pytest

torch = pytest.importorskip('torch')
from liveact_experiments.step0_stream import StreamingStepZero
from liveact_experiments.kv_anchor import apply_dual_rebase
from liveact_experiments.flex_plan import FlexChunkPlan, compact_kv_memory


@pytest.mark.parametrize('devices', [('cpu', 'cpu'), ('cuda:0', 'cuda:1')])
@pytest.mark.parametrize('compress', [False, True])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float8_e4m3fn])
def test_dual_fence_rebases_real_owner_before_prediction(monkeypatch, devices, compress, dtype):
    if devices[0] == 'cpu':
        monkeypatch.setattr(torch.cuda, 'device', lambda *_: nullcontext())
        monkeypatch.setattr(torch.cuda, 'synchronize', lambda *_: None)
        monkeypatch.setattr(torch, 'autocast', lambda *a, **kw: nullcontext())
    elif torch.cuda.device_count() < 2:
        pytest.skip('two CUDA devices required')
    stage = FlexChunkPlan((1, 2, 4)).stage(5 if compress else 3)
    # Distinct step caches prove that GPU0 step0 was never substituted.
    def layer(device, bias, dtype=dtype, scale=1):
        base = (torch.arange(20, device=device, dtype=torch.float32).view(1, 20, 1, 1) + bias) * scale
        return {key: base.to(dtype if key in ('k', 'v') else torch.float32).clone()
                for key in ('k', 'v', 'k_scale', 'v_scale')}
    main = {0: {0: layer(devices[0], 200, torch.float32)},
            1: {0: layer(devices[0], 0)}}
    producer = object.__new__(StreamingStepZero)
    producer.device = torch.device(devices[1])
    producer.graph = False
    producer.frame_len = 1
    producer.capacity = 20
    producer.cache = {0: layer(devices[1], 0, scale=2)}
    producer.raw_model = SimpleNamespace(blocks=[])
    producer.y = torch.zeros(1, 1, 64, 1, 1)
    producer.clip_context = producer.ref_target_masks = torch.zeros(1)
    producer.reference_bank = None
    producer.timestep_values = [1000, 900]
    producer.queue = queue.Queue()
    producer.stop = threading.Event()
    producer.decode_busy = threading.Event()
    producer.results = {}
    producer.result_lock = threading.Condition()
    producer.error = None
    producer.stages_done = 0
    producer.compute_ms = []
    def fold(cache):
        for item in cache.values():
            compact_kv_memory(item['k'], item['v'], 1, 15,
                              lambda x: x.float().mean(dim=1, keepdim=True).to(x.dtype),
                              lambda x: x.float().mean(dim=1, keepdim=True).to(x.dtype))
    def model(noise, **kwargs):
        if kwargs['update_cache']:
            fold(kwargs['kv_cache'])
        return [kwargs['kv_cache'][0]['k'][:, 4:7].float().clone()]
    producer.model = model
    producer.thread = threading.Thread(target=producer._produce, daemon=True)
    producer.thread.start()
    try:
        copies = [(10, 13), (11, 14)] if compress else [(4, 5), (5, 6)]
        apply_dual_rebase(producer, main, copies, 1, timeout=3)
        producer.submit(stage.index, stage, torch.zeros(1), [])
        prediction, _, _ = producer.take(stage.index, devices[0], timeout=3)
        if compress:
            fold(main[1])
        # Each ring uses its OWN step-specific values, with identical temporal slots.
        torch.testing.assert_close(prediction / 2, main[1][0]['k'][:, 4:7].float())
        torch.testing.assert_close(main[0][0]['k'].flatten(),
                                  torch.arange(20, device=devices[0], dtype=torch.float32) + 200)
        assert producer.error is None
    finally:
        producer.close_run()
    assert not producer.thread.is_alive()


def test_stop_settles_an_undelivered_kv_fence():
    producer = object.__new__(StreamingStepZero)
    producer.queue = queue.Queue()
    producer.stop = threading.Event()
    producer.result_lock = threading.Condition()
    producer.thread = threading.Thread(target=lambda: None)
    producer.thread.start()
    done = Future()
    producer.queue.put(('kv_rebase', [(10, 4)], done))
    producer.close_run()
    with pytest.raises(RuntimeError, match='producer stopped'):
        done.result(timeout=.1)
