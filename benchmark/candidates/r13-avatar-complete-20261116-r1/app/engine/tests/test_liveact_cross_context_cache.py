"""Invalidation contracts for the isolated worker's static cross-attention K/V."""
import importlib.util
import os
from pathlib import Path

import pytest

SOURCE = os.environ.get("DH_LIVEACT_TRIAL_SOURCE")
pytestmark = pytest.mark.skipif(not SOURCE, reason="requires patched isolated LiveAct source")


@pytest.fixture
def cache():
    torch = pytest.importorskip("torch")
    path = Path(SOURCE) / "liveact_experiments/cross_context_cache.py"
    spec = importlib.util.spec_from_file_location("trial_cross_context", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # GPU microbench separately compares this compiled function bit for bit.
    module.project_cross_context = module.project_cross_context._torchdynamo_orig_callable
    layer = torch.nn.Module()
    layer.num_heads, layer.head_dim = 2, 4
    for name in ("k", "v", "k_img", "v_img"):
        setattr(layer, name, torch.nn.Linear(8, 8))
    layer.norm_k = torch.nn.LayerNorm(8)
    layer.norm_k_img = torch.nn.LayerNorm(8)
    block = torch.nn.Module()
    block.cross_attn = layer
    model = torch.nn.Module()
    model.blocks = torch.nn.ModuleList([block])
    model.eval()
    return module, model, layer, torch


def test_same_address_text_and_avatar_changes_invalidate(cache):
    module, model, layer, torch = cache
    context = torch.randn(1, 262, 8)
    with torch.inference_mode():
        module.prepare_cross_context(model, context)
        pointers = [x.data_ptr() for x in layer._cross_context_kv]
        module.prepare_cross_context(model, context.clone())
        assert model._cross_context_hits == 1
        for index in (260, 10):
            context[:, index].add_(2)
            module.prepare_cross_context(model, context)
            expected = module.project_cross_context(layer, context)
            for actual, reference in zip(layer._cross_context_kv, expected):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
            assert [x.data_ptr() for x in layer._cross_context_kv] == pointers
        assert model._cross_context_misses == 3
        assert model._cross_context_input.data_ptr() != context.data_ptr()


def test_dtype_change_refreshes_buffers(cache):
    module, model, layer, torch = cache
    context = torch.randn(1, 262, 8)
    with torch.inference_mode():
        module.prepare_cross_context(model, context)
        model.double()
        module.prepare_cross_context(model, context.double())
        assert model._cross_context_misses == 2
        assert all(value.dtype == torch.float64 for value in layer._cross_context_kv)


def test_training_grad_and_missing_image_context_are_rejected(cache):
    module, model, _, torch = cache
    context = torch.randn(1, 262, 8)
    with pytest.raises(RuntimeError, match="eval inference"):
        module.prepare_cross_context(model, context)
    with torch.inference_mode():
        model.train()
        with pytest.raises(RuntimeError, match="eval inference"):
            module.prepare_cross_context(model, context)
        model.eval()
        with pytest.raises(ValueError, match="image and text"):
            module.prepare_cross_context(model, context[:, :257])
