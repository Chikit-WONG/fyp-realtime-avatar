import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="optional tensor-level check; runs in the GPU environment")


_ATTENTION_PATH = Path(__file__).parents[1] / "wan" / "modules" / "attention.py"
_SPEC = importlib.util.spec_from_file_location("wan_attention_under_test", _ATTENTION_PATH)
attention_module = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(attention_module)


def test_attention_uses_numerically_equivalent_sdpa_when_flash_is_unavailable(monkeypatch):
    monkeypatch.setattr(attention_module, "FLASH_ATTN_2_AVAILABLE", False)
    monkeypatch.setattr(attention_module, "FLASH_ATTN_3_AVAILABLE", False)
    generator = torch.Generator().manual_seed(42)
    q = torch.randn(2, 7, 4, 8, generator=generator)
    k = torch.randn(2, 7, 4, 8, generator=generator)
    v = torch.randn(2, 7, 4, 8, generator=generator)

    actual = attention_module.attention(q, k, v, causal=False, dtype=torch.float32)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(1, 2),
        k.transpose(1, 2),
        v.transpose(1, 2),
        dropout_p=0.0,
        is_causal=False,
    ).transpose(1, 2).contiguous()

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)
