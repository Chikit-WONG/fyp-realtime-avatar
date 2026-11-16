"""Regression tests for the active-range FP8 KV cache store contract."""

import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MODEL_SOURCE = (ROOT / "model_liveact" / "model_memory.py").read_text(encoding="utf-8")


def _load_function(name, namespace):
    tree = ast.parse(MODEL_SOURCE)
    node = next(
        item for item in tree.body
        if isinstance(item, ast.FunctionDef) and item.name == name
    )
    module = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "model_memory.py", "exec"), namespace)
    return namespace[name]


def _load_attention_methods(namespace):
    tree = ast.parse(MODEL_SOURCE)
    cls = next(
        item for item in tree.body
        if isinstance(item, ast.ClassDef) and item.name == "WanSelfAttention"
    )
    needed = {"_quantize_kv_tensor", "_store_kv_cache"}
    nodes = [
        item for item in cls.body
        if isinstance(item, ast.FunctionDef) and item.name in needed
    ]
    assert {node.name for node in nodes} == needed
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    exec(compile(module, "model_memory.py", "exec"), namespace)
    return namespace["_quantize_kv_tensor"], namespace["_store_kv_cache"]


def test_dirty_range_planner_merges_write_and_compaction_destinations():
    resolve = _load_function("resolve_kv_cache_dirty_ranges", {})
    assert resolve(6, 10, 14, frame_seqlen=1, compress_source_tokens=14) == ((2, 10),)
    assert resolve(6, 10, 14, frame_seqlen=1, compress_source_tokens=22) == ((2, 14),)
    assert resolve(4, 6, 8) == ((4, 6),)
    with pytest.raises(ValueError, match="exceeds valid_tokens"):
        resolve(6, 10, 10, frame_seqlen=1, compress_source_tokens=22)


def test_dirty_range_store_matches_legacy_full_prefix_fp8_bytes_and_scales():
    torch = pytest.importorskip("torch")
    quantize, store = _load_attention_methods({"torch": torch})

    class Probe:
        _quantize_kv_tensor = quantize
        _store_kv_cache = store

    def cache(tokens):
        return {
            "k": torch.zeros(1, tokens, 2, 4, dtype=torch.float8_e4m3fn),
            "v": torch.zeros(1, tokens, 2, 4, dtype=torch.float8_e4m3fn),
            "k_scale": torch.ones(1, tokens, 2, 1, dtype=torch.float32),
            "v_scale": torch.ones(1, tokens, 2, 1, dtype=torch.float32),
            "fp8_kv_cache": True,
            "active_range_fp8": True,
            "offload_cache": False,
        }

    def clone_cache(source):
        return {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in source.items()
        }

    torch.manual_seed(1)
    probe = Probe()
    valid_tokens = 8
    k = torch.randn(1, valid_tokens, 2, 4, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    initial = cache(valid_tokens)
    probe._store_kv_cache(initial, k, v, valid_tokens)

    candidate = clone_cache(initial)
    legacy = clone_cache(initial)
    updated_k, updated_v = k.clone(), v.clone()
    updated_k[:, 4:6].add_(1)
    updated_v[:, 4:6].sub_(1)
    probe._store_kv_cache(legacy, updated_k, updated_v, valid_tokens)

    resolve = _load_function("resolve_kv_cache_dirty_ranges", {})
    probe._store_kv_cache(
        candidate,
        updated_k,
        updated_v,
        valid_tokens,
        dirty_ranges=resolve(4, 6, valid_tokens),
    )
    for key in ("k", "v", "k_scale", "v_scale"):
        assert torch.equal(candidate[key], legacy[key]), key
