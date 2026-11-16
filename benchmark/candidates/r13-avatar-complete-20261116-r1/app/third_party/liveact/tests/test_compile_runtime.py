import pytest
torch = pytest.importorskip("torch")


def test_static_fp8_cache_keeps_addresses_and_matches_legacy_quantization():
    # Load just the cache methods so this CPU regression needs no model assets.
    import ast
    from pathlib import Path
    source = Path(__file__).resolve().parents[1] / 'model_liveact/model_memory.py'
    cls = next(n for n in ast.parse(source.read_text()).body
               if isinstance(n, ast.ClassDef) and n.name == 'WanSelfAttention')
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and
               n.name in {'_quantize_kv_tensor', '_store_kv_cache'}]
    namespace = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])),
                 str(source), 'exec'), namespace)
    probe = type('Probe', (), {n: namespace[n] for n in
                              ('_quantize_kv_tensor', '_store_kv_cache')})()
    k = torch.randn(1, 8, 2, 4, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cache = {'k': torch.empty_like(k, dtype=torch.float8_e4m3fn),
             'v': torch.empty_like(v, dtype=torch.float8_e4m3fn),
             'k_scale': torch.empty(1, 8, 2, 1), 'v_scale': torch.empty(1, 8, 2, 1),
             'fp8_kv_cache': True, 'static_address': True, 'offload_cache': False}
    pointers = {n: cache[n].data_ptr() for n in ('k', 'v', 'k_scale', 'v_scale')}
    for shift in (0, 1):
        probe._store_kv_cache(cache, k + shift, v - shift, 8)
        for name, tensor in [('k', k + shift), ('v', v - shift)]:
            expected, scale = probe._quantize_kv_tensor(tensor)
            assert torch.equal(cache[name], expected)
            assert torch.equal(cache[name + '_scale'], scale)
        assert all(cache[n].data_ptr() == address for n, address in pointers.items())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Explicit graphs require CUDA')
def test_explicit_graph_restores_capture_side_effects_and_reuses_pool():
    from liveact_experiments.cuda_graph import GraphedDiT

    class Stateful(torch.nn.Module):
        def forward(self, x, *, kv_cache, factor):
            state = kv_cache[0]['k']
            state.mul_(factor).add_(x)
            return [state * 2]

    state = torch.zeros(32, device='cuda')
    cache = {0: {'k': state}}
    model = GraphedDiT(Stateful())
    saved = []
    expected = 0
    with torch.inference_mode():
        for factor in (2, 3, 2, 3, 2):
            expected = expected * factor + 1
            prediction = model(torch.ones_like(state), kv_cache=cache, factor=factor)[0]
            torch.testing.assert_close(state, torch.full_like(state, expected))
            saved.append((prediction, expected * 2))
        for prediction, value in saved:
            torch.testing.assert_close(prediction, torch.full_like(state, value))
    assert len(model.entries) == 2
    model.clear_graphs()
    assert not model.entries
