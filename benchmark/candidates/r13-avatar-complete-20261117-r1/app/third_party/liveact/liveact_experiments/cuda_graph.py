"""Explicit DiT CUDA graphs around existing compiled kernels and SageAttention.

Each signature owns inputs; graph temporaries share a pool. Only one graph is
executed at a time and returned predictions are cloned out of that pool.
Cache writes are replayed once: warmup/capture state is restored before replay.
"""
import os

import torch
from torch.utils._pytree import tree_map


def _signature(value, *, storage=False):
    if isinstance(value, torch.Tensor):
        return ('tensor', tuple(value.shape), tuple(value.stride()), value.dtype,
                value.device, value.data_ptr() if storage else None)
    if isinstance(value, dict):
        return tuple((k, _signature(v, storage=storage)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return (type(value).__name__, tuple(_signature(v, storage=storage) for v in value))
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    raise TypeError(f'CUDA graph input not supported: {type(value).__name__}')


class GraphedDiT(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.entries = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.stream = torch.cuda.Stream()

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__('model'), name)

    def clear_graphs(self):
        torch.cuda.synchronize()
        self.entries.clear()
        self.pool = torch.cuda.graph_pool_handle()

    def forward(self, *args, **kwargs):
        cache = kwargs['kv_cache']
        dynamic_kwargs = {k: v for k, v in kwargs.items() if k != 'kv_cache'}
        key = (_signature(args), _signature(dynamic_kwargs), _signature(cache, storage=True))
        entry = self.entries.get(key)
        verify = os.environ.get('LIVEACT_VERIFY_CUDA_GRAPH', '1') != '0'
        if entry is None:
            if verify:
                def verify_input(x):
                    if isinstance(x, torch.Tensor) and x.is_floating_point():
                        if not bool(x.isfinite().all()):
                            raise ValueError(f'Non-finite DiT input: shape={tuple(x.shape)} dtype={x.dtype}')
                    return x
                tree_map(verify_input, (args, dynamic_kwargs))
            static_args = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, args)
            static_kwargs = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, dynamic_kwargs)
            # Metadata belongs to this signature, tensor storage belongs to the
            # engine cache and survives graph replay and request resets.
            static_cache = tree_map(lambda x: x, cache)
            static_kwargs['kv_cache'] = static_cache
            snapshots = [(x, x.clone()) for x in cache_tensors(cache)]
            try:
                expected = tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x,
                                    self.model(*static_args, **static_kwargs))
                self.stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.stream):
                    self.model(*static_args, **static_kwargs)
                torch.cuda.current_stream().wait_stream(self.stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self.pool, stream=self.stream):
                    output = self.model(*static_args, **static_kwargs)
            finally:
                for tensor, snapshot in snapshots:
                    tensor.copy_(snapshot)
                torch.cuda.synchronize()
            entry = (graph, static_args, static_kwargs, output)
            if verify:
                graph.replay()
                for actual, reference in zip(output, expected):
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0,
                                               equal_nan=False)
                for tensor, snapshot in snapshots:
                    tensor.copy_(snapshot)
            del snapshots, expected
            self.entries[key] = entry
            print(f'[DiT CUDA Graph] captured signature {len(self.entries)}', flush=True)
        graph, static_args, static_kwargs, output = entry
        copy_tensors(static_args, args)
        copy_tensors({k: v for k, v in static_kwargs.items() if k != 'kv_cache'}, dynamic_kwargs)
        graph.replay()
        return tree_map(lambda x: x.clone() if isinstance(x, torch.Tensor) else x, output)


def cache_tensors(cache):
    for layers in cache.values():
        for value in layers.values():
            if isinstance(value, torch.Tensor):
                yield value


def copy_tensors(destination, source):
    if isinstance(source, torch.Tensor):
        destination.copy_(source)
    elif isinstance(source, dict):
        for k in source:
            copy_tensors(destination[k], source[k])
    elif isinstance(source, (list, tuple)):
        for d, s in zip(destination, source):
            copy_tensors(d, s)


@torch.inference_mode()
def check_sage_stream_support(device):
    """Fail at startup instead of producing black frames with legacy Sage CUDA."""
    from sageattention import sageattn
    source = [torch.randn(1, 128, 4, 128, device=device, dtype=torch.bfloat16)
              for _ in range(3)]
    reference = sageattn(*source, tensor_layout='NHD')
    inputs = [torch.full_like(x, float('nan')) for x in source]
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        torch.cuda._sleep(5_000_000)
        for target, value in zip(inputs, source):
            target.copy_(value)
        result = sageattn(*inputs, tensor_layout='NHD')
    torch.cuda.current_stream(device).wait_stream(stream)
    if not torch.equal(result, reference):
        raise RuntimeError(
            'SageAttention CUDA kernels do not respect the current PyTorch stream. '
            'Apply scripts/patch_sage_cuda_streams.py to SageAttention 2.2, rebuild '
            'in an isolated directory, and include that directory in PYTHONPATH '
            'before enabling CUDA graphs or streaming step0.'
        )
