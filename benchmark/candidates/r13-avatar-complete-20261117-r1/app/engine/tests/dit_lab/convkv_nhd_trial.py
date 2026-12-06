"""Depthwise ConvKV in the existing NHD layout, preserving checkpoint weights."""
import torch
import triton
import triton.language as tl


@triton.jit
def _compress(X, W, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N * 5120
    row, channel = i // 5120, i % 5120
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in range(5):
        x = tl.load(X + (row * 5 + j) * 5120 + channel, valid, 0).to(tl.float32)
        w = tl.load(W + channel * 5 + j, valid, 0).to(tl.float32)
        acc = tl.fma(x, w, acc)
    tl.store(Y + i, acc, valid)


@torch.library.custom_op("liveact_trial::convkv_nhd", mutates_args=())
def compress(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    output = torch.empty((1, x.shape[1] // 5, 40, 128), dtype=x.dtype, device=x.device)
    _compress[(triton.cdiv(output.numel(), 256),)](x, weight, output, output.shape[1], 256, num_warps=4)
    return output


@compress.register_fake
def _fake(x, weight):
    return x.new_empty((1, x.shape[1] // 5, 40, 128))


def supported(x, weight, n_frame):
    return (n_frame == 5 and x.is_cuda and x.dtype == torch.bfloat16
            and x.shape[0] == 1 and x.shape[2:] == (40, 128) and x.shape[1] % 5 == 0
            and x.stride(1) == 5120 and x.stride(2) == 128 and x.stride(3) == 1
            and weight.dtype == torch.bfloat16 and weight.shape == (5120, 1, 5)
            and weight.is_contiguous())


def patch_source(original):
    prefix = '''from liveact_experiments.convkv_nhd import compress as _convkv_nhd, supported as _convkv_supported
import os
_CONVKV_NHD = os.environ.get("LIVEACT_CONVKV_NHD", "0") == "1"
'''
    for name, arg in (("k_compress", "k"), ("v_compress", "v")):
        old = f"    def {name}(self, {arg}, n_frame=5):\n"
        # Both original methods use memory_proj_k; intentionally preserve it.
        new = old + f'''        if _CONVKV_NHD and _convkv_supported({arg}, self.memory_proj_k.weight, n_frame):
            return _convkv_nhd({arg}, self.memory_proj_k.weight)
'''
        if original.count(old) != 1:
            raise ValueError(f"ConvKV method changed: {name}")
        original = original.replace(old, new)
    return prefix + original
