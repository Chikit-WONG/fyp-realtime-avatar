"""Opt-in worker experiment; copy into the isolated worker, never the submodule."""
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class GeluFP4Projection(nn.Module):
    def __init__(self, projection):
        super().__init__()
        self.projection = projection

    def forward(self, x):
        if not x.is_cuda or x.dtype != torch.bfloat16 or x.shape[-1] != 13824:
            return self.projection(F.gelu(x, approximate="tanh"))
        flat = x.reshape(-1, x.shape[-1])
        m, n = flat.shape
        # Compute the dynamic global scale with exactly the original expression.
        # Only the second GELU/materialization is absorbed into the quantizer.
        y = F.gelu(flat, approximate="tanh")
        scale = (2688.0 / y.abs().max().clamp(min=1e-5)).to(torch.float32)
        q = torch.empty((m, n // 2), device=x.device, dtype=torch.uint8)
        s = torch.zeros((((m + 127) // 128) * 128, (n // 16 + 3) // 4),
                        device=x.device, dtype=torch.int32)
        torch.ops.liveact_trial.gelu_nvfp4(q, flat, s, scale)
        return self.projection.forward_quantized(
            q, s.view(torch.float8_e4m3fn), scale, input_shape=x.shape, output_dtype=x.dtype)


def install(model):
    from fp4_gemm import FP4Linear
    library = Path(os.environ["LIVEACT_GELU_NVFP4_LIB"])
    if not library.is_file():
        raise FileNotFoundError(library)
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("GELU/NVFP4 trial requires SM120")
    torch.ops.load_library(str(library))
    count = 0
    for block in model.modules():
        if type(block).__name__ != "WanAttentionBlock":
            continue
        ffn = block.ffn
        if not (isinstance(ffn, nn.Sequential) and len(ffn) == 3
                and isinstance(ffn[0], FP4Linear) and isinstance(ffn[2], FP4Linear)
                and isinstance(ffn[1], nn.GELU) and ffn[1].approximate == "tanh"):
            raise ValueError("unexpected Wan FFN layout")
        ffn[1] = nn.Identity()
        ffn[2] = GeluFP4Projection(ffn[2])
        count += 1
    if count != 40:
        raise ValueError(f"expected 40 Wan FFNs, got {count}")
    print(f"[DiT] GELU/NVFP4 trial enabled for {count} FFNs", flush=True)
