"""SM120 trial GEMM selection; quantization and unmeasured shapes stay unchanged."""
import os
from pathlib import Path
import torch
from lightx2v_kernel.gemm import cutlass_scaled_nvfp4_mm as _baseline

library = Path(os.environ.get('LIVEACT_NVFP4_M256_LIB',
    str(Path(__file__).parent / 'kernels' / 'dit_tile_m256_native.so')))
if torch.cuda.get_device_capability() != (12, 0):
    raise RuntimeError('M256 FP4 trial requires SM120')
torch.ops.load_library(str(library))


@torch.library.register_fake('liveact_trial::nvfp4_m256')
def _fake(out, a, b, sa, sb, alpha, bias=None):
    return None


def selected(m, n, k):
    return (m in (512, 2340, 4680)
            and (n, k) in ((5120, 5120), (13824, 5120), (5120, 13824)))


def cutlass_scaled_nvfp4_mm(a, b, sa, sb, alpha, bias=None):
    m, n, k = a.size(0), b.size(0), a.size(1) * 2
    if not selected(m, n, k):
        return _baseline(a, b, sa, sb, alpha, bias)
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    torch.ops.liveact_trial.nvfp4_m256.default(out, a, b, sa, sb, alpha, bias)
    return out
