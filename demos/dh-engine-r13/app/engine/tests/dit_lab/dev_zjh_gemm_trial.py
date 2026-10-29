"""Prebuilt, opt-in SM120 GEMM fusion operators for isolated worker trials."""
import importlib.util
import os
from pathlib import Path

import torch

_MODULES = {}
_COUNTS = {}
_VERIFIED = {}


def _verify(role, tensor):
    if os.environ.get('LIVEACT_DEV_ZJH_VERIFY', '0') != '1':
        return False
    arm = os.environ.get('LIVEACT_DEV_ZJH_VERIFY_ARM', '')
    if not arm or not Path(arm).is_file():
        return False
    key = role, str(tensor.device), tensor.shape[0]
    count = _VERIFIED.get(key, 0)
    if count >= 40:
        return False
    _VERIFIED[key] = count + 1
    if count in (0, 39):
        print(f'[DevZjhVerify] role={role} device={tensor.device} m={tensor.shape[0]} check={count+1}', flush=True)
    return True


def _load():
    if _MODULES:
        return
    root = Path(os.environ['LIVEACT_DEV_ZJH_GEMM_DIR'])
    for tile in (128, 256):
        name = f'dev_zjh_gemm_m{tile}'
        spec = importlib.util.spec_from_file_location(name, root / f'm{tile}/{name}.so')
        if spec is None or spec.loader is None:
            raise RuntimeError('GEMM trial extension cannot be loaded')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[tile] = mod


def _count(role):
    _COUNTS[role] = _COUNTS.get(role, 0) + 1
    if _COUNTS[role] == 1:
        print(f'[DevZjhGemm] first fused call role={role}', flush=True)


@torch.library.custom_op('dev_zjh_worker::epilogue', mutates_args=())
def _epilogue(a: torch.Tensor,b: torch.Tensor,sa: torch.Tensor,sb: torch.Tensor,
              alpha: torch.Tensor,residual: torch.Tensor,gate: torch.Tensor,
              bias: torch.Tensor | None) -> torch.Tensor:
    out = torch.empty_like(residual)
    _MODULES[256].epilogue(out,residual,a,b,sa,sb,alpha,bias,gate)
    if _verify('epilogue', a):
        from liveact_experiments.nvfp4_m256 import cutlass_scaled_nvfp4_mm
        projected = cutlass_scaled_nvfp4_mm(a,b,sa,sb,alpha,bias)
        expected = torch.addcmul(residual,projected,gate)
        if not torch.equal(out,expected):
            raise AssertionError(f"Real epilogue mismatch: {int(torch.count_nonzero(out != expected))}")
    _count('epilogue')
    return out


@_epilogue.register_fake
def _fake_epilogue(a,b,sa,sb,alpha,residual,gate,bias):
    return torch.empty_like(residual)


def gate_residual(a,b,sa,sb,alpha,residual,gate,bias=None):
    return _epilogue(a,b,sa,sb,alpha,residual,gate,bias)


@torch.library.custom_op('dev_zjh_worker::pair', mutates_args=())
def _pair(a: torch.Tensor,b: torch.Tensor,sa: torch.Tensor,sb: torch.Tensor,
          alpha: torch.Tensor,bias: torch.Tensor) -> torch.Tensor:
    out = torch.empty((a.shape[0],b.shape[0]),device=a.device,dtype=torch.bfloat16)
    _MODULES[128].pair(out,a,b,sa,sb,alpha,bias)
    if _verify('cross_kv', a):
        from liveact_experiments.nvfp4_m256 import cutlass_scaled_nvfp4_mm
        n = b.shape[0] // 2
        weights = b.chunk(2,dim=0)
        scales = sb.chunk(2,dim=0)
        left = cutlass_scaled_nvfp4_mm(a,weights[0],sa,scales[0],alpha[:1],bias[:n])
        right = cutlass_scaled_nvfp4_mm(a,weights[1],sa,scales[1],alpha[n:n+1],bias[n:])
        expected = torch.cat([left,right],dim=1)
        if not torch.equal(out,expected):
            raise AssertionError(f"Real cross KV mismatch: {int(torch.count_nonzero(out != expected))}")
    _count('cross_kv')
    return out


@_pair.register_fake
def _fake_pair(a,b,sa,sb,alpha,bias):
    return a.new_empty((a.shape[0],b.shape[0]),dtype=torch.bfloat16)


def load_gate_residual():
    if os.environ.get('LIVEACT_FP4_ATTN_EPILOGUE','0') != '1':
        return None
    return gate_residual


def load_pair():
    if os.environ.get('LIVEACT_FP4_CROSS_KV_WIDE','0') != '1':
        return None
    return _pair


if any(os.environ.get(k,'0') == '1' for k in ('LIVEACT_FP4_ATTN_EPILOGUE','LIVEACT_FP4_CROSS_KV_WIDE')):
    _load()
