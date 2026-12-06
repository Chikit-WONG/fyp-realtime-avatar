"""Private SageAttention V preprocessing without the BF16 layout workspace.

The guarded CUDA path preserves Sage's Q/K quantisation and attention kernel,
but replaces ``BF16 transpose/pad/permute -> FP8 quant`` with a scale pass and
a direct ``source -> permuted FP8`` pass. Unsupported contracts fall back to
the installed Sage implementation.
"""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Callable, Optional

import torch


_ORIGINAL_CORE_PER_CHANNEL_FP8: Optional[Callable] = None
_ORIGINAL_QUANT_PER_CHANNEL_FP8: Optional[Callable] = None
_EXTENSION = None
_STATS: Counter[str] = Counter()
_VERIFIED: Counter = Counter()


def _enabled() -> bool:
    return os.environ.get("LIVEACT_SAGE_V_FUSED", "0").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _load_extension():
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    library = os.environ.get("LIVEACT_SAGE_V_LIBRARY")
    if library:
        import importlib.util
        spec = importlib.util.spec_from_file_location("liveact_sage_v_fusion_sm120", library)
        if spec is None or spec.loader is None:
            raise RuntimeError("Sage V extension cannot be loaded")
        _EXTENSION = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_EXTENSION)
        return _EXTENSION
    from torch.utils.cpp_extension import load

    source = Path(__file__).with_name("csrc") / "sage_v_fusion.cu"
    build_directory = os.environ.get("LIVEACT_SAGE_V_BUILD_DIR")
    if build_directory:
        Path(build_directory).mkdir(parents=True, exist_ok=True)
    _EXTENSION = load(
        name="liveact_sage_v_fusion_sm120",
        sources=[str(source)],
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "--use_fast_math",
            "-gencode=arch=compute_120,code=sm_120",
        ],
        extra_cflags=["-O3", "-std=c++17"],
        build_directory=build_directory,
        verbose=os.environ.get("LIVEACT_EXTENSION_VERBOSE", "0") == "1",
    )
    return _EXTENSION


@torch.library.custom_op(
    "liveact::sage_v_fp8_preprocess_cuda",
    mutates_args=(),
    device_types="cuda",
)
def _sage_v_fp8_preprocess_cuda(
    value: torch.Tensor,
    tensor_layout: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _load_extension().preprocess(value, tensor_layout)


@torch.library.register_fake("liveact::sage_v_fp8_preprocess_cuda")
def _sage_v_fp8_preprocess_cuda_fake(value, tensor_layout):
    if tensor_layout == 0:
        batch, tokens, heads, head_dim = value.shape
    else:
        batch, heads, tokens, head_dim = value.shape
    padded_tokens = ((tokens + 63) // 64) * 64
    shape = (
        (batch, head_dim, heads, padded_tokens)
        if tensor_layout == 0
        else (batch, heads, head_dim, padded_tokens)
    )
    return (
        torch.empty(shape, device=value.device, dtype=torch.float8_e4m3fn),
        torch.empty(
            (batch, heads, head_dim), device=value.device, dtype=torch.float32
        ),
    )


def _can_fuse(
    value: torch.Tensor,
    *,
    tensor_layout: str,
    scale_max: float,
    smooth_v: bool,
) -> bool:
    if not _enabled() or value.device.type != "cuda":
        return False
    if torch.cuda.get_device_capability(value.device) != (12, 0):
        return False
    return (
        value.ndim == 4
        and value.dtype in (torch.float16, torch.bfloat16)
        and value.stride(-1) == 1
        and value.shape[-1] in (64, 128)
        and tensor_layout in ("NHD", "HND")
        and not smooth_v
        and scale_max == 2.25
    )


def sage_per_channel_fp8(
    value: torch.Tensor,
    tensor_layout: str = "HND",
    scale_max: float = 448.0,
    smooth_v: bool = True,
):
    """Drop-in replacement for ``sageattention.quant.per_channel_fp8``."""

    if _can_fuse(
        value,
        tensor_layout=tensor_layout,
        scale_max=scale_max,
        smooth_v=smooth_v,
    ):
        _STATS["fused"] += 1
        if _STATS["fused"] == 1:
            print(f"[SageVFusion] first fused input shape={tuple(value.shape)} layout={tensor_layout}", flush=True)
        output, scale = torch.ops.liveact.sage_v_fp8_preprocess_cuda.default(
            value, 0 if tensor_layout == "NHD" else 1
        )
        arm = os.environ.get("LIVEACT_DEV_ZJH_VERIFY_ARM", "")
        key = str(value.device), tuple(value.shape), tensor_layout, str(value.dtype)
        if (os.environ.get("LIVEACT_DEV_ZJH_VERIFY", "0") == "1"
                and arm and Path(arm).is_file() and _VERIFIED[key] < 40):
            expected, expected_scale, _ = _ORIGINAL_CORE_PER_CHANNEL_FP8(
                value, tensor_layout=tensor_layout, scale_max=scale_max, smooth_v=smooth_v)
            if not torch.equal(output.view(torch.uint8), expected.view(torch.uint8)):
                raise AssertionError("Real Sage V bytes changed")
            if not torch.equal(scale.view(torch.uint8), expected_scale.view(torch.uint8)):
                raise AssertionError("Real Sage V scale changed")
            _VERIFIED[key] += 1
            if _VERIFIED[key] in (1, 40):
                print(f"[DevZjhVerify] role=sage_v device={value.device} shape={tuple(value.shape)} check={_VERIFIED[key]}", flush=True)
        return output, scale, None

    _STATS["fallback"] += 1
    if _ORIGINAL_CORE_PER_CHANNEL_FP8 is None:
        from sageattention.quant import per_channel_fp8

        original = per_channel_fp8
    else:
        original = _ORIGINAL_CORE_PER_CHANNEL_FP8
    return original(
        value,
        tensor_layout=tensor_layout,
        scale_max=scale_max,
        smooth_v=smooth_v,
    )


def install_sage_v_fusion() -> bool:
    """Install the guarded private V preprocessor into Sage's Python route."""

    global _ORIGINAL_CORE_PER_CHANNEL_FP8, _ORIGINAL_QUANT_PER_CHANNEL_FP8
    if not _enabled():
        return False
    import sageattention.core as core
    import sageattention.quant as quant

    if core.per_channel_fp8 is sage_per_channel_fp8:
        return True
    _load_extension()
    _ORIGINAL_CORE_PER_CHANNEL_FP8 = core.per_channel_fp8
    _ORIGINAL_QUANT_PER_CHANNEL_FP8 = quant.per_channel_fp8
    core.per_channel_fp8 = sage_per_channel_fp8
    quant.per_channel_fp8 = sage_per_channel_fp8
    return True


def uninstall_sage_v_fusion() -> None:
    """Restore Sage's functions; primarily used by correctness tests."""

    if _ORIGINAL_CORE_PER_CHANNEL_FP8 is None:
        return
    import sageattention.core as core
    import sageattention.quant as quant

    core.per_channel_fp8 = _ORIGINAL_CORE_PER_CHANNEL_FP8
    if _ORIGINAL_QUANT_PER_CHANNEL_FP8 is not None:
        quant.per_channel_fp8 = _ORIGINAL_QUANT_PER_CHANNEL_FP8


def sage_v_fusion_stats() -> dict[str, int]:
    return dict(_STATS)
