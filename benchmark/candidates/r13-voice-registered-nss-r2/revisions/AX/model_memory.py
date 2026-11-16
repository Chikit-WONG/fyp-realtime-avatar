import os
_CONVKV_NHD = os.environ.get("LIVEACT_CONVKV_NHD", "0") == "1"
if _CONVKV_NHD:
    from liveact_experiments.convkv_nhd import compress as _convkv_nhd, supported as _convkv_supported
# Copyright 2024-2025 The Alibaba Wan Team Authors. All rights reserved.
from liveact_experiments.model_storage import configure_model_storage
from liveact_experiments.flex_plan import compact_kv_memory

configure_model_storage()

import copy
import math
import numpy as np
import os
import torch
if os.environ.get("LIVEACT_SAGE_V_FUSED", "0") == "1":
    from liveact_experiments.sage_v_fusion import install_sage_v_fusion
    if not install_sage_v_fusion():
        raise RuntimeError("Sage V fusion was requested but not installed")
    print("[SageVFusion] installed before model compilation", flush=True)
_FUSED_KV = os.environ.get('LIVEACT_FUSED_KV_INPUTS', '0') == '1'
if _FUSED_KV:
    from liveact_experiments.fused_kv_inputs import attention_inputs as _fused_kv_inputs
import torch.cuda.amp as amp
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
from diffusers import ModelMixin
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.loaders import PeftAdapterMixin

from .attention import flash_attention, SingleStreamAttention, sdpa_attention, flex_attention
from fp8_gemm import FP8Linear
from fp4_gemm import FP4Linear
from liveact_experiments.audio_first_frame import (
    describe_first_query_audio_path,
    resolve_stage_audio_policy,
)
import logging

# Explicit deployment choice; preserve the upstream automatic default.
_ATTENTION_BACKEND = os.environ.get("LIVEACT_ATTENTION_BACKEND", "auto").strip().lower()
if _ATTENTION_BACKEND not in {"auto", "sage", "sdpa"}:
    raise ValueError("LIVEACT_ATTENTION_BACKEND must be auto, sage, or sdpa")
_sageattn = None
USE_SAGEATTN = False
if _ATTENTION_BACKEND != "sdpa":
    try:
        from sageattention import sageattn as _sageattn
        USE_SAGEATTN = True
    except Exception:
        if _ATTENTION_BACKEND == "sage":
            raise
logging.info("LiveAct attention backend: %s", "sage" if USE_SAGEATTN else "sdpa")

if _sageattn is not None:
    # See `model_liveact/attention.py`: Dynamo tracing into SageAttention's
    # Python wrapper is what produced the graph breaks inside every attention
    # block.  One opaque call per call site instead of a dozen subgraphs.
    try:
        import torch._dynamo

        sageattn = torch._dynamo.disable(_sageattn)
    except BaseException:  # keep the plain call if Dynamo is unavailable
        sageattn = _sageattn

__all__ = [
    'WanModel',
    'build_absolute_rope_index_plan',
    'build_indexed_absolute_rope_plan',
    'build_rectangular_roi_token_indices',
    'resolve_kv_cache_ranges',
    'resolve_kv_cache_working_tokens',
    'resolve_kv_cache_dirty_ranges',
    'resolve_audio_projection',
    'resolve_stage_audio_policy',
    'resolve_roi_attention_plan',
    'resolve_indexed_audio_shape',
    'scatter_indexed_head_output',
]


def resolve_kv_cache_ranges(
        cache_capacity,
        current_tokens,
        frame_seqlen,
        start_idx=None,
        end_idx=None,
        valid_tokens=None,
        write_start=None,
        write_end=None):
    """Resolve the cache write range and the valid attention prefix.

    All range values are token counts and use half-open intervals. The
    ``valid_tokens``/``write_start``/``write_end`` metadata is deliberately
    all-or-none so an incompletely configured experiment cannot silently mix
    the dynamic and legacy cache layouts.

    When no metadata is supplied, this preserves LiveAct's original layout:
    the first six latent frames occupy the cache prefix and the following
    eight frames occupy the remainder of the 14-frame cache.

    Returns:
        ``(resolved_write_start, resolved_write_end, resolved_valid_tokens)``.
    """

    def as_non_negative_int(name, value, *, allow_zero=True):
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an integer token count, not bool")
        try:
            value = value.__index__()
        except AttributeError as exc:
            raise TypeError(f"{name} must be an integer token count") from exc
        if value < 0 or (not allow_zero and value == 0):
            qualifier = "positive" if not allow_zero else "non-negative"
            raise ValueError(f"{name} must be {qualifier}")
        return value

    cache_capacity = as_non_negative_int(
        "cache_capacity", cache_capacity, allow_zero=False)
    current_tokens = as_non_negative_int(
        "current_tokens", current_tokens, allow_zero=False)
    frame_seqlen = as_non_negative_int(
        "frame_seqlen", frame_seqlen, allow_zero=False)

    metadata = (valid_tokens, write_start, write_end)
    metadata_supplied = tuple(value is not None for value in metadata)
    if any(metadata_supplied) and not all(metadata_supplied):
        raise ValueError(
            "valid_tokens, write_start, and write_end must be supplied together")

    if all(metadata_supplied):
        resolved_valid_tokens = as_non_negative_int(
            "valid_tokens", valid_tokens, allow_zero=False)
        resolved_write_start = as_non_negative_int("write_start", write_start)
        resolved_write_end = as_non_negative_int("write_end", write_end)
    else:
        if start_idx is None or end_idx is None:
            raise ValueError(
                "start_idx and end_idx are required when cache metadata is absent")
        start_idx = as_non_negative_int("start_idx", start_idx)
        resolved_valid_tokens = as_non_negative_int(
            "end_idx", end_idx, allow_zero=False)
        legacy_split = 6 * frame_seqlen
        if legacy_split > cache_capacity:
            raise ValueError(
                "legacy cache capacity is smaller than the six-frame prefix")
        if start_idx == 0:
            resolved_write_start, resolved_write_end = 0, legacy_split
        else:
            resolved_write_start, resolved_write_end = legacy_split, cache_capacity

    if resolved_write_start > resolved_write_end:
        raise ValueError("write_start must not exceed write_end")
    if resolved_write_end > cache_capacity:
        raise ValueError("write_end exceeds cache capacity")
    if resolved_valid_tokens > cache_capacity:
        raise ValueError("valid_tokens exceeds cache capacity")
    if resolved_valid_tokens < resolved_write_end:
        raise ValueError("valid_tokens must include the complete write range")
    if resolved_write_end - resolved_write_start != current_tokens:
        raise ValueError(
            "cache write range length must equal the current key/value token count")
    if (
            resolved_write_start % frame_seqlen != 0
            or resolved_write_end % frame_seqlen != 0):
        raise ValueError("cache write range must contain complete latent frames")
    if resolved_valid_tokens % frame_seqlen != 0:
        raise ValueError("valid_tokens must contain complete latent frames")

    return resolved_write_start, resolved_write_end, resolved_valid_tokens


def resolve_kv_cache_working_tokens(
        cache_capacity,
        valid_tokens,
        active_range_enabled):
    """Return how many cache tokens must be materialized for this call.

    The active-range path is opt-in so the original full-cache FP8 path remains
    available as an A/B control. Both inputs are token counts; this helper has
    no Torch dependency and is safe to exercise in CPU-only test environments.
    """
    if not isinstance(active_range_enabled, bool):
        raise TypeError("active_range_enabled must be bool")

    def as_positive_int(name, value):
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an integer token count, not bool")
        try:
            value = value.__index__()
        except AttributeError as exc:
            raise TypeError(f"{name} must be an integer token count") from exc
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return value

    cache_capacity = as_positive_int("cache_capacity", cache_capacity)
    valid_tokens = as_positive_int("valid_tokens", valid_tokens)
    if valid_tokens > cache_capacity:
        raise ValueError("valid_tokens exceeds cache capacity")
    return valid_tokens if active_range_enabled else cache_capacity


def resolve_kv_cache_dirty_ranges(
        write_start,
        write_end,
        valid_tokens,
        *,
        frame_seqlen=None,
        compress_source_tokens=None):
    """Return merged FP8-cache intervals changed by one streaming update.

    The active-range FP8 cache is persistent.  A normal stage changes only its
    current write interval.  Cache compaction additionally overwrites the
    compressed/moved interval ``[2F, valid_before - 8F)`` where ``F`` is the
    frame token count.  Quantizing only these intervals is identical to a full
    prefix quantization because scale computation is token-local.
    """

    def as_count(name, value, *, positive=False):
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an integer token count, not bool")
        try:
            value = value.__index__()
        except AttributeError as exc:
            raise TypeError(f"{name} must be an integer token count") from exc
        if value < 0 or (positive and value == 0):
            qualifier = "positive" if positive else "non-negative"
            raise ValueError(f"{name} must be {qualifier}")
        return value

    write_start = as_count("write_start", write_start)
    write_end = as_count("write_end", write_end)
    valid_tokens = as_count("valid_tokens", valid_tokens, positive=True)
    if write_start >= write_end:
        raise ValueError("write_start must be smaller than write_end")
    if write_end > valid_tokens:
        raise ValueError("write range must fit inside valid_tokens")

    ranges = [(write_start, write_end)]
    if compress_source_tokens is not None:
        frame_seqlen = as_count("frame_seqlen", frame_seqlen, positive=True)
        compress_source_tokens = as_count(
            "compress_source_tokens", compress_source_tokens, positive=True)
        if compress_source_tokens < 14 * frame_seqlen:
            raise ValueError("compression requires a complete 14-frame prefix")
        compression_end = compress_source_tokens - 8 * frame_seqlen
        if compression_end > valid_tokens:
            raise ValueError("compressed cache range exceeds valid_tokens")
        ranges.append((2 * frame_seqlen, compression_end))

    merged = []
    for start, end in sorted(ranges):
        if start == end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def resolve_audio_projection(audio_available, skip_audio):
    """Return whether audio projection runs, validating the skip contract."""
    if not isinstance(audio_available, bool) or not isinstance(skip_audio, bool):
        raise TypeError("audio_available and skip_audio must be bool")
    if not audio_available and not skip_audio:
        raise ValueError("audio is required when skip_audio=False")
    return audio_available


def resolve_roi_attention_plan(
        roi_mode,
        input_grid_size,
        roi_bounds=None,
        full_grid_size=None,
        temporal_start=None,
        active_spatial_indices=None):
    """Validate and describe the rectangular ROI attention contract.

    Spatial values are patch-token coordinates. ``input_grid_size`` is
    ``(T, H, W)`` after patchification, while ``full_grid_size`` is ``(H, W)``
    for the uncropped frame. ROI modes require an explicit temporal origin so
    it cannot accidentally be inferred from cache token counts.
    """

    def as_non_negative_int(name, value, *, allow_zero=True):
        if isinstance(value, bool):
            raise TypeError(f"{name} must be an integer, not bool")
        try:
            value = value.__index__()
        except AttributeError as exc:
            raise TypeError(f"{name} must be an integer") from exc
        if value < 0 or (not allow_zero and value == 0):
            qualifier = "positive" if not allow_zero else "non-negative"
            raise ValueError(f"{name} must be {qualifier}")
        return value

    def int_tuple(name, value, length, *, positive=False):
        if value is None or isinstance(value, (str, bytes)):
            raise TypeError(f"{name} must be a {length}-item integer sequence")
        try:
            values = tuple(value)
        except TypeError as exc:
            raise TypeError(
                f"{name} must be a {length}-item integer sequence") from exc
        if len(values) != length:
            raise ValueError(f"{name} must contain {length} values")
        return tuple(
            as_non_negative_int(
                f"{name}[{index}]", item, allow_zero=not positive)
            for index, item in enumerate(values)
        )

    if roi_mode not in ("full", "kv", "all", "indexed"):
        raise ValueError("roi_mode must be 'full', 'kv', 'all', or 'indexed'")

    frames, input_h, input_w = int_tuple(
        "input_grid_size", input_grid_size, 3, positive=True)
    if temporal_start is not None:
        temporal_start = as_non_negative_int("temporal_start", temporal_start)

    if roi_mode == "full":
        if roi_bounds is not None:
            raise ValueError("roi_bounds must be omitted when roi_mode='full'")
        if full_grid_size is not None:
            supplied_full_grid = int_tuple(
                "full_grid_size", full_grid_size, 2, positive=True)
            if supplied_full_grid != (input_h, input_w):
                raise ValueError(
                    "full_grid_size must match the input grid in full mode")
        if active_spatial_indices is not None:
            raise ValueError(
                "active_spatial_indices must be omitted in full mode")
        return {
            "roi_mode": "full",
            "input_grid_size": (frames, input_h, input_w),
            "full_grid_size": (input_h, input_w),
            "roi_bounds": (0, 0, input_h, input_w),
            "query_spatial_bounds": (0, 0, input_h, input_w),
            "query_frame_tokens": input_h * input_w,
            "cache_frame_tokens": input_h * input_w,
            "gather_kv": False,
            "gather_model_tokens": False,
            "active_spatial_indices": None,
            "temporal_start": temporal_start,
        }

    if roi_mode == "indexed":
        if roi_bounds is not None:
            raise ValueError("roi_bounds must be omitted in indexed mode")
        if full_grid_size is None or temporal_start is None:
            raise ValueError(
                "indexed mode requires full_grid_size and an explicit temporal_start")
        full_h, full_w = int_tuple(
            "full_grid_size", full_grid_size, 2, positive=True)
        if (input_h, input_w) != (full_h, full_w):
            raise ValueError("indexed mode requires a full-grid model input")
        if active_spatial_indices is None or isinstance(
                active_spatial_indices, (str, bytes)):
            raise TypeError(
                "indexed mode requires an integer active_spatial_indices sequence")
        tensor_like = all(
            hasattr(active_spatial_indices, name)
            for name in ("ndim", "numel", "shape")
        )
        if tensor_like:
            if active_spatial_indices.ndim != 1:
                raise ValueError("active_spatial_indices tensor must be one-dimensional")
            active_count = int(active_spatial_indices.shape[0])
            spatial_indices = active_spatial_indices
        else:
            try:
                spatial_indices = tuple(active_spatial_indices)
            except TypeError as exc:
                raise TypeError(
                    "indexed mode requires an integer active_spatial_indices sequence") from exc
            spatial_indices = tuple(
                as_non_negative_int(
                    f"active_spatial_indices[{index}]", value)
                for index, value in enumerate(spatial_indices)
            )
            if tuple(sorted(spatial_indices)) != spatial_indices:
                raise ValueError("active_spatial_indices must be ascending")
            if len(set(spatial_indices)) != len(spatial_indices):
                raise ValueError("active_spatial_indices must be unique")
            if spatial_indices and spatial_indices[-1] >= full_h * full_w:
                raise ValueError("active_spatial_indices exceeds full_grid_size")
            active_count = len(spatial_indices)
        if active_count <= 0:
            raise ValueError("active_spatial_indices must not be empty")
        if active_count >= full_h * full_w:
            raise ValueError(
                "indexed mode must remove at least one token; use full fallback")
        return {
            "roi_mode": "indexed",
            "input_grid_size": (frames, input_h, input_w),
            "full_grid_size": (full_h, full_w),
            "roi_bounds": None,
            "query_spatial_bounds": None,
            "query_frame_tokens": active_count,
            "cache_frame_tokens": active_count,
            "gather_kv": False,
            "gather_model_tokens": True,
            "active_spatial_indices": spatial_indices,
            "temporal_start": temporal_start,
        }

    if full_grid_size is None or roi_bounds is None:
        raise ValueError(
            "ROI modes require roi_bounds and full_grid_size")
    if temporal_start is None:
        raise ValueError("ROI modes require an explicit temporal_start")

    full_h, full_w = int_tuple(
        "full_grid_size", full_grid_size, 2, positive=True)
    y0, x0, y1, x1 = int_tuple("roi_bounds", roi_bounds, 4)
    if y0 >= y1 or x0 >= x1:
        raise ValueError("roi_bounds must describe a non-empty rectangle")
    if y1 > full_h or x1 > full_w:
        raise ValueError("roi_bounds exceeds full_grid_size")

    roi_h, roi_w = y1 - y0, x1 - x0
    if roi_mode == "kv" and (input_h, input_w) != (full_h, full_w):
        raise ValueError(
            "roi_mode='kv' requires a full-grid input for Q and FFN")
    if roi_mode == "all" and (input_h, input_w) != (roi_h, roi_w):
        raise ValueError(
            "roi_mode='all' requires input cropped exactly to roi_bounds")

    return {
        "roi_mode": roi_mode,
        "input_grid_size": (frames, input_h, input_w),
        "full_grid_size": (full_h, full_w),
        "roi_bounds": (y0, x0, y1, x1),
        "query_spatial_bounds": (
            (0, 0, full_h, full_w) if roi_mode == "kv"
            else (y0, x0, y1, x1)
        ),
        "query_frame_tokens": input_h * input_w,
        "cache_frame_tokens": roi_h * roi_w,
        "gather_kv": roi_mode == "kv",
        "gather_model_tokens": False,
        "active_spatial_indices": None,
        "temporal_start": temporal_start,
    }


def build_rectangular_roi_token_indices(
        num_frames,
        full_grid_size,
        roi_bounds):
    """Return flattened full-grid token indices for a frame-major ROI gather."""
    plan = resolve_roi_attention_plan(
        roi_mode="kv",
        input_grid_size=(num_frames, *tuple(full_grid_size)),
        roi_bounds=roi_bounds,
        full_grid_size=full_grid_size,
        temporal_start=0,
    )
    frames, full_h, full_w = plan["input_grid_size"]
    y0, x0, y1, x1 = plan["roi_bounds"]
    return tuple(
        (frame * full_h + y) * full_w + x
        for frame in range(frames)
        for y in range(y0, y1)
        for x in range(x0, x1)
    )


def build_absolute_rope_index_plan(
        num_frames,
        temporal_start,
        spatial_bounds,
        full_grid_size):
    """Build absolute temporal/Y/X indices for rectangular token RoPE."""
    y0, x0, y1, x1 = tuple(spatial_bounds)
    roi_h, roi_w = y1 - y0, x1 - x0
    plan = resolve_roi_attention_plan(
        roi_mode="all",
        input_grid_size=(num_frames, roi_h, roi_w),
        roi_bounds=spatial_bounds,
        full_grid_size=full_grid_size,
        temporal_start=temporal_start,
    )
    frames = plan["input_grid_size"][0]
    y0, x0, y1, x1 = plan["roi_bounds"]
    temporal_start = plan["temporal_start"]
    return {
        "temporal_indices": tuple(
            range(temporal_start, temporal_start + frames)),
        "y_indices": tuple(range(y0, y1)),
        "x_indices": tuple(range(x0, x1)),
        "tokens_per_frame": (y1 - y0) * (x1 - x0),
        "total_tokens": frames * (y1 - y0) * (x1 - x0),
    }


def build_indexed_absolute_rope_plan(
        num_frames,
        temporal_start,
        spatial_indices,
        full_grid_size):
    """Build absolute coordinates for a fixed non-rectangular token layout."""

    full_h, full_w = tuple(full_grid_size)
    plan = resolve_roi_attention_plan(
        roi_mode="indexed",
        input_grid_size=(num_frames, full_h, full_w),
        full_grid_size=(full_h, full_w),
        temporal_start=temporal_start,
        active_spatial_indices=spatial_indices,
    )
    spatial_indices = plan["active_spatial_indices"]
    return {
        "temporal_indices": tuple(
            range(temporal_start, temporal_start + num_frames)),
        "spatial_indices": spatial_indices,
        "y_indices": tuple(index // full_w for index in spatial_indices),
        "x_indices": tuple(index % full_w for index in spatial_indices),
        "tokens_per_frame": len(spatial_indices),
        "total_tokens": num_frames * len(spatial_indices),
    }


def resolve_indexed_audio_shape(roi_plan):
    """Return a uniform (T, 1, K) grouping for indexed audio queries."""

    if not isinstance(roi_plan, dict) or roi_plan.get("roi_mode") != "indexed":
        raise ValueError("indexed audio shape requires an indexed ROI plan")
    frames = roi_plan["input_grid_size"][0]
    tokens_per_frame = roi_plan["query_frame_tokens"]
    if frames <= 0 or tokens_per_frame <= 0:
        raise ValueError("indexed audio dimensions must be positive")
    return frames, 1, tokens_per_frame


def scatter_indexed_head_output(
        active_output,
        dense_token_indices,
        dense_tokens):
    """Scatter active Head patches into a zero-filled dense token sequence."""

    if active_output.ndim != 3:
        raise ValueError("active Head output must have shape [B, L, C]")
    if dense_token_indices.ndim != 1:
        raise ValueError("dense_token_indices must be one-dimensional")
    if active_output.size(1) != dense_token_indices.numel():
        raise ValueError("active Head output length does not match its indices")
    if (
            dense_tokens <= 0
            or dense_token_indices.numel() <= 0
            or dense_token_indices.numel() >= dense_tokens):
        raise ValueError("indexed Head scatter must retain at least one inactive token")
    # Keep index validation inside the captured graph.  Calling ``.item()``
    # here synchronizes the GPU and may specialize a dynamic avatar's index
    # values under ``torch.compile(dynamic=False)`` even though the fixed
    # bucket shape is unchanged.
    torch._assert(
        torch.all(
            (dense_token_indices >= 0)
            & (dense_token_indices < dense_tokens)
        ),
        "indexed Head scatter index lies outside the dense sequence",
    )
    dense_output = active_output.new_zeros(
        (active_output.size(0), dense_tokens, active_output.size(2)))
    dense_output.index_copy_(1, dense_token_indices, active_output)
    return dense_output


def sinusoidal_embedding_1d(dim, position):
    # preprocess
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)

    # calculation
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half)))
    x = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    return x


# @amp.autocast(enabled=False)
def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta,
                        torch.arange(0, dim, 2).to(torch.float64).div(dim)))
    freqs = torch.polar(torch.ones_like(freqs), freqs)
    return freqs


def grid_size_list(grid_sizes):
    """Return ``grid_sizes`` as plain ``(f, h, w)`` tuples of Python ints.

    The streaming forward builds this metadata from tensor *shapes*, so it is
    static and does not need to travel as a tensor.  Handing it out as ints
    keeps ``torch.compile(dynamic=False)`` off the host-sync path: reading a
    tensor with ``.tolist()``/``.item()`` lowers to
    ``aten._local_scalar_dense``, which the inductor backend cannot codegen, so
    dynamo has to break the graph (measured on gpu1: one break per compiled
    stage shape, ``Backend compiler exception ... _local_scalar_dense``).

    Offline callers (scripts, the sequence-parallel model) still pass the
    historical ``[B, 3]`` tensor; those are converted here, and that conversion
    is only reached when a tensor is actually handed in, which never happens on
    the compiled path.
    """

    if torch.is_tensor(grid_sizes):
        rows = grid_sizes.tolist()
    else:
        rows = grid_sizes
    return [tuple(int(v) for v in row) for row in rows]


_FAST_ROPE = os.environ.get('LIVEACT_FAST_ROPE', '0') == '1'


def _fast_causal_rope(x, grid_sizes, freqs, start_frame):
    """Real-valued rotation with the same angles as the complex form.

    The reference path upcasts the whole KV window to float32, builds a complex
    view and multiplies — 2×1.5 GB of traffic per layer per step.  Staying in
    the input dtype with an explicit (cos, sin) rotation keeps it to one fused
    elementwise pass.  Everything here stays traceable by Dynamo: no Python
    state, no ``.item()``.
    """
    grids = grid_size_list(grid_sizes)
    if len(grids) != 1:
        return None
    s, n, d = x.size(1), x.size(2), x.size(3)
    channels = d // 2
    grid = grids[0]
    _, h, w = grid
    if int(h) * int(w) * (s // (int(h) * int(w))) != s:
        # A short tail (grid covers fewer tokens than the tensor) keeps using
        # the reference implementation.
        return None
    f = s // (int(h) * int(w))
    if f * int(h) * int(w) != s:
        return None
    freqs_t, freqs_h, freqs_w = freqs.split(
        [channels - 2 * (channels // 3), channels // 3, channels // 3], dim=1)
    table = torch.cat([
        freqs_t[start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
        freqs_h[:h].view(1, h, 1, -1).expand(f, h, w, -1),
        freqs_w[:w].view(1, 1, w, -1).expand(f, h, w, -1),
    ], dim=-1).reshape(s, 1, channels)
    cos = table.real.to(x.dtype)
    sin = table.imag.to(x.dtype)
    pairs = x.reshape(x.size(0), s, n, channels, 2)
    real = pairs[..., 0]
    imag = pairs[..., 1]
    out = torch.stack(
        (real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return out.flatten(3)


def causal_rope_apply(x, grid_sizes, freqs, start_frame=0):
    if _FAST_ROPE:
        fast = _fast_causal_rope(x, grid_sizes, freqs, start_frame)
        if fast is not None:
            return fast
    s, n, c = x.size(1), x.size(2), x.size(3) // 2

    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for i, (f, h, w) in enumerate(grid_size_list(grid_sizes)):
        seq_len = s
        f = int(seq_len // (h * w))
        # The complex RoPE product only needs single precision at inference;
        # float64 here converted 90M elements per call (measured 61 ms/step).
        x_i = torch.view_as_complex(x[i, :seq_len].to(torch.float32).reshape(seq_len, n, -1, 2))
        freqs_i = torch.cat([
            freqs[0][start_frame:start_frame + f].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)
        freqs_i = freqs_i.to(device=x_i.device)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])

        output.append(x_i)
    return torch.stack(output)  # .float()


def causal_rope_apply_absolute(
        x,
        freqs,
        num_frames,
        temporal_start,
        spatial_bounds,
        full_grid_size):
    """Apply RoPE using absolute coordinates for a rectangular token grid."""
    index_plan = build_absolute_rope_index_plan(
        num_frames=num_frames,
        temporal_start=temporal_start,
        spatial_bounds=spatial_bounds,
        full_grid_size=full_grid_size,
    )
    if x.size(1) != index_plan["total_tokens"]:
        raise ValueError(
            "token count does not match the absolute RoPE index plan")

    channel_pairs = x.size(3) // 2
    temporal_freqs, y_freqs, x_freqs = freqs.split(
        [
            channel_pairs - 2 * (channel_pairs // 3),
            channel_pairs // 3,
            channel_pairs // 3,
        ],
        dim=1,
    )
    temporal_indices = index_plan["temporal_indices"]
    y_indices = index_plan["y_indices"]
    x_indices = index_plan["x_indices"]
    if (
            temporal_indices[-1] >= temporal_freqs.size(0)
            or y_indices[-1] >= y_freqs.size(0)
            or x_indices[-1] >= x_freqs.size(0)):
        raise ValueError("absolute RoPE index exceeds the frequency table")

    frame_count = len(temporal_indices)
    height = len(y_indices)
    width = len(x_indices)
    token_count = index_plan["total_tokens"]
    rope = torch.cat(
        [
            temporal_freqs[
                temporal_indices[0]:temporal_indices[-1] + 1
            ].view(frame_count, 1, 1, -1).expand(
                frame_count, height, width, -1),
            y_freqs[y_indices[0]:y_indices[-1] + 1].view(
                1, height, 1, -1).expand(
                frame_count, height, width, -1),
            x_freqs[x_indices[0]:x_indices[-1] + 1].view(
                1, 1, width, -1).expand(
                frame_count, height, width, -1),
        ],
        dim=-1,
    ).reshape(token_count, 1, -1)

    output = []
    for batch_index in range(x.size(0)):
        x_complex = torch.view_as_complex(
            x[batch_index].to(torch.float32).reshape(
                token_count, x.size(2), -1, 2))
        positioned = torch.view_as_real(
            x_complex * rope.to(device=x_complex.device)).flatten(2)
        output.append(positioned)
    return torch.stack(output)


def causal_rope_apply_indexed(
        x,
        freqs,
        num_frames,
        temporal_start,
        spatial_indices,
        full_grid_size):
    """Apply RoPE using absolute coordinates for non-rectangular tokens."""

    full_h, full_w = tuple(full_grid_size)
    spatial_indices = torch.as_tensor(
        spatial_indices, dtype=torch.long, device=x.device)
    if spatial_indices.ndim != 1 or spatial_indices.numel() <= 0:
        raise ValueError("indexed absolute RoPE requires a non-empty 1-D index")
    tokens_per_frame = spatial_indices.numel()
    total_tokens = num_frames * tokens_per_frame
    if x.size(1) != total_tokens:
        raise ValueError(
            "token count does not match the indexed absolute RoPE plan")
    torch._assert(
        torch.all((spatial_indices >= 0) & (spatial_indices < full_h * full_w)),
        "indexed absolute RoPE spatial index exceeds the full grid",
    )

    channel_pairs = x.size(3) // 2
    temporal_freqs, y_freqs, x_freqs = freqs.split(
        [
            channel_pairs - 2 * (channel_pairs // 3),
            channel_pairs // 3,
            channel_pairs // 3,
        ],
        dim=1,
    )
    temporal_indices = tuple(range(temporal_start, temporal_start + num_frames))
    y_indices = torch.div(spatial_indices, full_w, rounding_mode='floor')
    x_indices = torch.remainder(spatial_indices, full_w)
    if (
            temporal_indices[-1] >= temporal_freqs.size(0)
            or full_h > y_freqs.size(0)
            or full_w > x_freqs.size(0)):
        raise ValueError("indexed absolute RoPE index exceeds the frequency table")

    frame_count = len(temporal_indices)
    temporal_rope = temporal_freqs[
        temporal_indices[0]:temporal_indices[-1] + 1
    ].view(frame_count, 1, -1).expand(
        frame_count, tokens_per_frame, -1)
    spatial_y_rope = y_freqs.index_select(0, y_indices).view(
        1, tokens_per_frame, -1).expand(
            frame_count, tokens_per_frame, -1)
    spatial_x_rope = x_freqs.index_select(0, x_indices).view(
        1, tokens_per_frame, -1).expand(
            frame_count, tokens_per_frame, -1)
    rope = torch.cat(
        [temporal_rope, spatial_y_rope, spatial_x_rope], dim=-1
    ).reshape(total_tokens, 1, -1)

    output = []
    for batch_index in range(x.size(0)):
        x_complex = torch.view_as_complex(
            x[batch_index].to(torch.float32).reshape(
                total_tokens, x.size(2), -1, 2))
        positioned = torch.view_as_real(
            x_complex * rope.to(device=x_complex.device)).flatten(2)
        output.append(positioned)
    return torch.stack(output)


def rope_apply(x, grid_sizes, freqs, f_list=[], rope_list=[]):
    s, n, c = x.size(1), x.size(2), x.size(3) // 2

    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)

    output = []
    for f_l, r_l in zip(f_list, rope_list):
        start_f, end_f = f_l
        start_r, end_r = r_l
        f = end_f - start_f
        _, h, w = grid_size_list(grid_sizes)[0]
        seq_len = (end_f - start_f) * h * w
        x_i = torch.view_as_complex(
            x[0, start_f * h * w:end_f * h * w].to(torch.float32) \
                .reshape(seq_len, n, -1, 2)
        )
        freqs_i = torch.cat([
            freqs[0][start_r:end_r].view(f, 1, 1, -1).expand(f, h, w, -1),
            freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ],
            dim=-1).reshape(seq_len, 1, -1)
        freqs_i = freqs_i.to(device=x_i.device)
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        output.append(x_i)
    return torch.concat(output, dim=0).unsqueeze(0)


class WanRMSNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        r"""
        Args:
            x(Tensor): Shape [B, L, C]
        """
        return self._norm(x.float()).type_as(x) * self.weight

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class WanLayerNorm(nn.LayerNorm):

    def __init__(self, dim, eps=1e-6, elementwise_affine=False):
        super().__init__(dim, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        origin_dtype = inputs.dtype
        out = F.layer_norm(
            inputs.float(),
            self.normalized_shape,
            None if self.weight is None else self.weight.float(),
            None if self.bias is None else self.bias.float(),
            self.eps
        ).to(origin_dtype)
        return out


class WanSelfAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        # Installed by enable_fp4_gemm after Q/K/V are quantized.  Keeping the
        # optional fused projection here leaves the checkpoint layout intact.
        self._fp4_qkv = None
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.attn_mask = None
        self.memory_proj_k = nn.Conv1d(self.dim, self.dim, kernel_size=5, stride=5, groups=self.dim, bias=False)
        self.memory_proj_v = nn.Conv1d(self.dim, self.dim, kernel_size=5, stride=5, groups=self.dim, bias=False)

    def post_init(self, device):
        self.memory_proj_k = nn.Conv1d(self.dim, self.dim, kernel_size=5, stride=5, groups=self.dim, bias=False).to(
            device, dtype=torch.bfloat16)
        self.memory_proj_v = nn.Conv1d(self.dim, self.dim, kernel_size=5, stride=5, groups=self.dim, bias=False).to(
            device, dtype=torch.bfloat16)
        nn.init.constant_(self.memory_proj_k.weight, 1.0 / 5.0)
        nn.init.constant_(self.memory_proj_v.weight, 1.0 / 5.0)

    def k_compress(self, k, n_frame=5):
        if _CONVKV_NHD and _convkv_supported(k, self.memory_proj_k.weight, n_frame):
            return _convkv_nhd(k, self.memory_proj_k.weight)
        B, N, H, C = k.shape
        assert N % n_frame == 0
        T = N // n_frame
        k = k.view(B, N, H * C).transpose(1, 2)
        k = self.memory_proj_k(k)
        k = k.view(B, H, C, T).permute(0, 3, 1, 2)
        return k

    def v_compress(self, v, n_frame=5):
        if _CONVKV_NHD and _convkv_supported(v, self.memory_proj_v.weight, n_frame):
            return _convkv_nhd(v, self.memory_proj_v.weight)
        B, N, H, C = v.shape
        assert N % n_frame == 0
        T = N // n_frame
        v = v.view(B, N, H * C).transpose(1, 2)
        v = self.memory_proj_v(v)
        v = v.view(B, H, C, T).permute(0, 3, 1, 2)
        return v

    def kv_mean(self, kv, n_frame=5):
        B, N, H, C = kv.shape
        assert N % n_frame == 0
        T = N // n_frame
        kv = kv.view(B, T, n_frame, H, C).mean(dim=2)
        return kv

    def init_kvidx(self, frame_len, world_size):
        self.kv_idx0 = torch.tensor(list(range(6 * frame_len // world_size)),
                                    device=f'cuda:{int(os.getenv("RANK", 0))}')
        self.kv_idx2 = torch.tensor(list(range(14 * frame_len // world_size)),
                                    device=f'cuda:{int(os.getenv("RANK", 0))}')

    def _move_kv_cache_to_device(self, kv_cache, device):
        kv_cache["k"] = kv_cache["k"].to(device=device, non_blocking=True)
        kv_cache["v"] = kv_cache["v"].to(device=device, non_blocking=True)
        if kv_cache.get("k_scale") is not None:
            kv_cache["k_scale"] = kv_cache["k_scale"].to(device=device, non_blocking=True)
        if kv_cache.get("v_scale") is not None:
            kv_cache["v_scale"] = kv_cache["v_scale"].to(device=device, non_blocking=True)

    def _quantize_kv_tensor(self, kv):
        fp8_max = torch.finfo(torch.float8_e4m3fn).max
        scale = kv.detach().abs().amax(dim=-1, keepdim=True).to(torch.float32)
        scale = torch.clamp(scale / fp8_max, min=1e-12)
        q_kv = (kv / scale.to(dtype=kv.dtype)).to(torch.float8_e4m3fn)
        return q_kv.contiguous(), scale.contiguous()

    def _dequantize_kv_tensor(self, q_kv, scale, dtype):
        return q_kv.to(dtype=dtype) * scale.to(device=q_kv.device, dtype=dtype)

    def _load_kv_cache(self, kv_cache, device, dtype, working_tokens):
        if kv_cache["offload_cache"]:
            self._move_kv_cache_to_device(kv_cache, device)

        if kv_cache.get("fp8_kv_cache", False):
            k_cache = self._dequantize_kv_tensor(
                kv_cache["k"][:, :working_tokens],
                kv_cache["k_scale"][:, :working_tokens],
                dtype,
            )
            v_cache = self._dequantize_kv_tensor(
                kv_cache["v"][:, :working_tokens],
                kv_cache["v_scale"][:, :working_tokens],
                dtype,
            )
        else:
            if kv_cache["k"].dtype != dtype:
                kv_cache["k"] = kv_cache["k"].to(dtype=dtype)
            if kv_cache["v"].dtype != dtype:
                kv_cache["v"] = kv_cache["v"].to(dtype=dtype)
            k_cache = kv_cache["k"]
            v_cache = kv_cache["v"]
        return k_cache, v_cache

    def _store_kv_cache(
            self, kv_cache, k_cache, v_cache, valid_tokens, *, dirty_ranges=None):
        if kv_cache.get("fp8_kv_cache", False):
            if kv_cache.get("active_range_fp8", False):
                # Existing FP8 bytes/scales already represent unchanged cache
                # history. Re-quantize only current writes and compaction
                # destinations rather than every valid prior latent.
                if dirty_ranges is None:
                    dirty_ranges = ((0, valid_tokens),)
                for dirty_start, dirty_end in dirty_ranges:
                    q_k, k_scale = self._quantize_kv_tensor(
                        k_cache[:, dirty_start:dirty_end])
                    q_v, v_scale = self._quantize_kv_tensor(
                        v_cache[:, dirty_start:dirty_end])
                    kv_cache["k"][:, dirty_start:dirty_end].copy_(q_k)
                    kv_cache["v"][:, dirty_start:dirty_end].copy_(q_v)
                    kv_cache["k_scale"][:, dirty_start:dirty_end].copy_(k_scale)
                    kv_cache["v_scale"][:, dirty_start:dirty_end].copy_(v_scale)
            else:
                if kv_cache.get("static_address", False):
                    for name, value in (("k", k_cache), ("v", v_cache)):
                        quantized, scale = self._quantize_kv_tensor(value)
                        kv_cache[name].copy_(quantized)
                        kv_cache[name + "_scale"].copy_(scale)
                else:
                    kv_cache["k"], kv_cache["k_scale"] = self._quantize_kv_tensor(k_cache)
                    kv_cache["v"], kv_cache["v_scale"] = self._quantize_kv_tensor(v_cache)
        else:
            kv_cache["k"] = k_cache
            kv_cache["v"] = v_cache

        if kv_cache["offload_cache"]:
            self._move_kv_cache_to_device(kv_cache, 'cpu')

    def forward(
            self,
            x,
            seq_lens,
            grid_sizes,
            freqs,
            kv_cache={},
            start_idx=None,
            end_idx=None,
            update_cache=False,
            roi_plan=None, output_residual=None, output_gate=None):
        b, s, n, d = *x.shape[:2], self.num_heads, self.head_dim

        # query, key, value function
        def qkv_fn(x):
            if self._fp4_qkv is not None:
                q_proj, k_proj, v_proj = self._fp4_qkv(x)
            else:
                q_proj, k_proj, v_proj = self.q(x), self.k(x), self.v(x)
            q = self.norm_q(q_proj).view(b, s, n, d)
            k = self.norm_k(k_proj).view(b, s, n, d)
            v = v_proj.view(b, s, n, d)
            return q, k, v

        q, k, v = qkv_fn(x)
        if roi_plan is None:
            first_grid = grid_size_list(grid_sizes)[0]
            full_frame_seqlen = math.prod(first_grid[1:])
            if start_idx is None:
                raise ValueError("start_idx is required when roi_plan is absent")
            roi_plan = resolve_roi_attention_plan(
                roi_mode="full",
                input_grid_size=first_grid,
                temporal_start=start_idx // full_frame_seqlen,
            )

        roi_mode = roi_plan["roi_mode"]
        if roi_mode != "full":
            missing_metadata = tuple(
                key for key in ("valid_tokens", "write_start", "write_end")
                if kv_cache.get(key) is None
            )
            if missing_metadata:
                raise ValueError(
                    "ROI cache requires explicit token metadata: "
                    + ", ".join(missing_metadata))

        if roi_plan["gather_kv"]:
            frames, full_h, full_w = roi_plan["input_grid_size"]
            if s != frames * full_h * full_w:
                raise ValueError(
                    "full-grid token count does not match the ROI gather plan")
            y0, x0, y1, x1 = roi_plan["roi_bounds"]
            k = k.reshape(b, frames, full_h, full_w, n, d)[
                :, :, y0:y1, x0:x1
            ].reshape(b, -1, n, d)
            v = v.reshape(b, frames, full_h, full_w, n, d)[
                :, :, y0:y1, x0:x1
            ].reshape(b, -1, n, d)

        frame_seqlen = roi_plan["cache_frame_tokens"]
        current_start_frame = roi_plan["temporal_start"]
        if current_start_frame is None:
            raise ValueError("roi_plan must include a resolved temporal_start")
        expected_kv_tokens = roi_plan["input_grid_size"][0] * frame_seqlen
        if k.size(1) != expected_kv_tokens or v.size(1) != expected_kv_tokens:
            raise ValueError(
                "current K/V token count does not match the ROI cache frame size")
        write_start, write_end, valid_tokens = resolve_kv_cache_ranges(
            cache_capacity=kv_cache["k"].size(1),
            current_tokens=k.size(1),
            frame_seqlen=frame_seqlen,
            start_idx=start_idx,
            end_idx=end_idx,
            valid_tokens=kv_cache.get("valid_tokens"),
            write_start=kv_cache.get("write_start"),
            write_end=kv_cache.get("write_end"),
        )
        active_range_fp8 = (
            kv_cache.get("fp8_kv_cache", False)
            and kv_cache.get("active_range_fp8", False)
        )
        working_tokens = resolve_kv_cache_working_tokens(
            cache_capacity=kv_cache["k"].size(1),
            valid_tokens=valid_tokens,
            active_range_enabled=active_range_fp8,
        )
        compression_tokens = 14 * frame_seqlen
        # Compression reads slots [2, 14) of the *previous* cache state.  A
        # partial-tail steady stage (e.g. 4 latents written at [6, 10)) has a
        # smaller post-write valid range, so the frames that must exist before
        # compression are tracked separately from ``valid_tokens``.
        compress_source_tokens = kv_cache.get("compress_source_tokens")
        if compress_source_tokens is None:
            compress_source_tokens = valid_tokens
        cache_compressed = False
        if update_cache:
            working_tokens = max(working_tokens, compression_tokens, compress_source_tokens)
        fused_kv = (
            _FUSED_KV and _FAST_ROPE and active_range_fp8 and not update_cache
            and roi_mode == "full" and not kv_cache["offload_cache"]
            and tuple(roi_plan["input_grid_size"][1:]) == (45, 26)
            and freqs.dtype == torch.complex128
            and kv_cache["k"].is_contiguous() and kv_cache["v"].is_contiguous()
            and getattr(self, '_speed_anchor_enabled', False)
            and getattr(self, '_latent_anchor_controller', None) is None
            and getattr(self, '_concat_controller', None) is None
            and b == 1 and n == 40 and d == 128
            and k.dtype == torch.bfloat16 and v.dtype == torch.bfloat16
        )
        if fused_kv:
            k_cache, v_cache = None, None
        else:
            k_cache, v_cache = self._load_kv_cache(
                kv_cache,
                f'cuda:{int(os.getenv("RANK", 0))}',
                torch.bfloat16,
                working_tokens=working_tokens,
            )

        if update_cache:
            if compress_source_tokens < compression_tokens:
                raise ValueError(
                    "ConvKV compression requires 14 valid cache frames")
            if kv_cache["mean_memory"]:
                k_compress, v_compress = self.kv_mean, self.kv_mean
            else:
                k_compress, v_compress = self.k_compress, self.v_compress
            if compress_source_tokens > compression_tokens:
                compact_kv_memory(k_cache, v_cache, frame_seqlen,
                                  compress_source_tokens, k_compress, v_compress)
                cache_compressed = True
            else:
                k_cache[:, 2 * frame_seqlen: 3 * frame_seqlen].copy_(
                    k_compress(k_cache[:, 2 * frame_seqlen: 7 * frame_seqlen]))
                v_cache[:, 2 * frame_seqlen: 3 * frame_seqlen].copy_(
                    v_compress(v_cache[:, 2 * frame_seqlen: 7 * frame_seqlen]))
                k_cache[:, 3 * frame_seqlen: 4 * frame_seqlen].copy_(
                    k_compress(k_cache[:, 7 * frame_seqlen: 12 * frame_seqlen]))
                v_cache[:, 3 * frame_seqlen: 4 * frame_seqlen].copy_(
                    v_compress(v_cache[:, 7 * frame_seqlen: 12 * frame_seqlen]))

                k_cache[:, 4 * frame_seqlen: 6 * frame_seqlen].copy_(k_cache[:, 12 * frame_seqlen: 14 * frame_seqlen])
                v_cache[:, 4 * frame_seqlen: 6 * frame_seqlen].copy_(v_cache[:, 12 * frame_seqlen: 14 * frame_seqlen])
                cache_compressed = True

        if fused_kv:
            roped_query = causal_rope_apply(
                q, grid_sizes, freqs, start_frame=current_start_frame).type_as(v)
            roped_key, active_v_cache = _fused_kv_inputs(
                kv_cache["k"], kv_cache["k_scale"], kv_cache["v"], kv_cache["v_scale"],
                k, v, self._speed_ref_k, self._speed_ref_v, freqs,
                valid_tokens, write_start,
                roi_plan["input_grid_size"][1], roi_plan["input_grid_size"][2],
            )
        else:
            k_cache[:, write_start:write_end].copy_(k)
            v_cache[:, write_start:write_end].copy_(v)

            active_k_cache = k_cache[:, :valid_tokens]
            active_v_cache = v_cache[:, :valid_tokens]
            if roi_mode == "full":
                roped_query = causal_rope_apply(
                    q,
                    grid_sizes,
                    freqs,
                    start_frame=current_start_frame,
                ).type_as(v)
                roped_key = causal_rope_apply(
                    active_k_cache,
                    grid_sizes,
                    freqs,
                    start_frame=0,
                ).type_as(v)
            elif roi_mode in ("kv", "all"):
                query_frames = roi_plan["input_grid_size"][0]
                if roi_mode == "kv":
                    roped_query = causal_rope_apply(
                        q,
                        grid_sizes,
                        freqs,
                        start_frame=current_start_frame,
                    ).type_as(v)
                else:
                    roped_query = causal_rope_apply_absolute(
                        q,
                        freqs,
                        num_frames=query_frames,
                        temporal_start=current_start_frame,
                        spatial_bounds=roi_plan["query_spatial_bounds"],
                        full_grid_size=roi_plan["full_grid_size"],
                    ).type_as(v)
                roped_key = causal_rope_apply_absolute(
                    active_k_cache,
                    freqs,
                    num_frames=valid_tokens // frame_seqlen,
                    temporal_start=0,
                    spatial_bounds=roi_plan["roi_bounds"],
                    full_grid_size=roi_plan["full_grid_size"],
                ).type_as(v)
            elif roi_mode == "indexed":
                query_frames = roi_plan["input_grid_size"][0]
                spatial_indices = roi_plan["active_spatial_indices"]
                roped_query = causal_rope_apply_indexed(
                    q,
                    freqs,
                    num_frames=query_frames,
                    temporal_start=current_start_frame,
                    spatial_indices=spatial_indices,
                    full_grid_size=roi_plan["full_grid_size"],
                ).type_as(v)
                roped_key = causal_rope_apply_indexed(
                    active_k_cache,
                    freqs,
                    num_frames=valid_tokens // frame_seqlen,
                    temporal_start=0,
                    spatial_indices=spatial_indices,
                    full_grid_size=roi_plan["full_grid_size"],
                ).type_as(v)
            else:
                raise ValueError(f"unsupported ROI attention mode: {roi_mode!r}")

        controller = getattr(self, '_latent_anchor_controller', None)
        if controller is not None:
            roped_key, active_v_cache = controller.attention_inputs(
                self._latent_anchor_layer, roped_key, active_v_cache,
                current_start_frame, frame_seqlen)
        if getattr(self, '_speed_anchor_enabled', False) and not fused_kv:
            roped_key = torch.cat((roped_key, self._speed_ref_k), dim=1)
            active_v_cache = torch.cat((active_v_cache, self._speed_ref_v), dim=1)

        if USE_SAGEATTN:
            x = sageattn(
                roped_query,
                roped_key,
                active_v_cache,
                tensor_layout="NHD",
                is_causal=False,
            ).type_as(x)
        else:
            x = sdpa_attention(
                q=roped_query,
                k=roped_key,
                v=active_v_cache,
                k_lens=seq_lens,
                window_size=self.window_size,
                attn_mask=self.attn_mask,
            ).type_as(x)

        controller = getattr(self, "_concat_controller", None)
        if controller is not None:
            reference_query = roped_query if controller.use_rotated_query else q
            x = controller.combine(self._concat_layer, x, reference_query, roped_key, active_v_cache,
                temporal=current_start_frame + int(roi_plan["input_grid_size"][0]) - 1)

        if fused_kv:
            # Only the newly written range changes on this non-compressing path.
            for name, value in (("k", k), ("v", v)):
                quantized, scale = self._quantize_kv_tensor(value)
                kv_cache[name][:, write_start:write_end].copy_(quantized)
                kv_cache[name + "_scale"][:, write_start:write_end].copy_(scale)
        else:
            dirty_ranges = resolve_kv_cache_dirty_ranges(
                write_start,
                write_end,
                valid_tokens,
                frame_seqlen=frame_seqlen if cache_compressed else None,
                compress_source_tokens=(
                    compress_source_tokens if cache_compressed else None),
            )
            self._store_kv_cache(
                kv_cache,
                k_cache,
                v_cache,
                valid_tokens=valid_tokens,
                dirty_ranges=dirty_ranges,
            )

        # output
        x = x.flatten(2)
        fused_residual = False
        if output_residual is not None and output_gate is not None and isinstance(self.o, FP4Linear):
            fused_x = self.o.forward_gate_residual(x, output_gate, output_residual)
            if fused_x is not None:
                x = fused_x
                fused_residual = True
        if not fused_residual:
            x = self.o(x)
        if output_residual is not None:
            return x, None, fused_residual
        return x, None


class WanI2VCrossAttention(nn.Module):

    def __init__(self,
                 dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 eps=1e-6):
        assert dim % num_heads == 0
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.eps = eps

        # layers
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

        self.k_img = nn.Linear(dim, dim)
        self.v_img = nn.Linear(dim, dim)
        self.norm_k_img = WanRMSNorm(dim, eps=eps) if qk_norm else nn.Identity()

    def forward(self, x, context, context_lens, cross_kv_cache={}):
        context_img = context[:, :257]
        context = context[:, 257:]
        b, n, d = x.size(0), self.num_heads, self.head_dim

        # compute query, key, value
        q = self.norm_q(self.q(x)).view(b, -1, n, d)
        if hasattr(self, "_fp4_kv"):
            k, v = self._fp4_kv(context)
            k_img, v_img = self._fp4_kv_img(context_img)
            k = self.norm_k(k).view(b, -1, n, d)
            v = v.view(b, -1, n, d)
            k_img = self.norm_k_img(k_img).view(b, -1, n, d)
            v_img = v_img.view(b, -1, n, d)
        else:
            k = self.norm_k(self.k(context)).view(b, -1, n, d)
            v = self.v(context).view(b, -1, n, d)
            k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
            v_img = self.v_img(context_img).view(b, -1, n, d)
        # if not cross_kv_cache:
        #     # print('----init cross_kv_cache!!!')
        #     k = self.norm_k(self.k(context)).view(b, -1, n, d)
        #     v = self.v(context).view(b, -1, n, d)
        #     k_img = self.norm_k_img(self.k_img(context_img)).view(b, -1, n, d)
        #     v_img = self.v_img(context_img).view(b, -1, n, d)
        #     cross_kv_cache['k'], cross_kv_cache['v'], cross_kv_cache['k_img'], cross_kv_cache['v_img'] = \
        #         k, v, k_img, v_img
        # else:
        #     # print('----use cross_kv_cache!!!')
        #     k, v, k_img, v_img = \
        #         cross_kv_cache['k'], cross_kv_cache['v'], cross_kv_cache['k_img'], cross_kv_cache['v_img']
        if USE_SAGEATTN:
            img_x = sageattn(q, k_img, v_img, tensor_layout='NHD')
            x = sageattn(q, k, v, tensor_layout='NHD')
        else:
            # img_x = flash_attention(q, k_img, v_img, k_lens=None)
            img_x = sdpa_attention(q, k_img, v_img, k_lens=None)
            # compute attention
            # x = flash_attention(q, k, v, k_lens=context_lens)
            x = sdpa_attention(q, k, v, k_lens=context_lens)

        # output
        x = x.flatten(2)
        img_x = img_x.flatten(2)
        x = x + img_x
        x = self.o(x)
        return x


_MODULATION_INPUT_DTYPE = (
    os.environ.get('LIVEACT_MODULATION_INPUT_DTYPE', '0') == '1'
)


class WanAttentionBlock(nn.Module):

    def __init__(self,
                 cross_attn_type,
                 dim,
                 ffn_dim,
                 num_heads,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=False,
                 eps=1e-6,
                 output_dim=768,
                 norm_input_visual=True,
                 class_range=24,
                 class_interval=4):
        super().__init__()
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps

        # layers
        self.norm1 = WanLayerNorm(dim, eps)
        self.self_attn = WanSelfAttention(dim, num_heads, window_size, qk_norm, eps)
        self.norm3 = WanLayerNorm(
            dim, eps,
            elementwise_affine=True) if cross_attn_norm else nn.Identity()
        self.cross_attn = WanI2VCrossAttention(dim,
                                               num_heads,
                                               (-1, -1),
                                               qk_norm,
                                               eps)
        self.norm2 = WanLayerNorm(dim, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim), nn.GELU(approximate='tanh'),
            nn.Linear(ffn_dim, dim))

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim ** 0.5)

        # init audio module
        self.audio_cross_attn = SingleStreamAttention(
            dim=dim,
            encoder_hidden_states_dim=output_dim,
            num_heads=num_heads,
            qk_norm=False,
            qkv_bias=True,
            eps=eps,
            norm_layer=WanRMSNorm,
            # class_range=class_range,
            # class_interval=class_interval
        )
        self.norm_x = WanLayerNorm(dim, eps, elementwise_affine=True) if norm_input_visual else nn.Identity()

    def forward(
            self,
            x,
            e,
            seq_lens,
            grid_sizes,
            freqs,
            context,
            context_lens,
            kv_cache={},
            start_idx=None,
            end_idx=None,
            update_cache=False,
            cross_kv_cache={},
            audio_embedding=None,
            ref_target_masks=None,
            human_num=None,
            skip_audio=False,
            roi_plan=None,
            audio_first_frame_unmute=False,
            audio_context_offsets=None,
            audio_diagnostic_sink=None,
            audio_diagnostic_block_index=None,
    ):

        dtype = x.dtype
        # assert e.dtype == torch.float32
        if len(e.shape) == 3:
            # with amp.autocast(dtype=torch.float32):
            e = (self.modulation.to(e.device) + e).chunk(6, dim=1)
        else:
            # with amp.autocast(dtype=torch.float32):
            e = (self.modulation.unsqueeze(-2).to(e.device) + e)[0].chunk(6, dim=0)
        # assert e[0].dtype == torch.float32

        # self-attention
        if _MODULATION_INPUT_DTYPE:
            # bf16 modulation keeps norm+scale+shift inside one fused kernel;
            # the fp32 form materialises 1.5 GB per block (== 80 aten::mul per
            # step, ~32 ms, plus two _to_copy kernels).
            attn_input = self.norm1(x) * (1 + e[1].to(dtype)) + e[0].to(dtype)
        else:
            attn_input = (self.norm1(x).float() * (1 + e[1]) + e[0]).type_as(x)
        y, x_ref_attn_map, fused_attn_residual = self.self_attn(
            attn_input, seq_lens, grid_sizes,
            freqs, kv_cache=kv_cache, start_idx=start_idx, end_idx=end_idx,
            update_cache=update_cache, roi_plan=roi_plan,
            output_residual=x, output_gate=e[2])
        # with amp.autocast(dtype=torch.float32):
        x = y if fused_attn_residual else x + y * e[2]

        x = x.to(dtype)

        # cross-attention of text
        x = x + self.cross_attn(self.norm3(x), context, context_lens, cross_kv_cache=cross_kv_cache)

        # cross attn of audio
        if not skip_audio:
            if audio_embedding is None:
                raise ValueError(
                    "audio_embedding is required when skip_audio=False")
            # Audio K/V are gathered per query frame; N_t/N_h/N_w are static
            # metadata, so keep them as ints instead of a tensor row.
            audio_shape = grid_size_list(grid_sizes)[0]
            if roi_plan is None:
                frame_seqlen = math.prod(audio_shape[1:])
                start_f = start_idx // frame_seqlen
            else:
                frame_seqlen = roi_plan["query_frame_tokens"]
                start_f = roi_plan["temporal_start"]
            if roi_plan is not None and roi_plan["roi_mode"] == "indexed":
                # SingleStreamAttention only needs a uniform N_t grouping.  A
                # synthetic 1×K spatial shape makes each audio query frame
                # contain exactly the indexed active tokens without implying
                # contiguous spatial coordinates.
                audio_shape = resolve_indexed_audio_shape(roi_plan)
            x_a = self.audio_cross_attn(self.norm_x(x), encoder_hidden_states=audio_embedding,
                                        shape=audio_shape, start_f=start_f, USE_SAGEATTN=USE_SAGEATTN,
                                        audio_context_offsets=audio_context_offsets)
            if audio_diagnostic_sink is not None and start_f == 0:
                diagnostic_name = (
                    f"block_{int(audio_diagnostic_block_index):02d}"
                    if audio_diagnostic_block_index is not None
                    else "block_unknown"
                )
                audio_diagnostic_sink.capture_summary(
                    f"{diagnostic_name}_first_query_audio_attention_pre_mute",
                    x_a[:, :frame_seqlen],
                    metadata={
                        "start_f": int(start_f),
                        "frame_tokens": int(frame_seqlen),
                        "context_offsets": list(audio_context_offsets or (0,)),
                    },
                )
            if start_f == 0 and not audio_first_frame_unmute:
                x_a[:, :frame_seqlen] = 0
            if audio_diagnostic_sink is not None and start_f == 0:
                audio_diagnostic_sink.capture_summary(
                    f"{diagnostic_name}_first_query_audio_attention_post_mute",
                    x_a[:, :frame_seqlen],
                    metadata={"unmuted": bool(audio_first_frame_unmute)},
                )
            x = x + x_a

        if _MODULATION_INPUT_DTYPE:
            ffn_input = self.norm2(x) * (1 + e[4].to(dtype)) + e[3].to(dtype)
        else:
            ffn_input = (self.norm2(x).float() * (1 + e[4]) + e[3]).to(dtype)
        y = self.ffn(ffn_input)
        # with amp.autocast(dtype=torch.float32):
        x = x + y * e[5]

        x = x.to(dtype)

        return x


class Head(nn.Module):

    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = patch_size
        self.eps = eps

        # layers
        out_dim = math.prod(patch_size) * out_dim
        self.norm = WanLayerNorm(dim, eps)
        self.head = nn.Linear(dim, out_dim)

        # modulation
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim ** 0.5)

    def forward(self, x, e):
        r"""
        Args:
            x(Tensor): Shape [B, L1, C]
            e(Tensor): Shape [B, C]
        """
        # assert e.dtype == torch.float32
        # with amp.autocast(dtype=torch.float32):
        e = (self.modulation.to(e.device) + e.unsqueeze(1)).chunk(2, dim=1)
        x = (self.head(self.norm(x) * (1 + e[1]) + e[0]))
        return x


class MLPProj(torch.nn.Module):

    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.proj = torch.nn.Sequential(
            torch.nn.LayerNorm(in_dim), torch.nn.Linear(in_dim, in_dim),
            torch.nn.GELU(), torch.nn.Linear(in_dim, out_dim),
            torch.nn.LayerNorm(out_dim))

    def forward(self, image_embeds):
        clip_extra_context_tokens = self.proj(image_embeds)
        return clip_extra_context_tokens


class AudioProjModel(ModelMixin, ConfigMixin):
    def __init__(
            self,
            seq_len=5,
            seq_len_vf=12,
            blocks=12,
            channels=768,
            intermediate_dim=512,
            output_dim=768,
            context_tokens=32,
            norm_output_audio=False,
    ):
        super().__init__()

        self.seq_len = seq_len
        self.blocks = blocks
        self.channels = channels
        self.input_dim = seq_len * blocks * channels
        self.input_dim_vf = seq_len_vf * blocks * channels
        self.intermediate_dim = intermediate_dim
        self.context_tokens = context_tokens
        self.output_dim = output_dim

        # define multiple linear layers
        self.proj1 = nn.Linear(self.input_dim, intermediate_dim)
        self.proj1_vf = nn.Linear(self.input_dim_vf, intermediate_dim)
        self.proj2 = nn.Linear(intermediate_dim, intermediate_dim)
        self.proj3 = nn.Linear(intermediate_dim, context_tokens * output_dim)
        self.norm = nn.LayerNorm(output_dim) if norm_output_audio else nn.Identity()

    def forward(self, audio_embeds, audio_embeds_vf):
        video_length = audio_embeds.shape[1] + audio_embeds_vf.shape[1]
        B, _, _, S, C = audio_embeds.shape

        # process audio of first frame
        audio_embeds = rearrange(audio_embeds, "bz f w b c -> (bz f) w b c")
        batch_size, window_size, blocks, channels = audio_embeds.shape
        audio_embeds = audio_embeds.view(batch_size, window_size * blocks * channels)

        # process audio of latter frame
        audio_embeds_vf = rearrange(audio_embeds_vf, "bz f w b c -> (bz f) w b c")
        batch_size_vf, window_size_vf, blocks_vf, channels_vf = audio_embeds_vf.shape
        audio_embeds_vf = audio_embeds_vf.view(batch_size_vf, window_size_vf * blocks_vf * channels_vf)

        # first projection
        audio_embeds = torch.relu(self.proj1(audio_embeds))
        audio_embeds_vf = torch.relu(self.proj1_vf(audio_embeds_vf))
        audio_embeds = rearrange(audio_embeds, "(bz f) c -> bz f c", bz=B)
        audio_embeds_vf = rearrange(audio_embeds_vf, "(bz f) c -> bz f c", bz=B)
        audio_embeds_c = torch.concat([audio_embeds, audio_embeds_vf], dim=1)
        batch_size_c, N_t, C_a = audio_embeds_c.shape
        audio_embeds_c = audio_embeds_c.view(batch_size_c * N_t, C_a)

        # second projection
        audio_embeds_c = torch.relu(self.proj2(audio_embeds_c))

        context_tokens = self.proj3(audio_embeds_c).reshape(batch_size_c * N_t, self.context_tokens, self.output_dim)

        # normalization and reshape
        # with amp.autocast(dtype=torch.float32):
        context_tokens = self.norm(context_tokens)
        context_tokens = rearrange(context_tokens, "(bz f) m c -> bz f m c", f=video_length)

        return context_tokens


from torch.utils.checkpoint import checkpoint


class WanBlockOffloadManager:
    def __init__(self, blocks, onload_device, offload_device='cpu'):
        self.blocks = blocks
        self.onload_device = torch.device(onload_device)
        self.offload_device = torch.device(offload_device)
        self.prefetch_stream = torch.cuda.Stream(device=self.onload_device)
        self.compute_slot = 0
        self.prefetch_slot = 1
        self.pending_slots = set()
        self.slot_block_indices = [None, None]
        self.cuda_blocks = nn.ModuleList([
            copy.deepcopy(self.blocks[0]).to(self.onload_device),
            copy.deepcopy(self.blocks[0]).to(self.onload_device),
        ])

        for block in self.blocks:
            block.to(self.offload_device)
            self._pin_module_memory(block)

    def _copy_tensor(self, dst, src):
        dst.copy_(src, non_blocking=True)

    def _pin_tensor(self, tensor):
        if tensor is None or tensor.device.type != 'cpu' or tensor.is_pinned():
            return tensor
        return tensor.pin_memory()

    def _pin_module_memory(self, module):
        for name, param in module.named_parameters(recurse=False):
            if param is not None:
                param.data = self._pin_tensor(param.data)

        for name, buffer in module.named_buffers(recurse=False):
            if buffer is not None:
                module._buffers[name] = self._pin_tensor(buffer)

        if isinstance(module, (FP8Linear, FP4Linear)):
            module._fp16_weight_cpu = self._pin_tensor(module._fp16_weight_cpu)
            module._fp16_bias_cpu = self._pin_tensor(module._fp16_bias_cpu)

        for child in module.children():
            self._pin_module_memory(child)

    def _copy_fp8_linear(self, dst_module, src_module):
        if dst_module.linear is not None and src_module.linear is not None:
            self._copy_module_state(dst_module.linear, src_module.linear)

        if dst_module.bias is not None and src_module.bias is not None:
            self._copy_tensor(dst_module.bias.data, src_module.bias.data)

        dst_module._fp16_weight_cpu = src_module._fp16_weight_cpu
        dst_module._fp16_bias_cpu = src_module._fp16_bias_cpu

        if src_module._fp8_weight is None or src_module._fp8_weight_scale is None:
            dst_module._fp8_weight = None
            dst_module._fp8_weight_scale = None
            dst_module._weight_cache_device = None
            if dst_module._fp16_weight_cpu is not None:
                dst_module.materialize_fp8_weight(self.onload_device)
        else:
            if dst_module._fp8_weight is None or dst_module._fp8_weight.shape != src_module._fp8_weight.shape:
                dst_module._fp8_weight = src_module._fp8_weight.to(device=self.onload_device, non_blocking=True)
            else:
                self._copy_tensor(dst_module._fp8_weight, src_module._fp8_weight)

            if dst_module._fp8_weight_scale is None or dst_module._fp8_weight_scale.shape != src_module._fp8_weight_scale.shape:
                dst_module._fp8_weight_scale = src_module._fp8_weight_scale.to(device=self.onload_device,
                                                                               non_blocking=True)
            else:
                self._copy_tensor(dst_module._fp8_weight_scale, src_module._fp8_weight_scale)
            dst_module._weight_cache_device = dst_module._cached_fp8_device()

        dst_module._last_weight_version = src_module._last_weight_version

    def _copy_fp4_linear(self, dst_module, src_module):
        if dst_module.linear is not None and src_module.linear is not None:
            self._copy_module_state(dst_module.linear, src_module.linear)

        if dst_module.bias is not None and src_module.bias is not None:
            self._copy_tensor(dst_module.bias.data, src_module.bias.data)

        dst_module._fp16_weight_cpu = src_module._fp16_weight_cpu
        dst_module._fp16_bias_cpu = src_module._fp16_bias_cpu

        if src_module._fp4_weight is None or src_module._fp4_weight_scale is None or src_module._w_global_scale is None:
            dst_module._fp4_weight = None
            dst_module._fp4_weight_scale = None
            dst_module._w_global_scale = None
            dst_module._weight_cache_device = None
            if dst_module._fp16_weight_cpu is not None:
                dst_module.materialize_fp4_weight(self.onload_device)
        else:
            if dst_module._fp4_weight is None or dst_module._fp4_weight.shape != src_module._fp4_weight.shape:
                dst_module._fp4_weight = src_module._fp4_weight.to(device=self.onload_device, non_blocking=True)
            else:
                self._copy_tensor(dst_module._fp4_weight, src_module._fp4_weight)

            if dst_module._fp4_weight_scale is None or dst_module._fp4_weight_scale.shape != src_module._fp4_weight_scale.shape:
                dst_module._fp4_weight_scale = src_module._fp4_weight_scale.to(device=self.onload_device, non_blocking=True)
            else:
                self._copy_tensor(dst_module._fp4_weight_scale, src_module._fp4_weight_scale)

            dst_module._w_global_scale = src_module._w_global_scale.to(device=self.onload_device, non_blocking=True)
            dst_module._weight_cache_device = dst_module._cached_fp4_device()

        dst_module._last_weight_version = src_module._last_weight_version

    def _copy_module_state(self, dst_module, src_module):
        if isinstance(dst_module, FP8Linear) and isinstance(src_module, FP8Linear):
            self._copy_fp8_linear(dst_module, src_module)
            return
        if isinstance(dst_module, FP4Linear) and isinstance(src_module, FP4Linear):
            self._copy_fp4_linear(dst_module, src_module)
            return

        dst_params = dict(dst_module.named_parameters(recurse=False))
        src_params = dict(src_module.named_parameters(recurse=False))
        for name, dst_param in dst_params.items():
            src_param = src_params.get(name)
            if src_param is not None:
                self._copy_tensor(dst_param.data, src_param.data)

        dst_buffers = dict(dst_module.named_buffers(recurse=False))
        src_buffers = dict(src_module.named_buffers(recurse=False))
        for name, dst_buffer in dst_buffers.items():
            src_buffer = src_buffers.get(name)
            if src_buffer is not None:
                self._copy_tensor(dst_buffer, src_buffer)

        dst_children = dict(dst_module.named_children())
        src_children = dict(src_module.named_children())
        for name, dst_child in dst_children.items():
            src_child = src_children.get(name)
            if src_child is not None:
                self._copy_module_state(dst_child, src_child)

    def _load_slot(self, slot_idx, block_idx, async_transfer=False):
        def copy_block():
            self._copy_module_state(self.cuda_blocks[slot_idx], self.blocks[block_idx])
            self.slot_block_indices[slot_idx] = block_idx

        if async_transfer:
            with torch.cuda.stream(self.prefetch_stream):
                copy_block()
            self.pending_slots.add(slot_idx)
        else:
            copy_block()
            self.pending_slots.discard(slot_idx)

    def _wait_slot(self, slot_idx):
        if slot_idx in self.pending_slots:
            torch.cuda.current_stream(device=self.onload_device).wait_stream(self.prefetch_stream)
            self.pending_slots.discard(slot_idx)

    def get_block(self, block_idx):
        if self.slot_block_indices[self.compute_slot] == block_idx:
            self._wait_slot(self.compute_slot)
        elif self.slot_block_indices[self.prefetch_slot] == block_idx:
            self._wait_slot(self.prefetch_slot)
            self.compute_slot, self.prefetch_slot = self.prefetch_slot, self.compute_slot
        else:
            self._load_slot(self.compute_slot, block_idx, async_transfer=False)

        next_idx = block_idx + 1
        if next_idx < len(self.blocks) and self.slot_block_indices[self.prefetch_slot] != next_idx:
            # We are about to overwrite self.prefetch_slot on the prefetch stream.
            # Must ensure the compute stream has finished using it from previous steps.
            self.prefetch_stream.wait_stream(torch.cuda.current_stream(device=self.onload_device))
            self._load_slot(self.prefetch_slot, next_idx, async_transfer=True)

        return self.cuda_blocks[self.compute_slot]

    def unload_all(self):
        torch.cuda.current_stream(device=self.onload_device).wait_stream(self.prefetch_stream)
        self.pending_slots.clear()
        self.slot_block_indices = [None, None]


class WanModel(ModelMixin, ConfigMixin, PeftAdapterMixin):
    r"""
    Wan diffusion backbone supporting both text-to-video and image-to-video.
    """

    ignore_for_config = [
        'patch_size', 'cross_attn_norm', 'qk_norm', 'text_dim', 'window_size'
    ]
    _no_split_modules = ['WanAttentionBlock']

    @register_to_config
    def __init__(self,
                 model_type='i2v',
                 patch_size=(1, 2, 2),
                 text_len=512,
                 in_dim=16,
                 dim=2048,
                 ffn_dim=8192,
                 freq_dim=256,
                 text_dim=4096,
                 out_dim=16,
                 num_heads=16,
                 num_layers=32,
                 window_size=(-1, -1),
                 qk_norm=True,
                 cross_attn_norm=True,
                 eps=1e-6,
                 # audio params
                 audio_window=5,
                 intermediate_dim=512,
                 output_dim=768,
                 context_tokens=32,
                 vae_scale=4,  # vae timedownsample scale

                 norm_input_visual=True,
                 norm_output_audio=True,
                 weight_init=True):
        super().__init__()

        assert model_type == 'i2v', 'MultiTalk model requires your model_type is i2v.'
        self.model_type = model_type

        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.gradient_checkpointing = False

        self.norm_output_audio = norm_output_audio
        self.audio_window = audio_window
        self.intermediate_dim = intermediate_dim
        self.vae_scale = vae_scale

        self.return_layers_cosine = False
        self.cos_sims = []
        self.skip_layer = []
        self.block_offload_manager = None
        self.block_offload_enabled = False

        # embeddings
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size)
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim), nn.GELU(approximate='tanh'),
            nn.Linear(dim, dim))

        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))

        # blocks
        cross_attn_type = 'i2v_cross_attn'
        self.blocks = nn.ModuleList([
            WanAttentionBlock(cross_attn_type, dim, ffn_dim, num_heads,
                              window_size, qk_norm, cross_attn_norm, eps,
                              output_dim=output_dim, norm_input_visual=norm_input_visual)
            for _ in range(num_layers)
        ])

        # head
        self.head = Head(dim, out_dim, patch_size, eps)

        assert (dim % num_heads) == 0 and (dim // num_heads) % 2 == 0
        d = dim // num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

        if model_type == 'i2v':
            self.img_emb = MLPProj(1280, dim)
        else:
            raise NotImplementedError('Not supported model type.')

        # init audio adapter
        self.audio_proj = AudioProjModel(
            seq_len=audio_window,
            seq_len_vf=audio_window + vae_scale - 1,
            intermediate_dim=intermediate_dim,
            output_dim=output_dim,
            context_tokens=context_tokens,
            norm_output_audio=norm_output_audio,
        )

        # initialize weights
        if weight_init:
            self.init_weights()

    def init_freqs(self):
        d = self.dim // self.num_heads
        self.freqs = torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6))
        ],
            dim=1)

    def enable_block_offload(self, onload_device=None, offload_device='cpu'):
        if onload_device is None:
            onload_device = self.patch_embedding.weight.device
        onload_device = torch.device(onload_device)
        if onload_device.type != 'cuda':
            raise ValueError("WanModel block offload requires a CUDA onload device.")

        self.block_offload_manager = WanBlockOffloadManager(
            self.blocks,
            onload_device=onload_device,
            offload_device=offload_device,
        )
        self.block_offload_enabled = True
        torch.cuda.empty_cache()
        return self

    def disable_block_offload(self):
        if self.block_offload_manager is not None:
            self.block_offload_manager.unload_all()
            for block in self.blocks:
                block.to(self.patch_embedding.weight.device)
            self.block_offload_manager = None
        self.block_offload_enabled = False
        return self

    def forward(
            self,
            x,
            t,
            context,
            seq_len=None,
            clip_fea=None,
            y=None,
            audio=None,
            ref_target_masks=None,
            e0=None,
            kv_cache={},
            start_idx=None,
            end_idx=None,
            cross_kv_cache={},
            update_cache=True,
            skip_audio=False,
            roi_mode="full",
            roi_bounds=None,
            full_grid_size=None,
            temporal_start=None,
            active_spatial_indices=None,
            first_frame_audio_mode="legacy-muted",
            audio_diagnostic_sink=None,
    ):
        assert clip_fea is not None and y is not None
        project_audio = resolve_audio_projection(
            audio_available=audio is not None,
            skip_audio=skip_audio,
        )

        _, T, H, W = x[0].shape
        N_t = T // self.patch_size[0]
        N_h = H // self.patch_size[1]
        N_w = W // self.patch_size[2]

        if y is not None:
            # Index these two lists instead of iterating them.  `x` and `y` are
            # built outside the compiled region and handed in as arguments, and
            # Dynamo cannot trace the iterators that come with them (measured
            # gpu1 2026-10-10, one graph break each: `zip.__next__` here,
            # `list_iterator.__next__` in the patch-embedding loop below and in
            # the text-embedding pad loop).
            merged = []
            for index in range(min(len(x), len(y))):
                merged.append(torch.cat([x[index], y[index]], dim=0))
            x = merged
        x[0] = x[0].to(context[0].dtype)

        # embeddings
        embedded = []
        for index in range(len(x)):
            embedded.append(self.patch_embedding(x[index].unsqueeze(0)))
        x = embedded
        # The token grid is shape metadata, not data: keep it as plain ints so
        # every consumer below stays off the ``.tolist()``/``.item()``
        # host-sync path (see ``grid_size_list``).
        grid_sizes = tuple(tuple(int(v) for v in u.shape[2:]) for u in x)
        x = [u.flatten(2).transpose(1, 2) for u in x]

        if roi_mode != "full" and len(grid_sizes) != 1:
            raise ValueError("ROI attention currently requires batch size 1")
        roi_plan = resolve_roi_attention_plan(
            roi_mode=roi_mode,
            input_grid_size=grid_sizes[0],
            roi_bounds=roi_bounds,
            full_grid_size=full_grid_size,
            temporal_start=temporal_start,
            active_spatial_indices=active_spatial_indices,
        )
        if roi_plan["temporal_start"] is None:
            if start_idx is None:
                raise ValueError(
                    "start_idx is required when temporal_start is omitted")
            roi_plan = dict(roi_plan)
            roi_plan["temporal_start"] = (
                start_idx // roi_plan["cache_frame_tokens"])

        indexed_dense_token_indices = None
        if roi_plan["gather_model_tokens"]:
            if len(x) != 1:
                raise ValueError("indexed token execution requires batch size 1")
            frame_tokens = roi_plan["full_grid_size"][0] * roi_plan["full_grid_size"][1]
            spatial_indices = torch.as_tensor(
                roi_plan["active_spatial_indices"],
                dtype=torch.long,
                device=x[0].device,
            )
            frame_offsets = torch.arange(
                roi_plan["input_grid_size"][0],
                dtype=torch.long,
                device=x[0].device,
            ).unsqueeze(1) * frame_tokens
            indexed_dense_token_indices = (
                frame_offsets + spatial_indices.unsqueeze(0)
            ).reshape(-1)
            x = [x[0].index_select(1, indexed_dense_token_indices)]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        x = torch.cat(x)

        first_frame_audio_unmute, first_frame_audio_context_offsets = (
            resolve_stage_audio_policy(
                first_frame_audio_mode,
                start_f=int(roi_plan["temporal_start"]),
                query_latents=int(N_t),
            )
        )

        # time embeddings
        if e0 is None:
            # with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float())
            e0 = self.time_projection(e).unflatten(1, (6, self.dim))
            # assert e.dtype == torch.float32 and e0.dtype == torch.float32
        else:
            # with amp.autocast(dtype=torch.float32):
            e = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, t).float())

        # text embedding
        context_lens = None
        padded_context = []
        for index in range(len(context)):
            item = context[index]
            padded_context.append(torch.cat(
                [item, item.new_zeros(self.text_len - item.size(0), item.size(1))]))
        context = self.text_embedding(torch.stack(padded_context))

        # clip embedding
        if clip_fea is not None:
            context_clip = self.img_emb(clip_fea)
            context = torch.concat([context_clip, context], dim=1).to(x.dtype)

        if not project_audio:
            audio_embedding = None
            human_num = None
        else:
            audio_cond = audio.to(device=x.device, dtype=x.dtype)
            first_frame_audio_emb_s = audio_cond[:, :1, ...]
            latter_frame_audio_emb = audio_cond[:, 1:, ...]
            latter_frame_audio_emb = rearrange(
                latter_frame_audio_emb,
                "b (n_t n) w s c -> b n_t n w s c",
                n=self.vae_scale,
            )
            middle_index = self.audio_window // 2
            latter_first_frame_audio_emb = latter_frame_audio_emb[
                :, :, :1, :middle_index + 1, ...
            ]
            latter_first_frame_audio_emb = rearrange(
                latter_first_frame_audio_emb,
                "b n_t n w s c -> b n_t (n w) s c",
            )
            latter_last_frame_audio_emb = latter_frame_audio_emb[
                :, :, -1:, middle_index:, ...
            ]
            latter_last_frame_audio_emb = rearrange(
                latter_last_frame_audio_emb,
                "b n_t n w s c -> b n_t (n w) s c",
            )
            latter_middle_frame_audio_emb = latter_frame_audio_emb[
                :, :, 1:-1, middle_index:middle_index + 1, ...
            ]
            latter_middle_frame_audio_emb = rearrange(
                latter_middle_frame_audio_emb,
                "b n_t n w s c -> b n_t (n w) s c",
            )
            latter_frame_audio_emb_s = torch.concat(
                [
                    latter_first_frame_audio_emb,
                    latter_middle_frame_audio_emb,
                    latter_last_frame_audio_emb,
                ],
                dim=2,
            )
            audio_embedding = self.audio_proj(
                first_frame_audio_emb_s, latter_frame_audio_emb_s)
            human_num = len(audio_embedding)
            audio_embedding = torch.concat(
                audio_embedding.split(1), dim=2).to(x.dtype)
            if (
                audio_diagnostic_sink is not None
                and int(roi_plan["temporal_start"]) == 0
            ):
                # Capture exactly the projected audio contexts consumed by the
                # first video query.  T=4 still reads context 0 directly (and
                # can receive later-token audio indirectly through non-causal
                # video self-attention); the Q=1 look-ahead arm reads 0..3.
                first_query_context_offsets = tuple(
                    first_frame_audio_context_offsets or (0,)
                )
                first_query_context_indices = torch.as_tensor(
                    first_query_context_offsets,
                    dtype=torch.long,
                    device=audio_embedding.device,
                ).clamp_(0, audio_embedding.shape[1] - 1)
                first_query_audio_embedding = audio_embedding.index_select(
                    1, first_query_context_indices
                )
                audio_diagnostic_sink.capture_tensor(
                    "first_query_audio_embedding",
                    first_query_audio_embedding,
                    metadata={
                        "projected_context_indices": [
                            int(value) for value in first_query_context_indices.tolist()
                        ],
                        "projected_context_count": int(
                            first_query_audio_embedding.shape[1]
                        ),
                        "projected_context_tokens": int(audio_embedding.shape[2]),
                        "projected_context_dim": int(audio_embedding.shape[3]),
                        "video_query_latents": int(N_t),
                    },
                )
                audio_diagnostic_sink.record(
                    "first_query_audio_path",
                    describe_first_query_audio_path(
                        first_frame_audio_mode,
                        projected_context_tokens=int(audio_embedding.shape[2]),
                        encoder_latents=int(audio_embedding.shape[1]),
                        video_query_latents=int(N_t),
                        video_self_attention_is_causal=False,
                    ),
                )

        # convert ref_target_masks to token_ref_target_masks
        token_ref_target_masks = None
        if ref_target_masks is not None:
            ref_target_masks = ref_target_masks.unsqueeze(0)  # .to(torch.float32)
            token_ref_target_masks = nn.functional.interpolate(ref_target_masks, size=(N_h, N_w), mode='nearest')
            token_ref_target_masks = token_ref_target_masks.squeeze(0)
            token_ref_target_masks = (token_ref_target_masks > 0)
            token_ref_target_masks = token_ref_target_masks.view(token_ref_target_masks.shape[0], -1)
            if roi_plan["roi_mode"] == "indexed":
                token_ref_target_masks = token_ref_target_masks.index_select(
                    1,
                    torch.as_tensor(
                        roi_plan["active_spatial_indices"],
                        dtype=torch.long,
                        device=token_ref_target_masks.device,
                    ),
                )
            token_ref_target_masks = token_ref_target_masks.to(x.dtype)

        # arguments
        kwargs = dict(
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=self.freqs,
            context=context,
            context_lens=context_lens,
            audio_embedding=audio_embedding,
            ref_target_masks=token_ref_target_masks,
            human_num=human_num,
            start_idx=start_idx,
            end_idx=end_idx,
            update_cache=update_cache,
            skip_audio=skip_audio,
            roi_plan=roi_plan,
            audio_first_frame_unmute=first_frame_audio_unmute,
            audio_context_offsets=first_frame_audio_context_offsets,
        )

        block_offload_manager = self.block_offload_manager if self.block_offload_enabled else None
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            for block_index, block in enumerate(self.blocks):
                if block_offload_manager is not None:
                    block = block_offload_manager.get_block(block_index)
                if kv_cache.get(block_index) is None: kv_cache[block_index] = {}
                if cross_kv_cache.get(block_index) is None: cross_kv_cache[block_index] = {}
                block_kwargs = kwargs
                if audio_diagnostic_sink is not None:
                    block_kwargs = dict(
                        kwargs,
                        audio_diagnostic_sink=audio_diagnostic_sink,
                        audio_diagnostic_block_index=block_index,
                    )
                x = checkpoint(
                    block, x, kv_cache=kv_cache[block_index], cross_kv_cache=cross_kv_cache[block_index],
                    use_reentrant=False, **block_kwargs
                )
        else:
            for block_index, block in enumerate(self.blocks):
                if block_offload_manager is not None:
                    block = block_offload_manager.get_block(block_index)
                if kv_cache.get(block_index) is None: kv_cache[block_index] = {}
                if cross_kv_cache.get(block_index) is None: cross_kv_cache[block_index] = {}
                block_kwargs = kwargs
                if audio_diagnostic_sink is not None:
                    block_kwargs = dict(
                        kwargs,
                        audio_diagnostic_sink=audio_diagnostic_sink,
                        audio_diagnostic_block_index=block_index,
                    )
                x = block(
                    x,
                    kv_cache=kv_cache[block_index],
                    cross_kv_cache=cross_kv_cache[block_index],
                    **block_kwargs,
                )

        # head
        x = self.head(x, e)

        if roi_plan["roi_mode"] == "indexed":
            if indexed_dense_token_indices is None:
                raise RuntimeError("indexed token gather plan was not retained")
            dense_tokens = math.prod(grid_size_list(grid_sizes)[0])
            x = scatter_indexed_head_output(
                x, indexed_dense_token_indices, dense_tokens)

        # unpatchify
        x = self.unpatchify(x, grid_sizes)

        return torch.stack(x)  # .float()

    def unpatchify(self, x, grid_sizes):
        r"""
        Reconstruct video tensors from patch embeddings.

        Args:
            x (List[Tensor]):
                List of patchified features, each with shape [L, C_out * prod(patch_size)]
            grid_sizes (Tensor):
                Original spatial-temporal grid dimensions before patching,
                    shape [B, 3] (3 dimensions correspond to F_patches, H_patches, W_patches)

        Returns:
            List[Tensor]:
                Reconstructed video tensors with shape [C_out, F, H / 8, W / 8]
        """

        c = self.out_dim
        out = []
        for u, v in zip(x, grid_size_list(grid_sizes)):
            u = u[:math.prod(v)].view(*v, *self.patch_size, c)
            u = torch.einsum('fhwpqrc->cfphqwr', u)
            u = u.reshape(c, *[i * j for i, j in zip(v, self.patch_size)])
            out.append(u)
        return out

    def init_weights(self):
        r"""
        Initialize model parameters using Xavier initialization.
        """

        # basic init
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # init embeddings
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=.02)

        # init output layer
        nn.init.zeros_(self.head.head.weight)
