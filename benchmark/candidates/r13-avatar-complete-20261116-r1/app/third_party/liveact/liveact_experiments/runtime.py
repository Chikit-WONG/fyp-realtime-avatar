"""Runtime helpers shared by full-frame and ROI LiveAct inference."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .chunk_plan import ChunkPlan, ChunkStage
from .indexed_tokens import frame_major_indexed_token_indices


def keep_stream_pcm_bytes(file_size: int, keep_seconds: float, sample_rate: int) -> int:
    """Return the on-disk PCM length to keep when dropping an ungenerated idle tail."""

    if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size < 0:
        raise ValueError("file_size must be a non-negative integer")
    if not math.isfinite(keep_seconds) or keep_seconds < 0:
        raise ValueError("keep_seconds must be finite and non-negative")
    if not isinstance(sample_rate, int) or isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    aligned_size = file_size - (file_size % 2)
    keep_bytes = int(keep_seconds * sample_rate) * 2
    return min(max(0, keep_bytes), aligned_size)


def rewind_stream_features(pcm, read_offset: int, file_bytes: int):
    """Trim in-memory stream features if the on-disk PCM was truncated.

    Returns ``(pcm, read_offset, embeddings_invalid)``.
    """

    keep = max(0, int(file_bytes) - (int(file_bytes) % 2))
    samples = keep // 2
    reset = False
    if pcm.size > samples:
        pcm = pcm[:samples]
        reset = True
    if read_offset > keep:
        read_offset = keep
        reset = True
    return pcm, read_offset, reset


def audio_window_start(plan: ChunkPlan, stage_index: int) -> int:
    """Return the 20-fps audio-frame start for a 53-frame conditioning window.

    Initialization stages and the first steady stage all use the initial audio
    window. Each later steady stage advances by 8 latents × temporal stride 4.
    """

    # Window slot 0 must line up with the latent that occupies cache slot 0,
    # so the window start is the offset between a stage's absolute generated
    # position and the cache slot it writes.  For the legacy 8-latent steady
    # plan this reduces to 32 frames per steady stage; for partial-tail
    # plans (K=4/K=2) it stays put until the tail is full and compressed.
    stage = plan.stage(stage_index)
    return (
        stage.generated_latents.start - stage.cache_write_latents.start
    ) * plan.temporal_stride


def stage_count_for_audio(plan: ChunkPlan, duration_seconds: float, fps: float = 20.0) -> int:
    if not math.isfinite(duration_seconds) or duration_seconds <= 0:
        raise ValueError("audio duration must be positive")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    required_frames = max(1, math.ceil(duration_seconds * fps))
    stage_index = 0
    while plan.stage(stage_index).output_frames.end < required_frames:
        stage_index += 1
    return stage_index + 1


def first_audio_sensitive_segment_stage(plan: ChunkPlan) -> int:
    """Return the first stage that can be labelled a continuous audio segment.

    The micro plan intentionally emits one JPEG frame from its first latent.
    Cross-audio comparison showed that isolated frame is not a defensible audio
    response claim, so the first eligible segment is the 20-frame completion.
    Native plans produce a continuous 21-frame bootstrap in their first stage.
    """

    return 1 if plan.stage(0).frame_count == 1 else 0


def first_usable_continuous_segment_stage(plan: ChunkPlan) -> int:
    """Return the stage that completes the native 21-frame bootstrap span.

    A six-way one-latent plan exposes an audio-conditioned four-frame subchunk
    at stage 1, but that is not the same milestone as a complete continuous
    bootstrap segment.  Keeping these stages separate prevents a fast
    subchunk timestamp from being presented as full A/V readiness.
    """

    if plan.stage(0).frame_count != 1:
        return 0
    return len(plan.initialization_latents) - 1


def y_latent_slice(stage: ChunkStage) -> slice:
    return slice(stage.cache_write_latents.start, stage.cache_write_latents.end)


def stage_noise_block(
    stage: ChunkStage,
    seed: int,
    *,
    initial_cache_latents: int = 6,
) -> tuple[int, int, int, int]:
    """Describe a plan-invariant RNG block and the stage's local slice.

    All initialization schedules draw the original native ``T=6`` noise field
    once and slice it.  Steady ``T=8`` stages retain their historical seed and
    allocation shape.  The result is ``(rng_seed, block_T, slice_start,
    slice_end)``.
    """

    start = stage.generated_latents.start
    end = stage.generated_latents.end
    if start < initial_cache_latents:
        if end > initial_cache_latents:
            raise ValueError("an initialization stage crosses the initial noise block")
        block_start = 0
        block_latents = initial_cache_latents
    else:
        block_start = start
        block_latents = stage.latent_count
    return (
        int(seed) + block_start * 104729,
        block_latents,
        start - block_start,
        end - block_start,
    )


@dataclass
class DecodeHistory:
    """Tracks only GPU-resident recent latents; it never serializes raw latents."""

    initialization: list[Any] = field(default_factory=list)
    previous_steady: Any | None = None

    def decode_input(self, stage: ChunkStage, latent: Any, concatenate) -> tuple[Any, int]:
        if stage.role == "initial":
            self.initialization.append(latent)
            return latent, 0
        if stage.role == "initial_completion":
            previous = concatenate(self.initialization, dim=1)
            self.initialization.append(latent)
            context = previous[:, -stage.decode_context_latents :]
            combined = concatenate([context, latent], dim=1)
            return combined, stage.drop_decoded_frames
        if self.previous_steady is None:
            previous = concatenate(self.initialization, dim=1)
        else:
            previous = self.previous_steady
        context = previous[:, -stage.decode_context_latents :]
        combined = concatenate([context, latent], dim=1)
        # Keep a rolling window rather than only the last chunk: a K=2 steady
        # stage alone cannot supply the three-latent temporal decode context.
        self.previous_steady = combined[:, -stage.decode_context_latents :]
        self.initialization.clear()
        return combined, stage.drop_decoded_frames


def roi_token_bounds(roi: Any, *, patch_stride: int = 16) -> tuple[int, int, int, int]:
    """Convert a pixel-space RoiSelection into half-open token bounds."""

    if patch_stride <= 0:
        raise ValueError("patch_stride must be positive")
    y0 = int(roi.y0) // patch_stride
    x0 = int(roi.x0) // patch_stride
    y1 = y0 + int(roi.token_height)
    x1 = x0 + int(roi.token_width)
    return y0, x0, y1, x1


def roi_latent_bounds(roi: Any, *, patch_stride: int = 16, vae_stride: int = 8):
    if patch_stride % vae_stride:
        raise ValueError("patch stride must be divisible by VAE stride")
    scale = patch_stride // vae_stride
    y0, x0, y1, x1 = roi_token_bounds(roi, patch_stride=patch_stride)
    return y0 * scale, x0 * scale, y1 * scale, x1 * scale


def resolve_stage_roi_mode(
    default_roi_mode: str,
    stage_scope_policy: str,
    stage_index: int,
    *,
    roi_full_frame: bool = False,
) -> str:
    """Resolve a stage's spatial execution mode with a fail-closed fallback.

    ``full_stage0_then_person_roi`` deliberately keeps the first visual query
    full-frame.  A full-frame mask/ROI is never sent through the compact path:
    doing so would create a second numerical implementation with no token
    savings and would make the safety fallback harder to audit.
    """

    if default_roi_mode not in {"full", "kv", "all", "indexed"}:
        raise ValueError(
            "default_roi_mode must be 'full', 'kv', 'all', or 'indexed'"
        )
    if stage_scope_policy not in {
        "uniform",
        "full_stage0_then_person_roi",
    }:
        raise ValueError(f"unknown stage scope policy: {stage_scope_policy!r}")
    if isinstance(stage_index, bool) or not isinstance(stage_index, int):
        raise TypeError("stage_index must be an integer")
    if stage_index < 0:
        raise ValueError("stage_index must be non-negative")
    if not isinstance(roi_full_frame, bool):
        raise TypeError("roi_full_frame must be bool")
    if roi_full_frame:
        return "full"
    if stage_scope_policy == "full_stage0_then_person_roi" and stage_index == 0:
        return "full"
    return default_roi_mode


def rectangular_roi_token_indices(
    *,
    full_grid_size: tuple[int, int],
    roi_bounds: tuple[int, int, int, int],
    latent_frames: int = 1,
) -> tuple[int, ...]:
    """Return frame-major full-grid token indices for a rectangular ROI."""

    if isinstance(latent_frames, bool) or not isinstance(latent_frames, int):
        raise TypeError("latent_frames must be an integer")
    if latent_frames <= 0:
        raise ValueError("latent_frames must be positive")
    full_h, full_w = (int(value) for value in full_grid_size)
    y0, x0, y1, x1 = (int(value) for value in roi_bounds)
    if full_h <= 0 or full_w <= 0:
        raise ValueError("full_grid_size must be positive")
    if not (0 <= y0 < y1 <= full_h and 0 <= x0 < x1 <= full_w):
        raise ValueError("roi_bounds must be a non-empty rectangle inside the grid")
    return tuple(
        (frame * full_h + y) * full_w + x
        for frame in range(latent_frames)
        for y in range(y0, y1)
        for x in range(x0, x1)
    )


def compact_full_frame_kv_prefix(
    source_step_cache: dict[Any, dict[str, Any]],
    destination_step_cache: dict[Any, dict[str, Any]],
    *,
    full_grid_size: tuple[int, int],
    roi_bounds: tuple[int, int, int, int],
    valid_latents: int = 1,
) -> dict[str, int]:
    """Migrate a full-frame raw K/V prefix into a uniform compact ROI cache.

    K/V cache tensors are stored *before* positional RoPE is applied.  The
    exact same frame-major spatial gather is therefore valid for K, V, and the
    per-token FP8 scales.  Background tokens are intentionally not copied.
    Later calls reapply RoPE using the ROI's absolute spatial coordinates.

    The function rejects mixed or approximate scale semantics.  BF16 caches
    must have no scales on either side; FP8 caches must provide both source and
    destination scales with matching dtypes and token axes.
    """

    if set(source_step_cache) != set(destination_step_cache):
        raise ValueError("source and destination KV cache layers do not match")
    if isinstance(valid_latents, bool) or not isinstance(valid_latents, int):
        raise TypeError("valid_latents must be an integer")
    if valid_latents <= 0:
        raise ValueError("valid_latents must be positive")

    full_h, full_w = (int(value) for value in full_grid_size)
    full_tokens_per_latent = full_h * full_w
    token_indices = rectangular_roi_token_indices(
        full_grid_size=(full_h, full_w),
        roi_bounds=roi_bounds,
        latent_frames=valid_latents,
    )
    compact_valid_tokens = len(token_indices)
    full_valid_tokens = valid_latents * full_tokens_per_latent
    index_list = list(token_indices)

    for layer_id in source_step_cache:
        source = source_step_cache[layer_id]
        destination = destination_step_cache[layer_id]
        if int(source.get("valid_tokens", 0)) != full_valid_tokens:
            raise ValueError(
                f"source KV layer {layer_id} does not contain exactly "
                f"{valid_latents} full-frame latent(s)"
            )
        if int(source.get("write_start", -1)) != 0 or int(
            source.get("write_end", -1)
        ) != full_valid_tokens:
            raise ValueError(
                f"source KV layer {layer_id} stage-0 write metadata is invalid"
            )

        for name in ("k", "v"):
            source_tensor = source.get(name)
            destination_tensor = destination.get(name)
            if source_tensor is None or destination_tensor is None:
                raise ValueError(f"KV layer {layer_id} is missing {name}")
            if source_tensor.shape[1] < full_valid_tokens:
                raise ValueError(f"source KV layer {layer_id} {name} is too short")
            if destination_tensor.shape[1] < compact_valid_tokens:
                raise ValueError(
                    f"destination KV layer {layer_id} {name} is too short"
                )
            if source_tensor.dtype != destination_tensor.dtype:
                raise ValueError(
                    f"KV layer {layer_id} {name} dtype changes during migration"
                )
            gathered = source_tensor[:, index_list]
            if gathered.shape != destination_tensor[:, :compact_valid_tokens].shape:
                raise ValueError(
                    f"KV layer {layer_id} {name} gathered shape is incompatible"
                )
            destination_tensor[:, :compact_valid_tokens] = gathered

        for name in ("k_scale", "v_scale"):
            source_scale = source.get(name)
            destination_scale = destination.get(name)
            if (source_scale is None) != (destination_scale is None):
                raise ValueError(
                    f"KV layer {layer_id} {name} FP8 semantics do not match"
                )
            if source_scale is None:
                continue
            if source_scale.shape[1] < full_valid_tokens:
                raise ValueError(
                    f"source KV layer {layer_id} {name} is too short"
                )
            if destination_scale.shape[1] < compact_valid_tokens:
                raise ValueError(
                    f"destination KV layer {layer_id} {name} is too short"
                )
            if source_scale.dtype != destination_scale.dtype:
                raise ValueError(
                    f"KV layer {layer_id} {name} dtype changes during migration"
                )
            gathered_scale = source_scale[:, index_list]
            if (
                gathered_scale.shape
                != destination_scale[:, :compact_valid_tokens].shape
            ):
                raise ValueError(
                    f"KV layer {layer_id} {name} gathered shape is incompatible"
                )
            destination_scale[:, :compact_valid_tokens] = gathered_scale

        destination["valid_tokens"] = compact_valid_tokens
        destination["write_start"] = 0
        destination["write_end"] = compact_valid_tokens
        if "active_range_fp8" in source:
            destination["active_range_fp8"] = bool(source["active_range_fp8"])

    return {
        "layer_count": len(source_step_cache),
        "valid_latents": valid_latents,
        "full_tokens_per_latent": full_tokens_per_latent,
        "compact_tokens_per_latent": compact_valid_tokens // valid_latents,
        "full_valid_tokens": full_valid_tokens,
        "compact_valid_tokens": compact_valid_tokens,
        "removed_tokens": full_valid_tokens - compact_valid_tokens,
    }


def compact_full_frame_kv_prefix_indexed(
    source_step_cache: dict[Any, dict[str, Any]],
    destination_step_cache: dict[Any, dict[str, Any]],
    *,
    full_grid_size: tuple[int, int],
    spatial_indices: tuple[int, ...],
    valid_latents: int = 1,
) -> dict[str, int | str]:
    """Migrate a dense raw K/V prefix into a non-rectangular token cache.

    The cache is pre-RoPE, so the exact frame-major gather is applied to K, V,
    and each FP8 scale.  No background K/V is retained.  The same uniform
    spatial index set must subsequently be used for every query frame and for
    absolute indexed RoPE.
    """

    if set(source_step_cache) != set(destination_step_cache):
        raise ValueError("source and destination KV cache layers do not match")
    full_h, full_w = (int(value) for value in full_grid_size)
    if full_h <= 0 or full_w <= 0:
        raise ValueError("full_grid_size must be positive")
    full_tokens_per_latent = full_h * full_w
    token_indices = frame_major_indexed_token_indices(
        spatial_indices,
        full_grid_size=(full_h, full_w),
        latent_frames=valid_latents,
    )
    compact_valid_tokens = len(token_indices)
    compact_tokens_per_latent = len(spatial_indices)
    full_valid_tokens = valid_latents * full_tokens_per_latent
    index_list = list(token_indices)

    for layer_id in source_step_cache:
        source = source_step_cache[layer_id]
        destination = destination_step_cache[layer_id]
        if int(source.get("valid_tokens", 0)) != full_valid_tokens:
            raise ValueError(
                f"source KV layer {layer_id} does not contain exactly "
                f"{valid_latents} full-frame latent(s)"
            )
        if int(source.get("write_start", -1)) != 0 or int(
            source.get("write_end", -1)
        ) != full_valid_tokens:
            raise ValueError(
                f"source KV layer {layer_id} stage-0 write metadata is invalid"
            )

        for name in ("k", "v"):
            source_tensor = source.get(name)
            destination_tensor = destination.get(name)
            if source_tensor is None or destination_tensor is None:
                raise ValueError(f"KV layer {layer_id} is missing {name}")
            if source_tensor.shape[1] < full_valid_tokens:
                raise ValueError(f"source KV layer {layer_id} {name} is too short")
            if destination_tensor.shape[1] < compact_valid_tokens:
                raise ValueError(
                    f"destination KV layer {layer_id} {name} is too short"
                )
            if source_tensor.dtype != destination_tensor.dtype:
                raise ValueError(
                    f"KV layer {layer_id} {name} dtype changes during migration"
                )
            gathered = source_tensor[:, index_list]
            if gathered.shape != destination_tensor[:, :compact_valid_tokens].shape:
                raise ValueError(
                    f"KV layer {layer_id} {name} gathered shape is incompatible"
                )
            destination_tensor[:, :compact_valid_tokens] = gathered

        for name in ("k_scale", "v_scale"):
            source_scale = source.get(name)
            destination_scale = destination.get(name)
            if (source_scale is None) != (destination_scale is None):
                raise ValueError(
                    f"KV layer {layer_id} {name} FP8 semantics do not match"
                )
            if source_scale is None:
                continue
            if source_scale.shape[1] < full_valid_tokens:
                raise ValueError(
                    f"source KV layer {layer_id} {name} is too short"
                )
            if destination_scale.shape[1] < compact_valid_tokens:
                raise ValueError(
                    f"destination KV layer {layer_id} {name} is too short"
                )
            if source_scale.dtype != destination_scale.dtype:
                raise ValueError(
                    f"KV layer {layer_id} {name} dtype changes during migration"
                )
            gathered_scale = source_scale[:, index_list]
            if (
                gathered_scale.shape
                != destination_scale[:, :compact_valid_tokens].shape
            ):
                raise ValueError(
                    f"KV layer {layer_id} {name} gathered shape is incompatible"
                )
            destination_scale[:, :compact_valid_tokens] = gathered_scale

        destination["valid_tokens"] = compact_valid_tokens
        destination["write_start"] = 0
        destination["write_end"] = compact_valid_tokens
        if "active_range_fp8" in source:
            destination["active_range_fp8"] = bool(source["active_range_fp8"])

    return {
        "layout": "fixed_non_rectangular_spatial_indices",
        "layer_count": len(source_step_cache),
        "valid_latents": valid_latents,
        "full_tokens_per_latent": full_tokens_per_latent,
        "compact_tokens_per_latent": compact_tokens_per_latent,
        "full_valid_tokens": full_valid_tokens,
        "compact_valid_tokens": compact_valid_tokens,
        "removed_tokens": full_valid_tokens - compact_valid_tokens,
        "background_kv_tokens_retained": 0,
    }


def background_anchor(reference_latent, fixed_noise, timestep: float):
    """Deterministic straight-path anchor from noise (1000) to reference (0)."""

    coefficient = float(timestep) / 1000.0
    if not 0.0 <= coefficient <= 1.0:
        raise ValueError("background anchor timestep must be in [0, 1000]")
    return reference_latent * (1.0 - coefficient) + fixed_noise * coefficient


def lock_latent_background(latent, alpha, anchor):
    """Freeze the region outside a soft person alpha at the current timestep."""

    return latent * alpha + anchor * (1.0 - alpha)


def composite_rgb(generated, reference, alpha):
    """Final feathered RGB composition for tensors in the same numeric range."""

    return generated * alpha + reference * (1.0 - alpha)


def crop_latent_roi(latent, bounds: tuple[int, int, int, int]):
    """Crop a channel-first ``[C, T, H, W]`` latent to half-open ROI bounds."""

    if getattr(latent, "ndim", None) != 4:
        raise ValueError("latent ROI operations require a [C, T, H, W] tensor")
    y0, x0, y1, x1 = bounds
    if not (0 <= y0 < y1 <= latent.shape[2] and 0 <= x0 < x1 <= latent.shape[3]):
        raise ValueError("latent ROI bounds are outside the tensor")
    return latent[:, :, y0:y1, x0:x1]


def scatter_latent_roi(reference, roi_latent, bounds: tuple[int, int, int, int]):
    """Copy a cropped ``[C, T, H, W]`` latent into a full reference latent."""

    cropped_reference = crop_latent_roi(reference, bounds)
    if getattr(roi_latent, "shape", None) != cropped_reference.shape:
        raise ValueError("ROI latent shape does not match the destination bounds")
    result = reference.clone() if hasattr(reference, "clone") else reference.copy()
    y0, x0, y1, x1 = bounds
    result[:, :, y0:y1, x0:x1] = roi_latent
    return result


def advance_denoise_step(
    latent,
    noise_pred,
    dt,
    *,
    alpha=None,
    reference_latent=None,
    fixed_noise=None,
    next_timestep: float | None = None,
):
    """Apply one Euler update and, when requested, lock its background next."""

    updated = latent + (-noise_pred) * dt
    lock_values = (alpha, reference_latent, fixed_noise, next_timestep)
    if all(value is None for value in lock_values):
        return updated
    if any(value is None for value in lock_values):
        raise ValueError("background locking requires alpha, reference, noise and next timestep")
    anchor = background_anchor(reference_latent, fixed_noise, float(next_timestep))
    return lock_latent_background(updated, alpha, anchor)


def snapshot_kv_prefix(step_cache: dict[Any, dict[str, Any]]):
    """Clone only the valid per-layer KV prefix needed by a prepared stage."""

    snapshot = {}
    for layer_id, layer in step_cache.items():
        valid_tokens = int(layer.get("valid_tokens", 0))
        if valid_tokens <= 0:
            raise ValueError("cannot snapshot a KV layer without a valid prefix")
        layer_snapshot = {"valid_tokens": valid_tokens}
        for name in ("k", "v"):
            value = layer.get(name)
            if value is None or value.shape[1] < valid_tokens:
                raise ValueError(f"KV layer {name} does not contain its valid prefix")
            prefix = value[:, :valid_tokens]
            layer_snapshot[name] = prefix.clone() if hasattr(prefix, "clone") else prefix.copy()
        for name in ("k_scale", "v_scale"):
            value = layer.get(name)
            if value is None:
                layer_snapshot[name] = None
            else:
                prefix = value[:, :valid_tokens]
                layer_snapshot[name] = prefix.clone() if hasattr(prefix, "clone") else prefix.copy()
        for name in ("write_start", "write_end", "active_range_fp8"):
            if name in layer:
                layer_snapshot[name] = layer[name]
        snapshot[layer_id] = layer_snapshot
    return snapshot


def restore_kv_prefix(step_cache: dict[Any, dict[str, Any]], snapshot):
    """Restore a prepared KV prefix into an already selected/reset cache."""

    if set(step_cache) != set(snapshot):
        raise ValueError("KV snapshot layers do not match the destination cache")
    for layer_id, saved in snapshot.items():
        layer = step_cache[layer_id]
        valid_tokens = int(saved["valid_tokens"])
        for name in ("k", "v"):
            target = layer.get(name)
            source = saved[name]
            if target is None or target.shape[1] < valid_tokens or target[:, :valid_tokens].shape != source.shape:
                raise ValueError(f"KV snapshot {name} shape does not match the destination")
            target[:, :valid_tokens] = source
        for name in ("k_scale", "v_scale"):
            source = saved.get(name)
            target = layer.get(name)
            if source is None:
                continue
            if target is None or target.shape[1] < valid_tokens or target[:, :valid_tokens].shape != source.shape:
                raise ValueError(f"KV snapshot {name} shape does not match the destination")
            target[:, :valid_tokens] = source
        layer["valid_tokens"] = valid_tokens
        for name in ("write_start", "write_end", "active_range_fp8"):
            if name in saved:
                layer[name] = saved[name]


__all__ = [
    "DecodeHistory",
    "advance_denoise_step",
    "audio_window_start",
    "background_anchor",
    "compact_full_frame_kv_prefix",
    "compact_full_frame_kv_prefix_indexed",
    "composite_rgb",
    "crop_latent_roi",
    "lock_latent_background",
    "roi_latent_bounds",
    "roi_token_bounds",
    "rectangular_roi_token_indices",
    "resolve_stage_roi_mode",
    "restore_kv_prefix",
    "scatter_latent_roi",
    "snapshot_kv_prefix",
    "stage_count_for_audio",
    "y_latent_slice",
]
