"""CPU-side analysis and schema helpers for the standalone GPU context probe."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import p50, p95
from .quality import first_completion_boundary_flicker, full_frame_ssim


PROBE_SCHEMA_VERSION = 1
TIMING_FIELDS = (
    "cache_select_and_reset_ms",
    "stage0_input_prepare_ms",
    "wan_stage0_ms",
    "scheduler_stage0_ms",
    "vae_first_latent_ms",
    "jpeg_and_d2h_ms",
    "visual_first_frame_ready_ms",
    "vae_full_chunk_ms",
    "first_chunk_gpu_ready_ms",
    "first_chunk_host_ready_ms",
    "completion_input_prepare_ms",
    "wan_completion_ms",
    "scheduler_completion_ms",
    "vae_completion_ms",
    "bootstrap_21_frames_ready_ms",
)


def latent_seed_sequence(
    base_seed: int,
    *,
    start_latent: int,
    latent_count: int,
    stride: int = 104729,
) -> tuple[int, ...]:
    """Return shape-independent seeds for absolute latent indices."""

    for name, value, allow_zero in (
        ("base_seed", base_seed, True),
        ("start_latent", start_latent, True),
        ("latent_count", latent_count, False),
        ("stride", stride, False),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0 or (not allow_zero and value == 0):
            raise ValueError(
                f"{name} must be {'non-negative' if allow_zero else 'positive'}"
            )
    return tuple(
        base_seed + latent_index * stride
        for latent_index in range(start_latent, start_latent + latent_count)
    )


def _as_video(value: Any, *, name: str) -> np.ndarray:
    video = np.asarray(value)
    if video.ndim != 4 or video.shape[-1] not in (1, 3, 4):
        raise ValueError(f"{name} must have shape TxHxWxC")
    if video.shape[0] <= 0 or video.shape[1] <= 0 or video.shape[2] <= 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.issubdtype(video.dtype, np.number):
        raise TypeError(f"{name} must contain numeric pixels")
    result = video.astype(np.float64, copy=False)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite pixels")
    return result


def _mask_weights(mask: Any | None, height: int, width: int) -> np.ndarray | None:
    if mask is None:
        return None
    alpha = np.asarray(mask, dtype=np.float64)
    if alpha.ndim == 3 and alpha.shape[-1] == 1:
        alpha = alpha[..., 0]
    if alpha.shape != (height, width):
        raise ValueError("mask dimensions do not match video")
    if not np.all(np.isfinite(alpha)):
        raise ValueError("mask contains non-finite values")
    alpha = np.clip(alpha, 0.0, 1.0)
    if float(alpha.sum()) <= 0:
        raise ValueError("mask selects no pixels")
    return alpha[..., None]


def frame_difference(left: Any, right: Any, *, mask: Any | None = None) -> dict[str, Any]:
    """Compare two RGB frames using scale-normalized absolute differences."""

    left_frame = np.asarray(left)
    right_frame = np.asarray(right)
    if left_frame.shape != right_frame.shape or left_frame.ndim != 3:
        raise ValueError("frames must have identical HxWxC shapes")
    left_f = left_frame.astype(np.float64)
    right_f = right_frame.astype(np.float64)
    weights = _mask_weights(mask, left_f.shape[0], left_f.shape[1])
    delta = np.abs(left_f - right_f)
    magnitude = (np.abs(left_f) + np.abs(right_f)) * 0.5
    if weights is None:
        mae = float(delta.mean())
        scale = max(float(magnitude.mean()), 1e-8)
        changed_ratio = float(np.mean(delta > 1.0))
    else:
        denominator = float(weights.sum() * left_f.shape[-1])
        mae = float((delta * weights).sum() / denominator)
        scale = max(float((magnitude * weights).sum() / denominator), 1e-8)
        changed_ratio = float(((delta > 1.0) * weights).sum() / denominator)
    return {
        "exactly_identical": bool(np.array_equal(left_frame, right_frame)),
        "mae_0_255": mae,
        "normalized_mae": mae / scale,
        "max_abs_0_255": float(delta.max()),
        "changed_ratio_gt_1": changed_ratio,
    }


def audio_sensitivity_curve(
    video_a: Any,
    video_b: Any,
    *,
    mask: Any | None = None,
    normalized_mae_threshold: float = 1e-4,
    changed_ratio_threshold: float = 1e-3,
    continuous_frames: int = 3,
) -> dict[str, Any]:
    """Locate the first sensitive frame and first sustained sensitive segment."""

    left = _as_video(video_a, name="video_a")
    right = _as_video(video_b, name="video_b")
    if left.shape != right.shape:
        raise ValueError("paired videos must have identical shapes")
    if continuous_frames <= 0:
        raise ValueError("continuous_frames must be positive")
    per_frame = [
        frame_difference(left[index], right[index], mask=mask)
        for index in range(left.shape[0])
    ]
    sensitive = [
        item["normalized_mae"] >= normalized_mae_threshold
        and item["changed_ratio_gt_1"] >= changed_ratio_threshold
        for item in per_frame
    ]
    first = next((index for index, value in enumerate(sensitive) if value), None)
    continuous = None
    for index in range(0, len(sensitive) - continuous_frames + 1):
        if all(sensitive[index:index + continuous_frames]):
            continuous = index
            break
    return {
        "frame_count": len(per_frame),
        "thresholds": {
            "normalized_mae": normalized_mae_threshold,
            "changed_ratio_gt_1": changed_ratio_threshold,
            "continuous_frames": continuous_frames,
        },
        "first_audio_sensitive_frame_zero_based": first,
        "first_audio_sensitive_frame_one_based": None if first is None else first + 1,
        "continuous_audio_sensitive_onset_zero_based": continuous,
        "continuous_audio_sensitive_onset_one_based": (
            None if continuous is None else continuous + 1
        ),
        "per_frame": per_frame,
    }


def boundary_quality(video: Any, *, boundary_frame: int, mask: Any | None = None) -> dict[str, Any]:
    """Measure the transition into an initialization-completion stage."""

    frames = _as_video(video, name="video")
    if not 1 <= boundary_frame < frames.shape[0]:
        raise ValueError("boundary_frame must identify a transition inside the video")
    pair = frame_difference(
        frames[boundary_frame - 1], frames[boundary_frame], mask=mask
    )
    ssim = full_frame_ssim(
        frames[boundary_frame - 1], frames[boundary_frame], data_range=255.0
    ).to_dict(include_per_frame=False)
    flicker = first_completion_boundary_flicker(
        frames,
        boundary_frame=boundary_frame,
        mask=mask,
        data_range=255.0,
    ).to_dict(include_per_frame=False)
    return {
        "boundary_frame_zero_based": boundary_frame,
        "before_frame_zero_based": boundary_frame - 1,
        "transition": pair,
        "adjacent_frame_ssim": ssim,
        "boundary_excess_flicker": flicker,
    }


def summarize_timing_trials(trials: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Summarize a homogeneous list of measured trial timing dictionaries."""

    if not trials:
        raise ValueError("at least one measured trial is required")
    result: dict[str, Any] = {}
    for field in TIMING_FIELDS:
        values: list[float] = []
        unavailable_reason = None
        for trial in trials:
            value = trial.get(field)
            if value is None:
                unavailable_reason = "not applicable for this context mode"
                continue
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{field} must be numeric or null")
            numeric = float(value)
            if not math.isfinite(numeric) or numeric < 0:
                raise ValueError(f"{field} must be finite and non-negative")
            values.append(numeric)
        if values and len(values) != len(trials):
            raise ValueError(f"{field} availability differs across measured trials")
        if values:
            result[field] = {
                "status": "measured",
                "unit": "ms",
                "samples": values,
                "p50": float(p50(values)),
                "p95": float(p95(values)),
            }
        else:
            result[field] = {
                "status": "N/A",
                "unit": "ms",
                "reason": unavailable_reason or "not measured",
            }
    return result


__all__ = [
    "PROBE_SCHEMA_VERSION",
    "TIMING_FIELDS",
    "audio_sensitivity_curve",
    "boundary_quality",
    "frame_difference",
    "latent_seed_sequence",
    "summarize_timing_trials",
]
