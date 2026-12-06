"""Frame-wise quality metrics for the LiveAct latency ablations.

The core metrics only require NumPy.  LPIPS is imported lazily and is reported as
``N/A`` when its optional dependencies/model are unavailable; importing this
module never imports Torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from numbers import Real
from typing import Any, Iterable, Optional, Sequence, Tuple

import numpy as np

from .metrics import p95
from .model_storage import require_lpips_alexnet_asset


MEASURED = "ok"
NOT_AVAILABLE = "N/A"


@dataclass(frozen=True)
class QualityMetric:
    name: str
    status: str
    unit: str
    mean: Optional[float] = None
    p95: Optional[float] = None
    per_frame: Tuple[float, ...] = ()
    reason: Optional[str] = None
    details: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def measured(
        cls,
        name: str,
        values: Iterable[Real],
        *,
        unit: str,
        details: Optional[dict[str, Any]] = None,
    ) -> "QualityMetric":
        samples = tuple(float(value) for value in values)
        if not samples or any(not math.isfinite(value) for value in samples):
            raise ValueError("quality metrics require finite samples")
        return cls(
            name=name,
            status=MEASURED,
            unit=unit,
            mean=float(np.mean(samples)),
            p95=float(p95(samples)),
            per_frame=samples,
            details=dict(details or {}),
        )

    @classmethod
    def unavailable(cls, name: str, *, unit: str, reason: str) -> "QualityMetric":
        return cls(name=name, status=NOT_AVAILABLE, unit=unit, reason=reason)

    @property
    def is_available(self) -> bool:
        return self.status == MEASURED

    def to_dict(self, *, include_per_frame: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "unit": self.unit,
            "mean": self.mean,
            "p95": self.p95,
            "reason": self.reason,
            "details": self.details,
        }
        if include_per_frame:
            payload["per_frame"] = list(self.per_frame)
        return payload


@dataclass(frozen=True)
class QualityEvaluation:
    full_frame_ssim: QualityMetric
    lpips: QualityMetric
    outside_roi_drift: QualityMetric
    edge_ring_difference: QualityMetric
    first_completion_boundary_flicker: QualityMetric
    # Kept optional so the established R-I schema remains byte-for-byte
    # compatible.  Six-micro variants opt in and report every bootstrap join
    # under a name that does not imply only the first completion is measured.
    bootstrap_boundary_flicker: Optional[QualityMetric] = None
    static_background_drift: Optional[QualityMetric] = None

    def to_dict(self, *, include_per_frame: bool = True) -> dict[str, Any]:
        metrics = {
            "full_frame_ssim": self.full_frame_ssim.to_dict(
                include_per_frame=include_per_frame
            ),
            "lpips": self.lpips.to_dict(include_per_frame=include_per_frame),
            "outside_roi_drift": self.outside_roi_drift.to_dict(
                include_per_frame=include_per_frame
            ),
            "edge_ring_difference": self.edge_ring_difference.to_dict(
                include_per_frame=include_per_frame
            ),
            "first_completion_boundary_flicker": (
                self.first_completion_boundary_flicker.to_dict(
                    include_per_frame=include_per_frame
                )
            ),
        }
        if self.bootstrap_boundary_flicker is not None:
            metrics["bootstrap_boundary_flicker"] = (
                self.bootstrap_boundary_flicker.to_dict(
                    include_per_frame=include_per_frame
                )
            )
        if self.static_background_drift is not None:
            metrics["static_background_drift"] = (
                self.static_background_drift.to_dict(
                    include_per_frame=include_per_frame
                )
            )
        return {
            "schema_version": 1,
            "metrics": metrics,
        }


def _as_video(value: Any, *, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if array.ndim == 2:  # H, W -> 1, H, W, 1
        array = array[None, ..., None]
    elif array.ndim == 3:
        if array.shape[-1] in (1, 3, 4):  # H, W, C -> 1, H, W, C
            array = array[None, ...]
        else:  # T, H, W -> T, H, W, 1
            array = array[..., None]
    elif array.ndim != 4:
        raise ValueError(f"{name} must have shape HxW[xC] or TxHxW[xC]")
    if array.shape[-1] not in (1, 3, 4):
        raise ValueError(f"{name} must have 1, 3, or 4 channels")
    if not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} must contain numeric pixels")
    result = array.astype(np.float64, copy=False)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite pixels")
    return result


def _video_pair(reference: Any, candidate: Any) -> tuple[np.ndarray, np.ndarray]:
    reference_video = _as_video(reference, name="reference")
    candidate_video = _as_video(candidate, name="candidate")
    if reference_video.shape != candidate_video.shape:
        raise ValueError(
            f"reference and candidate shapes differ: "
            f"{reference_video.shape} != {candidate_video.shape}"
        )
    return reference_video, candidate_video


def _resolve_data_range(
    reference: np.ndarray,
    candidate: np.ndarray,
    data_range: Optional[float],
) -> float:
    if data_range is not None:
        if isinstance(data_range, bool) or not isinstance(data_range, Real):
            raise TypeError("data_range must be a real number")
        result = float(data_range)
        if not math.isfinite(result) or result <= 0:
            raise ValueError("data_range must be positive and finite")
        return result
    minimum = min(float(reference.min()), float(candidate.min()))
    maximum = max(float(reference.max()), float(candidate.max()))
    if 0.0 <= minimum and maximum <= 1.0:
        return 1.0
    if -1.0 <= minimum and maximum <= 1.0:
        return 2.0
    # Image/video arrays arrive as float64 after coercion, so recognize the
    # usual integer image range by values rather than dtype.
    if 0.0 <= minimum and maximum <= 255.0:
        return 255.0
    inferred = maximum - minimum
    if inferred <= 0:
        return 1.0
    return inferred


def _box_mean(frame: np.ndarray, window_size: int) -> np.ndarray:
    radius = window_size // 2
    padded = np.pad(frame, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    integral = np.pad(padded, ((1, 0), (1, 0), (0, 0)), mode="constant")
    integral = integral.cumsum(axis=0).cumsum(axis=1)
    summed = (
        integral[window_size:, window_size:]
        - integral[:-window_size, window_size:]
        - integral[window_size:, :-window_size]
        + integral[:-window_size, :-window_size]
    )
    return summed / float(window_size * window_size)


def _frame_ssim(
    reference: np.ndarray,
    candidate: np.ndarray,
    *,
    data_range: float,
    window_size: int,
) -> float:
    height, width = reference.shape[:2]
    usable_window = min(window_size, height, width)
    if usable_window % 2 == 0:
        usable_window -= 1
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    if usable_window < 3:
        x = reference.reshape(-1, reference.shape[-1])
        y = candidate.reshape(-1, candidate.shape[-1])
        mu_x = x.mean(axis=0)
        mu_y = y.mean(axis=0)
        var_x = np.mean((x - mu_x) ** 2, axis=0)
        var_y = np.mean((y - mu_y) ** 2, axis=0)
        covariance = np.mean((x - mu_x) * (y - mu_y), axis=0)
    else:
        mu_x = _box_mean(reference, usable_window)
        mu_y = _box_mean(candidate, usable_window)
        var_x = np.maximum(_box_mean(reference * reference, usable_window) - mu_x**2, 0.0)
        var_y = np.maximum(_box_mean(candidate * candidate, usable_window) - mu_y**2, 0.0)
        covariance = _box_mean(reference * candidate, usable_window) - mu_x * mu_y

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * covariance + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    score = np.divide(numerator, denominator, out=np.ones_like(numerator), where=denominator != 0)
    return float(np.clip(np.mean(score), -1.0, 1.0))


def full_frame_ssim(
    reference: Any,
    candidate: Any,
    *,
    data_range: Optional[float] = None,
    window_size: int = 11,
) -> QualityMetric:
    """Compute local-window SSIM over every complete frame and channel."""

    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
        raise ValueError("window_size must be a positive integer")
    if window_size % 2 == 0:
        raise ValueError("window_size must be odd")
    reference_video, candidate_video = _video_pair(reference, candidate)
    value_range = _resolve_data_range(reference_video, candidate_video, data_range)
    scores = (
        _frame_ssim(
            reference_video[index],
            candidate_video[index],
            data_range=value_range,
            window_size=window_size,
        )
        for index in range(reference_video.shape[0])
    )
    return QualityMetric.measured("full_frame_ssim", scores, unit="score")


def _as_mask_video(mask: Any, *, frames: int, height: int, width: int) -> np.ndarray:
    alpha = np.asarray(mask)
    if alpha.ndim == 2:
        alpha = np.broadcast_to(alpha[None, ...], (frames, height, width))
    elif alpha.ndim == 3 and alpha.shape == (height, width, 1):
        alpha = np.broadcast_to(alpha[..., 0][None, ...], (frames, height, width))
    elif alpha.ndim == 3 and alpha.shape[0] == 1:
        alpha = np.broadcast_to(alpha, (frames, height, width))
    elif alpha.ndim != 3 or alpha.shape != (frames, height, width):
        raise ValueError("mask must have shape HxW or TxHxW and match the video")
    if alpha.shape[1:] != (height, width):
        raise ValueError("mask spatial dimensions do not match the video")
    alpha = alpha.astype(np.float64, copy=False)
    if not np.all(np.isfinite(alpha)):
        raise ValueError("mask contains non-finite values")
    if alpha.max(initial=0.0) > 1.0:
        alpha = alpha / 255.0
    return np.clip(alpha, 0.0, 1.0)


def _weighted_frame_mae(
    reference: np.ndarray,
    candidate: np.ndarray,
    weights: np.ndarray,
    *,
    data_range: float,
) -> tuple[float, ...]:
    pixel_difference = np.mean(np.abs(reference - candidate), axis=-1) / data_range
    values = []
    for index in range(reference.shape[0]):
        denominator = float(weights[index].sum())
        if denominator <= 0:
            raise ValueError("selected metric region contains no pixels")
        values.append(float(np.sum(pixel_difference[index] * weights[index]) / denominator))
    return tuple(values)


def outside_roi_drift(
    reference: Any,
    candidate: Any,
    mask: Any,
    *,
    data_range: Optional[float] = None,
    threshold: Optional[float] = None,
) -> QualityMetric:
    """Measure normalized MAE outside the person ROI.

    With the default ``threshold=None``, the complement of the soft alpha is
    used as the pixel weight.  Supplying a threshold makes the region binary.
    """

    reference_video, candidate_video = _video_pair(reference, candidate)
    frames, height, width = reference_video.shape[:3]
    alpha = _as_mask_video(mask, frames=frames, height=height, width=width)
    if threshold is None:
        outside = 1.0 - alpha
    else:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("mask threshold must be between 0 and 1")
        outside = (alpha <= threshold).astype(np.float64)
    if not np.any(outside > 0):
        return QualityMetric.unavailable(
            "outside_roi_drift", unit="normalized_mae", reason="mask has no outside-ROI pixels"
        )
    value_range = _resolve_data_range(reference_video, candidate_video, data_range)
    return QualityMetric.measured(
        "outside_roi_drift",
        _weighted_frame_mae(
            reference_video, candidate_video, outside, data_range=value_range
        ),
        unit="normalized_mae",
        details={"mask_mode": "soft" if threshold is None else "binary", "threshold": threshold},
    )


def _dilate(binary: np.ndarray, radius: int) -> np.ndarray:
    # Pixels outside the image are not observable output pixels.  Edge padding
    # therefore avoids inventing a ring around an all-white fallback mask.
    padded = np.pad(binary, ((radius, radius), (radius, radius)), mode="edge")
    height, width = binary.shape
    result = np.zeros_like(binary, dtype=bool)
    for y_offset in range(2 * radius + 1):
        for x_offset in range(2 * radius + 1):
            result |= padded[y_offset : y_offset + height, x_offset : x_offset + width]
    return result


def _erode(binary: np.ndarray, radius: int) -> np.ndarray:
    padded = np.pad(binary, ((radius, radius), (radius, radius)), mode="edge")
    height, width = binary.shape
    result = np.ones_like(binary, dtype=bool)
    for y_offset in range(2 * radius + 1):
        for x_offset in range(2 * radius + 1):
            result &= padded[y_offset : y_offset + height, x_offset : x_offset + width]
    return result


def mask_edge_ring(mask: Any, *, frames: int, height: int, width: int, radius: int = 2) -> np.ndarray:
    if isinstance(radius, bool) or not isinstance(radius, int) or radius < 1:
        raise ValueError("ring radius must be a positive integer")
    alpha = _as_mask_video(mask, frames=frames, height=height, width=width)
    rings = []
    for frame_mask in alpha:
        binary = frame_mask >= 0.5
        rings.append(_dilate(binary, radius) ^ _erode(binary, radius))
    return np.asarray(rings, dtype=np.float64)


def edge_ring_difference(
    reference: Any,
    candidate: Any,
    mask: Any,
    *,
    data_range: Optional[float] = None,
    radius: int = 2,
) -> QualityMetric:
    """Measure normalized MAE in a ring around the person-mask boundary."""

    reference_video, candidate_video = _video_pair(reference, candidate)
    frames, height, width = reference_video.shape[:3]
    ring = mask_edge_ring(mask, frames=frames, height=height, width=width, radius=radius)
    if not np.any(ring > 0):
        return QualityMetric.unavailable(
            "edge_ring_difference", unit="normalized_mae", reason="mask has no measurable edge ring"
        )
    value_range = _resolve_data_range(reference_video, candidate_video, data_range)
    return QualityMetric.measured(
        "edge_ring_difference",
        _weighted_frame_mae(reference_video, candidate_video, ring, data_range=value_range),
        unit="normalized_mae",
        details={"radius_pixels": radius},
    )


def first_completion_boundary_flicker(
    video: Any,
    *,
    boundary_frame: int = 1,
    mask: Any = None,
    data_range: Optional[float] = None,
    baseline_transitions: int = 5,
) -> QualityMetric:
    """Detect a flash where the 1-frame publish joins the 20-frame completion.

    ``boundary_frame`` is the first frame emitted by the completion stage (1 for
    the micro plan).  The score is the boundary transition's normalized MAE in
    excess of the median of subsequent transitions; zero means no boundary-only
    spike.  Raw transition, baseline, and ratio are retained in ``details``.
    """

    candidate = _as_video(video, name="video")
    frames, height, width = candidate.shape[:3]
    if not 1 <= boundary_frame < frames:
        return QualityMetric.unavailable(
            "first_completion_boundary_flicker",
            unit="normalized_mae_excess",
            reason="video does not contain the requested boundary",
        )
    if isinstance(baseline_transitions, bool) or not isinstance(baseline_transitions, int):
        raise ValueError("baseline_transitions must be an integer")
    if baseline_transitions < 1:
        raise ValueError("baseline_transitions must be positive")
    weights = (
        np.ones((frames, height, width), dtype=np.float64)
        if mask is None
        else _as_mask_video(mask, frames=frames, height=height, width=width)
    )
    value_range = _resolve_data_range(candidate, candidate, data_range)

    def transition(index: int) -> float:
        frame_weights = np.maximum(weights[index - 1], weights[index])
        denominator = float(frame_weights.sum())
        if denominator <= 0:
            raise ValueError("flicker mask contains no selected pixels")
        difference = np.mean(np.abs(candidate[index] - candidate[index - 1]), axis=-1)
        return float(np.sum(difference * frame_weights) / denominator / value_range)

    boundary_value = transition(boundary_frame)
    later_indices = range(
        boundary_frame + 1,
        min(frames, boundary_frame + 1 + baseline_transitions),
    )
    baselines = tuple(transition(index) for index in later_indices)
    if not baselines:
        return QualityMetric.unavailable(
            "first_completion_boundary_flicker",
            unit="normalized_mae_excess",
            reason="video has no post-boundary transition for a baseline",
        )
    baseline = float(np.median(baselines))
    excess = max(0.0, boundary_value - baseline)
    ratio = None if baseline <= 1e-12 else boundary_value / baseline
    return QualityMetric.measured(
        "first_completion_boundary_flicker",
        (excess,),
        unit="normalized_mae_excess",
        details={
            "boundary_frame": boundary_frame,
            "boundary_transition": boundary_value,
            "baseline_median": baseline,
            "baseline_transition_count": len(baselines),
            "boundary_to_baseline_ratio": ratio,
        },
    )


def static_background_drift(
    static_reference: Any,
    candidate: Any,
    mask: Any,
    *,
    data_range: Optional[float] = None,
    background_threshold: float = 0.05,
) -> QualityMetric:
    """Measure far-background drift against the uploaded reference image.

    Unlike :func:`outside_roi_drift`, this metric never uses generated variant
    A as its reference.  A single transformed avatar frame is repeated across
    time and only high-confidence background pixels are scored.
    """

    candidate_video = _as_video(candidate, name="candidate")
    reference_frame = _as_video(static_reference, name="static_reference")
    if reference_frame.shape[0] != 1:
        raise ValueError("static_reference must contain exactly one frame")
    if reference_frame.shape[1:] != candidate_video.shape[1:]:
        raise ValueError("static reference and candidate spatial shapes differ")
    repeated = np.broadcast_to(reference_frame, candidate_video.shape)
    measured = outside_roi_drift(
        repeated,
        candidate_video,
        mask,
        data_range=data_range,
        threshold=background_threshold,
    )
    if not measured.is_available:
        return QualityMetric.unavailable(
            "static_background_drift",
            unit="normalized_mae",
            reason=measured.reason or "static background region is unavailable",
        )
    return QualityMetric.measured(
        "static_background_drift",
        measured.per_frame,
        unit="normalized_mae",
        details={
            "reference": "uploaded_avatar_after_inference_transform",
            "mask_mode": "high_confidence_background",
            "foreground_alpha_maximum": background_threshold,
        },
    )


def bootstrap_boundary_flicker(
    video: Any,
    *,
    boundary_frames: Sequence[int],
    mask: Any = None,
    data_range: Optional[float] = None,
    baseline_transitions: int = 5,
) -> QualityMetric:
    """Measure every join in a multi-stage bootstrap emission plan.

    A boundary index is the zero-based index of the first frame emitted by the
    next stage.  For a six-micro plan the cumulative stage endpoints are
    ``(1, 5, 9, 13, 17, 21)`` and are therefore also the transition indices to
    inspect.  Each join is compared only with ordinary transitions *inside*
    the following stage; another bootstrap join is never admitted into its
    baseline window.
    """

    if isinstance(boundary_frames, (str, bytes)):
        raise TypeError("boundary_frames must be a sequence of integers")
    boundaries = tuple(boundary_frames)
    if not boundaries:
        raise ValueError("boundary_frames must not be empty")
    if any(isinstance(frame, bool) or not isinstance(frame, int) for frame in boundaries):
        raise TypeError("boundary_frames must contain integers")
    if any(current <= previous for previous, current in zip(boundaries, boundaries[1:])):
        raise ValueError("boundary_frames must be strictly increasing")
    if isinstance(baseline_transitions, bool) or not isinstance(baseline_transitions, int):
        raise ValueError("baseline_transitions must be an integer")
    if baseline_transitions < 1:
        raise ValueError("baseline_transitions must be positive")

    candidate = _as_video(video, name="video")
    frames, height, width = candidate.shape[:3]
    missing = tuple(frame for frame in boundaries if not 1 <= frame < frames)
    if missing:
        return QualityMetric.unavailable(
            "bootstrap_boundary_flicker",
            unit="normalized_mae_excess",
            reason=(
                "video does not contain every requested bootstrap boundary: "
                + ", ".join(str(frame) for frame in missing)
            ),
        )

    weights = (
        np.ones((frames, height, width), dtype=np.float64)
        if mask is None
        else _as_mask_video(mask, frames=frames, height=height, width=width)
    )
    value_range = _resolve_data_range(candidate, candidate, data_range)

    def transition(index: int) -> float:
        frame_weights = np.maximum(weights[index - 1], weights[index])
        denominator = float(frame_weights.sum())
        if denominator <= 0:
            raise ValueError("flicker mask contains no selected pixels")
        difference = np.mean(np.abs(candidate[index] - candidate[index - 1]), axis=-1)
        return float(np.sum(difference * frame_weights) / denominator / value_range)

    excesses = []
    boundary_details = []
    for index, boundary_frame in enumerate(boundaries):
        next_boundary = boundaries[index + 1] if index + 1 < len(boundaries) else frames
        baseline_end = min(next_boundary, boundary_frame + 1 + baseline_transitions)
        baseline_frames = tuple(range(boundary_frame + 1, baseline_end))
        if not baseline_frames:
            return QualityMetric.unavailable(
                "bootstrap_boundary_flicker",
                unit="normalized_mae_excess",
                reason=(
                    f"bootstrap boundary {boundary_frame} has no ordinary "
                    "post-boundary transition for a baseline"
                ),
            )
        boundary_value = transition(boundary_frame)
        baselines = tuple(transition(frame) for frame in baseline_frames)
        baseline = float(np.median(baselines))
        excess = max(0.0, boundary_value - baseline)
        ratio = None if baseline <= 1e-12 else boundary_value / baseline
        excesses.append(excess)
        boundary_details.append(
            {
                "boundary_frame": boundary_frame,
                "boundary_transition": boundary_value,
                "baseline_median": baseline,
                "baseline_transition_count": len(baselines),
                "baseline_frames": list(baseline_frames),
                "boundary_to_baseline_ratio": ratio,
                "excess": excess,
            }
        )

    return QualityMetric.measured(
        "bootstrap_boundary_flicker",
        excesses,
        unit="normalized_mae_excess",
        details={
            "boundary_frames": list(boundaries),
            "boundary_count": len(boundaries),
            "boundary_index_semantics": "zero-based first frame emitted by the next stage",
            "baseline_policy": "following within-stage non-boundary transitions only",
            "boundaries": boundary_details,
        },
    )


def full_frame_lpips(
    reference: Any,
    candidate: Any,
    *,
    model: Any = None,
    device: str = "cpu",
    data_range: Optional[float] = None,
    strict: bool = False,
) -> QualityMetric:
    """Compute LPIPS per frame when Torch and ``lpips`` are available."""

    try:
        import torch
        if model is None:
            require_lpips_alexnet_asset()
            import lpips as lpips_package

            model = lpips_package.LPIPS(net="alex")
        if hasattr(model, "to"):
            model = model.to(device)
        if hasattr(model, "eval"):
            model.eval()

        reference_video, candidate_video = _video_pair(reference, candidate)
        value_range = _resolve_data_range(reference_video, candidate_video, data_range)
        minimum = min(float(reference_video.min()), float(candidate_video.min()))

        def tensor(video: np.ndarray):
            normalized = (video - minimum) / value_range
            normalized = np.clip(normalized, 0.0, 1.0)
            if normalized.shape[-1] == 1:
                normalized = np.repeat(normalized, 3, axis=-1)
            elif normalized.shape[-1] == 4:
                normalized = normalized[..., :3]
            value = torch.from_numpy(normalized.astype(np.float32)).permute(0, 3, 1, 2)
            return value.to(device) * 2.0 - 1.0

        with torch.no_grad():
            result = model(tensor(reference_video), tensor(candidate_video))
        values = result.detach().float().cpu().reshape(reference_video.shape[0], -1).mean(dim=1)
        return QualityMetric.measured("lpips", values.tolist(), unit="distance")
    except Exception as exc:
        if strict:
            raise
        return QualityMetric.unavailable(
            "lpips",
            unit="distance",
            reason=f"optional LPIPS unavailable: {type(exc).__name__}: {exc}",
        )


def evaluate_quality(
    reference: Any,
    candidate: Any,
    *,
    mask: Any = None,
    enable_lpips: bool = False,
    lpips_model: Any = None,
    data_range: Optional[float] = None,
    ring_radius: int = 2,
    boundary_frame: int = 1,
    boundary_frames: Optional[Sequence[int]] = None,
    static_reference: Any = None,
) -> QualityEvaluation:
    """Evaluate every planned quality dimension without fabricating missing data."""

    ssim_result = full_frame_ssim(reference, candidate, data_range=data_range)
    lpips_result = (
        full_frame_lpips(
            reference,
            candidate,
            model=lpips_model,
            data_range=data_range,
        )
        if enable_lpips
        else QualityMetric.unavailable("lpips", unit="distance", reason="LPIPS not requested")
    )
    if mask is None:
        outside_result = QualityMetric.unavailable(
            "outside_roi_drift", unit="normalized_mae", reason="person mask not supplied"
        )
        ring_result = QualityMetric.unavailable(
            "edge_ring_difference", unit="normalized_mae", reason="person mask not supplied"
        )
    else:
        outside_result = outside_roi_drift(
            reference, candidate, mask, data_range=data_range
        )
        ring_result = edge_ring_difference(
            reference, candidate, mask, data_range=data_range, radius=ring_radius
        )
    # When a second bootstrap join is known, do not let it enter the legacy
    # first-join baseline either.  R-I keep their established five-transition
    # window because ``boundary_frames`` is omitted for those variants.
    first_boundary_baseline_transitions = 5
    if boundary_frames is not None:
        requested_boundaries = tuple(boundary_frames)
        if len(requested_boundaries) > 1:
            first_boundary_baseline_transitions = min(
                first_boundary_baseline_transitions,
                max(1, requested_boundaries[1] - requested_boundaries[0] - 1),
            )
    flicker_result = first_completion_boundary_flicker(
        candidate,
        boundary_frame=boundary_frame,
        # This planned metric is a full-frame temporal join check.  ROI-only
        # flicker remains available by calling first_completion_boundary_flicker
        # directly with a mask.
        mask=None,
        data_range=data_range,
        baseline_transitions=first_boundary_baseline_transitions,
    )
    bootstrap_flicker_result = (
        bootstrap_boundary_flicker(
            candidate,
            boundary_frames=boundary_frames,
            # Keep the automatic join diagnostic full-frame, matching the
            # established first-completion metric.
            mask=None,
            data_range=data_range,
        )
        if boundary_frames is not None
        else None
    )
    static_background_result = (
        static_background_drift(
            static_reference,
            candidate,
            mask,
            data_range=data_range,
        )
        if static_reference is not None and mask is not None
        else None
    )
    return QualityEvaluation(
        full_frame_ssim=ssim_result,
        lpips=lpips_result,
        outside_roi_drift=outside_result,
        edge_ring_difference=ring_result,
        first_completion_boundary_flicker=flicker_result,
        bootstrap_boundary_flicker=bootstrap_flicker_result,
        static_background_drift=static_background_result,
    )
