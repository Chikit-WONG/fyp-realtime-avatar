"""Fail-closed fixed-bucket token selection for non-rectangular LiveAct ROI.

The selector in this module is deliberately independent from Torch and the
model implementation.  It turns a pair of *already safety-expanded* person
masks into one uniform spatial index set that can be reused for every latent
frame in a compiled Wan invocation.  Padding is computation-only: padded
tokens never widen the alpha used by background locking or RGB composition.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Sequence

import numpy as np


# Attention/FFN sequence-length buckets, not rectangles.  The largest bucket
# on each supported track keeps at least 12.5% of full-frame tokens out of the
# online blocks.  Unsupported resolutions fail closed instead of creating an
# unbounded torch.compile specialization.
INDEXED_TOKEN_BUCKETS = MappingProxyType({
    # One shape per resolution keeps the cache pool and torch.compile graph
    # count bounded.  The 256 track's indexed_compute_v4 four-case audit needs
    # at most 352/416 protected tokens.
    (26, 16): (352,),
    (45, 26): (1024,),
})


@dataclass(frozen=True)
class IndexedTokenSelection:
    """One auditable fixed-shape non-rectangular spatial token selection."""

    full_grid_size: tuple[int, int]
    spatial_indices: tuple[int, ...]
    required_tokens: int
    bucket_tokens: int
    padded_tokens: int
    fallback: bool
    fallback_reason: str | None
    min_reduction: float
    support_threshold: float = 0.10
    halo_tokens: int = 0
    world_size: int = 1

    def __post_init__(self) -> None:
        full_h, full_w = self.full_grid_size
        full_tokens = full_h * full_w
        if full_h <= 0 or full_w <= 0:
            raise ValueError("full_grid_size must be positive")
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if not self.fallback and self.world_size != 1:
            raise ValueError("indexed token execution is single-card only")
        if len(self.spatial_indices) != self.bucket_tokens:
            raise ValueError("spatial_indices must exactly fill the selected bucket")
        if len(set(self.spatial_indices)) != len(self.spatial_indices):
            raise ValueError("spatial_indices must be unique")
        if tuple(sorted(self.spatial_indices)) != self.spatial_indices:
            raise ValueError("spatial_indices must be in canonical ascending order")
        if any(index < 0 or index >= full_tokens for index in self.spatial_indices):
            raise ValueError("spatial index lies outside the full grid")
        if not (0 <= self.required_tokens <= self.bucket_tokens <= full_tokens):
            raise ValueError("token counts are inconsistent")
        if self.padded_tokens != self.bucket_tokens - self.required_tokens:
            raise ValueError("padded token count is inconsistent")
        if self.fallback != (self.bucket_tokens == full_tokens):
            raise ValueError("fallback selections must use the full frame")
        if self.fallback != (self.fallback_reason is not None):
            raise ValueError("fallback_reason must be present only for fallback")
        if not 0.0 <= self.min_reduction < 1.0:
            raise ValueError("min_reduction must be in [0, 1)")
        if not 0.0 <= self.support_threshold <= 1.0:
            raise ValueError("support_threshold must be in [0, 1]")
        if self.halo_tokens < 0:
            raise ValueError("halo_tokens must be non-negative")

    @property
    def full_tokens(self) -> int:
        return self.full_grid_size[0] * self.full_grid_size[1]

    @property
    def active_tokens(self) -> int:
        return self.bucket_tokens

    @property
    def reduction(self) -> float:
        return 1.0 - self.bucket_tokens / float(self.full_tokens)

    @property
    def diagnostics(self) -> dict[str, Any]:
        return {
            "strategy": "indexed_token_v4",
            "layout": "fixed_non_rectangular_spatial_indices",
            "world_size": self.world_size,
            "full_tokens_per_latent": self.full_tokens,
            "required_active_tokens_per_latent": self.required_tokens,
            "active_tokens_per_latent": self.active_tokens,
            "bucket_padding_tokens_per_latent": self.padded_tokens,
            "support_threshold": self.support_threshold,
            "additional_halo_tokens": self.halo_tokens,
            "token_reduction_ratio": self.reduction,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "cache_background_kv_tokens_retained": (
                self.full_tokens - self.required_tokens if self.fallback else 0
            ),
            "inactive_full_cache_used_after_transition": False if not self.fallback else None,
        }


def _full_frame_selection(
    full_grid_size: tuple[int, int],
    *,
    required_tokens: int,
    reason: str,
    min_reduction: float,
    support_threshold: float = 0.10,
    halo_tokens: int = 0,
    world_size: int = 1,
) -> IndexedTokenSelection:
    full_tokens = int(full_grid_size[0]) * int(full_grid_size[1])
    return IndexedTokenSelection(
        full_grid_size=tuple(int(value) for value in full_grid_size),
        spatial_indices=tuple(range(full_tokens)),
        required_tokens=min(max(int(required_tokens), 0), full_tokens),
        bucket_tokens=full_tokens,
        padded_tokens=full_tokens - min(max(int(required_tokens), 0), full_tokens),
        fallback=True,
        fallback_reason=reason,
        min_reduction=float(min_reduction),
        support_threshold=float(support_threshold),
        halo_tokens=int(halo_tokens),
        world_size=world_size,
    )


def _token_support(mask: Any, full_grid_size: tuple[int, int], threshold: float) -> np.ndarray:
    """Max-pool a 2-D pixel/latent mask into the requested patch-token grid."""

    values = np.asarray(mask, dtype=np.float32)
    values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError("indexed token masks must be two-dimensional")
    if not np.isfinite(values).all():
        raise ValueError("indexed token masks must contain finite values")
    full_h, full_w = full_grid_size
    if values.shape == (full_h, full_w):
        pooled = values
    else:
        height, width = values.shape
        if height % full_h or width % full_w:
            raise ValueError("mask dimensions must be integer multiples of the token grid")
        pooled = values.reshape(
            full_h,
            height // full_h,
            full_w,
            width // full_w,
        ).max(axis=(1, 3))
    return pooled >= float(threshold)


def _dilate_support(support: np.ndarray, halo_tokens: int) -> np.ndarray:
    if isinstance(halo_tokens, bool) or not isinstance(halo_tokens, int):
        raise TypeError("halo_tokens must be an integer")
    if halo_tokens < 0:
        raise ValueError("halo_tokens must be non-negative")
    result = support.astype(bool, copy=True)
    for _ in range(halo_tokens):
        expanded = result.copy()
        expanded[1:] |= result[:-1]
        expanded[:-1] |= result[1:]
        expanded[:, 1:] |= result[:, :-1]
        expanded[:, :-1] |= result[:, 1:]
        result = expanded
    return result


def _distance_order(required: np.ndarray) -> list[int]:
    """Return every grid index ordered by Manhattan distance then index."""

    height, width = required.shape
    distances = np.full((height, width), -1, dtype=np.int32)
    queue: deque[tuple[int, int]] = deque()
    for flat_index in np.flatnonzero(required.reshape(-1)).tolist():
        y, x = divmod(int(flat_index), width)
        distances[y, x] = 0
        queue.append((y, x))
    while queue:
        y, x = queue.popleft()
        distance = int(distances[y, x]) + 1
        for next_y, next_x in ((y - 1, x), (y, x - 1), (y, x + 1), (y + 1, x)):
            if (
                0 <= next_y < height
                and 0 <= next_x < width
                and distances[next_y, next_x] < 0
            ):
                distances[next_y, next_x] = distance
                queue.append((next_y, next_x))
    return sorted(
        range(height * width),
        key=lambda index: (int(distances.reshape(-1)[index]), index),
    )


def frame_major_indexed_token_indices(
    spatial_indices: Sequence[int],
    *,
    full_grid_size: tuple[int, int],
    latent_frames: int,
) -> tuple[int, ...]:
    """Repeat one uniform non-rectangular spatial layout for latent frames."""

    if isinstance(latent_frames, bool) or not isinstance(latent_frames, int):
        raise TypeError("latent_frames must be an integer")
    if latent_frames <= 0:
        raise ValueError("latent_frames must be positive")
    full_h, full_w = (int(value) for value in full_grid_size)
    full_tokens = full_h * full_w
    indices = tuple(int(index) for index in spatial_indices)
    if not indices:
        raise ValueError("spatial_indices must not be empty")
    if len(indices) != len(set(indices)) or tuple(sorted(indices)) != indices:
        raise ValueError("spatial_indices must be unique and ascending")
    if any(index < 0 or index >= full_tokens for index in indices):
        raise ValueError("spatial index lies outside the full grid")
    return tuple(
        frame * full_tokens + spatial_index
        for frame in range(latent_frames)
        for spatial_index in indices
    )


def indexed_token_footprint(
    spatial_indices: Sequence[int],
    *,
    full_grid_size: tuple[int, int],
    output_grid_size: tuple[int, int],
) -> np.ndarray:
    """Expand active patch tokens to an exact boolean latent/pixel footprint.

    The output dimensions must be integer multiples of the patch-token grid.
    This is used to hard-zero the latent-lock alpha outside selected tokens, so
    a sub-threshold feather tail can never retain an uncomputed latent value.
    """

    full_h, full_w = (int(value) for value in full_grid_size)
    output_h, output_w = (int(value) for value in output_grid_size)
    if full_h <= 0 or full_w <= 0 or output_h <= 0 or output_w <= 0:
        raise ValueError("indexed footprint grid sizes must be positive")
    if output_h % full_h or output_w % full_w:
        raise ValueError("output_grid_size must be an integer multiple of full_grid_size")
    indices = tuple(int(index) for index in spatial_indices)
    if not indices:
        raise ValueError("spatial_indices must not be empty")
    if len(indices) != len(set(indices)) or tuple(sorted(indices)) != indices:
        raise ValueError("spatial_indices must be unique and ascending")
    full_tokens = full_h * full_w
    if any(index < 0 or index >= full_tokens for index in indices):
        raise ValueError("spatial index lies outside the full grid")
    token_mask = np.zeros((full_h, full_w), dtype=bool)
    token_mask.reshape(-1)[list(indices)] = True
    return np.repeat(
        np.repeat(token_mask, output_h // full_h, axis=0),
        output_w // full_w,
        axis=1,
    )


def select_indexed_tokens(
    compute_mask: Any,
    *,
    full_grid_size: tuple[int, int],
    lock_mask: Any | None = None,
    threshold: float = 0.10,
    halo_tokens: int = 0,
    bucket_sizes: Iterable[int] | None = None,
    min_reduction: float = 0.125,
    world_size: int = 1,
    forced_fallback_reason: str | None = None,
) -> IndexedTokenSelection:
    """Select a fixed non-rectangular token bucket or fail closed to full.

    ``compute_mask`` should be the motion/uncertainty-expanded mask.  A
    separate ``lock_mask`` may be supplied to prove that every pixel which can
    influence background locking is also computed.  The union is dilated by
    one token by default, then padded to a compile bucket using nearest grid
    tokens.  Padding changes compute shape only; it does not change either
    alpha mask.  The default adds no second halo because the caller's
    motion-safe compute/lock profiles already include their uncertainty halo.
    """

    try:
        full_grid_size = tuple(int(value) for value in full_grid_size)
    except (TypeError, ValueError) as exc:
        raise TypeError("full_grid_size must be a two-item integer sequence") from exc
    if len(full_grid_size) != 2 or any(value <= 0 for value in full_grid_size):
        raise ValueError("full_grid_size must contain two positive integers")
    if isinstance(halo_tokens, bool) or not isinstance(halo_tokens, int):
        raise TypeError("halo_tokens must be an integer")
    if halo_tokens < 0:
        raise ValueError("halo_tokens must be non-negative")
    if world_size != 1:
        return _full_frame_selection(
            full_grid_size,
            required_tokens=0,
            reason="indexed_tokens_require_world_size_1",
            min_reduction=min_reduction,
            support_threshold=threshold,
            halo_tokens=halo_tokens,
            world_size=world_size,
        )
    if forced_fallback_reason is not None:
        if not isinstance(forced_fallback_reason, str) or not forced_fallback_reason.strip():
            raise ValueError("forced_fallback_reason must be a non-empty string")
        return _full_frame_selection(
            full_grid_size,
            required_tokens=0,
            reason=forced_fallback_reason,
            min_reduction=min_reduction,
            support_threshold=threshold,
            halo_tokens=halo_tokens,
        )
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not 0.0 <= float(min_reduction) < 1.0:
        raise ValueError("min_reduction must be in [0, 1)")

    full_tokens = full_grid_size[0] * full_grid_size[1]
    try:
        compute_support = _token_support(compute_mask, full_grid_size, threshold)
        lock_support = (
            compute_support
            if lock_mask is None
            else _token_support(lock_mask, full_grid_size, threshold)
        )
    except (TypeError, ValueError) as exc:
        return _full_frame_selection(
            full_grid_size,
            required_tokens=0,
            reason=f"invalid_mask:{exc}",
            min_reduction=min_reduction,
            support_threshold=threshold,
            halo_tokens=halo_tokens,
        )
    required = _dilate_support(compute_support | lock_support, halo_tokens)
    required_tokens = int(required.sum())
    if required_tokens == 0:
        return _full_frame_selection(
            full_grid_size,
            required_tokens=0,
            reason="empty_required_support",
            min_reduction=min_reduction,
            support_threshold=threshold,
            halo_tokens=halo_tokens,
        )

    if bucket_sizes is None:
        buckets = INDEXED_TOKEN_BUCKETS.get(full_grid_size)
        if buckets is None:
            return _full_frame_selection(
                full_grid_size,
                required_tokens=required_tokens,
                reason="unsupported_compile_grid",
                min_reduction=min_reduction,
                support_threshold=threshold,
                halo_tokens=halo_tokens,
            )
    else:
        try:
            buckets = tuple(sorted({int(value) for value in bucket_sizes}))
        except (TypeError, ValueError) as exc:
            raise TypeError("bucket_sizes must contain integers") from exc
    max_bucket = int(np.floor(full_tokens * (1.0 - float(min_reduction))))
    buckets = tuple(
        bucket for bucket in buckets
        if required_tokens <= bucket <= max_bucket
    )
    if not buckets:
        return _full_frame_selection(
            full_grid_size,
            required_tokens=required_tokens,
            reason="no_fixed_bucket_meets_required_support_and_min_reduction",
            min_reduction=min_reduction,
            support_threshold=threshold,
            halo_tokens=halo_tokens,
        )

    bucket_tokens = buckets[0]
    ordered = _distance_order(required)
    selected = tuple(sorted(ordered[:bucket_tokens]))
    if not set(np.flatnonzero(required.reshape(-1)).tolist()).issubset(selected):
        return _full_frame_selection(
            full_grid_size,
            required_tokens=required_tokens,
            reason="internal_required_support_not_covered",
            min_reduction=min_reduction,
            support_threshold=threshold,
            halo_tokens=halo_tokens,
        )
    return IndexedTokenSelection(
        full_grid_size=full_grid_size,
        spatial_indices=selected,
        required_tokens=required_tokens,
        bucket_tokens=bucket_tokens,
        padded_tokens=bucket_tokens - required_tokens,
        fallback=False,
        fallback_reason=None,
        min_reduction=float(min_reduction),
        support_threshold=float(threshold),
        halo_tokens=halo_tokens,
    )


__all__ = [
    "INDEXED_TOKEN_BUCKETS",
    "IndexedTokenSelection",
    "frame_major_indexed_token_indices",
    "indexed_token_footprint",
    "select_indexed_tokens",
]
