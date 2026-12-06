"""Contracts and CPU-only audits for the legacy sequence-parallel path.

The checked-in ``model_memory_sp.py`` is the original two-card reference
implementation.  It partitions the flattened video sequence with
``torch.chunk`` and then relies on each rank owning complete latent frames:
three frames per rank for the first six-latent chunk and four frames per rank
for every later eight-latent chunk.  That assumption is not true for the
experimental one- and five-latent stages.

This module deliberately does *not* claim to implement experimental sequence
parallelism.  It provides two things which are safe to use before the GPU
rewrite exists:

* an explicit runtime guard which preserves the legacy R reference and rejects
  accidental A-I execution on the reference-only worker; and
* a pure-Python audit of the exact flattened shards, including the global
  ``(t, h, w)`` coordinate where each shard starts and ends.

Keeping the audit Torch-free lets CI prove the partitioning problem without a
CUDA host or the xFuser dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Tuple


LEGACY_SP_WORLD_SIZE = 2
LEGACY_SP_VARIANT_CODE = "R"
LEGACY_SP_CHUNK_PLAN = "native"
LEGACY_SP_LATENT_SHAPES = frozenset({6, 8})


class UnsupportedSequenceParallelRuntime(ValueError):
    """Raised before a request can enter an unsupported distributed model."""


@dataclass(frozen=True)
class SequenceParallelRuntimeSupport:
    """Result of checking a variant against the worker execution mode."""

    supported: bool
    mode: str
    blockers: Tuple[str, ...] = ()

    def require(self) -> None:
        if not self.supported:
            raise UnsupportedSequenceParallelRuntime("; ".join(self.blockers))


@dataclass(frozen=True)
class TokenCoordinate:
    """Absolute latent-token coordinate in temporal-major flattening order."""

    t: int
    h: int
    w: int

    def to_dict(self) -> dict[str, int]:
        return {"t": self.t, "h": self.h, "w": self.w}


@dataclass(frozen=True)
class LegacyFlatShard:
    """One contiguous shard produced by the legacy ``torch.chunk`` policy."""

    rank: int
    token_start: int
    token_end: int
    first_coordinate: TokenCoordinate
    last_coordinate: TokenCoordinate
    starts_on_frame_boundary: bool
    ends_on_frame_boundary: bool

    @property
    def token_count(self) -> int:
        return self.token_end - self.token_start

    @property
    def owns_complete_frames(self) -> bool:
        return self.starts_on_frame_boundary and self.ends_on_frame_boundary

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "token_count": self.token_count,
            "first_coordinate": self.first_coordinate.to_dict(),
            "last_coordinate": self.last_coordinate.to_dict(),
            "starts_on_frame_boundary": self.starts_on_frame_boundary,
            "ends_on_frame_boundary": self.ends_on_frame_boundary,
            "owns_complete_frames": self.owns_complete_frames,
        }


@dataclass(frozen=True)
class LegacyFlatChunkAudit:
    """Shape audit for a flattened temporal-major sequence."""

    num_frames: int
    token_height: int
    token_width: int
    temporal_start: int
    world_size: int
    shards: Tuple[LegacyFlatShard, ...]

    @property
    def frame_tokens(self) -> int:
        return self.token_height * self.token_width

    @property
    def total_tokens(self) -> int:
        return self.num_frames * self.frame_tokens

    @property
    def equal_shard_sizes(self) -> bool:
        return len({shard.token_count for shard in self.shards}) == 1

    @property
    def whole_frame_shards(self) -> bool:
        return all(shard.owns_complete_frames for shard in self.shards)

    @property
    def compatible_with_legacy_native_shape(self) -> bool:
        return (
            self.world_size == LEGACY_SP_WORLD_SIZE
            and self.num_frames in LEGACY_SP_LATENT_SHAPES
            and self.equal_shard_sizes
            and self.whole_frame_shards
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_frames": self.num_frames,
            "token_height": self.token_height,
            "token_width": self.token_width,
            "frame_tokens": self.frame_tokens,
            "temporal_start": self.temporal_start,
            "world_size": self.world_size,
            "total_tokens": self.total_tokens,
            "equal_shard_sizes": self.equal_shard_sizes,
            "whole_frame_shards": self.whole_frame_shards,
            "compatible_with_legacy_native_shape": (
                self.compatible_with_legacy_native_shape
            ),
            "shards": [shard.to_dict() for shard in self.shards],
        }


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _torch_chunk_sizes(total_tokens: int, chunks: int) -> Tuple[int, ...]:
    """Return the sizes produced by ``torch.chunk`` for a one-dimensional axis.

    PyTorch may return fewer than ``chunks`` pieces.  The distributed model
    cannot tolerate that, but reproducing it here makes the static audit exact.
    """

    total_tokens = _positive_int("total_tokens", total_tokens)
    chunks = _positive_int("chunks", chunks)
    split_size = (total_tokens + chunks - 1) // chunks
    full_splits, remainder = divmod(total_tokens, split_size)
    sizes = [split_size] * full_splits
    if remainder:
        sizes.append(remainder)
    return tuple(sizes)


def _coordinate(
    flat_token: int,
    *,
    frame_tokens: int,
    token_width: int,
    temporal_start: int,
) -> TokenCoordinate:
    frame, spatial = divmod(flat_token, frame_tokens)
    row, column = divmod(spatial, token_width)
    return TokenCoordinate(temporal_start + frame, row, column)


def audit_legacy_flat_chunks(
    *,
    num_frames: int,
    token_height: int,
    token_width: int,
    world_size: int = LEGACY_SP_WORLD_SIZE,
    temporal_start: int = 0,
) -> LegacyFlatChunkAudit:
    """Describe the current flattened-token partition without allocating tensors."""

    num_frames = _positive_int("num_frames", num_frames)
    token_height = _positive_int("token_height", token_height)
    token_width = _positive_int("token_width", token_width)
    world_size = _positive_int("world_size", world_size)
    if isinstance(temporal_start, bool) or not isinstance(temporal_start, int):
        raise ValueError("temporal_start must be a non-negative integer")
    if temporal_start < 0:
        raise ValueError("temporal_start must be a non-negative integer")

    frame_tokens = token_height * token_width
    total_tokens = num_frames * frame_tokens
    sizes = _torch_chunk_sizes(total_tokens, world_size)
    shards = []
    token_start = 0
    for rank, size in enumerate(sizes):
        token_end = token_start + size
        shards.append(
            LegacyFlatShard(
                rank=rank,
                token_start=token_start,
                token_end=token_end,
                first_coordinate=_coordinate(
                    token_start,
                    frame_tokens=frame_tokens,
                    token_width=token_width,
                    temporal_start=temporal_start,
                ),
                last_coordinate=_coordinate(
                    token_end - 1,
                    frame_tokens=frame_tokens,
                    token_width=token_width,
                    temporal_start=temporal_start,
                ),
                starts_on_frame_boundary=token_start % frame_tokens == 0,
                ends_on_frame_boundary=token_end % frame_tokens == 0,
            )
        )
        token_start = token_end

    return LegacyFlatChunkAudit(
        num_frames=num_frames,
        token_height=token_height,
        token_width=token_width,
        temporal_start=temporal_start,
        world_size=world_size,
        shards=tuple(shards),
    )


def assess_sequence_parallel_runtime(
    variant: Any,
    engine_world_size: int,
) -> SequenceParallelRuntimeSupport:
    """Check the *implemented* runtime, not a proposed future migration.

    ``variant`` is intentionally structural instead of importing
    :class:`VariantSpec`; this keeps the module dependency-free and also lets
    tests construct deliberately unsupported candidate specs.
    """

    engine_world_size = _positive_int("engine_world_size", engine_world_size)
    required_world_size = int(getattr(variant, "world_size"))
    code = str(getattr(variant, "code"))
    chunk_plan = str(getattr(variant, "chunk_plan"))
    kv_dtype = str(getattr(variant, "kv_dtype"))
    precompute_steps = int(getattr(variant, "precompute_steps"))
    uses_person_mask = bool(getattr(variant, "uses_person_mask"))

    blockers = []
    if required_world_size != engine_world_size:
        blockers.append(
            f"variant {code} requires world size {required_world_size}; "
            f"this worker has {engine_world_size}"
        )

    if engine_world_size == 1:
        return SequenceParallelRuntimeSupport(
            supported=not blockers,
            mode="single-card-experimental",
            blockers=tuple(blockers),
        )

    if engine_world_size != LEGACY_SP_WORLD_SIZE:
        blockers.append(
            "the checked-in sequence-parallel model supports exactly two ranks"
        )
    if code != LEGACY_SP_VARIANT_CODE:
        blockers.append(
            "the checked-in sequence-parallel model is reference-only (variant R)"
        )
    if chunk_plan != LEGACY_SP_CHUNK_PLAN:
        blockers.append(
            "micro [1,5,8] stages require explicit token coordinates and are not ported"
        )
    if kv_dtype != "bfloat16":
        blockers.append(
            "active-range FP8 KV is implemented only in the single-card model"
        )
    if precompute_steps:
        blockers.append(
            "distributed avatar-step precompute and cache restore are not ported"
        )
    if uses_person_mask:
        blockers.append(
            "background lock and compact person ROI execution are not ported"
        )

    return SequenceParallelRuntimeSupport(
        supported=not blockers,
        mode="legacy-two-card-reference",
        blockers=tuple(dict.fromkeys(blockers)),
    )


def require_sequence_parallel_runtime(variant: Any, engine_world_size: int) -> None:
    """Fail before model execution when the worker/variant pair is unsupported."""

    assess_sequence_parallel_runtime(variant, engine_world_size).require()


def audit_many_shapes(
    shapes: Iterable[int],
    *,
    token_height: int,
    token_width: int,
    world_size: int = LEGACY_SP_WORLD_SIZE,
) -> Tuple[LegacyFlatChunkAudit, ...]:
    """Convenience helper used by the CLI audit and CPU tests."""

    return tuple(
        audit_legacy_flat_chunks(
            num_frames=int(shape),
            token_height=token_height,
            token_width=token_width,
            world_size=world_size,
        )
        for shape in shapes
    )


__all__ = [
    "LEGACY_SP_CHUNK_PLAN",
    "LEGACY_SP_LATENT_SHAPES",
    "LEGACY_SP_VARIANT_CODE",
    "LEGACY_SP_WORLD_SIZE",
    "LegacyFlatChunkAudit",
    "LegacyFlatShard",
    "SequenceParallelRuntimeSupport",
    "TokenCoordinate",
    "UnsupportedSequenceParallelRuntime",
    "assess_sequence_parallel_runtime",
    "audit_legacy_flat_chunks",
    "audit_many_shapes",
    "require_sequence_parallel_runtime",
]
