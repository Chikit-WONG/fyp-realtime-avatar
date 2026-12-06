"""Chunk scheduling contracts for native and one-latent-first inference."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterator, Mapping, Tuple


@dataclass(frozen=True, order=True)
class HalfOpenRange:
    """A validated ``[start, end)`` range."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if isinstance(self.start, bool) or isinstance(self.end, bool):
            raise TypeError("range bounds must be integers")
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            raise TypeError("range bounds must be integers")
        if self.start < 0 or self.end < self.start:
            raise ValueError("range must satisfy 0 <= start <= end")

    @property
    def length(self) -> int:
        return self.end - self.start

    def scale(self, factor: int) -> "HalfOpenRange":
        if isinstance(factor, bool) or not isinstance(factor, int) or factor <= 0:
            raise ValueError("range scale must be a positive integer")
        return HalfOpenRange(self.start * factor, self.end * factor)

    def to_dict(self) -> dict[str, int]:
        return {"start": self.start, "end": self.end, "length": self.length}


@dataclass(frozen=True)
class ChunkStage:
    """One inference/decode stage in a chunk plan.

    Cache ranges are in *latent frames*.  Model code must call
    :meth:`cache_write_tokens`/:meth:`cache_valid_tokens` with the per-latent
    spatial token count before setting ``write_start``, ``write_end``, or
    ``valid_tokens`` in a layer cache.
    """

    index: int
    role: str
    latent_count: int
    generated_latents: HalfOpenRange
    output_frames: HalfOpenRange
    cache_write_latents: HalfOpenRange
    cache_valid_latents: HalfOpenRange
    compress_before: bool
    decode_context_latents: int
    decoded_frame_count: int
    drop_decoded_frames: int
    # Latent frames already resident in the cache when this stage starts.
    # ConvKV compression reads slots [2, 14), so a compressing stage must see
    # the full 14-frame cache even when it only rewrites a small slice of it.
    cache_valid_before_latents: int = 0

    @property
    def frame_count(self) -> int:
        return self.output_frames.length

    @property
    def emitted_frame_count(self) -> int:
        return self.frame_count

    @property
    def cache_write_range(self) -> HalfOpenRange:
        return self.cache_write_latents

    @property
    def cache_valid_range(self) -> HalfOpenRange:
        return self.cache_valid_latents

    def cache_write_tokens(self, tokens_per_latent: int) -> HalfOpenRange:
        return self.cache_write_latents.scale(tokens_per_latent)

    def cache_valid_tokens(self, tokens_per_latent: int) -> HalfOpenRange:
        return self.cache_valid_latents.scale(tokens_per_latent)

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "role": self.role,
            "latent_count": self.latent_count,
            "generated_latents": self.generated_latents.to_dict(),
            "output_frames": self.output_frames.to_dict(),
            "frame_count": self.frame_count,
            "cache_write_latents": self.cache_write_latents.to_dict(),
            "cache_valid_latents": self.cache_valid_latents.to_dict(),
            "compress_before": self.compress_before,
            "decode_context_latents": self.decode_context_latents,
            "decoded_frame_count": self.decoded_frame_count,
            "drop_decoded_frames": self.drop_decoded_frames,
            "cache_valid_before_latents": self.cache_valid_before_latents,
        }


@dataclass(frozen=True)
class ChunkPlan:
    """An infinite stage schedule with a finite initialization prefix."""

    name: str
    initialization_latents: Tuple[int, ...]
    steady_latents: int = 8
    initial_cache_latents: int = 6
    cache_capacity_latents: int = 14
    temporal_stride: int = 4
    steady_decode_context_latents: int = 3
    steady_decode_drop_frames: int = 9

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("chunk plan name must not be empty")
        if not self.initialization_latents or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.initialization_latents
        ):
            raise ValueError("initialization_latents must be positive integers")
        if sum(self.initialization_latents) != self.initial_cache_latents:
            raise ValueError("initialization stages must exactly fill the initial cache")
        if self.temporal_stride <= 0 or self.steady_latents <= 0:
            raise ValueError("stride and steady latent count must be positive")
        steady_span = self.cache_capacity_latents - self.initial_cache_latents
        if steady_span <= 0 or steady_span % self.steady_latents:
            raise ValueError(
                "steady latents must fill the cache tail [initial, capacity) in whole stages"
            )

    @property
    def steady_fills_per_cycle(self) -> int:
        """Steady stages needed to fill [initial, capacity) before compressing."""

        return (self.cache_capacity_latents - self.initial_cache_latents) // self.steady_latents

    @classmethod
    def native(cls) -> "ChunkPlan":
        return NATIVE_CHUNK_PLAN

    @classmethod
    def micro(cls) -> "ChunkPlan":
        return MICRO_CHUNK_PLAN

    @classmethod
    def six_micro(cls) -> "ChunkPlan":
        return SIX_MICRO_CHUNK_PLAN

    @classmethod
    def one_two_three(cls) -> "ChunkPlan":
        return ONE_TWO_THREE_CHUNK_PLAN

    @classmethod
    def one_three_two(cls) -> "ChunkPlan":
        return ONE_THREE_TWO_CHUNK_PLAN

    @classmethod
    def stream_one(cls) -> "ChunkPlan":
        return STREAM_ONE_CHUNK_PLAN

    @property
    def compression_start_stage_index(self) -> int:
        """First zero-based stage which compresses history before writing."""

        return len(self.initialization_latents) + self.steady_fills_per_cycle

    @property
    def compression_start_generated_latent(self) -> int:
        return self.cache_capacity_latents

    @property
    def compression_start_output_frame(self) -> int:
        # Four temporal frames per new latent after the very first frame.
        return (self.cache_capacity_latents - 1) * self.temporal_stride + 1

    @property
    def warmup_latent_shapes(self) -> Tuple[int, ...]:
        return tuple(dict.fromkeys(self.initialization_latents + (self.steady_latents,)))

    def latent_count(self, stage_index: int) -> int:
        self._validate_stage_index(stage_index)
        if stage_index < len(self.initialization_latents):
            return self.initialization_latents[stage_index]
        return self.steady_latents

    def stage(self, stage_index: int) -> ChunkStage:
        self._validate_stage_index(stage_index)
        prefix_count = len(self.initialization_latents)
        latent_count = self.latent_count(stage_index)

        if stage_index < prefix_count:
            generated_start = sum(self.initialization_latents[:stage_index])
            cache_start = generated_start
            cache_end = generated_start + latent_count
            valid_end = cache_end
            valid_before = generated_start
            role = "initial" if stage_index == 0 else "initial_completion"
            compress_before = False
        else:
            steady_index = stage_index - prefix_count
            generated_start = self.initial_cache_latents + steady_index * self.steady_latents
            # Steady stages fill the cache tail [initial, capacity) slot by
            # slot.  Only when the tail is full does the next stage compress
            # history back to the initial prefix and start a new cycle.
            slot = steady_index % self.steady_fills_per_cycle
            cache_start = self.initial_cache_latents + slot * self.steady_latents
            cache_end = cache_start + latent_count
            valid_end = cache_end
            role = "steady"
            compress_before = steady_index > 0 and slot == 0
            valid_before = self.cache_capacity_latents if compress_before else cache_start

        output_start = self._output_frames_before(stage_index)
        if stage_index == 0:
            decode_context = 0
            decoded_frames = (latent_count - 1) * self.temporal_stride + 1
            drop_frames = 0
        elif stage_index < prefix_count:
            # Initialization can be split into arbitrarily many stages.  The
            # temporal VAE only needs the same three-latent history used by the
            # steady path; bounding the context avoids repeatedly decoding the
            # complete prefix for a 1+1+1+1+1+1 bootstrap.
            generated_before = sum(self.initialization_latents[:stage_index])
            decode_context = min(
                generated_before,
                self.steady_decode_context_latents,
            )
            decoded_latents = decode_context + latent_count
            decoded_frames = (decoded_latents - 1) * self.temporal_stride + 1
            # Every latent after the very first contributes temporal_stride
            # newly emitted frames.  Everything else is VAE history.
            emitted_frames = latent_count * self.temporal_stride
            drop_frames = decoded_frames - emitted_frames
        else:
            decode_context = self.steady_decode_context_latents
            decoded_latents = decode_context + latent_count
            decoded_frames = (decoded_latents - 1) * self.temporal_stride + 1
            drop_frames = self.steady_decode_drop_frames

        emitted_frames = decoded_frames - drop_frames
        return ChunkStage(
            index=stage_index,
            role=role,
            latent_count=latent_count,
            generated_latents=HalfOpenRange(generated_start, generated_start + latent_count),
            output_frames=HalfOpenRange(output_start, output_start + emitted_frames),
            cache_write_latents=HalfOpenRange(cache_start, cache_end),
            cache_valid_latents=HalfOpenRange(0, valid_end),
            compress_before=compress_before,
            decode_context_latents=decode_context,
            decoded_frame_count=decoded_frames,
            drop_decoded_frames=drop_frames,
            cache_valid_before_latents=valid_before,
        )

    def stages(self, count: int) -> Tuple[ChunkStage, ...]:
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("stage count must be a non-negative integer")
        return tuple(self.stage(index) for index in range(count))

    def iter_stages(self, start: int = 0) -> Iterator[ChunkStage]:
        self._validate_stage_index(start)
        index = start
        while True:
            yield self.stage(index)
            index += 1

    def latent_counts(self, count: int) -> Tuple[int, ...]:
        return tuple(stage.latent_count for stage in self.stages(count))

    def frame_counts(self, count: int) -> Tuple[int, ...]:
        return tuple(stage.frame_count for stage in self.stages(count))

    def to_cache_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "initialization_latents": list(self.initialization_latents),
            "steady_latents": self.steady_latents,
            "initial_cache_latents": self.initial_cache_latents,
            "cache_capacity_latents": self.cache_capacity_latents,
            "temporal_stride": self.temporal_stride,
            "steady_decode_context_latents": self.steady_decode_context_latents,
            "steady_decode_drop_frames": self.steady_decode_drop_frames,
        }

    def to_dict(self, stage_count: int = 3) -> dict[str, object]:
        return {
            **self.to_cache_dict(),
            "steady_fills_per_cycle": self.steady_fills_per_cycle,
            "compression_start_stage_index": self.compression_start_stage_index,
            "compression_start_generated_latent": self.compression_start_generated_latent,
            "compression_start_output_frame": self.compression_start_output_frame,
            "warmup_latent_shapes": list(self.warmup_latent_shapes),
            "stages": [stage.to_dict() for stage in self.stages(stage_count)],
        }

    def _output_frames_before(self, stage_index: int) -> int:
        if stage_index == 0:
            return 0
        generated_latents = sum(self.initialization_latents)
        if stage_index < len(self.initialization_latents):
            generated_latents = sum(self.initialization_latents[:stage_index])
        else:
            generated_latents += (stage_index - len(self.initialization_latents)) * self.steady_latents
        return (generated_latents - 1) * self.temporal_stride + 1

    @staticmethod
    def _validate_stage_index(stage_index: int) -> None:
        if isinstance(stage_index, bool) or not isinstance(stage_index, int) or stage_index < 0:
            raise ValueError("stage index must be a non-negative integer")


NATIVE_CHUNK_PLAN = ChunkPlan(name="native", initialization_latents=(6,))
MICRO_CHUNK_PLAN = ChunkPlan(name="micro", initialization_latents=(1, 5))
# Low-latency steady streaming.  The ConvKV memory requires a 14-latent cache,
# so instead of shrinking the cache these plans fill its [6, 14) tail in two
# (K=4, 0.8 s of video) or four (K=2, 0.4 s) stages and compress once per
# cycle.  The 1+5 bootstrap is unchanged.
MICRO_STEADY4_CHUNK_PLAN = ChunkPlan(
    name="micro_steady4", initialization_latents=(1, 5), steady_latents=4
)
MICRO_STEADY2_CHUNK_PLAN = ChunkPlan(
    name="micro_steady2", initialization_latents=(1, 5), steady_latents=2
)
# Every stage is 1 latent.  First decode is 1 frame; later stages emit 4.
# Init fills the 6-slot prefix as six 1s so ConvKV stays 14.
MICRO_STEADY1_CHUNK_PLAN = ChunkPlan(
    name="micro_steady1",
    initialization_latents=(1, 1, 1, 1, 1, 1),
    steady_latents=1,
)
SIX_MICRO_CHUNK_PLAN = ChunkPlan(
    name="six_micro",
    initialization_latents=(1, 1, 1, 1, 1, 1),
)
STREAM_ONE_CHUNK_PLAN = ChunkPlan(
    name="stream_one",
    initialization_latents=(1, 1, 1, 1, 1, 1),
    steady_latents=1,
    cache_capacity_latents=7,
)
ONE_TWO_THREE_CHUNK_PLAN = ChunkPlan(
    name="one_two_three",
    initialization_latents=(1, 2, 3),
    steady_latents=2,
    cache_capacity_latents=8,
)
ONE_THREE_TWO_CHUNK_PLAN = ChunkPlan(
    name="one_three_two",
    initialization_latents=(1, 3, 2),
    steady_latents=3,
    cache_capacity_latents=9,
)
CHUNK_PLANS: Mapping[str, ChunkPlan] = MappingProxyType(
    {
        "native": NATIVE_CHUNK_PLAN,
        "micro": MICRO_CHUNK_PLAN,
        "micro_steady4": MICRO_STEADY4_CHUNK_PLAN,
        "micro_steady2": MICRO_STEADY2_CHUNK_PLAN,
        "micro_steady1": MICRO_STEADY1_CHUNK_PLAN,
        "six_micro": SIX_MICRO_CHUNK_PLAN,
        "stream_one": STREAM_ONE_CHUNK_PLAN,
        "one_two_three": ONE_TWO_THREE_CHUNK_PLAN,
        "one_three_two": ONE_THREE_TWO_CHUNK_PLAN,
    }
)
WARMUP_LATENT_SHAPES = tuple(
    sorted({shape for plan in CHUNK_PLANS.values() for shape in plan.warmup_latent_shapes})
)


def get_chunk_plan(name: str) -> ChunkPlan:
    try:
        return CHUNK_PLANS[name.strip().lower()]
    except (AttributeError, KeyError) as exc:
        raise KeyError(f"unknown LiveAct chunk plan: {name!r}") from exc
