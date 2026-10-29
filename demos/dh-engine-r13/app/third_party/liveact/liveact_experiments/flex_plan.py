"""Opt-in, whole-inference-block schedules with bounded ConvKV spill.

The legacy V plan is deliberately returned unchanged for 1,5,2. New plans
use the same learned 14-to-6 compressor, retaining overflow after slot 14.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .chunk_plan import ChunkPlan, ChunkStage, HalfOpenRange, get_chunk_plan

SUPPORTED_SCHEDULES = ((1, 2), (1, 5, 2), (1, 2, 4), (1, 1, 2, 4))


def normalize_chunk_schedule(value):
    if value is None or value == "":
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
        try:
            value = json.loads(value) if value.startswith("[") else [int(x.strip()) for x in value.split(",")]
        except (ValueError, TypeError) as exc:
            raise ValueError("chunk_schedule must be an integer array or comma-separated integers") from exc
    if not isinstance(value, (list, tuple)) or not value or any(type(x) is not int or x <= 0 for x in value):
        raise ValueError("chunk_schedule must contain positive integers")
    result = list(value)
    while len(result) > 1 and result[-1] == result[-2]:
        result.pop()
    result = tuple(result)
    if result not in SUPPORTED_SCHEDULES:
        raise ValueError("supported chunk schedules: 1,2; 1,5,2; 1,2,4; 1,1,2,4 (last size repeats)")
    return result


def validate_flexible_variant(plan, variant, world_size=1):
    if not getattr(plan, "is_flexible", False):
        return
    if (variant.code != "V" or variant.denoise_steps != 2 or world_size != 1
            or variant.roi_mode != "full" or variant.background_lock):
        raise ValueError("flex chunk schedules require V, two steps, full frame and one WAN rank")


def resolve_chunk_plan(schedule=None, variant=None):
    if variant is None:
        from .variants import get_variant
        variant = get_variant("V")
    elif isinstance(variant, str):
        from .variants import get_variant
        variant = get_variant(variant)
    normalized = normalize_chunk_schedule(schedule)
    if normalized is None:
        return get_chunk_plan(variant.chunk_plan)
    if variant.code != "V":
        raise ValueError("chunk_schedule overrides are supported only for variant V")
    if normalized == (1, 5, 2):
        return get_chunk_plan("micro_steady2")
    if normalized == (1, 1, 2, 4):
        # Four-latent steady writes cannot go directly from absolute slot 12
        # to 16: the cache has 15 slots, while the learned compressor requires
        # a complete 14-latent prefix.  Fill 12→14 with a two-latent bridge,
        # then compress 14→6 and continue with aligned four-latent writes.
        return FlexChunkPlan((1, 1, 2, 4, 4, 2, 4))
    plan = FlexChunkPlan(normalized)
    validate_flexible_variant(plan, variant, variant.world_size)
    return plan


@dataclass(frozen=True)
class FlexChunkPlan:
    schedule: tuple[int, ...]
    is_flexible = True
    initial_cache_latents = 6
    cache_capacity_latents = 15
    temporal_stride = 4
    steady_decode_context_latents = 3
    steady_decode_drop_frames = 9
    condition_frames = 57

    def __post_init__(self):
        if self.schedule not in ((1, 2), (1, 2, 4), (1, 1, 2, 4, 4, 2, 4)):
            raise ValueError("unsupported flex schedule")

    @property
    def name(self):
        return "flex-v1-" + "-".join(map(str, self.schedule))

    @property
    def steady_latents(self):
        return self.schedule[-1]

    @property
    def initialization_latents(self):
        values = []
        while sum(values) < 6:
            values.append(self.latent_count(len(values)))
        return tuple(values)

    @property
    def steady_fills_per_cycle(self):
        return 8 // self.steady_latents

    @property
    def warmup_latent_shapes(self):
        return tuple(dict.fromkeys(self.schedule))

    def latent_count(self, index):
        ChunkPlan._validate_stage_index(index)
        return self.schedule[min(index, len(self.schedule) - 1)]

    def generated_before(self, index):
        return sum(self.schedule[:index]) + max(0, index - len(self.schedule)) * self.steady_latents

    def stage(self, index):
        ChunkPlan._validate_stage_index(index)
        start = self.generated_before(index)
        count = self.latent_count(index)
        previous_start = self.generated_before(max(0, index - 1))
        cycles = max(0, (start - 14) // 8 + 1)
        previous_cycles = max(0, (previous_start - 14) // 8 + 1)
        write = start - 8 * cycles
        context = min(start, 3)
        decoded = (context + count - 1) * 4 + 1
        emitted = (count - 1) * 4 + 1 if index == 0 else count * 4
        output_start = max(0, (start - 1) * 4 + 1)
        role = "initial" if index == 0 else ("initial_completion" if index < len(self.initialization_latents) else "steady")
        return ChunkStage(index, role, count, HalfOpenRange(start, start + count),
                          HalfOpenRange(output_start, output_start + emitted),
                          HalfOpenRange(write, write + count), HalfOpenRange(0, write + count),
                          cycles > previous_cycles, context, decoded, decoded - emitted,
                          start - 8 * previous_cycles)

    stages = ChunkPlan.stages
    latent_counts = ChunkPlan.latent_counts
    frame_counts = ChunkPlan.frame_counts
    iter_stages = ChunkPlan.iter_stages
    _validate_stage_index = staticmethod(ChunkPlan._validate_stage_index)

    @property
    def compression_start_stage_index(self):
        return next(i for i in range(16) if self.stage(i).compress_before)

    @property
    def compression_start_generated_latent(self):
        return self.stage(self.compression_start_stage_index).generated_latents.start

    @property
    def compression_start_output_frame(self):
        return self.stage(self.compression_start_stage_index).output_frames.start

    def to_cache_dict(self):
        return {"name": self.name, "schedule": list(self.schedule), "repeat_last": True,
                "initialization_latents": list(self.initialization_latents),
                "steady_latents": self.steady_latents, "initial_cache_latents": 6,
                "cache_capacity_latents": 15, "temporal_stride": 4,
                "steady_decode_context_latents": 3, "steady_decode_drop_frames": 9,
                "noise_policy": "absolute-six-eight-v1", "compression_policy": "conv14to6-spill-v1",
                "condition_frames": 57, "is_flexible": True, "precompute_steps": 0}

    to_dict = ChunkPlan.to_dict


@dataclass
class RuntimeFlexChunkPlan:
    """Stateful flex plan which can insert short chunks at run-time.

    A burst is consumed only by stages which have not been materialized yet.
    This is important for a streaming worker: an already-started CUDA graph
    keeps its original shape, while the next safe chunk boundary may use
    ``1,4``, ``1,2``, ``2,2`` or ``2,4`` before returning to the configured
    steady size. ``1`` is only the first mouth picture (4 frames / 0.2 s);
    the following stage goes back to a size the overlap pipeline can sustain.
    """

    base: FlexChunkPlan
    _counts: list[int] = field(default_factory=list)
    _burst: list[int] = field(default_factory=list)
    is_flexible = True

    def __getattr__(self, name):
        # deepcopy probes special methods before restoring dataclass fields.
        # Accessing self.base via this hook recursively probes an absent base.
        return getattr(object.__getattribute__(self, "base"), name)

    def request_burst(self, counts=(2, 2)):
        values = [int(value) for value in counts]
        if values not in ([1, 2], [1, 4], [2, 2], [2, 4]):
            raise ValueError("runtime chunk burst must be 1,2, 1,4, 2,2 or 2,4")
        # Do not replace a pending tail after a notification arrives mid-burst.
        # Permit one extra burst, but bound repeated notifications.
        if not self._burst:
            self._burst[:] = values
        elif len(self._burst) == 1:
            self._burst.extend(values)

    def latent_count(self, index):
        ChunkPlan._validate_stage_index(index)
        while len(self._counts) <= index:
            next_index = len(self._counts)
            if next_index < len(self.base.initialization_latents):
                count = self.base.latent_count(next_index)
            elif self._burst:
                count = self._burst[0]
                start = sum(self._counts)
                cycles = max(0, (start - 14) // 8 + 1)
                write = start - 8 * cycles
                if write + count > self.cache_capacity_latents:
                    # At some insertion phases, a requested 4 needs one more
                    # 2 before the cache can compress. Keep the 4 queued.
                    # A 1 that cannot be placed is dropped; emitting another
                    # 1 would spin the queue.
                    if count <= 1:
                        self._burst.pop(0)
                    count = 2
                else:
                    self._burst.pop(0)
            else:
                count = self.base.steady_latents
                start = sum(self._counts)
                cycles = max(0, (start - 14) // 8 + 1)
                write = start - 8 * cycles
                if write + count > self.cache_capacity_latents:
                    # Bridge an odd write phase before the next compression.
                    count = 2
            self._counts.append(count)
        return self._counts[index]

    def generated_before(self, index):
        ChunkPlan._validate_stage_index(index)
        if index:
            self.latent_count(index - 1)
        return sum(self._counts[:index])

    def preview_stage(self, index):
        """Inspect a prospective stage without consuming a pending burst."""
        preview = RuntimeFlexChunkPlan(self.base, list(self._counts), list(self._burst))
        return preview.stage(index)

    def stage(self, index):
        ChunkPlan._validate_stage_index(index)
        start = self.generated_before(index)
        count = self.latent_count(index)
        previous_start = self.generated_before(max(0, index - 1))
        cycles = max(0, (start - 14) // 8 + 1)
        previous_cycles = max(0, (previous_start - 14) // 8 + 1)
        write = start - 8 * cycles
        if write + count > self.cache_capacity_latents:
            raise RuntimeError(
                f"runtime chunk crosses KV capacity: start={start} count={count} write={write}"
            )
        context = min(start, self.steady_decode_context_latents)
        decoded = (context + count - 1) * self.temporal_stride + 1
        emitted = (count - 1) * self.temporal_stride + 1 if index == 0 else count * self.temporal_stride
        output_start = max(0, (start - 1) * self.temporal_stride + 1)
        role = "initial" if index == 0 else (
            "initial_completion" if index < len(self.base.initialization_latents) else "steady"
        )
        return ChunkStage(
            index, role, count, HalfOpenRange(start, start + count),
            HalfOpenRange(output_start, output_start + emitted),
            HalfOpenRange(write, write + count), HalfOpenRange(0, write + count),
            cycles > previous_cycles, context, decoded, decoded - emitted,
            start - 8 * previous_cycles,
        )

    stages = ChunkPlan.stages
    latent_counts = ChunkPlan.latent_counts
    frame_counts = ChunkPlan.frame_counts
    iter_stages = ChunkPlan.iter_stages

    def to_cache_dict(self):
        return {**self.base.to_cache_dict(), "runtime_burst": [2, 2],
                "runtime_burst_options": [[1, 2], [1, 4], [2, 2], [2, 4]]}

    to_dict = ChunkPlan.to_dict


def noise_segments(start, count, seed):
    """Canonical absolute blocks: [0,6), [6,14), [14,22), ... ."""
    if start < 0 or count <= 0:
        raise ValueError("invalid noise interval")
    end = start + count
    while start < end:
        block_start = 0 if start < 6 else 6 + ((start - 6) // 8) * 8
        block_size = 6 if block_start == 0 else 8
        take_end = min(end, block_start + block_size)
        yield (int(seed) + block_start * 104729, block_size, start - block_start, take_end - block_start)
        start = take_end


def compact_kv_memory(k_cache, v_cache, frame_tokens, valid_before, compress_k, compress_v):
    """Compress old slots before writing current K/V; preserve every spill token.

    Tensor operations are duck typed so the actual mutation can be tested with
    NumPy on CPU. Learned compress_k/v are the existing model operations.
    """
    if valid_before < 14 * frame_tokens or valid_before > k_cache.shape[1]:
        raise ValueError("ConvKV compression requires a complete valid 14-latent prefix")
    import os as _os
    import torch as _torch
    _debug = _os.environ.get('LIVEACT_COMPACT_DEBUG') == '1'

    def _mark(tag):
        if _debug:
            _torch.cuda.synchronize()
            print(f'[compact] {tag} valid_before={valid_before} '
                  f'frame={frame_tokens} shape={tuple(k_cache.shape)}', flush=True)

    spill_start = 14 * frame_tokens
    for cache, compress in ((k_cache, compress_k), (v_cache, compress_v)):
        spill = cache[:, spill_start:valid_before]
        spill = spill.clone() if hasattr(spill, "clone") else spill.copy()
        _mark(f'spill {tuple(spill.shape)}')
        cache[:, 2 * frame_tokens:3 * frame_tokens] = compress(cache[:, 2 * frame_tokens:7 * frame_tokens])
        _mark('compress 2..7')
        cache[:, 3 * frame_tokens:4 * frame_tokens] = compress(cache[:, 7 * frame_tokens:12 * frame_tokens])
        _mark('compress 7..12')
        cache[:, 4 * frame_tokens:6 * frame_tokens] = cache[:, 12 * frame_tokens:14 * frame_tokens]
        _mark('move 12..14')
        cache[:, 6 * frame_tokens:6 * frame_tokens + valid_before - spill_start] = spill
        _mark('write spill')
