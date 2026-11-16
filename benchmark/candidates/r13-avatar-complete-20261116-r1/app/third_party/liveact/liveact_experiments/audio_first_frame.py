"""Contracts for the isolated first-frame audio-sensitivity experiment.

The production LiveAct path deliberately mutes the audio residual for the
first latent.  These small, Torch-free helpers make that behavior explicit and
define opt-in controls without pretending that future *video* latents were
computed.  In every look-ahead control the video query remains one latent;
only projected audio K/V contexts are gathered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence, Tuple

from .chunk_plan import ChunkPlan


LEGACY_MUTED = "legacy-muted"
UNMUTED_SINGLE = "unmuted-single"
UNMUTED_SHORT_LOOKAHEAD = "unmuted-short-lookahead"
UNMUTED_LOOKAHEAD4 = "unmuted-lookahead4"
T1_CONTROL = "t1-control"
T1_UNMUTED_SINGLE = "t1-unmuted-single"
T1_UNMUTED_SHORT_LOOKAHEAD = "t1-unmuted-short-lookahead"
T4_FULL_SLICE1 = "t4-full-slice1"
T1_AUDIO_KV4 = "t1-audio-kv4"

AUDIO_CONTEXT_BOUNDARY_POLICY = "clamp-repeat-to-[0,last]"

# Kept outside CHUNK_PLANS so ordinary workers do not compile or warm T=2/T=4.
# The first T=4 stage represents 13 video frames.  The T=2 completion decodes
# the six-latent bootstrap and drops those 13 frames, emitting the remaining 8;
# the cumulative bootstrap timeline is therefore still 21 frames.
T4_SLICE1_CHUNK_PLAN = ChunkPlan(
    name=T4_FULL_SLICE1,
    initialization_latents=(4, 2),
)


@dataclass(frozen=True)
class FirstFrameVideoContextSpec:
    """How many video latents the DiT evaluates before the first JPEG."""

    name: str
    dit_query_latents: int
    first_jpeg_decode_latents: int
    full_chunk_decode_latents: int
    chunk_plan: str
    audio_mode: str
    video_kv_source: str
    description: str

    def __post_init__(self) -> None:
        if self.dit_query_latents <= 0:
            raise ValueError("dit_query_latents must be positive")
        if self.first_jpeg_decode_latents != 1:
            raise ValueError("the first JPEG must decode exactly one latent")
        if self.full_chunk_decode_latents < self.first_jpeg_decode_latents:
            raise ValueError("full chunk cannot be shorter than the first JPEG slice")
        if self.full_chunk_decode_latents > self.dit_query_latents:
            raise ValueError("cannot decode video latents that DiT did not evaluate")
        get_first_frame_audio_spec(self.audio_mode)

    @property
    def computes_future_video_latents_before_jpeg(self) -> bool:
        return self.dit_query_latents > 1

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["computes_future_video_latents_before_jpeg"] = (
            self.computes_future_video_latents_before_jpeg
        )
        audio_spec = get_first_frame_audio_spec(self.audio_mode)
        resolved_stage0_indices = tuple(max(0, offset) for offset in audio_spec.context_offsets)
        payload["audio_context_offsets"] = list(audio_spec.context_offsets)
        payload["stage0_resolved_audio_context_indices"] = list(
            resolved_stage0_indices
        )
        payload["audio_context_boundary_policy"] = AUDIO_CONTEXT_BOUNDARY_POLICY
        payload["stage0_repeats_boundary_context"] = (
            len(set(resolved_stage0_indices)) != len(resolved_stage0_indices)
        )
        return payload


@dataclass(frozen=True)
class FirstFrameAudioSpec:
    """One diagnostic-only first-frame audio policy.

    ``context_offsets`` index projected audio-latent contexts relative to each
    video query.  They never create video Q, K/V, or FFN tokens.  The policy is
    applied only when ``start_f == 0`` and the query has exactly one latent;
    later chunks retain the checkpoint's one-audio-context-per-query behavior.
    """

    name: str
    unmute_first_frame: bool
    context_offsets: Tuple[int, ...]
    description: str

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("first-frame audio mode must have a name")
        if not isinstance(self.unmute_first_frame, bool):
            raise TypeError("unmute_first_frame must be bool")
        if not self.context_offsets:
            raise ValueError("context_offsets must not be empty")
        if tuple(sorted(set(self.context_offsets))) != self.context_offsets:
            raise ValueError("context_offsets must be unique and increasing")
        if 0 not in self.context_offsets:
            raise ValueError("context_offsets must include the current audio context")

    @property
    def projected_audio_context_count(self) -> int:
        return len(self.context_offsets)

    @property
    def adds_video_tokens(self) -> bool:
        """This experiment is audio-only by construction."""

        return False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["context_offsets"] = list(self.context_offsets)
        payload["projected_audio_context_count"] = self.projected_audio_context_count
        payload["context_boundary_policy"] = AUDIO_CONTEXT_BOUNDARY_POLICY
        payload["adds_video_tokens"] = False
        payload["scope"] = "stage0-one-latent-only"
        return payload


_FIRST_FRAME_AUDIO_SPECS = {
    LEGACY_MUTED: FirstFrameAudioSpec(
        name=LEGACY_MUTED,
        unmute_first_frame=False,
        context_offsets=(0,),
        description=(
            "Checkpoint-compatible control: compute one projected audio context, "
            "then zero the first-latent audio residual."
        ),
    ),
    UNMUTED_SINGLE: FirstFrameAudioSpec(
        name=UNMUTED_SINGLE,
        unmute_first_frame=True,
        context_offsets=(0,),
        description=(
            "Ablation control: retain the checkpoint's single projected audio "
            "context but stop zeroing its first-latent residual."
        ),
    ),
    UNMUTED_SHORT_LOOKAHEAD: FirstFrameAudioSpec(
        name=UNMUTED_SHORT_LOOKAHEAD,
        unmute_first_frame=True,
        context_offsets=(-1, 0, 1),
        description=(
            "Boundary-centered short look-ahead control: request projected "
            "audio contexts -1, 0, and +1.  At absolute t=0 no negative "
            "history exists, so clamp-repeat resolves them to [0, 0, 1].  "
            "Video Q/K/V/FFN remains T=1."
        ),
    ),
    UNMUTED_LOOKAHEAD4: FirstFrameAudioSpec(
        name=UNMUTED_LOOKAHEAD4,
        unmute_first_frame=True,
        context_offsets=(0, 1, 2, 3),
        description=(
            "Experimental Q=1 control: the first video query attends to four "
            "projected audio-latent contexts (current plus three look-ahead); "
            "no future video Q/K/V/FFN tokens are evaluated."
        ),
    ),
}

FIRST_FRAME_AUDIO_SPECS: Mapping[str, FirstFrameAudioSpec] = MappingProxyType(
    _FIRST_FRAME_AUDIO_SPECS
)


def get_first_frame_audio_spec(name: str | None) -> FirstFrameAudioSpec:
    """Resolve an explicit policy; ``None`` is the zero-change legacy path."""

    normalized = LEGACY_MUTED if name is None else str(name).strip().lower()
    try:
        return FIRST_FRAME_AUDIO_SPECS[normalized]
    except KeyError as exc:
        choices = ", ".join(FIRST_FRAME_AUDIO_SPECS)
        raise ValueError(
            f"unknown first-frame audio mode {name!r}; choose one of: {choices}"
        ) from exc


_FIRST_FRAME_VIDEO_CONTEXT_SPECS = {
    T1_CONTROL: FirstFrameVideoContextSpec(
        name=T1_CONTROL,
        dit_query_latents=1,
        first_jpeg_decode_latents=1,
        full_chunk_decode_latents=1,
        chunk_plan="micro",
        audio_mode=LEGACY_MUTED,
        video_kv_source="current-video-latent-only",
        description="Current one-latent first-frame control.",
    ),
    T1_UNMUTED_SINGLE: FirstFrameVideoContextSpec(
        name=T1_UNMUTED_SINGLE,
        dit_query_latents=1,
        first_jpeg_decode_latents=1,
        full_chunk_decode_latents=1,
        chunk_plan="micro",
        audio_mode=UNMUTED_SINGLE,
        video_kv_source="current-video-latent-plus-one-projected-audio-context",
        description=(
            "Keep video Q/K/V/FFN at T=1 and retain exactly one projected "
            "audio context; only stop zeroing the first-latent audio residual."
        ),
    ),
    T1_UNMUTED_SHORT_LOOKAHEAD: FirstFrameVideoContextSpec(
        name=T1_UNMUTED_SHORT_LOOKAHEAD,
        dit_query_latents=1,
        first_jpeg_decode_latents=1,
        full_chunk_decode_latents=1,
        chunk_plan="micro",
        audio_mode=UNMUTED_SHORT_LOOKAHEAD,
        video_kv_source=(
            "current-video-latent-plus-boundary-replicated-short-audio-contexts"
        ),
        description=(
            "Keep video Q/K/V/FFN at T=1 and request centered audio offsets "
            "[-1,0,1].  At absolute t=0 clamp-repeat maps the unavailable "
            "negative history to contexts [0,0,1], separately from audio-KV4."
        ),
    ),
    T4_FULL_SLICE1: FirstFrameVideoContextSpec(
        name=T4_FULL_SLICE1,
        dit_query_latents=4,
        first_jpeg_decode_latents=1,
        full_chunk_decode_latents=4,
        chunk_plan=T4_FULL_SLICE1,
        audio_mode=LEGACY_MUTED,
        video_kv_source="four-current-video-latents-noncausal-within-current-chunk",
        description=(
            "Run full DiT Q/K/V/FFN at T=4, then decode latent[0:1] for the "
            "first JPEG before separately decoding the full T=4 chunk.  The current "
            "implementation has no causal self-attention mask, so query 0 can read "
            "the other three current-chunk video K/V tokens."
        ),
    ),
    T1_AUDIO_KV4: FirstFrameVideoContextSpec(
        name=T1_AUDIO_KV4,
        dit_query_latents=1,
        first_jpeg_decode_latents=1,
        full_chunk_decode_latents=1,
        chunk_plan="micro",
        audio_mode=UNMUTED_LOOKAHEAD4,
        video_kv_source="current-video-latent-plus-four-projected-audio-contexts",
        description=(
            "Keep video Q/K/V/FFN at T=1 and expand only audio cross-attention "
            "K/V to contexts 0-3.  This is not a claim of cached future video K/V."
        ),
    ),
}

FIRST_FRAME_VIDEO_CONTEXT_SPECS: Mapping[str, FirstFrameVideoContextSpec] = (
    MappingProxyType(_FIRST_FRAME_VIDEO_CONTEXT_SPECS)
)


def get_first_frame_video_context_spec(name: str | None) -> FirstFrameVideoContextSpec:
    normalized = T1_CONTROL if name is None else str(name).strip().lower()
    try:
        return FIRST_FRAME_VIDEO_CONTEXT_SPECS[normalized]
    except KeyError as exc:
        choices = ", ".join(FIRST_FRAME_VIDEO_CONTEXT_SPECS)
        raise ValueError(
            f"unknown first-frame video context mode {name!r}; choose one of: {choices}"
        ) from exc


def first_frame_decode_ranges(name: str | None) -> dict[str, tuple[int, int]]:
    spec = get_first_frame_video_context_spec(name)
    return {
        "first_jpeg": (0, spec.first_jpeg_decode_latents),
        "full_chunk": (0, spec.full_chunk_decode_latents),
    }


def get_video_context_chunk_plan(name: str | None) -> ChunkPlan:
    spec = get_first_frame_video_context_spec(name)
    if spec.name == T4_FULL_SLICE1:
        return T4_SLICE1_CHUNK_PLAN
    # Import lazily to make it unmistakable that the experimental plan is not
    # registered in the ordinary warmup matrix.
    from .chunk_plan import MICRO_CHUNK_PLAN

    return MICRO_CHUNK_PLAN


def select_first_and_full_decode_latents(latent: Any, name: str | None) -> tuple[Any, Any]:
    """Return views into one unchanged DiT output for first/full VAE passes.

    This helper never calls the denoiser.  In the T=4 arm both slices therefore
    provably originate from the same Wan output: ``[:, 0:1]`` for the first
    JPEG and ``[:, 0:4]`` for the later full-chunk decode.
    """

    spec = get_first_frame_video_context_spec(name)
    try:
        latent_count = int(latent.shape[1])
    except (AttributeError, IndexError, TypeError) as exc:
        raise TypeError("latent must expose a [batch, time, ...] shape") from exc
    if latent_count < spec.full_chunk_decode_latents:
        raise ValueError(
            f"{spec.name} requires {spec.full_chunk_decode_latents} DiT latents, "
            f"received {latent_count}"
        )
    first = latent[:, : spec.first_jpeg_decode_latents]
    full = latent[:, : spec.full_chunk_decode_latents]
    return first, full


def resolve_stage_audio_policy(
    mode: str | None,
    *,
    start_f: int,
    query_latents: int,
) -> tuple[bool, tuple[int, ...] | None]:
    """Return ``(unmute, offsets)`` for one model call.

    ``None`` offsets select the original contiguous one-context slice in the
    attention kernel.  This keeps the normal path byte-for-byte simple and
    avoids gather/index tensors unless the experimental look-ahead is active.
    """

    if isinstance(start_f, bool) or not isinstance(start_f, int) or start_f < 0:
        raise ValueError("start_f must be a non-negative integer")
    if (
        isinstance(query_latents, bool)
        or not isinstance(query_latents, int)
        or query_latents <= 0
    ):
        raise ValueError("query_latents must be a positive integer")
    spec = get_first_frame_audio_spec(mode)
    if start_f != 0 or query_latents != 1:
        return False, None
    offsets = None if spec.context_offsets == (0,) else spec.context_offsets
    return spec.unmute_first_frame, offsets


def audio_context_index_plan(
    *,
    encoder_latents: int,
    query_start: int,
    query_latents: int,
    offsets: Sequence[int],
) -> tuple[tuple[int, ...], ...]:
    """Build clamp-repeated projected-audio K/V indices for each video query.

    Negative history does not exist at absolute t=0.  Rather than fabricating
    it, the experimental centered control uses the same boundary replication
    convention as a clamped temporal signal: ``(-1, 0, 1) -> (0, 0, 1)``.
    Duplicate indices are intentional and remain visible in diagnostics.
    """

    for name, value, allow_zero in (
        ("encoder_latents", encoder_latents, False),
        ("query_start", query_start, True),
        ("query_latents", query_latents, False),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer")
        if value < 0 or (not allow_zero and value == 0):
            raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'}")
    normalized_offsets = tuple(offsets)
    if not normalized_offsets:
        raise ValueError("offsets must not be empty")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in normalized_offsets):
        raise TypeError("offsets must contain integers")
    if tuple(sorted(set(normalized_offsets))) != normalized_offsets:
        raise ValueError("offsets must be unique and increasing")

    last = encoder_latents - 1
    return tuple(
        tuple(min(last, max(0, query_start + query_index + offset)) for offset in normalized_offsets)
        for query_index in range(query_latents)
    )


def describe_first_query_audio_path(
    mode: str | None = None,
    *,
    projected_context_tokens: int = 32,
    encoder_latents: int = 14,
    video_query_latents: int = 1,
    video_self_attention_is_causal: bool = False,
) -> dict[str, Any]:
    """Return an auditable description of the stage-0 first-query path."""

    if projected_context_tokens <= 0:
        raise ValueError("projected_context_tokens must be positive")
    if (
        isinstance(video_query_latents, bool)
        or not isinstance(video_query_latents, int)
        or video_query_latents <= 0
    ):
        raise ValueError("video_query_latents must be a positive integer")
    if not isinstance(video_self_attention_is_causal, bool):
        raise TypeError("video_self_attention_is_causal must be bool")
    spec = get_first_frame_audio_spec(mode)
    indices = audio_context_index_plan(
        encoder_latents=encoder_latents,
        query_start=0,
        query_latents=1,
        offsets=spec.context_offsets,
    )[0]
    return {
        "mode": spec.to_dict(),
        "video_query_latents": video_query_latents,
        "video_future_latents_computed": video_query_latents - 1,
        "video_self_attention_is_causal": video_self_attention_is_causal,
        "first_query_can_read_later_current_chunk_video_tokens": bool(
            video_query_latents > 1 and not video_self_attention_is_causal
        ),
        "first_query_may_receive_indirect_future_audio_in_later_blocks": bool(
            video_query_latents > 1 and not video_self_attention_is_causal
        ),
        "get_audio_emb_wav2vec_indices_for_frame0": [0, 0, 0, 1, 2],
        "audio_projection_branch": "first_frame/proj1",
        "projected_audio_latent_indices": list(indices),
        "requested_audio_context_offsets": list(spec.context_offsets),
        "audio_context_boundary_policy": AUDIO_CONTEXT_BOUNDARY_POLICY,
        "negative_history_unavailable_at_absolute_start": any(
            offset < 0 for offset in spec.context_offsets
        ),
        "projected_audio_context_indices_have_repeats": (
            len(set(indices)) != len(indices)
        ),
        "context_tokens_per_projected_latent": projected_context_tokens,
        "first_query_kv_tokens": projected_context_tokens * len(indices),
        "legacy_attention_slice": "encoder_hidden_states[start_f:start_f+B]",
        "legacy_start_f": 0,
        "legacy_end_f_exclusive": 1,
        "legacy_query_batch_B": 1,
        "full_53_frame_window_projected_audio_latents": encoder_latents,
        "audio_residual_zeroed_after_attention": not spec.unmute_first_frame,
    }


__all__ = [
    "AUDIO_CONTEXT_BOUNDARY_POLICY",
    "FIRST_FRAME_AUDIO_SPECS",
    "FIRST_FRAME_VIDEO_CONTEXT_SPECS",
    "LEGACY_MUTED",
    "T1_AUDIO_KV4",
    "T1_CONTROL",
    "T1_UNMUTED_SHORT_LOOKAHEAD",
    "T1_UNMUTED_SINGLE",
    "T4_FULL_SLICE1",
    "T4_SLICE1_CHUNK_PLAN",
    "UNMUTED_LOOKAHEAD4",
    "UNMUTED_SHORT_LOOKAHEAD",
    "UNMUTED_SINGLE",
    "FirstFrameAudioSpec",
    "FirstFrameVideoContextSpec",
    "audio_context_index_plan",
    "describe_first_query_audio_path",
    "first_frame_decode_ranges",
    "get_first_frame_audio_spec",
    "get_first_frame_video_context_spec",
    "get_video_context_chunk_plan",
    "resolve_stage_audio_policy",
    "select_first_and_full_decode_latents",
]
