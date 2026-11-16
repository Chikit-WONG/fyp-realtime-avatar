"""Decision-complete definitions for canonical and follow-up experiments."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Tuple


THREE_STEP_TIMESTEPS = (1000.0, 937.5, 833.33333333, 0.0)
TWO_STEP_TIMESTEPS = (1000.0, 833.3333, 0.0)
ONE_STEP_TIMESTEPS = (1000.0, 0.0)
CACHE_KEY_NAMESPACE = "liveact-precompute-v1"
CANONICAL_VARIANT_CODES = tuple("RABCDEFGHI")
FOLLOWUP_VARIANT_CODES = tuple("JKLMNOPQSTUVW")
ALL_VARIANT_CODES = CANONICAL_VARIANT_CODES + FOLLOWUP_VARIANT_CODES


def _jsonable(value: Any) -> Any:
    """Return a canonical JSON-compatible representation.

    Cache keys must not depend on dict insertion order, tuple/list choice, or a
    platform-specific Path representation.  Unsupported objects fail loudly so
    that their unstable repr cannot accidentally become part of a cache key.
    """

    if is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)
    if hasattr(value, "to_cache_dict"):
        value = value.to_cache_dict()
    elif hasattr(value, "to_dict") and not isinstance(value, Mapping):
        value = value.to_dict()
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("cache-key floats must be finite")
        return value
    raise TypeError(f"unsupported cache-key component: {type(value).__name__}")


def stable_cache_key(*, namespace: str = CACHE_KEY_NAMESPACE, **components: Any) -> str:
    """Hash named cache components using canonical UTF-8 JSON.

    The namespace is included in the hashed payload, so changing the cache
    contract can invalidate every old entry without changing call sites.
    """

    if not namespace:
        raise ValueError("cache-key namespace must not be empty")
    payload = {"namespace": namespace, "components": _jsonable(components)}
    encoded = json.dumps(
        payload,
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class PrecomputeCacheKey:
    """Inputs which make an avatar-precomputed denoising result reusable."""

    model_revision: str
    prompt: str
    seed: int
    resolution: Tuple[int, int]
    mask_revision: str
    chunk_plan: str

    def __post_init__(self) -> None:
        if not self.model_revision:
            raise ValueError("model_revision must not be empty")
        if not self.prompt:
            raise ValueError("prompt must not be empty")
        if len(self.resolution) != 2 or any(
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
            for value in self.resolution
        ):
            raise ValueError("resolution must be a positive (height, width) pair")
        if not self.mask_revision:
            raise ValueError("mask_revision must not be empty")
        if not self.chunk_plan:
            raise ValueError("chunk_plan must not be empty")

    def to_cache_dict(self) -> dict[str, Any]:
        return {
            "model_revision": self.model_revision,
            "prompt": self.prompt,
            "seed": self.seed,
            "resolution": list(self.resolution),
            "mask_revision": self.mask_revision,
            "chunk_plan": self.chunk_plan,
        }

    @property
    def digest(self) -> str:
        return stable_cache_key(**self.to_cache_dict())

    def __str__(self) -> str:
        return self.digest


@dataclass(frozen=True)
class VariantSpec:
    """One row in the controlled R-Q experiment matrix.

    Spatial scopes are explicit because H intentionally keeps full-image Q/FFN
    while compacting only K/V; I compacts Q, K/V, and FFN together.
    """

    code: str
    label: str
    description: str
    chunk_plan: str
    timesteps: Tuple[float, ...]
    world_size: int = 1
    kv_dtype: str = "fp8_e4m3fn"
    precompute_steps: int = 0
    audio_step_indices: Tuple[int, ...] = ()
    query_scope: str = "full"
    kv_scope: str = "full"
    ffn_scope: str = "full"
    background_lock: bool = False
    roi_strategy: str = "paired_bucket_v1"
    mask_profile: str = "semantic_v1"
    background_profile: str = "single_latent_v1"
    stage_scope_policy: str = "uniform"
    spatial_token_layout: str = "rectangular"

    def __post_init__(self) -> None:
        if len(self.code) != 1 or self.code not in ALL_VARIANT_CODES:
            raise ValueError(f"invalid experiment code: {self.code!r}")
        if self.chunk_plan not in {
            "native", "micro", "micro_steady4", "micro_steady2", "micro_steady1",
            "six_micro", "stream_one", "one_two_three", "one_three_two"
        }:
            raise ValueError(f"unknown chunk plan: {self.chunk_plan!r}")
        if len(self.timesteps) < 2:
            raise ValueError("timesteps must contain at least a start and an end")
        if any(left <= right for left, right in zip(self.timesteps, self.timesteps[1:])):
            raise ValueError("timesteps must be strictly decreasing")
        if self.timesteps[-1] != 0.0:
            raise ValueError("the final timestep must be zero")
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if not 0 <= self.precompute_steps <= self.denoise_steps:
            raise ValueError("precompute_steps must be within the denoise schedule")
        if len(set(self.audio_step_indices)) != len(self.audio_step_indices):
            raise ValueError("audio step indices must be unique")
        if any(index < 0 or index >= self.denoise_steps for index in self.audio_step_indices):
            raise ValueError("audio step index is outside the denoise schedule")
        valid_scopes = {"full", "person_roi"}
        if {self.query_scope, self.kv_scope, self.ffn_scope} - valid_scopes:
            raise ValueError("spatial scopes must be 'full' or 'person_roi'")
        if self.roi_strategy not in {
            "paired_bucket_v1",
            "independent_bucket_v2",
            "border_strip_v3",
            "indexed_token_v4",
        }:
            raise ValueError(f"unknown ROI strategy: {self.roi_strategy!r}")
        if self.mask_profile not in {
            "semantic_v1",
            "motion_safe_v2",
            "border_strip_v3",
            "indexed_compute_v4",
        }:
            raise ValueError(f"unknown mask profile: {self.mask_profile!r}")
        if self.background_profile not in {"single_latent_v1", "reference_video_v2"}:
            raise ValueError(f"unknown background profile: {self.background_profile!r}")
        if self.background_profile != "single_latent_v1" and not self.background_lock:
            raise ValueError("a non-legacy background profile requires background_lock")
        if self.stage_scope_policy not in {
            "uniform",
            "full_stage0_then_person_roi",
        }:
            raise ValueError(
                f"unknown stage scope policy: {self.stage_scope_policy!r}"
            )
        if self.spatial_token_layout not in {"rectangular", "indexed"}:
            raise ValueError(
                f"unknown spatial token layout: {self.spatial_token_layout!r}"
            )
        if self.spatial_token_layout == "indexed" and (
            self.world_size != 1
            or self.query_scope != "person_roi"
            or self.kv_scope != "person_roi"
            or self.ffn_scope != "person_roi"
            or not self.background_lock
        ):
            raise ValueError(
                "indexed tokens require single-card person ROI Q/K/V/FFN "
                "with background locking"
            )
        if self.stage_scope_policy == "full_stage0_then_person_roi" and (
            self.query_scope != "person_roi"
            or self.kv_scope != "person_roi"
            or self.ffn_scope != "person_roi"
        ):
            raise ValueError(
                "full_stage0_then_person_roi requires person ROI Q/K/V/FFN "
                "after stage 0"
            )

    @property
    def denoise_steps(self) -> int:
        return len(self.timesteps) - 1

    @property
    def online_steps(self) -> int:
        return self.denoise_steps - self.precompute_steps

    @property
    def online_step_indices(self) -> Tuple[int, ...]:
        return tuple(range(self.precompute_steps, self.denoise_steps))

    @property
    def forces_audio_on_every_online_step(self) -> bool:
        return set(self.online_step_indices).issubset(self.audio_step_indices)

    @property
    def uses_person_mask(self) -> bool:
        return self.background_lock or "person_roi" in {
            self.query_scope,
            self.kv_scope,
            self.ffn_scope,
        }

    @property
    def roi_mode(self) -> str:
        if self.query_scope == self.kv_scope == self.ffn_scope == "person_roi":
            return "indexed" if self.spatial_token_layout == "indexed" else "all"
        if (
            self.query_scope == self.ffn_scope == "full"
            and self.kv_scope == "person_roi"
        ):
            return "kv"
        return "full"

    def roi_mode_for_stage(self, stage_index: int) -> str:
        """Resolve the requested model scope before mask fallback is applied."""

        if isinstance(stage_index, bool) or not isinstance(stage_index, int):
            raise TypeError("stage_index must be an integer")
        if stage_index < 0:
            raise ValueError("stage_index must be non-negative")
        if (
            self.stage_scope_policy == "full_stage0_then_person_roi"
            and stage_index == 0
        ):
            return "full"
        return self.roi_mode

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "label": self.label,
            "description": self.description,
            "chunk_plan": self.chunk_plan,
            "timesteps": list(self.timesteps),
            "denoise_steps": self.denoise_steps,
            "world_size": self.world_size,
            "kv_dtype": self.kv_dtype,
            "precompute_steps": self.precompute_steps,
            "online_steps": self.online_steps,
            "audio_step_indices": list(self.audio_step_indices),
            "query_scope": self.query_scope,
            "kv_scope": self.kv_scope,
            "ffn_scope": self.ffn_scope,
            "background_lock": self.background_lock,
            "roi_strategy": self.roi_strategy,
            "mask_profile": self.mask_profile,
            "background_profile": self.background_profile,
            "stage_scope_policy": self.stage_scope_policy,
            "spatial_token_layout": self.spatial_token_layout,
        }


def prepared_step_cache_key(base: PrecomputeCacheKey, variant: VariantSpec) -> str:
    """Return a shape-safe key for a GPU-resident precomputed denoise step.

    ``PrecomputeCacheKey`` remains the reusable static-avatar key documented by
    the experiment protocol.  A denoised latent additionally depends on the
    execution variant: F/G/H/I share a chunk plan, but do not share spatial
    scopes or background semantics.
    """
    if not isinstance(base, PrecomputeCacheKey):
        raise TypeError("base must be a PrecomputeCacheKey")
    if not isinstance(variant, VariantSpec):
        raise TypeError("variant must be a VariantSpec")
    return stable_cache_key(
        namespace="liveact-precomputed-step-v1",
        static_key=base.to_cache_dict(),
        variant=variant.code,
        timesteps=variant.timesteps,
        precompute_steps=variant.precompute_steps,
        query_scope=variant.query_scope,
        kv_scope=variant.kv_scope,
        ffn_scope=variant.ffn_scope,
        background_lock=variant.background_lock,
        roi_strategy=variant.roi_strategy,
        mask_profile=variant.mask_profile,
        background_profile=variant.background_profile,
        stage_scope_policy=variant.stage_scope_policy,
        spatial_token_layout=variant.spatial_token_layout,
    )


def _variant(
    code: str,
    label: str,
    description: str,
    *,
    chunk_plan: str,
    timesteps: Tuple[float, ...],
    world_size: int = 1,
    kv_dtype: str = "fp8_e4m3fn",
    precompute_steps: int = 0,
    audio_step_indices: Tuple[int, ...],
    query_scope: str = "full",
    kv_scope: str = "full",
    ffn_scope: str = "full",
    background_lock: bool = False,
    roi_strategy: str = "paired_bucket_v1",
    mask_profile: str = "semantic_v1",
    background_profile: str = "single_latent_v1",
    stage_scope_policy: str = "uniform",
    spatial_token_layout: str = "rectangular",
) -> VariantSpec:
    return VariantSpec(
        code=code,
        label=label,
        description=description,
        chunk_plan=chunk_plan,
        timesteps=timesteps,
        world_size=world_size,
        kv_dtype=kv_dtype,
        precompute_steps=precompute_steps,
        audio_step_indices=audio_step_indices,
        query_scope=query_scope,
        kv_scope=kv_scope,
        ffn_scope=ffn_scope,
        background_lock=background_lock,
        roi_strategy=roi_strategy,
        mask_profile=mask_profile,
        background_profile=background_profile,
        stage_scope_policy=stage_scope_policy,
        spatial_token_layout=spatial_token_layout,
    )


_VARIANTS = {
    "R": _variant(
        "R", "原生 LiveAct", "双卡 BF16 KV、6-latent 首块、3-step 参考。",
        chunk_plan="native", timesteps=THREE_STEP_TIMESTEPS, world_size=2,
        kv_dtype="bfloat16", audio_step_indices=(1, 2),
    ),
    "A": _variant(
        "A", "单卡公平基线", "单卡 FP8 KV、6-latent 首块、3-step 全图。",
        chunk_plan="native", timesteps=THREE_STEP_TIMESTEPS,
        audio_step_indices=(1, 2),
    ),
    "B": _variant(
        "B", "1+5 首块", "只替换为 micro chunk，隔离首块长度收益。",
        chunk_plan="micro", timesteps=THREE_STEP_TIMESTEPS,
        audio_step_indices=(1, 2),
    ),
    "C": _variant(
        "C", "两步原生首块", "6-latent 首块、2-step，隔离删一步收益。",
        chunk_plan="native", timesteps=TWO_STEP_TIMESTEPS,
        audio_step_indices=(1,),
    ),
    "D": _variant(
        "D", "1+5 两步", "micro chunk 与 2-step 的累计低风险候选。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS,
        audio_step_indices=(1,),
    ),
    "E": _variant(
        "E", "真正单步", "1+5 首块、真正 1-step，唯一 forward 强制音频。",
        chunk_plan="micro", timesteps=ONE_STEP_TIMESTEPS,
        audio_step_indices=(0,),
    ),
    "F": _variant(
        "F", "头像预计算", "2-step 的第一步在头像就绪阶段预计算，在线一步带音频。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,),
    ),
    "G": _variant(
        "G", "背景锁定", "F 加全图计算后的背景 anchor 锁定；不宣称模型加速。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,), background_lock=True,
    ),
    "H": _variant(
        "H", "人物紧凑 K/V", "F 加全图 Q/FFN、仅人物 ROI 的紧凑 K/V。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,), kv_scope="person_roi",
    ),
    "I": _variant(
        "I", "完整人物 ROI", "F 加人物矩形 ROI 的 Q/K/V/FFN 与背景 anchor。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,), query_scope="person_roi", kv_scope="person_roi",
        ffn_scope="person_roi", background_lock=True,
    ),
    "J": _variant(
        "J", "6×1 单步", "首个 6-latent 块拆为六个 1-latent stage，唯一 forward 开启音频。",
        chunk_plan="six_micro", timesteps=ONE_STEP_TIMESTEPS,
        audio_step_indices=(0,),
    ),
    "K": _variant(
        "K", "6×1 两步", "首个 6-latent 块拆为六个 1-latent stage，使用 2-step。",
        chunk_plan="six_micro", timesteps=TWO_STEP_TIMESTEPS,
        audio_step_indices=(1,),
    ),
    "L": _variant(
        "L", "6×1 三步", "首个 6-latent 块拆为六个 1-latent stage，保持 3-step。",
        chunk_plan="six_micro", timesteps=THREE_STEP_TIMESTEPS,
        audio_step_indices=(1, 2),
    ),
    "M": _variant(
        "M", "智能背景锚定", "F 加运动安全 soft alpha 与参考静态视频 latent 背景锚定；全图计算。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,), background_lock=True,
        mask_profile="motion_safe_v2", background_profile="reference_video_v2",
    ),
    "N": _variant(
        "N", "智能背景 ROI", "M 加独立宽高 bucket 的人物矩形 Q/K/V/FFN ROI。",
        chunk_plan="micro", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,), query_scope="person_roi", kv_scope="person_roi",
        ffn_scope="person_roi", background_lock=True,
        roi_strategy="independent_bucket_v2", mask_profile="motion_safe_v2",
        background_profile="reference_video_v2",
    ),
    "O": _variant(
        "O",
        "首帧全图→六微块紧凑 ROI",
        (
            "2-step 第一去噪步预计算；stage 0 全图，之后把有效人物 K/V "
            "迁移到紧凑 cache，并以人物 ROI Q/K/V/FFN 完成六微块与稳态。"
        ),
        chunk_plan="six_micro",
        timesteps=TWO_STEP_TIMESTEPS,
        precompute_steps=1,
        audio_step_indices=(1,),
        query_scope="person_roi",
        kv_scope="person_roi",
        ffn_scope="person_roi",
        background_lock=True,
        roi_strategy="independent_bucket_v2",
        mask_profile="motion_safe_v2",
        background_profile="reference_video_v2",
        stage_scope_policy="full_stage0_then_person_roi",
    ),
    "P": _variant(
        "P",
        "首帧全图→边界条带 ROI",
        (
            "保持 O 的 stage 0 全图路径；stage 1 起使用 border_strip_v3 "
            "清除孤立 mask 噪点，并仅裁掉四边高置信背景整行/整列。"
        ),
        chunk_plan="six_micro",
        timesteps=TWO_STEP_TIMESTEPS,
        precompute_steps=1,
        audio_step_indices=(1,),
        query_scope="person_roi",
        kv_scope="person_roi",
        ffn_scope="person_roi",
        background_lock=True,
        roi_strategy="border_strip_v3",
        mask_profile="border_strip_v3",
        background_profile="reference_video_v2",
        stage_scope_policy="full_stage0_then_person_roi",
    ),
    "Q": _variant(
        "Q",
        "首帧全图→非矩形 latent token",
        (
            "保持 O/P 的 stage 0 全图路径；stage 1 起仅对固定 bucket "
            "中的非矩形人物 token 执行 Q/K/V/FFN，绝对 RoPE 后散射回全图并锁定背景。"
        ),
        chunk_plan="six_micro",
        timesteps=TWO_STEP_TIMESTEPS,
        precompute_steps=1,
        audio_step_indices=(1,),
        query_scope="person_roi",
        kv_scope="person_roi",
        ffn_scope="person_roi",
        background_lock=True,
        roi_strategy="indexed_token_v4",
        mask_profile="indexed_compute_v4",
        background_profile="reference_video_v2",
        stage_scope_policy="full_stage0_then_person_roi",
        spatial_token_layout="indexed",
    ),
    "S": _variant(
        "S", "1+1+1+1+1+1 预计算", "F 的公平六微块版本；每次在线输出一个 latent。",
        chunk_plan="stream_one", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,),
    ),
    "T": _variant(
        "T", "1+2+3 预计算", "F 的公平 1+2+3 首段版本。",
        chunk_plan="one_two_three", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,),
    ),
    "U": _variant(
        "U", "1+3+2 预计算", "F 的公平 1+3+2 首段版本。",
        chunk_plan="one_three_two", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,),
    ),
    "V": _variant(
        "V", "2-step 2-latent 流式",
        "F 的 1+5 起步不变；稳态每块 2 latent（8 帧 / 0.4 s）。2-step，第一步预计算，在线一步带音频。"
        "cache 保持 14，分四次写满 [6,14) 后压缩。",
        chunk_plan="micro_steady2", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,),
    ),
    "W": _variant(
        "W", "稳态 2-latent 流式",
        "F 的 1+5 起步不变；稳态每块 2 latent（8 帧 / 0.4 s），cache 保持 14，分四次填满再压缩。",
        chunk_plan="micro_steady2", timesteps=TWO_STEP_TIMESTEPS, precompute_steps=1,
        audio_step_indices=(1,),
    ),
}

VARIANTS: Mapping[str, VariantSpec] = MappingProxyType(_VARIANTS)


def get_variant(code: str) -> VariantSpec:
    """Return a canonical or follow-up variant by case-insensitive code."""

    try:
        return VARIANTS[code.strip().upper()]
    except (AttributeError, KeyError) as exc:
        raise KeyError(f"unknown LiveAct experiment variant: {code!r}") from exc
