"""Pure-Python experiment contracts for the LiveAct latency study.

This package deliberately has no Torch dependency.  The inference and web layers
can both import these contracts, and the planning/metrics tests can run on a CPU-
only Python installation.
"""

from .model_storage import configure_model_storage, require_lpips_alexnet_asset

configure_model_storage()

from .artifacts import (
    DEFAULT_ARTIFACT_CAPACITY_BYTES,
    ArtifactCapacityExceeded,
    ArtifactCapacityLedger,
    ArtifactFile,
    ArtifactManifest,
    CapacityCheck,
    check_artifact_capacity,
    ensure_artifact_capacity,
)
from .attention_backends import attention_type_name, select_xfuser_ring_attention_type
from .chunk_plan import (
    CHUNK_PLANS,
    MICRO_CHUNK_PLAN,
    MICRO_STEADY1_CHUNK_PLAN,
    MICRO_STEADY2_CHUNK_PLAN,
    MICRO_STEADY4_CHUNK_PLAN,
    NATIVE_CHUNK_PLAN,
    SIX_MICRO_CHUNK_PLAN,
    WARMUP_LATENT_SHAPES,
    ChunkPlan,
    ChunkStage,
    HalfOpenRange,
    get_chunk_plan,
)
from .metrics import MetricSummary, RunMetrics, p50, p95, percentile
from .sequence_parallel import (
    LegacyFlatChunkAudit,
    SequenceParallelRuntimeSupport,
    UnsupportedSequenceParallelRuntime,
    assess_sequence_parallel_runtime,
    audit_legacy_flat_chunks,
    require_sequence_parallel_runtime,
)
from .variants import (
    ALL_VARIANT_CODES,
    CANONICAL_VARIANT_CODES,
    FOLLOWUP_VARIANT_CODES,
    VARIANTS,
    PrecomputeCacheKey,
    VariantSpec,
    get_variant,
    prepared_step_cache_key,
    stable_cache_key,
)

__all__ = [
    "ALL_VARIANT_CODES",
    "ArtifactCapacityExceeded",
    "ArtifactCapacityLedger",
    "ArtifactFile",
    "ArtifactManifest",
    "CapacityCheck",
    "CANONICAL_VARIANT_CODES",
    "CHUNK_PLANS",
    "ChunkPlan",
    "ChunkStage",
    "DEFAULT_ARTIFACT_CAPACITY_BYTES",
    "HalfOpenRange",
    "FOLLOWUP_VARIANT_CODES",
    "MICRO_CHUNK_PLAN",
    "MICRO_STEADY1_CHUNK_PLAN",
    "MICRO_STEADY2_CHUNK_PLAN",
    "MICRO_STEADY4_CHUNK_PLAN",
    "MetricSummary",
    "NATIVE_CHUNK_PLAN",
    "SIX_MICRO_CHUNK_PLAN",
    "PrecomputeCacheKey",
    "RunMetrics",
    "LegacyFlatChunkAudit",
    "SequenceParallelRuntimeSupport",
    "UnsupportedSequenceParallelRuntime",
    "VARIANTS",
    "VariantSpec",
    "WARMUP_LATENT_SHAPES",
    "check_artifact_capacity",
    "configure_model_storage",
    "require_lpips_alexnet_asset",
    "attention_type_name",
    "ensure_artifact_capacity",
    "get_chunk_plan",
    "get_variant",
    "assess_sequence_parallel_runtime",
    "audit_legacy_flat_chunks",
    "p50",
    "p95",
    "percentile",
    "prepared_step_cache_key",
    "require_sequence_parallel_runtime",
    "stable_cache_key",
    "select_xfuser_ring_attention_type",
]
