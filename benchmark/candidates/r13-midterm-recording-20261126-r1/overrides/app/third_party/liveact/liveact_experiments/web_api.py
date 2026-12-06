"""Flask API for avatars, run events, artifacts, clocks, and the gallery."""

from __future__ import annotations

import json
import hashlib
import io
import math
import mimetypes
import os
import shutil
import threading
import tempfile
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from flask import Blueprint, Response, jsonify, request, send_file
from PIL import Image, ImageChops, ImageEnhance

from .artifacts import (
    DEFAULT_ARTIFACT_CAPACITY_BYTES,
    ArtifactCapacityExceeded,
    ArtifactCapacityLedger,
    ArtifactManifest,
)
from .audio_first_frame import LEGACY_MUTED, get_first_frame_audio_spec
from .flex_plan import normalize_chunk_schedule, resolve_chunk_plan
from .events import TERMINAL_EVENT_TYPES, RunRecord, RunRegistry, pack_frame
from .masking import MaskManager, load_alpha, mask_cache_key, normalized_rgb
from .metrics import MetricSummary, RunMetrics
from .runtime import keep_stream_pcm_bytes
from .source_timing import trace as trace_source_timing
from .variants import VARIANTS, get_variant


RunSubmitter = Callable[[dict[str, Any]], None]
PreparationSubmitter = Callable[[dict[str, Any]], None]
_BROWSER_WARMUPS = 2
_BROWSER_MEASURED = 20
_BROWSER_TTFF_TARGET_MS = 600.0
_MAX_AUDIO_UPLOAD_BYTES = 256 * 1024**2
_BROWSER_AUDIO_MODES = {"visual_only", "uploaded_audio_master", "silent_benchmark"}
_BROWSER_FIRST_FRAME_TRANSPORTS = {
    "sse_inline_base64",
    "url_fetch",
    "legacy_unspecified",
}

# These thresholds deliberately describe the automatic comparison only.  The
# API also exposes ``manual_status`` so an automatic pass is never confused
# with the still-separate blinded face/lip/identity review.
_AUTOMATIC_QUALITY_POLICY = {
    "full_frame_ssim": {"direction": "minimum", "threshold": 0.85},
    "lpips": {"direction": "maximum", "threshold": 0.10},
    "outside_roi_drift": {"direction": "maximum", "threshold": 0.03},
    "edge_ring_difference": {"direction": "maximum", "threshold": 0.05},
    "first_completion_boundary_flicker": {
        "direction": "maximum",
        "threshold": 0.02,
    },
}
_SIX_MICRO_QUALITY_POLICY = {
    "bootstrap_boundary_flicker": {
        "direction": "maximum",
        "threshold": 0.02,
        "statistic": "p95",
    },
}
_BACKGROUND_V2_QUALITY_POLICY = {
    "static_background_drift": {
        "direction": "maximum",
        "threshold": 0.01,
        "statistic": "p95",
    },
}
_QUALITY_PASS_VALUES = {"pass", "passed", "good", "green", "success"}
_QUALITY_FAIL_VALUES = {"fail", "failed", "bad", "red", "reject"}
_FOLLOWUP_QUALITY_VARIANTS = frozenset("JKLMN")
_TRANSITION_QUALITY_VARIANTS = frozenset("O")
_TRANSITION_V2_QUALITY_VARIANTS = frozenset("P")
_TRANSITION_V3_QUALITY_VARIANTS = frozenset("Q")

_FIRST_FRAME_SPECIALIST_RESOLUTIONS = ("256x416", "416x720")
_FIRST_FRAME_SPECIALIST_MODES = (
    "t1-control",
    "t1-unmuted-single",
    "t1-unmuted-short-lookahead",
    "t1-audio-kv4",
    "t4-full-slice1",
)
_FIRST_FRAME_SPECIALIST_MODE_LABELS = {
    "t1-control": "T=1 原始首帧控制组",
    "t1-unmuted-single": "T=1 解除首帧 residual 清零",
    "t1-unmuted-short-lookahead": "T=1 短音频 look-ahead",
    "t1-audio-kv4": "Q=1 / Audio K/V=4",
    "t4-full-slice1": "完整计算 T=4 / 先解码 1",
}
_FIRST_FRAME_SPECIALIST_REPORTS = (
    ("legacy", "first-frame-context-probe-{resolution}.json"),
    ("v2", "first-frame-context-v2-probe-{resolution}.json"),
)
_FIRST_FRAME_SPECIALIST_ACTIVE_MANIFEST = "first-frame-context-active.json"
_FIRST_FRAME_SPECIALIST_ACTIVE_KIND = "first_frame_context_active_reports"
_FIRST_FRAME_SPECIALIST_QUALITY_THRESHOLDS = {
    "full_frame_ssim_minimum": 0.85,
    "first_frame_normalized_mae_maximum": 0.05,
}


def _optional_non_negative_float(value: Any, *, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite non-negative number or null")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a finite non-negative number or null"
        ) from exc
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(f"{name} must be a finite non-negative number or null")
    return numeric


def _optional_compile_shape_ms(value: Any) -> dict[str, float] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("compile_shape_ms must be an object or null")
    if len(value) > 32:
        raise ValueError("compile_shape_ms contains too many shapes")
    result: dict[str, float] = {}
    for raw_shape, raw_ms in value.items():
        shape = str(raw_shape).strip()
        if not shape or len(shape) > 32:
            raise ValueError("compile_shape_ms shape keys must contain 1-32 characters")
        duration = _optional_non_negative_float(
            raw_ms, name=f"compile_shape_ms[{shape!r}]"
        )
        if duration is None:
            raise ValueError("compile_shape_ms values cannot be null")
        result[shape] = duration
    return result or None


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', suffix='.tmp', delete=False) as output:
            temporary = Path(output.name)
            output.write(encoded)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _refresh_artifact_manifest(directory: Path) -> bool:
    """Refresh mutable run entries after late browser metrics arrive.

    A run's initial manifest is written when inference completes, while the
    browser can only report decode/paint timing after displaying the JPEG.
    Rebuilding from disk prevents the late metrics update from leaving stale
    sizes and ensures the raw browser sample is part of the artifact set.
    """

    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        # The browser may paint before the GPU worker completes.  In that race,
        # the worker sees browser-metrics.json when it creates the manifest.
        return False

    current = ArtifactManifest.from_json(manifest_path.read_text(encoding="utf-8"))
    entries = {item.path: item for item in current.files}
    browser_path = directory / "browser-metrics.json"
    if browser_path.is_file() and "browser-metrics.json" not in entries:
        entries["browser-metrics.json"] = None

    refreshed = ArtifactManifest(
        run_id=current.run_id,
        variant_code=current.variant_code,
        created_at_utc=current.created_at_utc,
        metadata=current.metadata,
        schema_version=current.schema_version,
    )
    for relative_path, previous in sorted(entries.items()):
        if previous is None:
            refreshed.add_path(
                directory,
                relative_path,
                role="browser_metrics",
                media_type="application/json",
            )
            continue
        refreshed.add_path(
            directory,
            relative_path,
            role=previous.role,
            media_type=previous.media_type,
            # Existing manifests currently omit hashes.  If one is supplied,
            # retaining it for immutable entries is preferable to dropping it;
            # mutable metrics entries should not carry a stale digest.
            sha256=(
                None
                if relative_path in {"metrics.json", "browser-metrics.json"}
                else previous.sha256
            ),
        )
    _atomic_json(manifest_path, refreshed.to_dict())
    return True


# Wan VAE + patch embed require both sides divisible by 16. 854x480 is the
# requested 480p 16:9 target; 854 % 16 != 0, so it snaps to 848x480.
# 192x320 is the low-latency tier: same 0.6 aspect as 256x416, ~58% of the
# tokens; meant to be paired with the pipeline VAE worker's x2 upscaler.
_ALLOWED_RESOLUTIONS = {(416, 720), (256, 416), (848, 480), (192, 320), (352, 608)}
_RESOLUTION_ALIASES = {(854, 480): (848, 480)}


def parse_resolution(value: str) -> tuple[int, int]:
    """Parse a UI resolution into a ``(width, height)`` pair."""

    pieces = str(value).lower().replace("*", "x").split("x")
    if len(pieces) != 2:
        raise ValueError("resolution must look like 416x720, 256x416, 848x480, or 192x320")
    width, height = (int(piece.strip()) for piece in pieces)
    mapped = _RESOLUTION_ALIASES.get((width, height), (width, height))
    if mapped not in _ALLOWED_RESOLUTIONS:
        raise ValueError(
            "resolution must be 416x720, 256x416, 848x480, or 192x320 "
            "(854x480 snaps to 848x480 for 16-pixel alignment)"
        )
    return mapped


def _normalize_browser_audio_mode(value: Any) -> str:
    mode = str(value or "visual_only").strip()
    if mode not in _BROWSER_AUDIO_MODES:
        raise ValueError(f"unsupported browser_audio_mode {mode!r}")
    return mode


def _normalize_boolean_flag(value: Any, *, name: str) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be boolean")


def _browser_benchmark_key(
    variant: str,
    first_frame_audio_mode: str,
    browser_audio_mode: str,
    kv_active_range: bool,
    chunk_schedule: tuple[int, ...] | None = None,
) -> str:
    key = (
        f"{variant}:{first_frame_audio_mode}:{browser_audio_mode}:"
        f"kv_active_range={str(kv_active_range).lower()}"
    )
    if chunk_schedule is not None:
        key += ":chunk_schedule=" + ",".join(str(value) for value in chunk_schedule)
    return key


def normalize_browser_metric_sample(
    payload: Mapping[str, Any],
    *,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate one browser timing sample, optionally merging a late media update."""

    combined = {**dict(previous or {}), **dict(payload)}
    forbidden_inline_fields = (
        "inline_jpeg_base64",
        "first_frame_jpeg_base64",
        "jpeg_base64",
    )
    if any(combined.get(name) is not None for name in forbidden_inline_fields):
        raise ValueError(
            "inline JPEG payload must not be persisted in browser metrics"
        )
    sample_id = str(combined.get("sample_id") or "primary").strip()
    if not sample_id or len(sample_id) > 64:
        raise ValueError("sample_id must contain 1-64 characters")
    click = float(combined["click_epoch_ms"])
    paint = float(combined["first_paint_epoch_ms"])
    if not math.isfinite(click) or not math.isfinite(paint):
        raise ValueError("click and first-paint timestamps must be finite")
    if paint < click:
        raise ValueError("first paint precedes click")

    previous_completion = (
        _optional_non_negative_float(
            previous.get("run_completed_epoch_ms"),
            name="previous run_completed_epoch_ms",
        )
        if previous is not None
        else None
    )
    run_completed_epoch = combined.get("run_completed_epoch_ms")
    if previous_completion is not None and "run_completed_epoch_ms" in payload:
        supplied_completion = _optional_non_negative_float(
            payload.get("run_completed_epoch_ms"),
            name="run_completed_epoch_ms",
        )
        if supplied_completion is None or not math.isclose(
            supplied_completion,
            previous_completion,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError("run_completed_epoch_ms cannot be cleared or rewritten")
    if run_completed_epoch is not None:
        run_completed_epoch = float(run_completed_epoch)
        if not math.isfinite(run_completed_epoch) or run_completed_epoch < paint:
            raise ValueError("run completion must be finite and not precede first paint")
        first_complete_use_ms = run_completed_epoch - click
        supplied_first_complete = combined.get("first_complete_use_ms")
        if supplied_first_complete is not None and not math.isclose(
            float(supplied_first_complete), first_complete_use_ms, abs_tol=2.0
        ):
            raise ValueError("first complete-use duration disagrees with its timestamps")
    else:
        first_complete_use_ms = None
        if combined.get("first_complete_use_ms") is not None:
            raise ValueError("first_complete_use_ms requires run_completed_epoch_ms")
    preparation_costs: dict[str, float | None] = {}
    for name in (
        "avatar_upload_to_ready_ms",
        "audio_upload_to_ready_ms",
        "mask_model_prepare_ms",
        "static_prepare_ms",
        "variant_prepare_ms",
    ):
        preparation_costs[name] = _optional_non_negative_float(
            combined.get(name), name=name
        )
        if previous is not None and previous.get(name) is not None and name in payload:
            previous_value = _optional_non_negative_float(
                previous.get(name), name=f"previous {name}"
            )
            if preparation_costs[name] is None or not math.isclose(
                preparation_costs[name], previous_value, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError(f"{name} cannot be cleared or rewritten")

    cold = combined.get("cold")
    if cold is not None and not isinstance(cold, bool):
        raise ValueError("cold must be boolean or null")
    if (
        previous is not None
        and isinstance(previous.get("cold"), bool)
        and "cold" in payload
        and cold is not previous.get("cold")
    ):
        raise ValueError("cold cannot be cleared or rewritten")
    compile_shape_ms = _optional_compile_shape_ms(combined.get("compile_shape_ms"))
    if (
        previous is not None
        and previous.get("compile_shape_ms") is not None
        and "compile_shape_ms" in payload
        and compile_shape_ms != _optional_compile_shape_ms(previous.get("compile_shape_ms"))
    ):
        raise ValueError("compile_shape_ms cannot be cleared or rewritten")

    clock = dict(combined.get("clock") or {})
    raw_uncertainty = clock.get("uncertainty_ms")
    uncertainty = float(raw_uncertainty) if raw_uncertainty is not None else float("inf")
    if raw_uncertainty is not None and (not math.isfinite(uncertainty) or uncertainty < 0):
        raise ValueError("clock uncertainty must be finite and non-negative")
    raw_offset = clock.get("offset_ms")
    clock_offset = float(raw_offset) if raw_offset is not None else None
    if clock_offset is not None and not math.isfinite(clock_offset):
        raise ValueError("clock offset must be finite")

    received_epoch = combined.get("jpeg_received_epoch_ms")
    if received_epoch is not None:
        received_epoch = float(received_epoch)
        if not math.isfinite(received_epoch):
            raise ValueError("JPEG receive timestamp must be finite")
    decode_ms = float(combined.get("decode_ms", 0.0))
    paint_ms = float(combined.get("paint_ms", 0.0))
    if any(not math.isfinite(value) or value < 0 for value in (decode_ms, paint_ms)):
        raise ValueError("decode and paint durations must be finite and non-negative")
    request_to_accepted_ms = _optional_non_negative_float(
        combined.get("run_request_to_accepted_ms"),
        name="run_request_to_accepted_ms",
    )
    if request_to_accepted_ms is not None and request_to_accepted_ms > paint - click + 2.0:
        raise ValueError("run acceptance cannot occur after first paint")

    first_frame_transport = str(
        combined.get("first_frame_transport") or "legacy_unspecified"
    )
    if first_frame_transport not in _BROWSER_FIRST_FRAME_TRANSPORTS:
        raise ValueError(
            f"unsupported first_frame_transport {first_frame_transport!r}"
        )

    def optional_non_negative_integer(name: str) -> int | None:
        raw = combined.get(name)
        if raw is None:
            return None
        if isinstance(raw, bool):
            raise ValueError(f"{name} must be a non-negative integer or null")
        try:
            numeric = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"{name} must be a non-negative integer or null"
            ) from exc
        if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
            raise ValueError(f"{name} must be a non-negative integer or null")
        return int(numeric)

    first_frame_transport_bytes = optional_non_negative_integer(
        "first_frame_transport_bytes"
    )
    inline_base64_chars = optional_non_negative_integer(
        "first_frame_inline_base64_chars"
    )
    raw_transport_ms = combined.get("first_frame_transport_ms")
    first_frame_transport_ms = (
        None if raw_transport_ms is None else float(raw_transport_ms)
    )
    if first_frame_transport_ms is not None and (
        not math.isfinite(first_frame_transport_ms) or first_frame_transport_ms < 0
    ):
        raise ValueError("first_frame_transport_ms must be finite and non-negative")
    if (
        first_frame_transport != "legacy_unspecified"
        and first_frame_transport_bytes is None
    ):
        raise ValueError("measured first-frame transport must include its byte count")
    if (
        first_frame_transport != "legacy_unspecified"
        and first_frame_transport_ms is None
    ):
        raise ValueError("measured first-frame transport must include its duration")
    if first_frame_transport == "sse_inline_base64" and inline_base64_chars is None:
        raise ValueError("inline first-frame transport must include base64 character count")

    audio_mode = str(combined.get("audio_mode") or "visual_only")
    if audio_mode not in _BROWSER_AUDIO_MODES:
        raise ValueError(f"unsupported audio_mode {audio_mode!r}")
    hls_transport_failed = combined.get("hls_transport_failed", False)
    if not isinstance(hls_transport_failed, bool):
        raise ValueError("hls_transport_failed must be boolean")
    hls_alignment_failed = combined.get("hls_alignment_failed", False)
    if not isinstance(hls_alignment_failed, bool):
        raise ValueError("hls_alignment_failed must be boolean")
    hls_alignment_failure_reason = combined.get("hls_alignment_failure_reason")
    if hls_alignment_failure_reason is not None:
        if not isinstance(hls_alignment_failure_reason, str):
            raise ValueError("hls_alignment_failure_reason must be a string or null")
        hls_alignment_failure_reason = hls_alignment_failure_reason.strip()[:512]
    hls_prebuffer_available_seconds = _optional_non_negative_float(
        combined.get("hls_prebuffer_available_seconds"),
        name="hls_prebuffer_available_seconds",
    )
    hls_prebuffer_required_seconds = _optional_non_negative_float(
        combined.get("hls_prebuffer_required_seconds"),
        name="hls_prebuffer_required_seconds",
    )
    if hls_alignment_failed and not hls_transport_failed:
        raise ValueError("hls alignment failure must mark the HLS transport failed")
    if hls_alignment_failed and not hls_alignment_failure_reason:
        raise ValueError("hls alignment failure requires a reason")
    if (
        previous is not None
        and previous.get("hls_transport_failed") is True
        and "hls_transport_failed" in payload
        and not hls_transport_failed
    ):
        raise ValueError("hls_transport_failed cannot be cleared")
    hls_initial_alignment_ms = _optional_non_negative_float(
        combined.get("hls_initial_alignment_ms"),
        name="hls_initial_alignment_ms",
    )
    if hls_initial_alignment_ms is not None:
        if audio_mode != "uploaded_audio_master":
            raise ValueError(
                "hls_initial_alignment_ms requires uploaded_audio_master mode"
            )
        if previous is None:
            raise ValueError(
                "hls_initial_alignment_ms is only accepted as a late media update"
            )
    previous_hls_alignment = (
        _optional_non_negative_float(
            previous.get("hls_initial_alignment_ms"),
            name="previous hls_initial_alignment_ms",
        )
        if previous is not None
        else None
    )
    if previous_hls_alignment is not None and "hls_initial_alignment_ms" in payload:
        if hls_initial_alignment_ms is None or not math.isclose(
            hls_initial_alignment_ms,
            previous_hls_alignment,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise ValueError("hls_initial_alignment_ms cannot be cleared or rewritten")
    audio_start_epoch = combined.get("audio_playback_start_epoch_ms")
    if audio_start_epoch is not None:
        audio_start_epoch = float(audio_start_epoch)
        if not math.isfinite(audio_start_epoch) or audio_start_epoch < click:
            raise ValueError("audio playback start must be finite and not precede click")
        audio_start_ms = audio_start_epoch - click
        supplied_audio_start_ms = combined.get("audio_playback_start_ms")
        if supplied_audio_start_ms is not None and not math.isclose(
            float(supplied_audio_start_ms), audio_start_ms, abs_tol=2.0
        ):
            raise ValueError("audio playback duration disagrees with its timestamps")
    else:
        audio_start_ms = None

    segment_epoch = combined.get("audio_sensitive_segment_ready_epoch_ms")
    if segment_epoch is not None:
        segment_epoch = float(segment_epoch)
        if not math.isfinite(segment_epoch):
            raise ValueError("audio-sensitive segment timestamp must be finite")
    segment_ready_ms = combined.get("audio_sensitive_segment_ready_ms")
    if segment_ready_ms is not None:
        segment_ready_ms = float(segment_ready_ms)
        if not math.isfinite(segment_ready_ms) or segment_ready_ms < 0:
            raise ValueError("audio-sensitive segment duration must be finite and non-negative")

    first_frame_excluded = combined.get("audio_sensitive_first_frame_excluded")
    if first_frame_excluded is not None and not isinstance(first_frame_excluded, bool):
        raise ValueError("audio_sensitive_first_frame_excluded must be boolean or null")
    claim_scope = combined.get("audio_sensitive_claim_scope")
    if claim_scope is not None and not isinstance(claim_scope, str):
        raise ValueError("audio_sensitive_claim_scope must be a string or null")
    max_drift_ms = _optional_non_negative_float(
        combined.get("audio_video_max_drift_ms"),
        name="audio_video_max_drift_ms",
    )
    hard_corrections = optional_non_negative_integer(
        "audio_video_hard_corrections"
    )
    if (max_drift_ms is None) != (hard_corrections is None):
        raise ValueError(
            "audio/video drift and hard corrections must both be numbers or both null"
        )
    if max_drift_ms is not None and (
        audio_mode != "uploaded_audio_master"
        or hls_initial_alignment_ms is None
        or hls_transport_failed
    ):
        raise ValueError(
            "audio/video sync metrics require an aligned uploaded_audio_master HLS"
        )

    return {
        **combined,
        "sample_id": sample_id,
        "click_epoch_ms": click,
        "first_paint_epoch_ms": paint,
        "run_completed_epoch_ms": run_completed_epoch,
        "first_complete_use_ms": first_complete_use_ms,
        "jpeg_received_epoch_ms": received_epoch,
        "decode_ms": decode_ms,
        "paint_ms": paint_ms,
        "first_frame_transport": first_frame_transport,
        "first_frame_transport_bytes": first_frame_transport_bytes,
        "first_frame_transport_ms": first_frame_transport_ms,
        "first_frame_inline_base64_chars": inline_base64_chars,
        "browser_ttff_ms": paint - click,
        "run_request_to_accepted_ms": request_to_accepted_ms,
        "network_segment_available": (
            uncertainty <= 50.0 and received_epoch is not None and clock_offset is not None
        ),
        "audio_mode": audio_mode,
        "hls_initial_alignment_ms": hls_initial_alignment_ms,
        "hls_transport_failed": hls_transport_failed,
        "hls_alignment_failed": hls_alignment_failed,
        "hls_alignment_failure_reason": hls_alignment_failure_reason,
        "hls_prebuffer_available_seconds": hls_prebuffer_available_seconds,
        "hls_prebuffer_required_seconds": hls_prebuffer_required_seconds,
        "audio_playback_start_epoch_ms": audio_start_epoch,
        "audio_playback_start_ms": audio_start_ms,
        "audio_sensitive_segment_ready_epoch_ms": segment_epoch,
        "audio_sensitive_segment_ready_ms": segment_ready_ms,
        "audio_sensitive_first_frame_excluded": first_frame_excluded,
        "audio_sensitive_claim_scope": claim_scope,
        "audio_video_max_drift_ms": max_drift_ms,
        "audio_video_hard_corrections": hard_corrections,
        **preparation_costs,
        "cold": cold,
        "compile_shape_ms": compile_shape_ms,
        "received_server_epoch_ms": time.time_ns() / 1_000_000,
    }


def upsert_browser_metric_sample(
    existing: Sequence[Mapping[str, Any]],
    payload: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], bool]:
    """Append the primary paint sample or merge one late audio/media update."""

    samples = [dict(item) for item in existing]
    sample_id = str(payload.get("sample_id") or "primary").strip()
    matches = [
        index
        for index, sample in enumerate(samples)
        if str(sample.get("sample_id") or "primary") == sample_id
    ]
    update = bool(payload.get("update_existing", False))
    if update:
        if len(matches) != 1:
            raise ValueError("media update requires exactly one existing browser sample")
        index = matches[0]
        normalized = normalize_browser_metric_sample(payload, previous=samples[index])
        normalized.pop("update_existing", None)
        samples[index] = normalized
        return samples, True
    if matches:
        raise ValueError(f"browser sample {sample_id!r} already exists")
    normalized = normalize_browser_metric_sample(payload)
    normalized.pop("update_existing", None)
    samples.append(normalized)
    return samples, False


def _gallery_sample_fields(
    *containers: Mapping[str, Any] | None,
    source_name: str,
) -> tuple[str, str]:
    """Resolve a stable sample identity without mixing unrelated gallery rows."""

    sample_id = ""
    sample_label = ""
    for container in containers:
        if not isinstance(container, Mapping):
            continue
        sample = container.get("sample")
        if isinstance(sample, Mapping):
            sample_id = sample_id or str(sample.get("id") or "").strip()
            sample_label = sample_label or str(sample.get("label") or "").strip()
        sample_id = sample_id or str(
            container.get("sample_id") or container.get("sample_key") or ""
        ).strip()
        sample_label = sample_label or str(container.get("sample_label") or "").strip()
        avatar_id = str(container.get("avatar_id") or "").strip()
        audio_sha256 = str(container.get("audio_sha256") or "").strip().lower()
        mask = container.get("mask")
        if isinstance(mask, Mapping):
            avatar_id = avatar_id or str(mask.get("avatar_id") or "").strip()
        configuration = container.get("configuration")
        if isinstance(configuration, Mapping):
            avatar_id = avatar_id or str(configuration.get("avatar_id") or "").strip()
            audio_sha256 = audio_sha256 or str(
                configuration.get("audio_sha256") or ""
            ).strip().lower()
        if not sample_id and avatar_id:
            sample_id = (
                f"{avatar_id}:{audio_sha256[:16]}" if audio_sha256 else avatar_id
            )
    if not sample_id:
        sample_id = f"source:{Path(source_name).stem}"
    if not sample_label:
        compact = sample_id.removeprefix("source:")
        sample_label = f"样例 {compact[:12]}"
    return sample_id, sample_label


def gallery_entries_from_payload(payload: Any, *, source_name: str) -> list[dict[str, Any]]:
    """Normalize supported gallery JSON shapes and attach sample grouping metadata."""

    entries: list[dict[str, Any]] = []
    if isinstance(payload, Mapping) and isinstance(payload.get("resolutions"), Mapping):
        for resolution_key, raw_group in payload["resolutions"].items():
            group = raw_group if isinstance(raw_group, Mapping) else {}
            variants = group.get("variants")
            if not isinstance(variants, Mapping):
                continue
            for code, raw_cell in variants.items():
                if not isinstance(raw_cell, Mapping):
                    continue
                cell = dict(raw_cell)
                sample_id, sample_label = _gallery_sample_fields(
                    cell, group, payload, source_name=source_name
                )
                timing = (cell.get("metrics") or {}).get("browser_ttff") or {}
                p95 = (timing.get("summary") or {}).get("p95")
                run_ids = cell.get("run_ids") or []
                representative = next((item for item in reversed(run_ids) if item), None)
                entries.append({
                    "variant": code,
                    "resolution": str(resolution_key),
                    "sample_id": sample_id,
                    "sample_label": sample_label,
                    "first_frame_audio_mode": str(
                        cell.get("first_frame_audio_mode")
                        or group.get("first_frame_audio_mode")
                        or LEGACY_MUTED
                    ),
                    "browser_ttff_p95_ms": p95,
                    "latency_status": cell.get("latency_status", "N/A"),
                    "quality_status": cell.get("quality_status", "pending"),
                    "metrics": cell,
                    "run_id": representative,
                    "video_url": (
                        f"/api/runs/{representative}/video.mp4" if representative else None
                    ),
                    "first_frame_url": (
                        f"/api/runs/{representative}/first-frame.jpg" if representative else None
                    ),
                    "source": source_name,
                    "generated_at_utc": payload.get("generated_at_utc"),
                })
        return entries

    if isinstance(payload, list):
        raw_entries = payload
    elif isinstance(payload, Mapping) and isinstance(payload.get("entries"), list):
        raw_entries = payload["entries"]
    elif isinstance(payload, Mapping) and payload.get("variant"):
        raw_entries = [payload]
    else:
        return entries

    parent = payload if isinstance(payload, Mapping) else None
    for raw_entry in raw_entries:
        if not isinstance(raw_entry, Mapping):
            continue
        entry = dict(raw_entry)
        sample_id, sample_label = _gallery_sample_fields(
            entry, parent, source_name=source_name
        )
        entry.setdefault("sample_id", sample_id)
        entry.setdefault("sample_label", sample_label)
        entry.setdefault("source", source_name)
        entries.append(entry)
    return entries


def _specialist_report_resolution(payload: Mapping[str, Any]) -> str | None:
    resolution = (payload.get("inputs") or {}).get("resolution")
    if (
        isinstance(resolution, Sequence)
        and not isinstance(resolution, (str, bytes))
        and len(resolution) == 2
    ):
        try:
            return f"{int(resolution[0])}x{int(resolution[1])}"
        except (TypeError, ValueError):
            return None
    return None


def _specialist_input_fingerprint(payload: Mapping[str, Any]) -> str:
    """Fingerprint only fields that make cross-report mode comparisons fair."""

    inputs = payload.get("inputs") if isinstance(payload.get("inputs"), Mapping) else {}
    audio = inputs.get("audio") if isinstance(inputs.get("audio"), Mapping) else {}
    mask = inputs.get("mask") if isinstance(inputs.get("mask"), Mapping) else {}
    avatar = inputs.get("avatar") if isinstance(inputs.get("avatar"), Mapping) else {}
    identity = {
        "avatar_sha256": avatar.get("sha256"),
        "mask_sha256": mask.get("sha256"),
        "mask_source": mask.get("source") or mask.get("fallback"),
        "audio_a_sha256": (audio.get("audio_a") or {}).get("sha256")
        if isinstance(audio.get("audio_a"), Mapping)
        else None,
        "audio_b_sha256": (audio.get("audio_b") or {}).get("sha256")
        if isinstance(audio.get("audio_b"), Mapping)
        else None,
        "prompt": inputs.get("prompt"),
        "seed": inputs.get("seed"),
        "resolution": inputs.get("resolution"),
        "denoise_timesteps": inputs.get("denoise_timesteps"),
    }
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _specialist_report_basename(value: Any, *, location: str) -> str:
    """Validate one report-root basename without platform-specific gaps."""

    basename = str(value or "").strip()
    if (
        not basename
        or basename in {".", ".."}
        or "/" in basename
        or "\\" in basename
        or Path(basename).is_absolute()
        or Path(basename).name != basename
    ):
        raise ValueError(f"{location} must be a report basename")
    return basename


def _specialist_report_sha256(value: Any, *, location: str) -> str | None:
    if value is None:
        return None
    digest = str(value).strip().lower()
    if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
        raise ValueError(f"{location} must be a 64-character hexadecimal SHA256")
    return digest


def _active_specialist_report_declarations(
    report_root: Path,
    resolution: str,
) -> list[dict[str, Any]] | None:
    """Read the optional fail-closed active-report selection manifest.

    ``None`` means the manifest is absent and callers may use the legacy fixed
    filenames.  Once the manifest exists, an omitted resolution deliberately
    selects no reports for that track; malformed or missing declarations never
    fall back to potentially stale evidence.
    """

    root = report_root.resolve()
    manifest_path = root / _FIRST_FRAME_SPECIALIST_ACTIVE_MANIFEST
    if not os.path.lexists(manifest_path):
        return None
    resolved_manifest = manifest_path.resolve()
    if resolved_manifest.parent != root or not resolved_manifest.is_file():
        raise ValueError("first-frame active manifest escapes report_root")
    payload = json.loads(resolved_manifest.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("first-frame active manifest root must be an object")
    if payload.get("kind") != _FIRST_FRAME_SPECIALIST_ACTIVE_KIND:
        raise ValueError(
            f"first-frame active manifest kind must be {_FIRST_FRAME_SPECIALIST_ACTIVE_KIND!r}"
        )
    try:
        schema_version = int(payload.get("schema_version"))
    except (TypeError, ValueError) as exc:
        raise ValueError("first-frame active manifest schema_version must be 1") from exc
    if schema_version != 1:
        raise ValueError("first-frame active manifest schema_version must be 1")
    resolutions = payload.get("resolutions")
    if not isinstance(resolutions, Mapping):
        raise ValueError("first-frame active manifest must contain resolutions{}")
    unsupported = set(map(str, resolutions)) - set(_FIRST_FRAME_SPECIALIST_RESOLUTIONS)
    if unsupported:
        raise ValueError(
            "first-frame active manifest contains unsupported resolutions: "
            + ", ".join(sorted(unsupported))
        )
    raw_entries = resolutions.get(resolution, [])
    if not isinstance(raw_entries, Sequence) or isinstance(raw_entries, (str, bytes)):
        raise ValueError(f"active reports for {resolution} must be an array")
    if len(raw_entries) > 16:
        raise ValueError(f"active reports for {resolution} contains too many files")

    declarations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw_entry in enumerate(raw_entries):
        location = f"resolutions[{resolution!r}][{index}]"
        if isinstance(raw_entry, str):
            basename = _specialist_report_basename(raw_entry, location=location)
            expected_sha256 = None
        elif isinstance(raw_entry, Mapping):
            basename = _specialist_report_basename(
                raw_entry.get("file"), location=f"{location}.file"
            )
            expected_sha256 = _specialist_report_sha256(
                raw_entry.get("sha256"), location=f"{location}.sha256"
            )
            unsupported_fields = set(map(str, raw_entry)) - {"file", "sha256"}
            if unsupported_fields:
                raise ValueError(
                    f"{location} contains unsupported fields: "
                    + ", ".join(sorted(unsupported_fields))
                )
        else:
            raise ValueError(f"{location} must be a basename string or object")
        if basename in seen:
            raise ValueError(f"active reports for {resolution} repeats {basename!r}")
        seen.add(basename)
        candidate = (root / basename).resolve()
        if candidate.parent != root:
            raise ValueError(f"active report {basename!r} escapes report_root")
        if not candidate.is_file():
            raise ValueError(f"active report {basename!r} is missing")
        actual_sha256 = _file_sha256(candidate)
        if expected_sha256 is not None and actual_sha256 != expected_sha256:
            raise ValueError(f"active report {basename!r} SHA256 mismatch")
        declarations.append(
            {
                "source_key": f"active-{index}-{hashlib.sha256(basename.encode('utf-8')).hexdigest()[:12]}",
                "path": candidate,
                "sha256": actual_sha256,
            }
        )
    return declarations


def _load_first_frame_specialist_reports(
    report_root: Path,
    resolution: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    reports: list[dict[str, Any]] = []
    errors: list[str] = []
    active = _active_specialist_report_declarations(report_root, resolution)
    if active is None:
        candidates = [
            {
                "source_key": source_key,
                "path": report_root / pattern.format(resolution=resolution),
                "sha256": None,
                "selection": "legacy_fixed_filename_fallback",
            }
            for source_key, pattern in _FIRST_FRAME_SPECIALIST_REPORTS
        ]
    else:
        candidates = [
            {**declaration, "selection": "active_manifest"}
            for declaration in active
        ]
    for candidate in candidates:
        source_key = candidate["source_key"]
        path = candidate["path"]
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, Mapping):
                raise ValueError("report root must be an object")
            if _specialist_report_resolution(payload) != resolution:
                raise ValueError("report input resolution disagrees with its filename")
            if not isinstance(payload.get("modes"), Mapping):
                raise ValueError("report has no modes object")
            reports.append(
                {
                    "source_key": source_key,
                    "path": path,
                    "payload": payload,
                    "fingerprint": _specialist_input_fingerprint(payload),
                    "sha256": candidate.get("sha256") or _file_sha256(path),
                    "selection": candidate["selection"],
                }
            )
        except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
            if candidate["selection"] == "active_manifest":
                raise ValueError(f"active report {path.name!r} is invalid: {exc}") from exc
            errors.append(f"{path.name}: {exc}")
    return reports, errors


def _specialist_asset_key(source_key: str, kind: str, identifier: str) -> str:
    digest = hashlib.sha256(
        f"{source_key}\0{kind}\0{identifier}".encode("utf-8")
    ).hexdigest()[:24]
    return f"{source_key}-{kind}-{digest}"


def _specialist_safe_path(repository_root: Path, raw_path: Any) -> Path | None:
    text = str(raw_path or "").strip()
    if not text:
        return None
    candidate = Path(text)
    if not candidate.is_absolute():
        candidate = repository_root / candidate
    candidate = candidate.resolve()
    try:
        candidate.relative_to(repository_root)
    except ValueError:
        return None
    return candidate


def _specialist_artifact_declarations(
    payload: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Return only browser-safe JPEG/MP4 declarations, never tensors."""

    declarations: dict[str, dict[str, Any]] = {}
    allowed_roles = {"first_frame", "bootstrap_video"}
    artifact_section = payload.get("artifacts")
    if isinstance(artifact_section, Mapping):
        candidates = artifact_section.get("files")
        if isinstance(candidates, Sequence) and not isinstance(candidates, (str, bytes)):
            for raw in candidates:
                if not isinstance(raw, Mapping):
                    continue
                role = str(raw.get("role") or "")
                path = str(raw.get("path") or "").replace("\\", "/")
                if role in allowed_roles and path:
                    declarations[path] = dict(raw)
    modes = payload.get("modes")
    if isinstance(modes, Mapping):
        for raw_mode in modes.values():
            if not isinstance(raw_mode, Mapping):
                continue
            for audio_label in ("audio_a", "audio_b"):
                arm = raw_mode.get(audio_label)
                artifacts = arm.get("artifacts") if isinstance(arm, Mapping) else None
                if not isinstance(artifacts, Sequence) or isinstance(artifacts, (str, bytes)):
                    continue
                for raw in artifacts:
                    if not isinstance(raw, Mapping):
                        continue
                    role = str(raw.get("role") or "")
                    path = str(raw.get("path") or "").replace("\\", "/")
                    if role in allowed_roles and path:
                        declarations[path] = dict(raw)
    return declarations


def _specialist_asset_catalog(
    report_root: Path,
    resolution: str,
) -> dict[str, tuple[Path, str]]:
    repository_root = report_root.resolve().parent
    reports, _errors = _load_first_frame_specialist_reports(report_root, resolution)
    catalog: dict[str, tuple[Path, str]] = {}
    for report in reports:
        source_key = report["source_key"]
        payload = report["payload"]
        artifact_section = payload.get("artifacts")
        artifact_root_raw = (
            artifact_section.get("root") if isinstance(artifact_section, Mapping) else None
        )
        artifact_root = _specialist_safe_path(repository_root, artifact_root_raw)
        if artifact_root is not None:
            for relative_path, declaration in _specialist_artifact_declarations(payload).items():
                pure = Path(relative_path)
                if pure.is_absolute() or ".." in pure.parts:
                    continue
                target = (artifact_root / pure).resolve()
                try:
                    target.relative_to(artifact_root)
                    target.relative_to(repository_root)
                except ValueError:
                    continue
                media_type = str(declaration.get("media_type") or "")
                if media_type not in {"image/jpeg", "video/mp4"}:
                    media_type = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
                if media_type not in {"image/jpeg", "video/mp4"}:
                    continue
                key = _specialist_asset_key(source_key, "artifact", relative_path)
                catalog[key] = (target, media_type)

        inputs = payload.get("inputs") if isinstance(payload.get("inputs"), Mapping) else {}
        audio = inputs.get("audio") if isinstance(inputs.get("audio"), Mapping) else {}
        for audio_label in ("audio_a", "audio_b"):
            metadata = audio.get(audio_label)
            if not isinstance(metadata, Mapping):
                continue
            target = _specialist_safe_path(repository_root, metadata.get("path"))
            if target is None:
                continue
            media_type = mimetypes.guess_type(target.name)[0] or "audio/wav"
            if not media_type.startswith("audio/"):
                media_type = "audio/wav"
            key = _specialist_asset_key(source_key, "audio", audio_label)
            catalog[key] = (target, media_type)
    return catalog


def resolve_first_frame_specialist_asset(
    report_root: str | Path,
    resolution: str,
    asset_key: str,
) -> tuple[Path, str] | None:
    """Resolve one opaque key to an explicitly declared, repo-local media file."""

    if resolution not in _FIRST_FRAME_SPECIALIST_RESOLUTIONS:
        return None
    if not asset_key or Path(asset_key).name != asset_key or len(asset_key) > 96:
        return None
    return _specialist_asset_catalog(Path(report_root).resolve(), resolution).get(asset_key)


def _specialist_timing(arm: Mapping[str, Any], name: str) -> dict[str, Any]:
    timings = arm.get("timings") if isinstance(arm.get("timings"), Mapping) else {}
    raw = timings.get(name)
    if not isinstance(raw, Mapping) or str(raw.get("status") or "measured") not in {
        "ok", "measured"
    }:
        return {"status": "N/A"}
    values: dict[str, Any] = {"status": "measured", "unit": raw.get("unit") or "ms"}
    for field in ("p50", "p95"):
        try:
            value = float(raw[field])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0:
            values[f"{field}_ms"] = value
    samples = raw.get("samples")
    if isinstance(samples, Sequence) and not isinstance(samples, (str, bytes)):
        values["sample_count"] = len(samples)
    return values if "p50_ms" in values or "p95_ms" in values else {"status": "N/A"}


def _specialist_quality(
    mode: str,
    against_control: Mapping[str, Any],
) -> dict[str, Any]:
    if mode == "t1-control":
        return {
            "status": "reference",
            "automatic_status": "reference",
            "manual_status": "not_applicable",
            "label": "控制组参考",
            "thresholds": _FIRST_FRAME_SPECIALIST_QUALITY_THRESHOLDS,
        }
    raw_mode = against_control.get(mode)
    if not isinstance(raw_mode, Mapping):
        return {
            "status": "pending",
            "automatic_status": "pending",
            "manual_status": "pending",
            "label": "缺少对控制组质量证据",
            "thresholds": _FIRST_FRAME_SPECIALIST_QUALITY_THRESHOLDS,
        }
    evidence: dict[str, Any] = {}
    automatic: list[str] = []
    for audio_label in ("audio_a", "audio_b"):
        comparison = raw_mode.get(audio_label)
        if not isinstance(comparison, Mapping):
            automatic.append("pending")
            continue
        ssim_raw = comparison.get("full_frame_ssim")
        first_raw = comparison.get("first_frame_difference")
        try:
            ssim = float(ssim_raw.get("mean")) if isinstance(ssim_raw, Mapping) else math.nan
            first_mae = (
                float(first_raw.get("normalized_mae"))
                if isinstance(first_raw, Mapping)
                else math.nan
            )
        except (TypeError, ValueError):
            ssim, first_mae = math.nan, math.nan
        status = "pending"
        if math.isfinite(ssim) and math.isfinite(first_mae):
            status = (
                "pass"
                if ssim >= _FIRST_FRAME_SPECIALIST_QUALITY_THRESHOLDS["full_frame_ssim_minimum"]
                and first_mae
                <= _FIRST_FRAME_SPECIALIST_QUALITY_THRESHOLDS[
                    "first_frame_normalized_mae_maximum"
                ]
                else "fail"
            )
        evidence[audio_label] = {
            "automatic_status": status,
            "full_frame_ssim_mean": ssim if math.isfinite(ssim) else None,
            "first_frame_normalized_mae": first_mae if math.isfinite(first_mae) else None,
        }
        automatic.append(status)
    automatic_status = (
        "fail"
        if "fail" in automatic
        else "pass"
        if automatic and all(value == "pass" for value in automatic)
        else "pending"
    )
    # Automatic similarity is useful evidence, but lip shape and identity still
    # require the separate blinded manual review.  Never expose auto-pass as a
    # final green quality pass.
    status = "fail" if automatic_status == "fail" else (
        "review_required" if automatic_status == "pass" else "pending"
    )
    return {
        "status": status,
        "automatic_status": automatic_status,
        "manual_status": "pending",
        "label": (
            "自动质量失败"
            if status == "fail"
            else "自动指标通过；待人工"
            if status == "review_required"
            else "质量证据待补"
        ),
        "thresholds": _FIRST_FRAME_SPECIALIST_QUALITY_THRESHOLDS,
        "evidence": evidence,
    }


def _specialist_media_url(resolution: str, key: str | None) -> str | None:
    return (
        f"/api/first-frame-specialist/{resolution}/media/{key}"
        if key
        else None
    )


def _specialist_mode_payload(
    *,
    mode: str,
    report: Mapping[str, Any],
    source_key: str,
    resolution: str,
) -> dict[str, Any]:
    payload = report["payload"]
    raw_mode = payload["modes"][mode]
    comparison = (payload.get("within_mode_audio_comparisons") or {}).get(mode) or {}
    inputs = payload.get("inputs") if isinstance(payload.get("inputs"), Mapping) else {}
    audio_inputs = inputs.get("audio") if isinstance(inputs.get("audio"), Mapping) else {}
    arms: list[dict[str, Any]] = []
    for audio_label in ("audio_a", "audio_b"):
        arm = raw_mode.get(audio_label) if isinstance(raw_mode, Mapping) else None
        if not isinstance(arm, Mapping):
            continue
        role_paths = {
            str(item.get("role")): str(item.get("path"))
            for item in arm.get("artifacts", [])
            if isinstance(item, Mapping) and item.get("role") and item.get("path")
        }
        first_path = role_paths.get("first_frame")
        video_path = role_paths.get("bootstrap_video")
        first_key = (
            _specialist_asset_key(source_key, "artifact", first_path)
            if first_path
            else None
        )
        video_key = (
            _specialist_asset_key(source_key, "artifact", video_path)
            if video_path
            else None
        )
        audio_metadata = audio_inputs.get(audio_label)
        audio_metadata = audio_metadata if isinstance(audio_metadata, Mapping) else {}
        audio_key = _specialist_asset_key(source_key, "audio", audio_label)
        arms.append(
            {
                "audio_key": audio_label,
                "audio_label": str(arm.get("audio_label") or audio_label),
                "audio_sha256": str(
                    arm.get("audio_sha256") or audio_metadata.get("sha256") or ""
                ),
                "audio_duration_seconds": audio_metadata.get("source_duration_seconds"),
                "audio_url": _specialist_media_url(resolution, audio_key),
                "first_frame_url": _specialist_media_url(resolution, first_key),
                "bootstrap_video_url": _specialist_media_url(resolution, video_key),
                "latency_valid": bool(arm.get("latency_valid")),
                "warmup_count": int(arm.get("warmup_count") or 0),
                "measurement_count": int(arm.get("measurement_count") or 0),
                "metrics": {
                    "server_visual_ready": _specialist_timing(
                        arm, "visual_first_frame_ready_ms"
                    ),
                    "wan_stage0": _specialist_timing(arm, "wan_stage0_ms"),
                    "vae_first_latent": _specialist_timing(
                        arm, "vae_first_latent_ms"
                    ),
                    "first_chunk_ready": _specialist_timing(
                        arm, "first_chunk_host_ready_ms"
                    ),
                },
                "final_mp4_audio": arm.get("final_mp4_audio"),
            }
        )
    sensitivity = comparison.get("person_audio_sensitivity")
    sensitivity = sensitivity if isinstance(sensitivity, Mapping) else {}
    available = comparison.get("first_audio_sensitive_visual_available")
    available = available if isinstance(available, Mapping) else {}
    first_frame = comparison.get("first_frame")
    first_frame = first_frame if isinstance(first_frame, Mapping) else {}
    encoded = first_frame.get("encoded_jpeg")
    encoded = encoded if isinstance(encoded, Mapping) else {}
    first_sensitive = comparison.get("published_first_audio_sensitive_frame_one_based")
    if first_sensitive is None:
        first_sensitive = sensitivity.get("first_audio_sensitive_frame_one_based")
    protocol_complete = len(arms) == 2 and all(
        arm["latency_valid"]
        and arm["warmup_count"] >= _BROWSER_WARMUPS
        and arm["measurement_count"] >= _BROWSER_MEASURED
        for arm in arms
    )
    quality = _specialist_quality(
        mode,
        payload.get("against_t1_control")
        if isinstance(payload.get("against_t1_control"), Mapping)
        else {},
    )
    spec = raw_mode.get("spec") if isinstance(raw_mode, Mapping) else {}
    warning = None
    if mode == "t4-full-slice1":
        warning = (
            "Wan/DiT 必须先完整计算 4 latent 才会返回；先切 latent[0:1] "
            "只能缩短 VAE/JPEG/传输，不能缩短 Wan 阶段。"
        )
    return {
        "mode": mode,
        "label": _FIRST_FRAME_SPECIALIST_MODE_LABELS[mode],
        "available": True,
        "source": report["path"].name,
        "source_key": source_key,
        "spec": spec,
        "description": spec.get("description") if isinstance(spec, Mapping) else None,
        "warning": warning,
        "arms": arms,
        "server_hot_protocol_complete_2_plus_20": protocol_complete,
        "quality": quality,
        "audio_sensitivity": {
            "first_frame_exactly_identical_across_audio": encoded.get(
                "exactly_identical"
            ),
            "first_frame_sensitive_at_threshold": first_frame.get(
                "audio_sensitive_at_configured_threshold"
            ),
            "first_audio_sensitive_frame_one_based": first_sensitive,
            "first_audio_sensitive_time_seconds": comparison.get(
                "first_audio_sensitive_time_seconds"
            ),
            "continuous_audio_sensitive_onset_one_based": sensitivity.get(
                "continuous_audio_sensitive_onset_one_based"
            ),
            "server_visual_available_p50_ms": available.get("p50_ms"),
            "server_visual_available_p95_ms": available.get("p95_ms"),
            "availability_scope": available.get("scope"),
        },
    }


def build_first_frame_specialist_payload(
    report_root: str | Path,
) -> dict[str, Any]:
    """Merge v2 supplements over legacy reports, independently per resolution.

    The result is deliberately separate from the formal R-I gallery.  Every
    duration in this payload is server-pipeline evidence; none is a browser
    click-to-Canvas 600 ms acceptance sample.
    """

    root = Path(report_root).resolve()
    tracks: list[dict[str, Any]] = []
    for resolution in _FIRST_FRAME_SPECIALIST_RESOLUTIONS:
        active_manifest_selected = os.path.lexists(
            root / _FIRST_FRAME_SPECIALIST_ACTIVE_MANIFEST
        )
        reports, errors = _load_first_frame_specialist_reports(root, resolution)
        active_manifest_used = active_manifest_selected

        def preferred_report() -> dict[str, Any]:
            return next(
                (
                    item
                    for item in reversed(reports)
                    if item["source_key"] == "v2"
                ),
                reports[-1],
            )

        merge_warning = None
        if len(reports) > 1 and len({item["fingerprint"] for item in reports}) != 1:
            # Prefer the last explicit active declaration (or v2 in the legacy
            # fallback) and refuse to combine incomparable avatar/audio/seed
            # evidence merely because the filename has the same resolution.
            reports = [preferred_report()]
            merge_warning = (
                "活动 reports 输入指纹不一致；为避免不公平对照，仅展示优先级最高的一份。"
                if active_manifest_used
                else "v2 与旧 report 输入指纹不一致；为避免不公平对照，仅展示 v2。"
            )
        mode_sources: dict[str, dict[str, Any]] = {}
        for report in reports:  # legacy first, then v2: same-name v2 wins
            for mode in report["payload"]["modes"]:
                if mode in _FIRST_FRAME_SPECIALIST_MODES:
                    mode_sources[mode] = report
        modes: list[dict[str, Any]] = []
        for mode in _FIRST_FRAME_SPECIALIST_MODES:
            report = mode_sources.get(mode)
            if report is None:
                modes.append(
                    {
                        "mode": mode,
                        "label": _FIRST_FRAME_SPECIALIST_MODE_LABELS[mode],
                        "available": False,
                        "reason": "同分辨率 v2 / 旧 report 均未包含此 mode",
                        "quality": {
                            "status": "pending",
                            "label": "尚未运行",
                        },
                        "arms": [],
                    }
                )
            else:
                modes.append(
                    _specialist_mode_payload(
                        mode=mode,
                        report=report,
                        source_key=report["source_key"],
                        resolution=resolution,
                    )
                )
        anchor = preferred_report() if reports else None
        audio_contrast: dict[str, Any] = {"status": "N/A"}
        if anchor is not None:
            inputs = anchor["payload"].get("inputs") or {}
            audio = inputs.get("audio") if isinstance(inputs, Mapping) else {}
            pcm = inputs.get("pcm_0_500ms_precheck") if isinstance(inputs, Mapping) else {}
            audio_contrast = {
                "status": "measured",
                "strong_contrast_pass": (
                    pcm.get("strong_contrast_pass") if isinstance(pcm, Mapping) else None
                ),
                "pcm_0_500ms": pcm if isinstance(pcm, Mapping) else {},
                "audio_a": dict(audio.get("audio_a") or {})
                if isinstance(audio, Mapping) and isinstance(audio.get("audio_a"), Mapping)
                else {},
                "audio_b": dict(audio.get("audio_b") or {})
                if isinstance(audio, Mapping) and isinstance(audio.get("audio_b"), Mapping)
                else {},
            }
            for audio_label in ("audio_a", "audio_b"):
                metadata = audio_contrast[audio_label]
                metadata.pop("path", None)
                metadata["audio_url"] = _specialist_media_url(
                    resolution,
                    _specialist_asset_key(anchor["source_key"], "audio", audio_label),
                )
        tracks.append(
            {
                "resolution": resolution,
                "available": bool(reports),
                "sources": [item["path"].name for item in reports],
                "errors": errors,
                "merge_warning": merge_warning,
                "protocol": {
                    "scope": "server_pipeline_specialist",
                    "browser_600ms_acceptance_metric": False,
                    "browser_canvas_paint_included": False,
                    "network_included": False,
                    "report_selection": (
                        _FIRST_FRAME_SPECIALIST_ACTIVE_MANIFEST
                        if active_manifest_used
                        else "legacy fixed-filename fallback"
                    ),
                    "mode_merge": (
                        "active manifest order; later report wins"
                        if active_manifest_used
                        else "legacy then v2; same-name v2 wins"
                    ),
                },
                "audio_contrast": audio_contrast,
                "modes": modes,
            }
        )
    return {
        "kind": "first_frame_context_specialist",
        "scope": "server_pipeline_specialist_not_browser_600ms_acceptance",
        "browser_600ms_acceptance_metric": False,
        "mode_order": list(_FIRST_FRAME_SPECIALIST_MODES),
        "tracks": tracks,
    }


def _quality_status(value: Any) -> str:
    if value is True:
        return "pass"
    if value is False:
        return "fail"
    normalized = str(value or "").strip().lower()
    if normalized in _QUALITY_PASS_VALUES:
        return "pass"
    if normalized in _QUALITY_FAIL_VALUES:
        return "fail"
    return "pending"


def _quality_metric(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping) or str(raw.get("status") or "ok") != "ok":
        return None
    try:
        mean = float(raw["mean"])
        p95 = float(raw.get("p95", mean))
    except (KeyError, TypeError, ValueError):
        return None
    if not math.isfinite(mean) or not math.isfinite(p95):
        return None
    return {
        "mean": mean,
        "p95": p95,
        "unit": raw.get("unit"),
        "status": "ok",
    }


def _clean_quality_provenance(raw: Any) -> dict[str, Any] | None:
    """Normalize the immutable Git/model identity used by formal evidence."""

    if not isinstance(raw, Mapping):
        return None
    if raw.get("status") not in {None, "ok"}:
        return None
    revision = str(raw.get("git_revision") or "").strip().lower()
    dirty = raw.get("git_dirty")
    model_revision = str(raw.get("model_revision") or "").strip()
    if (
        len(revision) != 40
        or any(character not in "0123456789abcdef" for character in revision)
        or dirty is not False
        or not model_revision
    ):
        return None
    return {
        "git_revision": revision,
        "git_dirty": False,
        "model_revision": model_revision,
    }


def _quality_cell_provenance(
    cell: Mapping[str, Any], group: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Resolve one quality cell's provenance without masking contradictions."""

    cell_declared = "provenance" in cell
    cell_provenance = _clean_quality_provenance(cell.get("provenance"))
    if cell_declared and cell_provenance is None:
        return None
    group_raw = group.get("cohort_provenance")
    if not isinstance(group_raw, Mapping):
        group_raw = group
    group_provenance = _clean_quality_provenance(group_raw)
    if cell_provenance and group_provenance and cell_provenance != group_provenance:
        return None
    return cell_provenance or group_provenance


def _gallery_entry_provenance(entry: Mapping[str, Any]) -> dict[str, Any] | None:
    """Read clean provenance from either a benchmark cell or run metrics."""

    direct = _clean_quality_provenance(entry.get("provenance"))
    if direct is not None:
        return direct
    metrics = entry.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    declared = metrics.get("provenance")
    if declared is not None:
        return _clean_quality_provenance(declared)
    metadata = metrics.get("metadata")
    return _clean_quality_provenance(metadata)


def _automatic_quality_status(
    metrics: Mapping[str, Any],
    *,
    variant_code: str | None = None,
) -> str:
    """Classify the persisted automatic metrics using an explicit policy."""

    policy = dict(_AUTOMATIC_QUALITY_POLICY)
    if str(variant_code or "").upper() in {"J", "K", "L", "O", "P", "Q"}:
        policy.update(_SIX_MICRO_QUALITY_POLICY)
    if str(variant_code or "").upper() in {"M", "N", "O", "P", "Q"}:
        policy.update(_BACKGROUND_V2_QUALITY_POLICY)
    normalized: dict[str, dict[str, Any]] = {}
    for name in policy:
        metric = _quality_metric(metrics.get(name))
        if metric is None:
            return "pending"
        normalized[name] = metric
    for name, metric_policy in policy.items():
        value = normalized[name][str(metric_policy.get("statistic") or "mean")]
        threshold = float(metric_policy["threshold"])
        if metric_policy["direction"] == "minimum" and value < threshold:
            return "fail"
        if metric_policy["direction"] == "maximum" and value > threshold:
            return "fail"
    return "pass"


def _canonical_quality_evidence(
    payload: Any,
    *,
    source_name: str,
) -> list[dict[str, Any]]:
    """Normalize canonical-quality.json cells without treating ``status=ok``
    (metric computation succeeded) as a human quality pass.
    """

    if not isinstance(payload, Mapping) or not isinstance(
        payload.get("resolutions"), Mapping
    ):
        return []
    evidence: list[dict[str, Any]] = []
    for group_key, raw_group in payload["resolutions"].items():
        if not isinstance(raw_group, Mapping) or not isinstance(
            raw_group.get("variants"), Mapping
        ):
            continue
        resolution_value = raw_group.get("resolution")
        if isinstance(resolution_value, Sequence) and not isinstance(
            resolution_value, (str, bytes)
        ) and len(resolution_value) == 2:
            resolution = f"{int(resolution_value[0])}x{int(resolution_value[1])}"
        else:
            resolution = str(group_key).rsplit("@", 1)[-1]
        sample_id = str(raw_group.get("sample_id") or "").strip()
        if not sample_id and "@" in str(group_key):
            sample_id = str(group_key).rsplit("@", 1)[0]
        if not sample_id:
            continue
        group_reference = raw_group.get("reference")
        group_reference_id = (
            str(group_reference.get("run_id") or "")
            if isinstance(group_reference, Mapping)
            else ""
        )
        for raw_code, raw_cell in raw_group["variants"].items():
            if not isinstance(raw_cell, Mapping):
                continue
            code = str(raw_code).upper()
            if code not in VARIANTS:
                continue
            metrics = raw_cell.get("metrics")
            if not isinstance(metrics, Mapping):
                metrics = {}
            cell_policy = dict(_AUTOMATIC_QUALITY_POLICY)
            if code in {"J", "K", "L", "O", "P", "Q"}:
                cell_policy.update(_SIX_MICRO_QUALITY_POLICY)
            if code in {"M", "N", "O", "P", "Q"}:
                cell_policy.update(_BACKGROUND_V2_QUALITY_POLICY)
            normalized_metrics = {
                name: metric
                for name in cell_policy
                if (metric := _quality_metric(metrics.get(name))) is not None
            }
            automatic_status = _automatic_quality_status(
                metrics, variant_code=code
            )
            manual_review = raw_cell.get("manual_review")
            manual_status = _quality_status(
                manual_review.get("status")
                if isinstance(manual_review, Mapping)
                else raw_cell.get("manual_quality_status")
            )
            explicit_status = _quality_status(raw_cell.get("quality_status"))
            if explicit_status != "pending":
                quality_status = explicit_status
            elif manual_status == "fail" or automatic_status == "fail":
                quality_status = "fail"
            elif manual_status == "pass" and automatic_status == "pass":
                quality_status = "pass"
            else:
                # An automatic pass is useful live evidence, but its scope is
                # carried alongside it so the UI labels it as automatic.
                quality_status = automatic_status
            cell_reference = raw_cell.get("reference")
            reference_run_id = (
                str(cell_reference.get("run_id") or "")
                if isinstance(cell_reference, Mapping)
                else group_reference_id
            )
            provenance = _quality_cell_provenance(raw_cell, raw_group)
            evidence.append(
                {
                    "sample_id": sample_id,
                    "resolution": resolution,
                    "variant": code,
                    "run_id": str(raw_cell.get("run_id") or ""),
                    "reference_run_id": reference_run_id,
                    "provenance": provenance,
                    "configuration_sha256": str(
                        raw_cell.get("configuration_sha256") or ""
                    ),
                    "quality_status": quality_status,
                    "automatic_status": automatic_status,
                    "manual_status": manual_status,
                    "review_scope": "automatic_only"
                    if manual_status == "pending"
                    else "automatic_and_manual",
                    "metrics": normalized_metrics,
                    "policy": {
                        "name": "canonical-auto-v1",
                        "thresholds": cell_policy,
                    },
                    "source": source_name,
                }
            )
    return evidence


def _aggregate_quality_evidence(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    statuses = [str(item.get("quality_status") or "pending") for item in rows]
    automatic = [str(item.get("automatic_status") or "pending") for item in rows]
    manual = [str(item.get("manual_status") or "pending") for item in rows]

    def aggregate_status(values: Sequence[str]) -> str:
        if "fail" in values:
            return "fail"
        if values and all(value == "pass" for value in values):
            return "pass"
        return "pending"

    metric_names = set.intersection(
        *(set(item.get("metrics", {})) for item in rows)
    ) if rows else set()
    metrics: dict[str, Any] = {}
    for name in sorted(metric_names):
        values = [item["metrics"][name] for item in rows]
        metrics[name] = {
            "status": "ok",
            "mean": sum(float(value["mean"]) for value in values) / len(values),
            # Worst observed sample p95 is safer than averaging tails.
            "p95": max(float(value["p95"]) for value in values),
            "unit": values[0].get("unit"),
            "aggregate": "mean_of_means_and_max_sample_p95",
        }
    return {
        "quality_status": aggregate_status(statuses),
        "automatic_status": aggregate_status(automatic),
        "manual_status": aggregate_status(manual),
        "review_scope": "canonical_resolution_aggregate",
        "sample_count": len(rows),
        "sample_ids": sorted(str(item["sample_id"]) for item in rows),
        "metrics": metrics,
        "policy": rows[0].get("policy") if rows else None,
        "source": rows[0].get("source") if rows else None,
    }


def enrich_gallery_entries_with_quality(
    entries: Sequence[Mapping[str, Any]],
    quality_payload: Any,
    *,
    source_name: str = "canonical-quality.json",
    allowed_variants: frozenset[str] | None = None,
    strict_identity: bool = False,
) -> list[dict[str, Any]]:
    """Attach exact canonical quality cells, with an explicitly scoped
    resolution aggregate for TTFF-only gallery rows that use another audio.

    Follow-up evidence opts into ``strict_identity``: it is attached only to
    the exact representative run with the same clean Git/model provenance.
    This prevents a newer J-N report from relabeling historical R-I media.
    """

    rows = _canonical_quality_evidence(quality_payload, source_name=source_name)
    if allowed_variants is not None:
        rows = [row for row in rows if row["variant"] in allowed_variants]
    exact = {
        (row["sample_id"], row["resolution"], row["variant"]): row for row in rows
    }
    strict_exact = {
        (row["sample_id"], row["resolution"], row["variant"], row["run_id"]): row
        for row in rows
        if row["run_id"]
    }
    strict_run_exact: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["run_id"]:
            strict_run_exact.setdefault(
                (row["resolution"], row["variant"], row["run_id"]), []
            ).append(row)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((row["resolution"], row["variant"]), []).append(row)
    aggregate = {
        key: _aggregate_quality_evidence(value) for key, value in grouped.items()
    }

    enriched: list[dict[str, Any]] = []
    for raw_entry in entries:
        entry = dict(raw_entry)
        code = str(entry.get("variant") or "").upper()
        resolution = str(entry.get("resolution") or "")
        sample_id = str(entry.get("sample_id") or "")
        run_id = str(entry.get("run_id") or "")
        if strict_identity:
            evidence = strict_exact.get((sample_id, resolution, code, run_id))
            identity_match = "sample_id+resolution+variant+run_id"
            # ``sample_id`` is a report-local grouping label.  Historical
            # browser matrices derive it from avatar/audio while the quality
            # adapter used a repository sample alias.  An exact run id still
            # identifies the same immutable artifact and is therefore a safe
            # alias bridge.  A duplicated run id makes the report internally
            # ambiguous and fails closed even if one sample label also matches.
            run_matches = strict_run_exact.get((resolution, code, run_id), [])
            if len(run_matches) != 1:
                evidence = None
            elif evidence is None:
                evidence = run_matches[0]
                identity_match = "resolution+variant+exact_run_id"
            entry_provenance = _gallery_entry_provenance(entry)
            evidence_provenance = (
                evidence.get("provenance") if evidence is not None else None
            )
            if evidence is not None and (
                entry_provenance is None
                or (
                    evidence_provenance is not None
                    and evidence_provenance != entry_provenance
                )
            ):
                evidence = None
            evidence_config = str(
                evidence.get("configuration_sha256") or ""
            ) if evidence is not None else ""
            entry_config = str(entry.get("configuration_sha256") or "")
            if evidence is not None and evidence_config and entry_config != evidence_config:
                evidence = None
            exact_match = evidence is not None
        else:
            evidence = exact.get((sample_id, resolution, code))
            exact_match = evidence is not None
            if evidence is None:
                evidence = aggregate.get((resolution, code))
        if evidence is not None:
            evidence = dict(evidence)
            if strict_identity:
                evidence["identity_match"] = identity_match
                if evidence["sample_id"] != sample_id:
                    evidence["sample_id_alias"] = {
                        "gallery": sample_id,
                        "quality_report": evidence["sample_id"],
                    }
            entry["quality"] = evidence
            if _quality_status(entry.get("quality_status")) == "pending":
                entry["quality_status"] = evidence["quality_status"]
            reference_run_id = str(evidence.get("reference_run_id") or "")
            evidence_run_id = str(evidence.get("run_id") or "")
            if (
                exact_match
                and run_id
                and reference_run_id
                and (not evidence_run_id or evidence_run_id == run_id)
            ):
                entry["diff_url"] = (
                    f"/api/runs/{run_id}/first-frame-diff.jpg"
                    f"?reference={reference_run_id}"
                )
                entry["diff_scope"] = "first_frame_absolute_rgb"
        enriched.append(entry)
    return enriched


def _first_frame_diff_jpeg(candidate: Path, reference: Path) -> bytes:
    """Return a visible, in-memory RGB absolute-difference JPEG."""

    with Image.open(candidate) as candidate_image, Image.open(reference) as reference_image:
        left = candidate_image.convert("RGB")
        right = reference_image.convert("RGB")
        if left.size != right.size:
            raise ValueError("candidate and reference first frames have different sizes")
        difference = ImageChops.difference(left, right)
        # Fourfold gain makes subtle differences visible while retaining zero
        # as black.  The response header identifies this visualization gain.
        difference = ImageEnhance.Brightness(difference).enhance(4.0)
        output = io.BytesIO()
        difference.save(output, format="JPEG", quality=92, optimize=True)
        return output.getvalue()


class _OwnerPromptState:
    """One complete immutable JSON snapshot, owned by the generation thread.

    Attached to RunRecord so the existing bounded registry owns its lifetime.
    Never reads a last-good disk fallback and never infers command completion.
    """
    def __init__(self, run_id):
        self.run_id = run_id
        self.owner = threading.get_ident()
        self.lock = threading.Lock()
        self.serialized = '{}'
        self.sequence = 0

    def publish(self, run_id, state):
        if run_id != self.run_id or threading.get_ident() != self.owner:
            raise RuntimeError('prompt state publication owner mismatch')
        if not isinstance(state, dict):
            raise ValueError('prompt state must be an object')
        command = state.get('command_id')
        if not isinstance(command, str) or not command.isascii() or not command.isdecimal() or len(command)>24:
            raise ValueError('prompt state requires exact numeric command identity')
        if type(state.get('terminal')) is not bool:
            raise ValueError('prompt state requires explicit terminal status')
        for key in ('stage_index', 'first_index', 'end_index'):
            if type(state.get(key)) is not int or state[key]<0:
                raise ValueError('prompt state requires exact nonnegative boundary')
        if state['end_index'] < state['first_index']:
            raise ValueError('prompt state boundaries reversed')
        # Serialize before taking the lock. No caller-owned mutable references.
        value = json.dumps(state, allow_nan=False, separators=(',', ':'))
        if len(value.encode('utf8')) > 8192:
            raise ValueError('prompt state exceeds bounded snapshot size')
        with self.lock:
            self.serialized = value
            self.sequence += 1
            sequence = self.sequence
        print('[FypPromptStateMemory] '+json.dumps(dict(event='published', run=run_id,
            owner_thread=self.owner, sequence=sequence, command_id=command,
            stage_index=state['stage_index'], first_index=state['first_index'],
            end_index=state['end_index'], terminal=state['terminal'])), flush=True)

    def read(self, run_id):
        if run_id != self.run_id:
            raise RuntimeError('prompt state read belongs to another run')
        with self.lock:
            value, sequence = self.serialized, self.sequence
        return dict(json.loads(value), state_transport='owner-memory-v1',
                    state_run=run_id, state_sequence=sequence)


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_artifact_directory(root: Path, run_id: str) -> Path:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError(f"unsafe run id: {run_id!r}")
    resolved_root = root.resolve()
    directory = (resolved_root / run_id).resolve()
    if directory.parent != resolved_root or not directory.is_dir():
        raise ValueError(f"run artifacts are missing: {run_id}")
    return directory


def enrich_gallery_entries_with_runtime_diagnostics(
    entries: Sequence[Mapping[str, Any]],
    artifact_root: str | Path,
) -> list[dict[str, Any]]:
    """Attach representative run identity, preparation, and token counters.

    Browser benchmark summaries intentionally contain aggregate timings rather
    than a copy of every RunMetrics/config field.  Journey comparisons need the
    exact input identity, while F/H/I also need precompute or compact/full token
    counters.  Keep these values explicitly scoped to the representative run
    instead of presenting them as 20-run percentile aggregates.
    """

    root = Path(artifact_root).resolve()
    cache: dict[str, tuple[str, dict[str, Any]] | None] = {}
    enriched: list[dict[str, Any]] = []
    for raw_entry in entries:
        entry = dict(raw_entry)
        variant = str(entry.get("variant") or "").upper()
        run_id = str(entry.get("run_id") or "").strip()
        if variant not in VARIANTS or not run_id:
            enriched.append(entry)
            continue

        if run_id not in cache:
            try:
                directory = _run_artifact_directory(root, run_id)
                run_metrics = _read_json_object(directory / "metrics.json")
                run_variant = str(run_metrics.get("variant_code") or "").upper()
                if run_variant != variant:
                    raise ValueError("representative run variant does not match gallery entry")
                metadata = run_metrics.get("metadata")
                metadata = metadata if isinstance(metadata, Mapping) else {}
                precompute = metadata.get("precompute")
                precompute = precompute if isinstance(precompute, Mapping) else {}
                counters = run_metrics.get("counters")
                counters = counters if isinstance(counters, Mapping) else {}
                diagnostics: dict[str, Any] = {
                    "scope": "gallery_representative_run",
                    "run_id": run_id,
                }
                for source_name, target_name in (
                    ("git_revision", "git_revision"),
                    ("model_revision", "liveact_model_revision"),
                    ("wav2vec_revision", "wav2vec_revision"),
                    ("lightx2v_revision", "lightx2v_revision"),
                ):
                    value = str(metadata.get(source_name) or "").strip()
                    if value:
                        diagnostics[target_name] = value
                if isinstance(metadata.get("git_dirty"), bool):
                    diagnostics["git_dirty"] = metadata["git_dirty"]
                config_path = directory / "config.json"
                if config_path.is_file():
                    config = _read_json_object(config_path)
                    if _variant_code(config) != run_variant:
                        raise ValueError("representative config and metrics variants disagree")
                    resolution = config.get("resolution")
                    if (
                        isinstance(resolution, Sequence)
                        and not isinstance(resolution, (str, bytes))
                        and len(resolution) == 2
                    ):
                        diagnostics["resolution"] = (
                            f"{int(resolution[0])}x{int(resolution[1])}"
                        )
                    seed = config.get("seed")
                    if isinstance(seed, int) and not isinstance(seed, bool):
                        diagnostics["seed"] = seed
                    prompt = config.get("prompt")
                    if isinstance(prompt, str):
                        diagnostics["prompt"] = prompt
                    mask_revision = config.get("mask_revision")
                    mask_revision = (
                        mask_revision if isinstance(mask_revision, Mapping) else {}
                    )
                    for source_name, target_name in (
                        ("avatar_id", "avatar_id"),
                        ("image_sha256", "avatar_image_sha256"),
                        ("model_revision", "mask_model_revision"),
                    ):
                        value = str(mask_revision.get(source_name) or "").strip()
                        if value:
                            diagnostics[target_name] = value
                    mask_revision_number = mask_revision.get("revision")
                    if (
                        isinstance(mask_revision_number, int)
                        and not isinstance(mask_revision_number, bool)
                    ):
                        diagnostics["mask_revision"] = mask_revision_number
                audio_path = directory / "input_audio.wav"
                if audio_path.is_file():
                    diagnostics["audio_sha256"] = _file_sha256(audio_path)
                prepare_ms = _optional_non_negative_float(
                    precompute.get("prepare_ms"),
                    name="gallery precompute prepare_ms",
                )
                if prepare_ms is not None:
                    diagnostics["precompute_prepare_ms"] = prepare_ms
                if isinstance(precompute.get("cache_hit"), bool):
                    diagnostics["precompute_cache_hit"] = precompute["cache_hit"]
                for name in (
                    "tokens_per_latent",
                    "full_tokens_per_latent",
                    "stage0_tokens_per_latent",
                    "post_stage0_tokens_per_latent",
                    "post_stage0_token_reduction_ppm",
                    "roi_selector_fallback_count",
                    "indexed_required_tokens_per_latent",
                    "indexed_bucket_padding_tokens_per_latent",
                    "kv_bytes_allocated",
                    "roi_coverage_ppm",
                ):
                    value = _optional_non_negative_float(
                        counters.get(name),
                        name=f"gallery {name}",
                    )
                    if value is not None:
                        diagnostics[name] = int(value)
                roi_selection = metadata.get("roi_selection")
                if isinstance(roi_selection, Mapping):
                    diagnostics["roi_selection"] = dict(roi_selection)
                indexed_selection = metadata.get("indexed_token_selection")
                if isinstance(indexed_selection, Mapping):
                    diagnostics["indexed_token_selection"] = dict(indexed_selection)
                cache[run_id] = (run_variant, diagnostics)
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                # Gallery media and aggregate timing remain useful even when a
                # historical representative run has been moved or is stale.
                cache[run_id] = None

        cached = cache[run_id]
        if cached is not None and cached[0] == variant:
            entry["runtime_diagnostics"] = dict(cached[1])
        enriched.append(entry)
    return enriched


def _variant_code(config: Mapping[str, Any]) -> str:
    variant = config.get("variant")
    if isinstance(variant, Mapping):
        variant = variant.get("code")
    code = str(variant or "").upper()
    if code not in VARIANTS:
        raise ValueError("run config has an invalid variant")
    return code


def _mask_identity(config: Mapping[str, Any]) -> tuple[Any, ...]:
    mask = config.get("mask_revision")
    if not isinstance(mask, Mapping):
        raise ValueError("run config has no mask revision snapshot")
    required = ("avatar_id", "revision", "image_sha256", "model_revision")
    if any(name not in mask for name in required):
        raise ValueError("mask revision snapshot is incomplete")
    return tuple(mask[name] for name in required)


def _verified_browser_ttff(
    directory: Path,
    *,
    expected_audio_mode: str,
) -> tuple[float, dict[str, Any]]:
    browser_path = directory / "browser-metrics.json"
    raw_browser = json.loads(browser_path.read_text(encoding="utf-8"))
    if not isinstance(raw_browser, list) or len(raw_browser) != 1:
        raise ValueError("each batch run must contain exactly one browser-metrics sample")
    sample = raw_browser[0]
    if not isinstance(sample, Mapping):
        raise ValueError("browser-metrics sample must be an object")
    click = float(sample["click_epoch_ms"])
    paint = float(sample["first_paint_epoch_ms"])
    persisted = float(sample["browser_ttff_ms"])
    if not all(math.isfinite(value) for value in (click, paint, persisted)) or paint < click:
        raise ValueError("browser-metrics contains invalid timestamps")
    computed = paint - click
    if not math.isclose(computed, persisted, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("browser-metrics TTFF does not equal paint minus click")
    request_to_accepted_ms = _optional_non_negative_float(
        sample.get("run_request_to_accepted_ms"),
        name="persisted run_request_to_accepted_ms",
    )
    if request_to_accepted_ms is not None and request_to_accepted_ms > computed + 2.0:
        raise ValueError("browser-metrics acceptance occurs after first paint")

    run_completed_epoch = sample.get("run_completed_epoch_ms")
    first_complete_use_ms = None
    if run_completed_epoch is not None:
        run_completed_epoch = float(run_completed_epoch)
        first_complete_use_ms = float(sample["first_complete_use_ms"])
        if (
            not math.isfinite(run_completed_epoch)
            or run_completed_epoch < paint
            or not math.isfinite(first_complete_use_ms)
            or not math.isclose(
                first_complete_use_ms,
                run_completed_epoch - click,
                rel_tol=0.0,
                abs_tol=2.0,
            )
        ):
            raise ValueError("browser-metrics contains invalid complete-use timing")
    elif sample.get("first_complete_use_ms") is not None:
        raise ValueError("browser-metrics complete-use duration has no completion timestamp")

    metrics = _read_json_object(directory / "metrics.json")
    timing = (metrics.get("timings") or {}).get("browser_ttff")
    values = timing.get("samples") if isinstance(timing, Mapping) else None
    if not isinstance(values, list) or len(values) != 1:
        raise ValueError("final metrics must contain exactly one browser_ttff sample")
    final_value = float(values[0])
    if not math.isfinite(final_value) or not math.isclose(
        final_value, computed, rel_tol=0.0, abs_tol=1e-6
    ):
        raise ValueError("final metrics and browser-metrics TTFF disagree")
    if first_complete_use_ms is not None:
        final_complete = (metrics.get("timings") or {}).get("first_complete_use")
        final_complete_values = (
            final_complete.get("samples") if isinstance(final_complete, Mapping) else None
        )
        if (
            not isinstance(final_complete_values, list)
            or len(final_complete_values) != 1
            or not math.isclose(
                float(final_complete_values[0]),
                first_complete_use_ms,
                rel_tol=0.0,
                abs_tol=2.0,
            )
        ):
            raise ValueError("final metrics and browser-metrics complete-use timing disagree")
    if request_to_accepted_ms is not None:
        final_accept = (metrics.get("timings") or {}).get(
            "run_request_to_accepted"
        )
        final_accept_values = (
            final_accept.get("samples") if isinstance(final_accept, Mapping) else None
        )
        if (
            not isinstance(final_accept_values, list)
            or len(final_accept_values) != 1
            or not math.isclose(
                float(final_accept_values[0]),
                request_to_accepted_ms,
                rel_tol=0.0,
                abs_tol=2.0,
            )
        ):
            raise ValueError(
                "final metrics and browser-metrics request acceptance timing disagree"
            )
    audio_mode = _normalize_browser_audio_mode(sample.get("audio_mode"))
    if audio_mode != expected_audio_mode:
        raise ValueError(
            "persisted browser sample audio_mode disagrees with run config"
        )
    hls_transport_failed = sample.get("hls_transport_failed", False)
    if not isinstance(hls_transport_failed, bool):
        raise ValueError("persisted hls_transport_failed must be boolean")
    hls_alignment_failed = sample.get("hls_alignment_failed", False)
    if not isinstance(hls_alignment_failed, bool):
        raise ValueError("persisted hls_alignment_failed must be boolean")
    if hls_alignment_failed and not hls_transport_failed:
        raise ValueError("persisted HLS alignment failure is not marked failed")
    media: dict[str, Any] = {
        "click_epoch_ms": click,
        "first_paint_epoch_ms": paint,
        "run_completed_epoch_ms": run_completed_epoch,
        "first_complete_use_ms": first_complete_use_ms,
        "run_request_to_accepted_ms": request_to_accepted_ms,
        "audio_mode": audio_mode,
        "audio_playback_start_ms": sample.get("audio_playback_start_ms"),
        "hls_initial_alignment_ms": _optional_non_negative_float(
            sample.get("hls_initial_alignment_ms"),
            name="persisted hls_initial_alignment_ms",
        ),
        "hls_transport_failed": hls_transport_failed,
        "hls_alignment_failed": hls_alignment_failed,
        "hls_alignment_failure_reason": sample.get(
            "hls_alignment_failure_reason"
        ),
        "audio_sensitive_first_frame_excluded": sample.get(
            "audio_sensitive_first_frame_excluded"
        ),
        "audio_sensitive_claim_scope": sample.get("audio_sensitive_claim_scope"),
        "first_frame_transport": str(
            sample.get("first_frame_transport") or "legacy_unspecified"
        ),
        "first_frame_transport_bytes": sample.get("first_frame_transport_bytes"),
        "first_frame_transport_ms": sample.get("first_frame_transport_ms"),
        "first_frame_inline_base64_chars": sample.get(
            "first_frame_inline_base64_chars"
        ),
        "preparation": {
            name: _optional_non_negative_float(sample.get(name), name=f"persisted {name}")
            for name in (
                "avatar_upload_to_ready_ms",
                "audio_upload_to_ready_ms",
                "mask_model_prepare_ms",
                "static_prepare_ms",
                "variant_prepare_ms",
            )
        },
        "cold": sample.get("cold") if isinstance(sample.get("cold"), bool) else None,
        "compile_shape_ms": _optional_compile_shape_ms(sample.get("compile_shape_ms")),
    }
    segment_timing = (metrics.get("timings") or {}).get("audio_sensitive_segment_ready")
    segment_values = segment_timing.get("samples") if isinstance(segment_timing, Mapping) else None
    if isinstance(segment_values, list) and len(segment_values) == 1:
        segment_value = float(segment_values[0])
        if math.isfinite(segment_value) and segment_value >= 0:
            media["audio_sensitive_segment_ready_ms"] = segment_value
    return computed, media


def build_browser_benchmark_summary(
    payload: Mapping[str, Any], artifact_root: str | Path
) -> dict[str, Any]:
    """Verify a 2+20 browser batch entirely from persisted run artifacts."""

    raw_runs = payload.get("runs")
    if not isinstance(raw_runs, Sequence) or isinstance(raw_runs, (str, bytes)):
        raise ValueError("runs must be an array")
    if len(raw_runs) != _BROWSER_WARMUPS + _BROWSER_MEASURED:
        raise ValueError("browser benchmark requires exactly 2 warmups and 20 measured runs")

    expected = [
        *(('warmup', index) for index in range(_BROWSER_WARMUPS)),
        *(('measured', index) for index in range(_BROWSER_MEASURED)),
    ]
    root = Path(artifact_root).resolve()
    seen_ids: set[str] = set()
    verified_runs: list[dict[str, Any]] = []
    shared_identity: tuple[Any, ...] | None = None
    measured_values: list[float] = []
    measured_request_accepts: list[float] = []
    measured_audio_segments: list[float] = []
    measured_audio_starts: list[float] = []
    measured_transport_bytes: list[float] = []
    measured_transport_counts: dict[str, int] = {}
    measured_cold_states: list[bool | None] = []

    for position, (entry, expected_phase) in enumerate(zip(raw_runs, expected)):
        if not isinstance(entry, Mapping):
            raise ValueError(f"run entry {position} must be an object")
        phase, index = expected_phase
        if entry.get("phase") != phase or entry.get("index") != index:
            raise ValueError("run entries must be ordered warmup 0..1 then measured 0..19")
        run_id = str(entry.get("run_id") or "")
        if run_id in seen_ids:
            raise ValueError(f"duplicate run id: {run_id}")
        seen_ids.add(run_id)
        directory = _run_artifact_directory(root, run_id)
        config = _read_json_object(directory / "config.json")
        metrics = _read_json_object(directory / "metrics.json")
        if config.get("audio_diagnostics") or config.get("latency_valid") is False:
            raise ValueError("diagnostic runs are invalid for browser TTFF aggregation")
        if str(config.get("run_id")) != run_id or str(metrics.get("run_id")) != run_id:
            raise ValueError(f"run id mismatch in persisted artifacts: {run_id}")
        resolution = config.get("resolution")
        if not isinstance(resolution, list) or len(resolution) != 2:
            raise ValueError("run config has an invalid resolution")
        browser_batch = config.get("browser_benchmark")
        if not isinstance(browser_batch, Mapping):
            raise ValueError("run config is not marked as a browser benchmark round")
        if browser_batch.get("phase") != phase or browser_batch.get("index") != index:
            raise ValueError("persisted browser benchmark phase/index disagrees with request")
        client_id = str(browser_batch.get("client_id") or "")
        if not client_id:
            raise ValueError("persisted browser benchmark client id is missing")
        audio_sha256 = _file_sha256(directory / "input_audio.wav")
        first_frame_audio_mode = get_first_frame_audio_spec(
            config.get("first_frame_audio_mode")
        ).name
        browser_audio_mode = _normalize_browser_audio_mode(
            config.get("browser_audio_mode")
        )
        if browser_audio_mode != "silent_benchmark":
            raise ValueError(
                "formal browser benchmark runs require browser_audio_mode=silent_benchmark"
            )
        kv_active_range = _normalize_boolean_flag(
            config.get("kv_active_range", True), name="persisted kv_active_range"
        )
        identity = (
            _variant_code(config),
            tuple(int(value) for value in resolution),
            int(config["seed"]),
            _mask_identity(config),
            str(config.get("prompt") or ""),
            audio_sha256,
            first_frame_audio_mode,
            browser_audio_mode,
            kv_active_range,
            client_id,
            normalize_chunk_schedule(config.get("chunk_schedule")),
        )
        if shared_identity is None:
            shared_identity = identity
        elif identity != shared_identity:
            raise ValueError(
                "all 22 runs must use the same variant/resolution/seed/mask/prompt/audio "
                "and first-frame audio mode, browser audio mode, and kv_active_range"
                ", and chunk_schedule"
            )
        value, timestamps = _verified_browser_ttff(
            directory, expected_audio_mode=browser_audio_mode
        )
        if phase == "measured":
            measured_values.append(value)
            measured_cold_states.append(
                timestamps.get("cold")
                if isinstance(timestamps.get("cold"), bool)
                else None
            )
            transport = str(timestamps.get("first_frame_transport"))
            measured_transport_counts[transport] = (
                measured_transport_counts.get(transport, 0) + 1
            )
            transport_bytes = timestamps.get("first_frame_transport_bytes")
            if transport_bytes is not None:
                measured_transport_bytes.append(float(transport_bytes))
            segment_ms = timestamps.get("audio_sensitive_segment_ready_ms")
            if segment_ms is not None:
                measured_audio_segments.append(float(segment_ms))
            audio_start_ms = timestamps.get("audio_playback_start_ms")
            if audio_start_ms is not None:
                measured_audio_starts.append(float(audio_start_ms))
            request_accept_ms = timestamps.get("run_request_to_accepted_ms")
            if request_accept_ms is not None:
                measured_request_accepts.append(float(request_accept_ms))
        verified_runs.append(
            {
                "run_id": run_id,
                "phase": phase,
                "index": index,
                "browser_ttff_ms": value,
                **timestamps,
            }
        )

    if shared_identity is None or len(measured_values) != _BROWSER_MEASURED:
        raise ValueError("browser benchmark does not contain 20 measured TTFF samples")
    if measured_cold_states != [False] * _BROWSER_MEASURED:
        raise ValueError(
            "all 20 measured browser runs must report cold=false after the two warmups"
        )
    (
        variant,
        resolution,
        seed,
        mask_identity,
        prompt,
        audio_sha256,
        first_frame_audio_mode,
        browser_audio_mode,
        kv_active_range,
        client_id,
        chunk_schedule,
    ) = shared_identity
    benchmark_key = _browser_benchmark_key(
        variant,
        first_frame_audio_mode,
        browser_audio_mode,
        kv_active_range,
        chunk_schedule,
    )
    summary = MetricSummary.from_samples(measured_values).to_dict()
    audio_segment_metric = (
        {
            "status": "ok",
            "unit": "ms",
            "samples": measured_audio_segments,
            "summary": MetricSummary.from_samples(measured_audio_segments).to_dict(),
            "claim_scope": "first_continuous_audio_conditioned_chunk",
            "does_not_claim_micro_first_frame_sensitivity": True,
        }
        if len(measured_audio_segments) == _BROWSER_MEASURED
        else {
            "status": "N/A",
            "reason": "not recorded for all 20 measured runs",
        }
    )
    audio_start_metric = (
        {
            "status": "ok",
            "unit": "ms",
            "samples": measured_audio_starts,
            "summary": MetricSummary.from_samples(measured_audio_starts).to_dict(),
        }
        if len(measured_audio_starts) == _BROWSER_MEASURED
        else {
            "status": "N/A",
            "reason": "formal browser batch is intentionally silent",
        }
    )
    request_accept_metric = (
        {
            "status": "ok",
            "unit": "ms",
            "samples": measured_request_accepts,
            "summary": MetricSummary.from_samples(
                measured_request_accepts
            ).to_dict(),
        }
        if len(measured_request_accepts) == _BROWSER_MEASURED
        else {
            "status": "N/A",
            "reason": "not recorded for all 20 measured runs",
        }
    )
    latency_status = "pass" if summary["p95"] <= _BROWSER_TTFF_TARGET_MS else "fail"
    first_frame_transport_metric = {
        "status": (
            "ok"
            if measured_transport_counts == {"sse_inline_base64": _BROWSER_MEASURED}
            else "warning"
        ),
        "expected": "sse_inline_base64",
        "counts": measured_transport_counts,
        "fallback_count": measured_transport_counts.get("url_fetch", 0),
        "byte_samples": measured_transport_bytes,
        "byte_summary": (
            MetricSummary.from_samples(measured_transport_bytes).to_dict()
            if len(measured_transport_bytes) == _BROWSER_MEASURED
            else None
        ),
    }
    resolution_key = f"{resolution[0]}x{resolution[1]}"
    measured_ids = [item["run_id"] for item in verified_runs if item["phase"] == "measured"]
    warmup_ids = [item["run_id"] for item in verified_runs if item["phase"] == "warmup"]
    first_use = verified_runs[0]
    first_preparation = dict(first_use.get("preparation") or {})
    sample_id = f"{mask_identity[0]}:{audio_sha256[:16]}"
    sample_label = f"样例 {str(mask_identity[0])[:8]} / {audio_sha256[:8]}"
    return {
        "schema_version": 1,
        "kind": "browser_benchmark",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {
            "warmup_runs": _BROWSER_WARMUPS,
            "measured_runs": _BROWSER_MEASURED,
            "steady_chunks": 30,
            "ttff_target_ms": _BROWSER_TTFF_TARGET_MS,
            "resolution_aggregation": "forbidden",
            "source": "persisted browser Canvas paint artifacts",
            "aggregation_key": [
                "variant",
                "first_frame_audio_mode",
                "browser_audio_mode",
                "kv_active_range",
                "chunk_schedule",
            ],
            "browser_audio_mode": browser_audio_mode,
            "kv_active_range": kv_active_range,
            "chunk_schedule": chunk_schedule,
            "first_frame_transport_expected": "sse_inline_base64",
            "hot_measured_runs_verified": True,
            "visual_ttff_excludes": [
                "avatar_upload_to_ready_ms",
                "audio_upload_to_ready_ms",
                "mask_model_prepare_ms",
                "static_prepare_ms",
                "variant_prepare_ms",
                "compile_shape_ms",
                "first_complete_use_ms",
            ],
        },
        "resolutions": {
            resolution_key: {
                "resolution": list(resolution),
                "sample_id": sample_id,
                "sample_label": sample_label,
                "audio_sha256": audio_sha256,
                "first_frame_audio_mode": first_frame_audio_mode,
                "browser_audio_mode": browser_audio_mode,
                "kv_active_range": kv_active_range,
                "chunk_schedule": chunk_schedule,
                "benchmark_key": benchmark_key,
                "variants": {
                    variant: {
                        "status": "ok",
                        "warmup_runs_discarded": _BROWSER_WARMUPS,
                        "measured_run_count": _BROWSER_MEASURED,
                        "warmup_run_ids": warmup_ids,
                        "run_ids": measured_ids,
                        "metrics": {
                            "browser_ttff": {
                                "status": "ok",
                                "unit": "ms",
                                "samples": measured_values,
                                "summary": summary,
                            },
                            "run_request_to_accepted": request_accept_metric,
                            "audio_playback_start": audio_start_metric,
                            "audio_sensitive_segment_ready": audio_segment_metric,
                            "first_frame_transport": first_frame_transport_metric,
                        },
                        "latency_target_ms": _BROWSER_TTFF_TARGET_MS,
                        "latency_status": latency_status,
                        "quality_status": "pending",
                        "sample_id": sample_id,
                        "sample_label": sample_label,
                        "audio_sha256": audio_sha256,
                        "first_frame_audio_mode": first_frame_audio_mode,
                        "browser_audio_mode": browser_audio_mode,
                        "kv_active_range": kv_active_range,
                        "chunk_schedule": chunk_schedule,
                        "benchmark_key": benchmark_key,
                        "preparation": first_preparation,
                        "first_complete_use_ms": first_use.get(
                            "first_complete_use_ms"
                        ),
                        "cold": first_use.get("cold"),
                        "compile_shape_ms": first_use.get("compile_shape_ms"),
                        "verified_runs": verified_runs,
                        "seed": seed,
                        "prompt": prompt,
                        "browser_benchmark_client_id": client_id,
                        "mask": {
                            "avatar_id": mask_identity[0],
                            "revision": mask_identity[1],
                            "image_sha256": mask_identity[2],
                            "model_revision": mask_identity[3],
                        },
                    }
                },
                "winner": variant if latency_status == "pass" else "N/A",
                "steady": {"status": "N/A", "reason": "not part of browser TTFF batch"},
            }
        },
    }


class ExperimentApi:
    """Stateful API facade shared by Flask handlers and the GPU worker."""

    def __init__(
        self,
        *,
        root: str | Path,
        gallery_root: str | Path,
        mask_model_dir: str | Path,
        engine_resolution: tuple[int, int],
        engine_world_size: int,
        submit_run: RunSubmitter,
        submit_preparation: PreparationSubmitter | None = None,
        mask_device: str = "cuda:1",
        engine_no_compile: bool = False,
        default_chunk_schedule: Any = None,
        kv_anchor_rebase_supported: bool = True,
        artifact_capacity_bytes: int = DEFAULT_ARTIFACT_CAPACITY_BYTES,
    ):
        self.root = Path(root).resolve()
        self.gallery_root = Path(gallery_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.gallery_root.mkdir(parents=True, exist_ok=True)
        self.avatar_root = self.root / "_avatars"
        self.incoming_root = self.avatar_root / "incoming"
        self.incoming_root.mkdir(parents=True, exist_ok=True)
        self.audio_root = self.root / "_audio"
        self.audio_incoming_root = self.audio_root / "incoming"
        self.audio_cache_root = self.audio_root / "cache"
        self.audio_incoming_root.mkdir(parents=True, exist_ok=True)
        self.audio_cache_root.mkdir(parents=True, exist_ok=True)
        self.mask_manager = MaskManager(self.avatar_root / "cache", mask_model_dir)
        # Bootstrap exactly once.  New-run admission below uses only this
        # in-memory ledger rather than traversing every historical run.
        self.capacity_ledger = ArtifactCapacityLedger(
            self.root, capacity_bytes=artifact_capacity_bytes
        )
        self.engine_resolution = tuple(engine_resolution)
        self.engine_world_size = int(engine_world_size)
        self.submit_run = submit_run
        self.submit_preparation = submit_preparation
        self.mask_device = mask_device
        self._stream_audio_lock = threading.Lock()
        self._stream_prompt_lock = threading.Lock()
        # The generator publishes the furthest audio boundary it has already
        # consumed. Truncation may rewind only the unconsumed tail.
        self._stream_consumed_until: dict[str, float] = {}
        self._stream_rewind_bytes: dict[str, int] = {}
        # Optional KV-anchor experiment: last frame index the viewer will
        # have seen when the spliced speech starts (see kv_anchor.py).
        self._stream_kv_anchor: dict[str, int] = {}
        self._playback_rewinds = {}
        self.kv_anchor_rebase_supported = kv_anchor_rebase_supported
        self.engine_no_compile = bool(engine_no_compile)
        self.default_chunk_schedule = (
            normalize_chunk_schedule(default_chunk_schedule) or (1, 5, 2)
        )
        # Fail at startup for an invalid service default, before accepting work.
        resolve_chunk_plan(self.default_chunk_schedule, variant=get_variant("V"))
        self.runs = RunRegistry()
        # Single worker keeps frame order; JPEG encoding (~1 ms/frame) then
        # never sits on the GPU generation thread.
        self._frame_encoder = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="frame-jpeg"
        )
        self._avatars: dict[str, dict[str, Any]] = {}
        self._avatar_lock = threading.RLock()
        self._audio_lock = threading.RLock()
        self._browser_metrics_lock = threading.RLock()
        self.first_frame_specialist_report_root = (
            self.gallery_root.parent / "experiment-reports"
        ).resolve()
        self.quality_report_paths = tuple(
            dict.fromkeys(
                path.resolve()
                for path in (
                    self.gallery_root / "canonical-quality.json",
                    self.gallery_root.parent
                    / "experiment-reports"
                    / "canonical-quality.json",
                    self.gallery_root / "canonical-quality-followup.json",
                    self.gallery_root.parent
                    / "experiment-reports"
                    / "canonical-quality-followup.json",
                    self.gallery_root / "canonical-quality-transition.json",
                    self.gallery_root.parent
                    / "experiment-reports"
                    / "canonical-quality-transition.json",
                    self.gallery_root / "canonical-quality-transition-v2.json",
                    self.gallery_root.parent
                    / "experiment-reports"
                    / "canonical-quality-transition-v2.json",
                    self.gallery_root / "canonical-quality-transition-v3.json",
                    self.gallery_root.parent
                    / "experiment-reports"
                    / "canonical-quality-transition-v3.json",
                )
            )
        )

    _PROTECTED_ARTIFACTS = {"_avatars", "_audio"}

    def _evict_oldest_runs(self, need_bytes: int, *, keep_newest: int = 12) -> int:
        """Delete oldest completed run dirs so a new admission can reserve."""
        if os.environ.get("LIVEACT_AUTO_EVICT_RUNS", "0") != "1":
            return 0
        reserved = set(self.capacity_ledger.reservations)
        candidates: list[tuple[float, Path]] = []
        for child in self.root.iterdir():
            if not child.is_dir() or child.name in self._PROTECTED_ARTIFACTS:
                continue
            if child.name in reserved:
                continue
            try:
                mtime = child.stat().st_mtime
            except OSError:
                continue
            candidates.append((mtime, child))
        candidates.sort()
        if len(candidates) <= keep_newest:
            return 0
        freed = 0
        for _, directory in candidates[: len(candidates) - keep_newest]:
            if freed >= need_bytes:
                break
            try:
                shutil.rmtree(directory)
            except OSError:
                continue
            freed += self.capacity_ledger.forget(directory.name)
        return freed

    def _reserve_or_evict(self, run_id: str, requested_bytes: int) -> None:
        try:
            self.capacity_ledger.reserve(run_id, requested_bytes)
            return
        except ArtifactCapacityExceeded:
            self._evict_oldest_runs(requested_bytes + 64 * 1024**2)
            self.capacity_ledger.reserve(run_id, requested_bytes)

    def avatar_status(self, avatar_id: str) -> dict[str, Any] | None:
        record = self.mask_manager.get(avatar_id)
        if record is not None:
            return record.to_dict()
        with self._avatar_lock:
            status = self._avatars.get(avatar_id)
            return dict(status) if status else None

    def prepare_avatar_async(self, source: Path, avatar_id: str) -> None:
        def worker() -> None:
            try:
                record = self.mask_manager.prepare(source, device=self.mask_device)
                if record.avatar_id != avatar_id:
                    raise RuntimeError("avatar content hash changed during preparation")
                payload = record.to_dict()
            except Exception as exc:  # exposed as a status, never lost in a daemon thread
                payload = {
                    "avatar_id": avatar_id,
                    "status": "failed",
                    "error": str(exc),
                }
            with self._avatar_lock:
                self._avatars[avatar_id] = payload
            # Mask preparation mutates the startup-counted _avatars namespace.
            # Reconcile it off the run-admission/TTFF path.
            self.capacity_ledger.reconcile("_avatars", self.avatar_root)

        with self._avatar_lock:
            self._avatars[avatar_id] = {"avatar_id": avatar_id, "status": "preparing"}
        threading.Thread(target=worker, name=f"mask-{avatar_id}", daemon=True).start()

    def begin_prompt_state(self, run_id: str) -> None:
        """Opt one live generation owner into record-bound state publication."""
        record = self.runs.require(run_id)
        with self._stream_prompt_lock:
            if getattr(record, '_fyp_prompt_state', None) is not None:
                raise RuntimeError('prompt state publisher already bound')
            record._fyp_prompt_state = _OwnerPromptState(run_id)
        print('[FypPromptStateMemory] '+json.dumps(dict(event='bound', run=run_id,
            owner_thread=threading.get_ident())), flush=True)

    def publish_prompt_state(self, run_id: str, state: dict) -> None:
        record = self.runs.require(run_id)
        publisher = getattr(record, '_fyp_prompt_state', None)
        if publisher is None:
            raise RuntimeError('prompt state publisher is not bound')
        publisher.publish(run_id, state)

    def publish(self, run_id: str, event: str, **payload: Any) -> None:
        record = self.runs.require(run_id)
        record.status = event
        if event == "failed":
            record.error = str(payload.get("error") or "unknown inference error")
        controller = self._playback_rewinds.get(run_id)
        if controller is not None:
            payload['generation'] = controller.generation
        record.channel.publish(event, run_id=run_id, **payload)
        _atomic_json(record.directory / "status.json", record.to_dict())
        if event in TERMINAL_EVENT_TYPES:
            # Encoded frames still queued in the single encoder thread must
            # land before the end record, so close from that same thread.
            self._frame_encoder.submit(record.frames.close)
            self.capacity_ledger.settle(run_id, record.directory)

    def publish_frames(
        self,
        run_id: str,
        rgb: Any,
        *,
        first_frame_index: int,
        fps: float,
        quality: int = 85,
        stage_index: int | None = None,
    ) -> None:
        """Queue decoded RGB frames ``[F, H, W, 3]`` for the push transport.

        Encoding runs on a dedicated thread so the generation loop returns
        immediately; ``rgb`` must already be a host (CPU) uint8 array.
        """

        record = self.runs.get(run_id)
        if record is None or rgb is None:
            return
        frames = rgb if hasattr(rgb, "shape") else None
        if frames is None or frames.ndim != 4 or frames.shape[0] == 0:
            return
        height, width = int(frames.shape[1]), int(frames.shape[2])
        controller = self._playback_rewinds.get(run_id)
        generation = controller.generation if controller is not None else 0

        def encode() -> None:
            records = []
            for offset in range(frames.shape[0]):
                index = first_frame_index + offset
                buffer = io.BytesIO()
                Image.fromarray(frames[offset]).save(
                    buffer, format="JPEG", quality=quality, optimize=False
                )
                pts_ms = int(round(index * 1000.0 / fps))
                records.append(pack_frame(index, pts_ms, width, height, buffer.getvalue()))
            record.frames.push(records)
            trace_source_timing(
                'jpeg_push_complete', run_id=run_id, stage_index=stage_index, generation=generation,
                first_index=first_frame_index,
                last_index=first_frame_index + len(records) - 1, fps=fps,
                frame_count=len(records),
            )

        self._last_frame_future = self._frame_encoder.submit(encode)

    def resolve_run_directory(self, run_id: str) -> Path | None:
        record = self.runs.get(run_id)
        if record is not None:
            return record.directory
        if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
            return None
        candidate = (self.root / run_id).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError:
            return None
        return candidate if candidate.is_dir() else None

    def resolve_audio(self, audio_id: str) -> tuple[Path, dict[str, Any]] | None:
        """Resolve one immutable, content-addressed audio upload."""

        audio_id = str(audio_id or "").strip().lower()
        if len(audio_id) != 64 or any(ch not in "0123456789abcdef" for ch in audio_id):
            return None
        directory = (self.audio_cache_root / audio_id).resolve()
        try:
            directory.relative_to(self.audio_cache_root)
        except ValueError:
            return None
        source = directory / "source.audio"
        metadata_path = directory / "metadata.json"
        if not source.is_file() or not metadata_path.is_file():
            return None
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if metadata.get("audio_id") != audio_id or metadata.get("sha256") != audio_id:
            return None
        return source, metadata

    def resolve_run_plan(self, payload: Mapping[str, Any], variant: Any):
        """Freeze one run's inference schedule before artifacts or GPU work."""
        schedule = normalize_chunk_schedule(payload.get("chunk_schedule"))
        if schedule is None and variant.code == "V":
            schedule = self.default_chunk_schedule
        if schedule is not None and (
            variant.code != "V"
            or self.engine_world_size != 1
            or variant.denoise_steps != 2
            or {variant.query_scope, variant.kv_scope, variant.ffn_scope} != {"full"}
        ):
            raise ValueError(
                "chunk_schedule requires variant V, a single Wan rank, "
                "full-frame inference, and 2 denoising steps"
            )
        plan = resolve_chunk_plan(schedule, variant=variant)
        return plan, list(schedule) if schedule is not None else None

    def blueprint(self) -> Blueprint:
        api = Blueprint("liveact_experiments", __name__)

        @api.get("/api/chunk-schedules")
        def chunk_schedules():
            return jsonify(
                default_chunk_schedule=list(self.default_chunk_schedule),
                presets=[
                    {"chunk_schedule": [1, 5, 2], "output_frames": [1, 20, 8], "legacy": True},
                    {"chunk_schedule": [1, 2], "output_frames": [1, 8], "legacy": False},
                    {"chunk_schedule": [1, 2, 4], "output_frames": [1, 8, 16], "legacy": False},
                    {"chunk_schedule": [1, 1, 2, 4], "output_frames": [1, 4, 8, 16], "legacy": False},
                ],
                unit="latent_frames",
                repeat_last=True,
                variant="V",
                denoise_steps=2,
                engine_world_size=self.engine_world_size,
                per_run=True,
            )

        @api.post("/api/avatars")
        def create_avatar():
            upload = request.files.get("image")
            if upload is None or not upload.filename:
                return jsonify(error="multipart field 'image' is required"), 400
            try:
                image = normalized_rgb(Image.open(upload.stream))
                avatar_id = mask_cache_key(image)[:24]
            except Exception as exc:
                return jsonify(error=f"invalid image: {exc}"), 400
            source = self.incoming_root / f"{avatar_id}.png"
            image.save(source)
            self.capacity_ledger.reconcile("_avatars", self.avatar_root)
            existing = self.mask_manager.get(avatar_id)
            if existing is None or existing.status != "ready":
                current = self.avatar_status(avatar_id)
                if not current or current.get("status") != "preparing":
                    self.prepare_avatar_async(source, avatar_id)
            avatar = self.avatar_status(avatar_id) or {
                "avatar_id": avatar_id,
                "status": "preparing",
            }
            return (
                jsonify(
                    avatar=avatar,
                    status_url=f"/api/avatars/{avatar_id}",
                ),
                200 if avatar.get("status") == "ready" else 202,
            )

        @api.get("/api/avatars/<avatar_id>")
        def get_avatar(avatar_id: str):
            avatar = self.avatar_status(avatar_id)
            if avatar is None:
                return jsonify(error="avatar not found"), 404
            response = dict(avatar)
            if response.get("status") == "ready":
                response.update(
                    original_url=f"/api/avatars/{avatar_id}/original.png",
                    mask_url=f"/api/avatars/{avatar_id}/mask.png?r={response['revision']}",
                    overlay_url=f"/api/avatars/{avatar_id}/overlay.jpg?r={response['revision']}",
                )
            return jsonify(avatar=response)

        @api.get("/api/avatars/<avatar_id>/<asset>")
        def get_avatar_asset(avatar_id: str, asset: str):
            record = self.mask_manager.get(avatar_id)
            if record is None:
                return jsonify(error="avatar not found"), 404
            paths = {
                "original.png": (record.original_path, "image/png"),
                "mask.png": (record.edited_mask_path, "image/png"),
                "overlay.jpg": (record.overlay_path, "image/jpeg"),
            }
            if asset not in paths:
                return jsonify(error="avatar asset not found"), 404
            path, media_type = paths[asset]
            return send_file(path, mimetype=media_type, conditional=True)

        @api.put("/api/avatars/<avatar_id>/mask")
        def update_avatar_mask(avatar_id: str):
            upload = request.files.get("mask")
            if upload is None:
                return jsonify(error="multipart field 'mask' is required"), 400
            try:
                revision = int(request.form.get("revision", ""))
                record = self.mask_manager.update(
                    avatar_id, Image.open(upload.stream), expected_revision=revision
                )
            except KeyError:
                return jsonify(error="avatar not found"), 404
            except ValueError as exc:
                return jsonify(error=str(exc)), 409
            except Exception as exc:
                return jsonify(error=f"invalid mask: {exc}"), 400
            self.capacity_ledger.reconcile("_avatars", self.avatar_root)
            return jsonify(avatar=record.to_dict())

        @api.post("/api/audios")
        def create_audio():
            """Upload audio during the preparation phase, outside visual TTFF."""

            upload = request.files.get("audio")
            if upload is None or not upload.filename:
                return jsonify(error="multipart field 'audio' is required"), 400
            requested_bytes = max(int(request.content_length or 0), 0)
            if requested_bytes > _MAX_AUDIO_UPLOAD_BYTES:
                return jsonify(error="audio upload exceeds 256 MiB"), 413
            try:
                self.capacity_ledger.check(requested_bytes=requested_bytes).ensure_available()
            except ArtifactCapacityExceeded as exc:
                self._evict_oldest_runs(requested_bytes + 64 * 1024**2)
                try:
                    self.capacity_ledger.check(requested_bytes=requested_bytes).ensure_available()
                except ArtifactCapacityExceeded:
                    return jsonify(error=str(exc), auto_deleted=False), 507

            temporary = self.audio_incoming_root / f"{uuid.uuid4().hex}.upload"
            try:
                upload.save(temporary)
                size_bytes = temporary.stat().st_size
                if size_bytes <= 0:
                    raise ValueError("uploaded audio is empty")
                if size_bytes > _MAX_AUDIO_UPLOAD_BYTES:
                    raise ValueError("audio upload exceeds 256 MiB")
                audio_id = _file_sha256(temporary)
                directory = self.audio_cache_root / audio_id
                source = directory / "source.audio"
                metadata_path = directory / "metadata.json"
                filename = Path(str(upload.filename)).name[:255] or "input.audio"
                created = False
                with self._audio_lock:
                    existing = self.resolve_audio(audio_id)
                    if existing is None:
                        directory.mkdir(parents=True, exist_ok=True)
                        os.replace(temporary, source)
                        metadata = {
                            "schema_version": 1,
                            "audio_id": audio_id,
                            "sha256": audio_id,
                            "size_bytes": size_bytes,
                            "filename": filename,
                            "content_type": str(upload.mimetype or "application/octet-stream"),
                            "created_at_utc": time.strftime(
                                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                            ),
                        }
                        _atomic_json(metadata_path, metadata)
                        created = True
                    else:
                        source, metadata = existing
                self.capacity_ledger.reconcile("_audio", self.audio_root)
                return jsonify(audio=metadata, created=created), 201 if created else 200
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            except Exception as exc:
                return jsonify(error=f"failed to cache audio: {exc}"), 500
            finally:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass

        @api.post("/api/preparations")
        def create_preparation():
            if self.submit_preparation is None:
                return jsonify(error="precomputation is unavailable in this process"), 501
            payload = request.get_json(silent=True) if request.is_json else request.form
            if not isinstance(payload, Mapping):
                return jsonify(error="JSON object or form fields are required"), 400
            try:
                avatar_id = str(payload["avatar_id"])
                mask_revision = int(payload["mask_revision"])
                variant = get_variant(str(payload.get("variant", "V")))
                plan, chunk_schedule = self.resolve_run_plan(payload, variant)
                resolution = parse_resolution(str(payload.get("resolution", "256x416")))
                record = self.mask_manager.get(avatar_id)
                if record is None or record.status != "ready":
                    raise ValueError("avatar mask is not ready")
                if record.revision != mask_revision:
                    raise ValueError("mask revision mismatch")
                if resolution != self.engine_resolution:
                    raise ValueError(
                        f"this process serves {self.engine_resolution[0]}x{self.engine_resolution[1]}"
                    )
                params = {
                    "kind": "prepare",
                    "preparation_id": uuid.uuid4().hex,
                    "avatar_id": avatar_id,
                    "mask_revision": mask_revision,
                    "variant": variant.code,
                    "chunk_schedule": chunk_schedule,
                    "resolution": resolution,
                    "prompt": str(payload.get("prompt") or "A person is speaking naturally."),
                    "seed": int(payload.get("seed", 42)),
                    "img_path": record.original_path,
                    "mask_path": record.edited_mask_path,
                }
                self.submit_preparation(params)
            except (KeyError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 400
            return jsonify(
                preparation_id=params["preparation_id"],
                chunk_schedule=chunk_schedule,
                chunk_plan=plan.name,
                status="queued",
                status_url=f"/api/preparations/{params['preparation_id']}",
            ), 202

        @api.post("/api/runs")
        def create_run():
            payload = request.get_json(silent=True) if request.is_json else request.form
            if not isinstance(payload, Mapping):
                return jsonify(error="JSON object or form fields are required"), 400
            streaming_audio = str(
                payload.get("streaming_audio") or "false"
            ).strip().lower() in {"1", "true", "yes", "on"}
            audio = request.files.get("audio")
            audio_id = str(payload.get("audio_id") or "").strip().lower()
            cached_audio = self.resolve_audio(audio_id) if audio_id else None
            has_multipart_audio = audio is not None and bool(audio.filename)
            if audio_id and cached_audio is None:
                return jsonify(error="prepared audio_id was not found"), 404
            if cached_audio is not None and has_multipart_audio:
                return jsonify(error="audio_id and multipart audio are mutually exclusive"), 400
            if streaming_audio and (cached_audio is not None or has_multipart_audio):
                return jsonify(error="streaming_audio cannot include a completed audio file"), 400
            if not streaming_audio and cached_audio is None and not has_multipart_audio:
                return jsonify(
                    error="prepared audio_id or multipart field 'audio' is required"
                ), 400
            try:
                cached_audio_bytes = (
                    int(cached_audio[1].get("size_bytes") or 0) if cached_audio else 0
                )
                upload_bytes = max(
                    int(request.content_length or 0), cached_audio_bytes
                )
                avatar_id = str(payload["avatar_id"])
                mask_revision = int(payload["mask_revision"])
                variant = get_variant(payload.get("variant", "V"))
                plan, chunk_schedule = self.resolve_run_plan(payload, variant)
                seed = int(payload.get("seed", 42))
                first_frame_audio_mode = get_first_frame_audio_spec(
                    payload.get("first_frame_audio_mode")
                ).name
                if getattr(plan, "is_flexible", False) and first_frame_audio_mode != LEGACY_MUTED:
                    raise ValueError(
                        "flexible chunk_schedule requires first_frame_audio_mode=legacy-muted"
                    )
                audio_diagnostics_text = str(
                    payload.get("audio_diagnostics") or "false"
                ).lower()
                if audio_diagnostics_text not in {
                    "0", "1", "false", "true", "no", "yes", "off", "on"
                }:
                    raise ValueError("audio_diagnostics must be boolean")
                audio_diagnostics = audio_diagnostics_text in {"1", "true", "yes", "on"}
                if first_frame_audio_mode != LEGACY_MUTED and (
                    self.engine_world_size != 1
                    or plan.stage(0).latent_count != 1
                ):
                    raise ValueError(
                        "non-legacy first-frame audio modes require a single-card one-latent-first plan"
                    )
                if audio_diagnostics and (
                    self.engine_world_size != 1 or not self.engine_no_compile
                ):
                    raise ValueError(
                        "audio diagnostics require a single-card worker started with --no_compile"
                    )
                browser_audio_mode = _normalize_browser_audio_mode(
                    payload.get("browser_audio_mode")
                )
                kv_active_range = _normalize_boolean_flag(
                    payload.get("kv_active_range", "true"),
                    name="kv_active_range",
                )
                from identity_settings import validate_identity
                identity = validate_identity({"method": request.form.get("identity_method", "off"),
                    "gain": request.form.get("identity_gain", 0.05), "mix": request.form.get("identity_mix", 0.75)})
                stream_stage1_audio_frames = int(
                    payload.get("stream_stage1_audio_frames") or 53
                )
                if not 23 <= stream_stage1_audio_frames <= 53:
                    raise ValueError(
                        "stream_stage1_audio_frames must be between 23 and 53"
                    )
                if not streaming_audio and stream_stage1_audio_frames != 53:
                    raise ValueError(
                        "stream_stage1_audio_frames is only valid for streaming_audio runs"
                    )
                resolution = parse_resolution(payload.get("resolution", "256x416"))
                if resolution != self.engine_resolution:
                    raise ValueError(
                        f"this process serves {self.engine_resolution[0]}x{self.engine_resolution[1]}; "
                        "restart the worker for the other track"
                    )
                mask_record = self.mask_manager.get(avatar_id)
                if mask_record is None or mask_record.status != "ready":
                    raise ValueError("avatar mask is not ready")
                if mask_record.revision != mask_revision:
                    raise ValueError(
                        f"mask revision mismatch: expected {mask_revision}, current {mask_record.revision}"
                    )
                preparation_costs = {
                    "avatar_upload_to_ready_ms": _optional_non_negative_float(
                        payload.get("avatar_upload_to_ready_ms"),
                        name="avatar_upload_to_ready_ms",
                    ),
                    "audio_upload_to_ready_ms": _optional_non_negative_float(
                        payload.get("audio_upload_to_ready_ms"),
                        name="audio_upload_to_ready_ms",
                    ),
                    # The model-side duration is server-authoritative; the
                    # browser wall clock above independently includes upload,
                    # polling, mask fetch/decode, and Canvas readiness.
                    "mask_model_prepare_ms": float(mask_record.prepare_ms),
                    "static_prepare_ms": _optional_non_negative_float(
                        payload.get("static_prepare_ms"),
                        name="static_prepare_ms",
                    ),
                    "variant_prepare_ms": _optional_non_negative_float(
                        payload.get("variant_prepare_ms"),
                        name="variant_prepare_ms",
                    ),
                }
                if variant.world_size != self.engine_world_size:
                    raise ValueError(
                        f"variant {variant.code} requires world size {variant.world_size}; "
                        f"this worker has {self.engine_world_size}"
                    )
                browser_benchmark = None
                browser_benchmark_id = str(
                    payload.get("browser_benchmark_id") or ""
                ).strip()
                if browser_benchmark_id:
                    if cached_audio is None:
                        raise ValueError(
                            "formal browser benchmark runs require a prepared audio_id"
                        )
                    if audio_diagnostics:
                        raise ValueError(
                            "audio diagnostics invalidate latency and cannot enter a 2+20 browser batch"
                        )
                    if browser_audio_mode != "silent_benchmark":
                        raise ValueError(
                            "browser_benchmark_id requires "
                            "browser_audio_mode=silent_benchmark"
                        )
                    browser_phase = str(payload["browser_benchmark_phase"])
                    browser_index = int(payload["browser_benchmark_index"])
                    phase_limit = {"warmup": _BROWSER_WARMUPS, "measured": _BROWSER_MEASURED}
                    if browser_phase not in phase_limit or not 0 <= browser_index < phase_limit[browser_phase]:
                        raise ValueError("invalid browser benchmark phase/index")
                    browser_benchmark = {
                        "client_id": browser_benchmark_id,
                        "phase": browser_phase,
                        "index": browser_index,
                    }
            except (KeyError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 400

            run_id = f"{variant.code.lower()}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
            requested_bytes = max(256 * 1024**2, upload_bytes * 4)
            try:
                self._reserve_or_evict(run_id, requested_bytes)
            except ArtifactCapacityExceeded as exc:
                return jsonify(error=str(exc), auto_deleted=False), 507
            directory = self.root / run_id
            try:
                directory.mkdir(parents=True, exist_ok=False)
                audio_path = directory / "input_audio.wav"
                avatar_path = directory / "input_avatar.png"
                mask_path = directory / f"mask-r{mask_revision}.png"
                stream_pcm_path = directory / "stream_audio.pcm"
                stream_done_path = directory / "stream_audio.done"
                if streaming_audio:
                    # Stage 0 in the micro plan is deliberately audio-muted.
                    # A short silent WAV supplies tensor shape only; stage 1+
                    # wait for real PCM appended through the stream endpoint.
                    with wave.open(str(audio_path), "wb") as handle:
                        handle.setnchannels(1)
                        handle.setsampwidth(2)
                        handle.setframerate(24000)
                        handle.writeframes(b"\0" * (24000 * 2 * 2))
                    stream_pcm_path.touch()
                    (directory / "stream_prompt.txt").write_text(
                        payload.get("prompt")
                        or "A person is speaking naturally.",
                        encoding="utf-8",
                    )
                elif cached_audio is not None:
                    shutil.copyfile(cached_audio[0], audio_path)
                else:
                    audio.save(audio_path)
                shutil.copyfile(mask_record.original_path, avatar_path)
                shutil.copyfile(mask_record.edited_mask_path, mask_path)
                config = {
                    "schema_version": 1,
                    "run_id": run_id,
                    "variant": variant.to_dict(),
                    "stage_scope_policy": variant.stage_scope_policy,
                    "chunk_schedule": chunk_schedule,
                    "effective_execution": {
                        "denoise_steps": variant.denoise_steps,
                        "precompute_steps": (
                            0 if getattr(plan, "is_flexible", False)
                            else variant.precompute_steps
                        ),
                        "query_scope": variant.query_scope,
                        "kv_scope": variant.kv_scope,
                        "ffn_scope": variant.ffn_scope,
                        "chunk_plan": plan.name,
                    },
                    "chunk_plan": plan.to_dict(
                        stage_count=max(4, len(plan.initialization_latents) + 2)
                    ),
                    "mask_revision": mask_record.to_dict(),
                    "mask_snapshot": mask_path.name,
                    "avatar_snapshot": avatar_path.name,
                    "resolution": list(resolution),
                    "fps": 20,
                    "prompt": payload.get("prompt")
                    or "A person is speaking naturally.",
                    "seed": seed,
                    "kv_active_range": kv_active_range,
                    "browser_benchmark": browser_benchmark,
                    "browser_audio_mode": browser_audio_mode,
                    "audio_id": audio_id or _file_sha256(audio_path),
                    "audio_sha256": _file_sha256(audio_path),
                    "first_frame_audio_mode": first_frame_audio_mode,
                    "audio_diagnostics": audio_diagnostics,
                    "diagnostic_only_not_for_latency": audio_diagnostics,
                    "latency_valid": not audio_diagnostics,
                    "prompt_lookahead": str(payload.get("prompt_lookahead", "1")).lower() in {"1", "true", "yes"},
                    "streaming_audio": streaming_audio,
                    "stream_audio_sample_rate": 24000 if streaming_audio else None,
                    "stream_stage1_audio_frames": stream_stage1_audio_frames,
                    "identity": identity,
                    "preparation_costs": preparation_costs,
                }
                _atomic_json(directory / "config.json", config)
                params = {
                    "kind": "run",
                    "task_id": run_id,
                    "run_id": run_id,
                    "variant": variant.code,
                    "chunk_schedule": chunk_schedule,
                    "resolution": resolution,
                    "avatar_id": avatar_id,
                    "mask_revision": mask_revision,
                    "mask_path": str(mask_path),
                    "img_path": str(avatar_path),
                    "audio_path": str(audio_path),
                    "artifact_dir": str(directory),
                    "main_prompt": config["prompt"],
                    "prompt_lookahead": config["prompt_lookahead"],
                    "prompt_list": [],
                    "seed": config["seed"],
                    "kv_active_range": kv_active_range,
                    "fps": 20,
                    "stream_with_audio": True,
                    "browser_audio_mode": browser_audio_mode,
                    "first_frame_audio_mode": first_frame_audio_mode,
                    "audio_diagnostics": audio_diagnostics,
                    "preparation_costs": preparation_costs,
                    "streaming_audio": streaming_audio,
                    "stream_pcm_path": str(stream_pcm_path) if streaming_audio else None,
                    "stream_done_path": str(stream_done_path) if streaming_audio else None,
                    "stream_prompt_path": str(directory / "stream_prompt.txt") if streaming_audio else None,
                    "stream_chunk_burst_path": str(directory / "stream_chunk_burst.json") if streaming_audio else None,
                    "stream_audio_sample_rate": 24000 if streaming_audio else None,
                    "stream_stage1_audio_frames": stream_stage1_audio_frames,
                    "identity": identity,
                }
            except Exception as exc:
                if directory.is_dir():
                    # Preserve (and count) partial evidence; admission never
                    # auto-deletes artifacts, even after a creation failure.
                    self.capacity_ledger.settle(run_id, directory)
                else:
                    self.capacity_ledger.release(run_id)
                return jsonify(error=f"failed to create run artifacts: {exc}", run_id=run_id), 500

            record = RunRecord(run_id, directory, variant.code, resolution)
            try:
                self.runs.add(record)
            except Exception as exc:
                self.capacity_ledger.settle(run_id, directory)
                return jsonify(error=f"failed to register run: {exc}", run_id=run_id), 500
            try:
                self.publish(run_id, "queued", variant=variant.code, chunk_schedule=chunk_schedule)
                self.submit_run(params)
            except Exception as exc:
                try:
                    self.publish(run_id, "failed", error=str(exc))
                except Exception:
                    # A terminal status write must not strand its reservation.
                    self.capacity_ledger.settle(run_id, directory)
                return jsonify(error=str(exc), run_id=run_id), 503
            return (
                jsonify(
                    run_id=run_id,
                    chunk_schedule=chunk_schedule,
                    chunk_plan=plan.name,
                    events_url=f"/api/runs/{run_id}/events",
                    first_frame_url=f"/api/runs/{run_id}/first-frame.jpg",
                    video_url=f"/api/runs/{run_id}/video.mp4",
                    metrics_url=f"/api/runs/{run_id}/metrics.json",
                ),
                202,
            )

        @api.post("/api/runs/<run_id>/prompt")
        def set_run_prompt(run_id: str):
            """Swap the T5 prompt for upcoming streaming stages."""
            try:
                record = self.runs.require(run_id)
                config = _read_json_object(record.directory / "config.json")
                if not config.get("streaming_audio"):
                    raise ValueError("run is not configured for streaming audio")
                from shot_runtime import capabilities
                body = request.get_json(silent=True)
                if isinstance(body, dict) and body.get('lock') and capabilities(record.directory) != 1:
                    raise ValueError('current run does not support shot relocation')
                from liveact_experiments.stream_prompt_hold import write_prompt_command
                controller = self._playback_rewinds.get(run_id)
                if controller is None:
                    result = write_prompt_command(record.directory, body, self._stream_prompt_lock)
                else:
                    with controller.lock:
                        if controller.pending is not None or controller.busy:
                            raise ValueError('playback rewind owns prompt boundary')
                        result = write_prompt_command(record.directory, body, self._stream_prompt_lock)
                        controller.reservation = None
            except KeyError:
                return jsonify(error="run not found"), 404
            except (OSError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            return jsonify(**result), 200

        @api.get("/api/runs/<run_id>/prompt-plan")
        def get_prompt_plan(run_id: str):
            try:
                record = self.runs.require(run_id)
                state_path = record.directory / "stream_prompt_state.json"
                publisher = getattr(record, '_fyp_prompt_state', None)
                if publisher is None:
                    state = _read_json_object(state_path) if state_path.exists() else {}
                else:
                    if record.status in ('failed', 'cancelled'):
                        raise ValueError('prompt state run is no longer live')
                    state = publisher.read(run_id)
            except KeyError:
                return jsonify(error="run not found"), 404
            except (OSError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            from shot_runtime import capabilities
            return jsonify(plan_version=1, relocation_version=capabilities(record.directory),
                **{k: v for k, v in state.items() if k != 'relocation_version'}), 200

        @api.post("/api/runs/<run_id>/chunk-burst")
        def set_run_chunk_burst(run_id: str):
            """Request short chunks at the next unstarted stage boundary."""
            try:
                record = self.runs.require(run_id)
                config = _read_json_object(record.directory / "config.json")
                if not config.get("streaming_audio"):
                    raise ValueError("run is not configured for streaming audio")
                if tuple(config.get("chunk_schedule") or ()) != (1, 2, 4):
                    raise ValueError("runtime chunk bursts require chunk_schedule=1,2,4")
                body = request.get_json(silent=True) or {}
                chunks = body.get("chunks", [2, 2])
                if chunks not in ([1, 2], [1, 4], [2, 2], [2, 4]):
                    raise ValueError("chunks must be [1,2], [1,4], [2,2] or [2,4]")
                payload = {
                    "chunks": chunks,
                    "turn_seq": int(body.get("turn_seq") or 0),
                    "nonce_ns": time.time_ns(),
                }
                path = record.directory / "stream_chunk_burst.json"
                tmp = path.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(payload), encoding="utf-8")
                tmp.replace(path)
            except KeyError:
                return jsonify(error="run not found"), 404
            except (OSError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            return jsonify(ok=True, **payload), 202

        @api.post("/api/runs/<run_id>/audio")
        def append_run_audio(run_id: str):
            """Append mono signed-16 PCM to an active incremental run."""
            try:
                record = self.runs.require(run_id)
                config = _read_json_object(record.directory / "config.json")
                if not config.get("streaming_audio"):
                    raise ValueError("run is not configured for streaming audio")
                sample_rate = int(request.headers.get("X-Audio-Sample-Rate", "24000"))
                if sample_rate != int(config.get("stream_audio_sample_rate") or 24000):
                    raise ValueError("stream audio sample rate mismatch")
                payload = request.get_data(cache=False)
                if not payload or len(payload) % 2:
                    raise ValueError("non-empty int16-aligned PCM body is required")
                path = record.directory / "stream_audio.pcm"
                done = record.directory / "stream_audio.done"
                controller = self._playback_rewinds.get(run_id)
                if controller is not None and (controller.pending is not None or controller.busy):
                    raise ValueError('playback rewind owns audio boundary')
                with self._stream_audio_lock:
                    if done.exists():
                        raise ValueError("stream audio is already finished")
                    with path.open("ab") as handle:
                        handle.write(payload)
                        handle.flush()
                    total_bytes = path.stat().st_size
            except KeyError:
                return jsonify(error="run not found"), 404
            except (OSError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            return jsonify(
                accepted_bytes=len(payload),
                total_audio_seconds=total_bytes / 2 / sample_rate,
            ), 202

        @api.get("/api/runs/<run_id>/audio/rewind/capabilities")
        def playback_rewind_capabilities(run_id):
            try:
                self.runs.require(run_id)
                controller = self._playback_rewinds.get(run_id)
                return jsonify(supported=controller is not None,
                               audio_wait_poll=bool(getattr(controller, 'audio_wait_poll', False))), 200
            except KeyError:
                return jsonify(error='run not found'), 404

        @api.post("/api/runs/<run_id>/audio/rewind/prepare")
        def prepare_playback_rewind(run_id):
            try:
                record = self.runs.require(run_id)
                controller = self._playback_rewinds.get(run_id)
                if controller is None:
                    raise ValueError('playback rewind unavailable')
                body = request.get_json(silent=True) or {}
                mode = body.get('mode', 'interrupt')
                if mode not in ('interrupt', 'opening'):
                    raise ValueError('invalid playback rewind mode')
                head_only = body.get('head_only') is True
                idle_boundary = body.get('idle_boundary') is True
                preferred = body['preferred_frame']
                interrupt_restart = body.get('interrupt_restart') is True
                gesture_history = body.get('gesture_history') is True
                from liveact_experiments.playback_rewind import owned_action_descriptor, owned_action_file
                owned_action=owned_action_descriptor(body.get('owned_action'))
                if owned_action is not None:
                    if not gesture_history: raise ValueError('owned action requires history')
                    with self._stream_prompt_lock: owned_action_file(record.directory,owned_action)
                if gesture_history and (not interrupt_restart or mode != 'interrupt' or head_only or idle_boundary
                        or os.getenv('LIVEACT_GESTURE_REWIND_HISTORY','0') != '1'):
                    raise ValueError('gesture history unavailable')
                if interrupt_restart and (mode != 'interrupt' or head_only or idle_boundary
                        or os.getenv('LIVEACT_INTERRUPT_RESTART','0') != '1'
                        or not getattr(controller,'audio_wait_poll',False)
                        or (record.directory/'stream_audio.done').exists()):
                    raise ValueError('interrupt restart unavailable')
                if idle_boundary:
                    if mode != 'interrupt' or head_only:
                        raise ValueError('invalid idle interrupt mode')
                    from liveact_experiments.idle_interrupt import require_idle
                    config = _read_json_object(record.directory / 'config.json')
                    rate = int(config.get('stream_audio_sample_rate') or 24000)
                    with self._stream_audio_lock:
                        state = require_idle(controller,(record.directory/'stream_audio.pcm').stat().st_size,
                            rate,finished=(record.directory/'stream_audio.done').exists())
                    if int(preferred) > state['first_frame']:
                        raise ValueError('idle interrupt prefix too short')
                if head_only:
                    state = getattr(controller, 'head_wait', None)
                    if (mode != 'opening' or os.getenv('LIVEACT_HEAD_AUDIO_REPLACE', '0') != '1'
                            or state is None or not state['producer_ready'] or not state['decoder_idle']
                            or time.monotonic()-state['observed'] > .3
                            or state['generation'] != controller.generation
                            or state['first_frame'] < int(body['minimum_frame'])):
                        raise ValueError('no idle audio head')
                    preferred = state['first_frame']
                result = controller.offer(body['minimum_frame'], preferred,
                                          allow_inflight=mode == 'opening' or idle_boundary or interrupt_restart,
                                          allow_gesture_history=gesture_history, owned_action=owned_action)
                if interrupt_restart:
                    result.update(interrupt_restart_supported=True,interrupt_restart_frames=8)
                if idle_boundary:
                    if result['stage'] > state['index'] or result['first_frame'] > state['first_frame']:
                        raise ValueError('idle interrupt boundary advanced')
                    result['idle_boundary_supported'] = True
                    result['idle_boundary_frames'] = 8
                if head_only:
                    if result['stage'] != state['index'] or result['first_frame'] != state['first_frame']:
                        raise ValueError('head reservation changed')
                    result.update(head_only_supported=True,head_frames=state['end_frame']-state['first_frame'],
                                  head_prompt=state['prompt'])
                result['audio_wait_poll'] = bool(getattr(controller, 'audio_wait_poll', False))
                with self._stream_audio_lock:
                    result['consumed_audio_seconds'] = self._stream_consumed_until.get(run_id)
                return jsonify(result), 200
            except (KeyError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc), accepted=False), 409

        @api.post("/api/runs/<run_id>/audio/rewind/commit")
        def commit_playback_rewind(run_id):
            try:
                record = self.runs.require(run_id)
                controller = self._playback_rewinds.get(run_id)
                if controller is None:
                    raise ValueError('playback rewind unavailable')
                body = request.get_json(silent=True) or {}
                if not isinstance(body, dict):
                    raise ValueError('rewind body must be an object')
                mode = body.get('mode', 'interrupt')
                if mode not in ('interrupt', 'opening'):
                    raise ValueError('invalid playback rewind mode')
                prompt = body.get('prompt')
                if not isinstance(prompt, str) or not prompt.strip() or len(prompt)>10000:
                    raise ValueError('listening prompt required')
                head_only = body.get('head_only') is True
                idle_boundary = body.get('idle_boundary') is True
                interrupt_restart = body.get('interrupt_restart') is True
                gesture_history = body.get('gesture_history') is True
                from liveact_experiments.playback_rewind import owned_action_descriptor, owned_action_file
                owned_action=owned_action_descriptor(body.get('owned_action'))
                if owned_action is not None:
                    if not gesture_history: raise ValueError('owned action requires history')
                    with self._stream_prompt_lock: owned_action_file(record.directory,owned_action)
                if gesture_history and (not interrupt_restart or mode != 'interrupt' or head_only or idle_boundary
                        or os.getenv('LIVEACT_GESTURE_REWIND_HISTORY','0') != '1'):
                    raise ValueError('gesture history unavailable')
                if interrupt_restart and (mode != 'interrupt' or head_only or idle_boundary
                        or os.getenv('LIVEACT_INTERRUPT_RESTART','0') != '1'
                        or not getattr(controller,'audio_wait_poll',False)
                        or (record.directory/'stream_audio.done').exists()):
                    raise ValueError('interrupt restart unavailable')
                if idle_boundary and (mode != 'interrupt' or head_only):
                    raise ValueError('invalid idle interrupt mode')
                if head_only and (mode != 'opening' or os.getenv('LIVEACT_HEAD_AUDIO_REPLACE', '0') != '1'):
                    raise ValueError('head replacement disabled')
                config = _read_json_object(record.directory / 'config.json')
                rate = int(config.get('stream_audio_sample_rate') or 24000)
                with controller.lock:
                    reservation = controller.validate(body['token'], body['played_frame'])
                    idle_wait_index = None
                    if idle_boundary:
                        from liveact_experiments.idle_interrupt import require_idle
                        with self._stream_audio_lock:
                            state = require_idle(controller,(record.directory/'stream_audio.pcm').stat().st_size,
                                rate,finished=(record.directory/'stream_audio.done').exists())
                        if reservation[1] > state['index'] or reservation[2] > state['first_frame']:
                            raise ValueError('idle interrupt boundary advanced')
                        idle_wait_index = state['index']
                    # If the producer is waiting for more old PCM, let it reach
                    # the next safe boundary. Do not truncate the prefix here.
                    if not idle_boundary and not interrupt_restart and (mode != 'opening' or not getattr(controller, 'audio_wait_poll', False)):
                        with self._stream_audio_lock:
                            path = record.directory / 'stream_audio.pcm'
                            end = self._stream_consumed_until.get(run_id,0.) + 3.
                            need = round(end*rate)*2
                            have = path.stat().st_size
                            if need>have:
                                with path.open('ab') as pcm: pcm.write(bytes(need-have))
                    if interrupt_restart:
                        job = controller.commit(body['token'],body['played_frame'],prompt,mode=mode,
                                                interrupt_restart=True, gesture_history=gesture_history, owned_action=owned_action)
                    elif idle_boundary:
                        job = controller.commit(body['token'],body['played_frame'],prompt,mode=mode,
                                                idle_boundary=True,idle_wait_index=idle_wait_index)
                    elif head_only:
                        job = controller.commit(body['token'], body['played_frame'], prompt, mode=mode, head_only=True)
                    else:
                        job = controller.commit(body['token'], body['played_frame'], prompt, mode=mode)
                if not job.done.wait(8.):
                    return jsonify(error='rewind completion unknown', fatal=True), 504
                if job.error:
                    return jsonify(error=job.error, **(job.result or {})), 409
                return jsonify(job.result), 200
            except (KeyError, OSError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc), fatal=False), 409

        @api.post("/api/runs/<run_id>/audio/truncate")
        def truncate_run_audio(run_id: str):
            """Drop ungenerated PCM so a new utterance can start at the current picture."""
            try:
                record = self.runs.require(run_id)
                config = _read_json_object(record.directory / "config.json")
                if not config.get("streaming_audio"):
                    raise ValueError("run is not configured for streaming audio")
                sample_rate = int(config.get("stream_audio_sample_rate") or 24000)
                body = request.get_json(silent=True) or {}
                keep_seconds = float(body.get("keep_seconds"))
                from .kv_anchor import enabled as kv_anchor_enabled, resolve_anchor_frame
                proposal = body.get("kv_anchor_proposal")
                anchor_frame = body.get("kv_anchor_frame")
                minimum, preferred = 0, None
                if kv_anchor_enabled() and self.kv_anchor_rebase_supported:
                    if proposal is not None:
                        if not isinstance(proposal, dict):
                            raise ValueError("kv_anchor_proposal must be an object")
                        if not {"frame", "min_frame", "preferred_frame"} <= proposal.keys():
                            raise ValueError("incomplete anchor proposal")
                        anchor_frame = int(proposal["frame"])
                        minimum = int(proposal["min_frame"])
                        preferred = int(proposal["preferred_frame"])
                        if not 0 <= minimum <= preferred <= anchor_frame:
                            raise ValueError("invalid anchor proposal bounds")
                    elif anchor_frame is not None:
                        anchor_frame = max(0, int(anchor_frame))
                else:
                    anchor_frame = None
                path = record.directory / "stream_audio.pcm"
                done = record.directory / "stream_audio.done"
                with self._stream_audio_lock:
                    if done.exists():
                        raise ValueError("stream audio is already finished")
                    total_bytes = path.stat().st_size
                    if body.get("use_consumed_boundary") or anchor_frame is not None:
                        boundary = self._stream_consumed_until.get(run_id)
                        if boundary is None:
                            boundary = (float(body.get("fallback_keep_seconds", keep_seconds))
                                        if body.get("use_consumed_boundary") else keep_seconds)
                        keep_seconds = max(keep_seconds, boundary)
                    keep_bytes = keep_stream_pcm_bytes(
                        total_bytes, keep_seconds, sample_rate
                    )
                    if anchor_frame is not None:
                        anchor_frame = resolve_anchor_frame(
                            anchor_frame, keep_bytes / 2 / sample_rate,
                            consumed_seconds=self._stream_consumed_until.get(run_id),
                            min_frame=minimum, preferred_frame=preferred)
                    if keep_bytes < total_bytes:
                        with path.open("r+b") as handle:
                            handle.truncate(keep_bytes)
                        total_bytes = keep_bytes
                        previous = self._stream_rewind_bytes.get(run_id, keep_bytes)
                        self._stream_rewind_bytes[run_id] = min(previous, keep_bytes)
                    # A later ordinary truncate supersedes a deferred anchor.
                    if anchor_frame is not None:
                        self._stream_kv_anchor[run_id] = anchor_frame
                    else:
                        self._stream_kv_anchor.pop(run_id, None)
            except KeyError:
                return jsonify(error="run not found"), 404
            except (OSError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            return jsonify(
                keep_seconds=keep_seconds,
                total_audio_seconds=total_bytes / 2 / sample_rate,
                kv_anchor_accepted=anchor_frame is not None,
                kv_anchor_frame=anchor_frame,
            ), 200

        @api.post("/api/runs/<run_id>/audio/finish")
        def finish_run_audio(run_id: str):
            try:
                record = self.runs.require(run_id)
                config = _read_json_object(record.directory / "config.json")
                if not config.get("streaming_audio"):
                    raise ValueError("run is not configured for streaming audio")
                path = record.directory / "stream_audio.pcm"
                done = record.directory / "stream_audio.done"
                with self._stream_audio_lock:
                    done.touch(exist_ok=True)
                    total_bytes = path.stat().st_size
                sample_rate = int(config.get("stream_audio_sample_rate") or 24000)
            except KeyError:
                return jsonify(error="run not found"), 404
            except (OSError, TypeError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            return jsonify(
                status="audio_finished",
                total_audio_seconds=total_bytes / 2 / sample_rate,
            )

        @api.get("/api/runs/<run_id>/events")
        def run_events(run_id: str):
            try:
                record = self.runs.require(run_id)
            except KeyError:
                return jsonify(error="run not found"), 404
            last_event_id = request.headers.get("Last-Event-ID") or request.args.get("after", "0")
            try:
                after = int(last_event_id)
            except ValueError:
                after = 0
            return Response(
                record.channel.listen(after_sequence=after),
                mimetype="text/event-stream",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        @api.get("/api/runs/<run_id>/frames")
        def run_frames(run_id: str):
            """Binary push stream of JPEG frames (see events.pack_frame)."""

            try:
                record = self.runs.require(run_id)
            except KeyError:
                return jsonify(error="run not found"), 404
            try:
                after = int(request.args.get("after", "0"))
            except ValueError:
                after = 0
            return Response(
                record.frames.listen(after_index=after),
                mimetype="application/octet-stream",
                headers={
                    "Cache-Control": "no-cache, no-transform",
                    "X-Accel-Buffering": "no",
                    "Connection": "keep-alive",
                },
            )

        def artifact_response(run_id: str, name: str, media_type: str):
            directory = self.resolve_run_directory(run_id)
            if directory is None:
                return jsonify(error="run not found"), 404
            path = directory / name
            if not path.is_file():
                return jsonify(error=f"artifact {name} is not ready"), 404
            return send_file(path, mimetype=media_type, conditional=True)

        @api.get("/api/runs/<run_id>/status.json")
        def run_status_json(run_id: str):
            return artifact_response(run_id, "status.json", "application/json")

        @api.get("/api/runs/<run_id>/config.json")
        def run_config_json(run_id: str):
            return artifact_response(run_id, "config.json", "application/json")

        @api.get("/api/runs/<run_id>/events.json")
        def run_event_snapshot(run_id: str):
            record = self.runs.get(run_id)
            if record is None:
                return jsonify(error="run event history not found"), 404
            try:
                after = int(request.args.get("after", "0"))
                if after < 0:
                    raise ValueError("after must be non-negative")
            except ValueError as exc:
                return jsonify(error=str(exc)), 400
            return jsonify(
                run=record.to_dict(),
                events=[event.to_dict() for event in record.channel.snapshot(after)],
                terminal=record.status in TERMINAL_EVENT_TYPES,
            )

        @api.get("/api/runs/<run_id>/first-frame.jpg")
        def first_frame(run_id: str):
            return artifact_response(run_id, "first-frame.jpg", "image/jpeg")

        @api.get("/api/runs/<run_id>/video.mp4")
        def run_video(run_id: str):
            return artifact_response(run_id, "video.mp4", "video/mp4")

        @api.get("/api/runs/<run_id>/metrics.json")
        def run_metrics(run_id: str):
            return artifact_response(run_id, "metrics.json", "application/json")

        @api.get("/api/runs/<run_id>/first-frame-diff.jpg")
        def first_frame_diff(run_id: str):
            reference_run_id = str(request.args.get("reference") or "")
            candidate_directory = self.resolve_run_directory(run_id)
            reference_directory = self.resolve_run_directory(reference_run_id)
            if candidate_directory is None or reference_directory is None:
                return jsonify(error="candidate or reference run not found"), 404
            candidate = candidate_directory / "first-frame.jpg"
            reference = reference_directory / "first-frame.jpg"
            if not candidate.is_file() or not reference.is_file():
                return jsonify(error="candidate or reference first frame is not ready"), 404
            try:
                payload = _first_frame_diff_jpeg(candidate, reference)
            except (OSError, ValueError) as exc:
                return jsonify(error=str(exc)), 409
            response = send_file(
                io.BytesIO(payload),
                mimetype="image/jpeg",
                download_name=f"{run_id}-vs-{reference_run_id}-first-frame-diff.jpg",
                max_age=300,
            )
            response.headers["X-LiveAct-Diff-Scope"] = "first-frame-absolute-rgb"
            response.headers["X-LiveAct-Diff-Gain"] = "4"
            return response

        @api.post("/api/runs/<run_id>/browser-metrics")
        def browser_metrics(run_id: str):
            try:
                record = self.runs.require(run_id)
            except KeyError:
                return jsonify(error="run not found"), 404
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify(error="JSON object is required"), 400
            path = record.directory / "browser-metrics.json"
            try:
                config = _read_json_object(record.directory / "config.json")
                expected_audio_mode = _normalize_browser_audio_mode(
                    config.get("browser_audio_mode")
                )
                with self._browser_metrics_lock:
                    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
                    if not isinstance(existing, list):
                        raise ValueError("browser-metrics artifact must contain a list")
                    samples, updated = upsert_browser_metric_sample(existing, payload)
                    target_sample_id = str(payload.get("sample_id") or "primary").strip()
                    normalized = next(
                        item
                        for item in samples
                        if item["sample_id"] == target_sample_id
                    )
                    if any(
                        item.get("audio_mode") != expected_audio_mode
                        for item in samples
                    ):
                        raise ValueError(
                            "browser sample audio_mode disagrees with run config"
                        )
                    _atomic_json(path, samples)
            except (KeyError, TypeError, ValueError) as exc:
                return jsonify(error=f"invalid browser metrics: {exc}"), 400
            metrics_path = record.directory / "metrics.json"
            if metrics_path.exists():
                try:
                    run_metrics = RunMetrics.from_dict(
                        json.loads(metrics_path.read_text(encoding="utf-8"))
                    )
                    # The first browser post can race the worker's final
                    # metrics.json write.  A later media upsert must therefore
                    # restore any browser timing that the worker's atomic
                    # replacement did not preserve.  The normalized sample is
                    # authoritative here: upsert_browser_metric_sample rejects
                    # changes to these immutable click/paint/accept fields.
                    browser_timings = {
                        "browser_ttff": normalized["browser_ttff_ms"],
                        "browser_decode": float(normalized.get("decode_ms", 0.0)),
                        "browser_paint": float(normalized.get("paint_ms", 0.0)),
                    }
                    request_to_accepted = normalized.get(
                        "run_request_to_accepted_ms"
                    )
                    if request_to_accepted is not None:
                        browser_timings["run_request_to_accepted"] = float(
                            request_to_accepted
                        )
                    for timing_name, timing_value in browser_timings.items():
                        if timing_name not in run_metrics.timings_ms:
                            run_metrics.add_timing(timing_name, timing_value)
                    audio_start_ms = normalized.get("audio_playback_start_ms")
                    if audio_start_ms is not None and "audio_playback_start" not in run_metrics.timings_ms:
                        run_metrics.add_timing("audio_playback_start", float(audio_start_ms))
                    first_complete_use_ms = normalized.get("first_complete_use_ms")
                    if (
                        first_complete_use_ms is not None
                        and "first_complete_use" not in run_metrics.timings_ms
                    ):
                        run_metrics.add_timing(
                            "first_complete_use", float(first_complete_use_ms)
                        )
                    run_metrics.metadata["preparation_costs"] = {
                        name: normalized.get(name)
                        for name in (
                            "avatar_upload_to_ready_ms",
                            "audio_upload_to_ready_ms",
                            "mask_model_prepare_ms",
                            "static_prepare_ms",
                            "variant_prepare_ms",
                        )
                    }
                    if normalized.get("compile_shape_ms") is not None:
                        run_metrics.metadata["compile_shape_ms"] = normalized[
                            "compile_shape_ms"
                        ]
                    if normalized.get("cold") is not None:
                        run_metrics.cold = bool(normalized["cold"])
                    server_emit = run_metrics.metadata.get("server_emit_epoch_ms")
                    if (
                        normalized["network_segment_available"]
                        and server_emit is not None
                        and "network" not in run_metrics.timings_ms
                    ):
                        offset = float((normalized.get("clock") or {}).get("offset_ms", 0.0))
                        received_epoch = normalized.get("jpeg_received_epoch_ms")
                        network_ms = (
                            float(received_epoch) - (float(server_emit) - offset)
                            if received_epoch is not None else -1.0
                        )
                        if network_ms >= 0:
                            run_metrics.add_timing("network", network_ms)
                    _atomic_json(metrics_path, run_metrics.to_dict())
                except (OSError, TypeError, ValueError, KeyError):
                    # The raw browser sample remains authoritative even if an old
                    # metrics schema cannot be augmented after completion.
                    pass
            try:
                _refresh_artifact_manifest(record.directory)
            except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError) as exc:
                self.capacity_ledger.reconcile(run_id, record.directory)
                return jsonify(error=f"failed to refresh artifact manifest: {exc}"), 500
            try:
                self.capacity_ledger.reconcile(run_id, record.directory)
            except (OSError, TypeError, ValueError) as exc:
                return jsonify(error=f"failed to reconcile artifact capacity: {exc}"), 500
            return jsonify(
                accepted=True,
                updated=updated,
                browser_ttff_ms=normalized["browser_ttff_ms"],
                first_complete_use_ms=normalized.get("first_complete_use_ms"),
                audio_playback_start_ms=normalized.get("audio_playback_start_ms"),
                audio_sensitive_segment_ready_ms=normalized.get(
                    "audio_sensitive_segment_ready_ms"
                ),
                hls_initial_alignment_ms=normalized.get(
                    "hls_initial_alignment_ms"
                ),
                hls_transport_failed=normalized.get("hls_transport_failed", False),
                first_frame_transport=normalized.get("first_frame_transport"),
                first_frame_transport_bytes=normalized.get(
                    "first_frame_transport_bytes"
                ),
            )

        @api.get("/api/clock")
        def clock():
            return jsonify(server_epoch_ms=time.time_ns() / 1_000_000)

        @api.post("/api/browser-benchmarks")
        def create_browser_benchmark():
            payload = request.get_json(silent=True)
            if not isinstance(payload, dict):
                return jsonify(error="JSON object is required"), 400
            try:
                summary = build_browser_benchmark_summary(payload, self.root)
                benchmark_id = uuid.uuid4().hex
                path = self.gallery_root / f"browser-benchmark-{benchmark_id}.json"
                _atomic_json(path, summary)
            except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                return jsonify(error=f"invalid browser benchmark: {exc}"), 400
            return (
                jsonify(
                    benchmark_id=benchmark_id,
                    summary_url=f"/api/browser-benchmarks/{benchmark_id}.json",
                    summary=summary,
                ),
                201,
            )

        @api.get("/api/browser-benchmarks/<benchmark_id>.json")
        def get_browser_benchmark(benchmark_id: str):
            if len(benchmark_id) != 32 or any(
                character not in "0123456789abcdef" for character in benchmark_id
            ):
                return jsonify(error="browser benchmark not found"), 404
            path = self.gallery_root / f"browser-benchmark-{benchmark_id}.json"
            if not path.is_file():
                return jsonify(error="browser benchmark not found"), 404
            return send_file(path, mimetype="application/json", conditional=True)

        @api.get(
            "/api/first-frame-specialist/<resolution>/media/<asset_key>"
        )
        def first_frame_specialist_media(resolution: str, asset_key: str):
            try:
                resolved = resolve_first_frame_specialist_asset(
                    self.first_frame_specialist_report_root,
                    resolution,
                    asset_key,
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                # Fail closed without leaking server filesystem details from a
                # stale or tampered active-report manifest.
                return jsonify(error="specialist active-report manifest is invalid"), 409
            if resolved is None:
                return jsonify(error="specialist media is not declared"), 404
            path, media_type = resolved
            if not path.is_file():
                return jsonify(error="specialist media is not ready"), 404
            response = send_file(path, mimetype=media_type, conditional=True)
            response.headers["X-LiveAct-Metric-Scope"] = "server-pipeline-specialist"
            response.headers["X-LiveAct-Browser-600ms-Acceptance"] = "false"
            return response

        @api.get("/api/gallery")
        def gallery():
            entries: list[dict[str, Any]] = []
            for path in sorted(self.gallery_root.glob("**/*.json")):
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    entries.extend(
                        gallery_entries_from_payload(payload, source_name=path.name)
                    )
                except (OSError, ValueError):
                    continue
            for path in self.quality_report_paths:
                if not path.is_file():
                    continue
                try:
                    quality_payload = json.loads(path.read_text(encoding="utf-8"))
                    is_followup = path.name == "canonical-quality-followup.json"
                    is_transition = path.name == "canonical-quality-transition.json"
                    is_transition_v2 = (
                        path.name == "canonical-quality-transition-v2.json"
                    )
                    is_transition_v3 = (
                        path.name == "canonical-quality-transition-v3.json"
                    )
                    entries = enrich_gallery_entries_with_quality(
                        entries,
                        quality_payload,
                        source_name=path.name,
                        allowed_variants=(
                            _FOLLOWUP_QUALITY_VARIANTS
                            if is_followup
                            else _TRANSITION_QUALITY_VARIANTS
                            if is_transition
                            else _TRANSITION_V2_QUALITY_VARIANTS
                            if is_transition_v2
                            else _TRANSITION_V3_QUALITY_VARIANTS
                            if is_transition_v3
                            else None
                        ),
                        strict_identity=(
                            is_followup
                            or is_transition
                            or is_transition_v2
                            or is_transition_v3
                        ),
                    )
                except (OSError, TypeError, ValueError, json.JSONDecodeError):
                    # A malformed optional report must not take the demo or
                    # already-verified latency gallery offline.
                    continue
            entries = enrich_gallery_entries_with_runtime_diagnostics(
                entries,
                self.root,
            )
            available_codes = {str(item.get("variant", "")).upper() for item in entries}
            variants = [
                {
                    **variant.to_dict(),
                    "available": code in available_codes,
                }
                for code, variant in VARIANTS.items()
            ]
            try:
                first_frame_specialist = build_first_frame_specialist_payload(
                    self.first_frame_specialist_report_root
                )
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                # The independent specialist is optional evidence.  A malformed
                # report must not take the formal R-I gallery offline.
                first_frame_specialist = {
                    "kind": "first_frame_context_specialist",
                    "scope": "server_pipeline_specialist_not_browser_600ms_acceptance",
                    "browser_600ms_acceptance_metric": False,
                    "mode_order": list(_FIRST_FRAME_SPECIALIST_MODES),
                    "tracks": [],
                    "error": str(exc),
                }
            return jsonify(
                entries=entries,
                variants=variants,
                first_frame_specialist=first_frame_specialist,
            )

        @api.get("/api/health")
        def health():
            return jsonify(
                status="ok",
                engine_resolution=list(self.engine_resolution),
                engine_world_size=self.engine_world_size,
                mask_device=self.mask_device,
                queued_or_live_runs=sum(
                    item.status not in TERMINAL_EVENT_TYPES for item in self.runs.list()
                ),
            )

        return api


__all__ = [
    "ExperimentApi",
    "build_first_frame_specialist_payload",
    "build_browser_benchmark_summary",
    "enrich_gallery_entries_with_quality",
    "enrich_gallery_entries_with_runtime_diagnostics",
    "gallery_entries_from_payload",
    "parse_resolution",
    "resolve_first_frame_specialist_asset",
]
