#!/usr/bin/env python3
"""Build a resolution-separated Markdown answer to the four LiveAct questions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


NA = "N/A"
EXPECTED_WARMUPS = 2
EXPECTED_MEASURED = 20
MIN_STEADY_CHUNKS = 30
SHA256_HEX_LENGTH = 64
STEADY_FINGERPRINT_FIELDS = ("avatar_id", "mask_revision", "prompt", "seed")
ROI_DIAGNOSTIC_VARIANTS = ("F", "G", "H", "I")
CANONICAL_REPORT_VARIANTS = tuple("RABCDEFGHI")
FOLLOWUP_REPORT_VARIANTS = tuple("JKLMNOPQ")
ALL_REPORT_VARIANTS = CANONICAL_REPORT_VARIANTS + FOLLOWUP_REPORT_VARIANTS
FIRST_FRAME_CONTEXT_MODES = (
    "t1-control",
    "t1-unmuted-single",
    "t1-unmuted-short-lookahead",
    "t1-audio-kv4",
    "t4-full-slice1",
)
FIRST_FRAME_AUDIO_ARMS = ("audio_a", "audio_b")


def _ordered_report_variants(variants: Any) -> tuple[str, ...]:
    """Keep the legacy R-I rows and append only measured follow-up variants."""

    available = variants if isinstance(variants, Mapping) else {}
    return CANONICAL_REPORT_VARIANTS + tuple(
        code for code in FOLLOWUP_REPORT_VARIANTS if code in available
    )


def _report_variants_for_resolution(
    benchmark: Mapping[str, Any], resolution: str
) -> tuple[str, ...]:
    group = benchmark.get("resolutions", {}).get(resolution, {})
    variants = group.get("variants") if isinstance(group, Mapping) else {}
    return _ordered_report_variants(variants)


def _load_json(path: Optional[Path]) -> dict[str, Any]:
    if path is None:
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def validate_protocol(benchmark: Mapping[str, Any]) -> None:
    protocol = benchmark.get("protocol", {})
    if protocol.get("warmup_runs") != EXPECTED_WARMUPS:
        raise ValueError("benchmark protocol must use exactly 2 warmup runs")
    if protocol.get("measured_runs") != EXPECTED_MEASURED:
        raise ValueError("benchmark protocol must use exactly 20 measured runs")
    if int(protocol.get("steady_chunks", 0)) < MIN_STEADY_CHUNKS:
        raise ValueError("benchmark protocol must require at least 30 steady chunks")
    if protocol.get("resolution_aggregation") != "forbidden":
        raise ValueError("benchmark must explicitly forbid cross-resolution aggregation")


def _audio_sha256(payload: Mapping[str, Any], *, source: str) -> str:
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError(f"{source} has no configuration fingerprint")
    digest = str(configuration.get("audio_sha256") or "").lower()
    if len(digest) != SHA256_HEX_LENGTH or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError(f"{source} has no valid audio_sha256 fingerprint")
    return digest


def _normalized_fingerprint(payload: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    configuration = payload.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError(f"{source} has no configuration fingerprint")
    result: dict[str, Any] = {}
    for field in STEADY_FINGERPRINT_FIELDS:
        if field not in configuration:
            raise ValueError(f"{source} configuration is missing {field}")
        value = configuration[field]
        if field in {"mask_revision", "seed"}:
            if isinstance(value, bool):
                raise ValueError(f"{source} configuration has invalid {field}")
            try:
                value = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{source} configuration has invalid {field}") from exc
        else:
            value = str(value)
            if not value:
                raise ValueError(f"{source} configuration has empty {field}")
        result[field] = value
    return result


def _resolution_geometry(group: Mapping[str, Any], key: str, *, source: str) -> tuple[int, int]:
    value = group.get("resolution")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        try:
            resolution = (int(value[0]), int(value[1]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source} resolution {key} has invalid geometry") from exc
    else:
        try:
            resolution = tuple(int(part) for part in key.lower().split("x", 1))
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f"{source} resolution {key} has no valid geometry") from exc
    if len(resolution) != 2 or any(value <= 0 for value in resolution):
        raise ValueError(f"{source} resolution {key} has invalid geometry")
    canonical_key = f"{resolution[0]}x{resolution[1]}"
    if canonical_key != key:
        raise ValueError(
            f"{source} resolution key/geometry mismatch: {key} != {canonical_key}"
        )
    return resolution


def validate_steady_matrix(
    benchmark: Mapping[str, Any], steady_matrix: Mapping[str, Any]
) -> dict[str, str]:
    """Validate a steady-only companion while intentionally allowing different audio."""

    if steady_matrix.get("mode") != "steady_only":
        raise ValueError("--steady-matrix must contain a steady_only result")
    steady_protocol = steady_matrix.get("protocol")
    if not isinstance(steady_protocol, Mapping):
        raise ValueError("steady matrix has no protocol")
    if int(steady_protocol.get("steady_chunks", 0)) < MIN_STEADY_CHUNKS:
        raise ValueError("steady matrix must require at least 30 steady chunks")
    if steady_protocol.get("resolution_aggregation") != "forbidden":
        raise ValueError("steady matrix must forbid cross-resolution aggregation")

    ttff_fingerprint = _normalized_fingerprint(benchmark, source="TTFF benchmark")
    steady_fingerprint = _normalized_fingerprint(steady_matrix, source="steady matrix")
    mismatched = [
        field
        for field in STEADY_FINGERPRINT_FIELDS
        if ttff_fingerprint[field] != steady_fingerprint[field]
    ]
    if mismatched:
        raise ValueError(
            "TTFF/steady configuration fingerprint mismatch: " + ", ".join(mismatched)
        )

    ttff_resolutions = benchmark.get("resolutions")
    steady_resolutions = steady_matrix.get("resolutions")
    if not isinstance(ttff_resolutions, Mapping) or not isinstance(steady_resolutions, Mapping):
        raise ValueError("TTFF and steady matrices must contain resolution objects")
    if not steady_resolutions:
        raise ValueError("steady matrix contains no resolution results")
    for raw_key, raw_group in steady_resolutions.items():
        key = str(raw_key)
        if key not in ttff_resolutions:
            raise ValueError(f"steady matrix contains unknown TTFF resolution {key}")
        if not isinstance(raw_group, Mapping):
            raise ValueError(f"steady matrix resolution {key} is not an object")
        ttff_group = ttff_resolutions[key]
        if not isinstance(ttff_group, Mapping):
            raise ValueError(f"TTFF benchmark resolution {key} is not an object")
        if _resolution_geometry(raw_group, key, source="steady matrix") != _resolution_geometry(
            ttff_group, key, source="TTFF benchmark"
        ):
            raise ValueError(f"TTFF/steady resolution mismatch for {key}")
        ttff_winner = str(ttff_group.get("winner") or "N/A").upper()
        steady_winner = str(raw_group.get("winner") or "N/A").upper()
        if ttff_winner != "N/A" and steady_winner != "N/A" and ttff_winner != steady_winner:
            raise ValueError(
                f"TTFF/steady winner mismatch for {key}: {ttff_winner} != {steady_winner}"
            )
        raw_steady = raw_group.get("steady")
        if not isinstance(raw_steady, Mapping) or not raw_steady:
            raise ValueError(f"steady matrix resolution {key} has no steady cells")
        for variant, raw_cell in raw_steady.items():
            if not isinstance(raw_cell, Mapping) or raw_cell.get("status") != "ok":
                continue
            if raw_cell.get("warmup_runs_discarded") != EXPECTED_WARMUPS:
                raise ValueError(
                    f"steady matrix {key}/{variant} did not discard two warmup runs"
                )
            warmup_ids = raw_cell.get("warmup_run_ids")
            if not isinstance(warmup_ids, list) or len(warmup_ids) != EXPECTED_WARMUPS:
                raise ValueError(
                    f"steady matrix {key}/{variant} has incomplete warmup provenance"
                )

    # Audio is intentionally not part of the equality check.  Both hashes are
    # returned so the report can display the protocol separation prominently.
    return {
        "ttff_audio_sha256": _audio_sha256(benchmark, source="TTFF benchmark"),
        "steady_audio_sha256": _audio_sha256(steady_matrix, source="steady matrix"),
    }


def _variant_cell(
    payload: Mapping[str, Any], resolution: str, variant: str
) -> Mapping[str, Any]:
    return (
        payload.get("resolutions", {})
        .get(resolution, {})
        .get("variants", {})
        .get(variant, {})
    )


def _metric_p95(cell: Mapping[str, Any], name: str = "browser_ttff") -> Optional[float]:
    if cell.get("warmup_runs_discarded") != EXPECTED_WARMUPS:
        return None
    if cell.get("measured_run_count") != EXPECTED_MEASURED:
        return None
    metric = cell.get("metrics", {}).get(name, {})
    if not isinstance(metric, Mapping) or metric.get("status") != "ok":
        return None
    samples = metric.get("samples")
    summary = metric.get("summary", {})
    if not isinstance(samples, list) or len(samples) != EXPECTED_MEASURED:
        return None
    if not isinstance(summary, Mapping) or summary.get("count") != EXPECTED_MEASURED:
        return None
    if any(
        isinstance(sample, bool)
        or not isinstance(sample, (int, float))
        or not math.isfinite(float(sample))
        for sample in samples
    ):
        return None
    value = summary.get("p95")
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


def _quality_stat(
    quality: Mapping[str, Any],
    resolution: str,
    variant: str,
    metric_name: str,
    statistic: str,
) -> Optional[float]:
    resolutions = quality.get("resolutions")
    if not isinstance(resolutions, Mapping):
        return None

    def metric_value(group: Mapping[str, Any]) -> Optional[float]:
        variants = group.get("variants")
        cell = variants.get(variant) if isinstance(variants, Mapping) else None
        metrics = cell.get("metrics") if isinstance(cell, Mapping) else None
        metric = metrics.get(metric_name) if isinstance(metrics, Mapping) else None
        if not isinstance(metric, Mapping) or metric.get("status") != "ok":
            return None
        value = metric.get(statistic)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        ):
            return float(value)
        return None

    # Preserve compatibility with the original one-group-per-resolution quality
    # matrix.  If such a group exists, its failure must not be hidden by falling
    # back to any additional sample groups.
    direct_group = resolutions.get(resolution)
    if isinstance(direct_group, Mapping):
        return metric_value(direct_group)

    try:
        target_width, target_height = (int(piece) for piece in resolution.split("x", 1))
    except (AttributeError, TypeError, ValueError):
        return None

    matching_groups: list[Mapping[str, Any]] = []
    for raw_group in resolutions.values():
        if not isinstance(raw_group, Mapping):
            continue
        geometry = raw_group.get("resolution")
        if (
            isinstance(geometry, Sequence)
            and not isinstance(geometry, (str, bytes))
            and len(geometry) == 2
        ):
            try:
                parsed = (int(geometry[0]), int(geometry[1]))
            except (TypeError, ValueError):
                continue
            if parsed == (target_width, target_height):
                matching_groups.append(raw_group)
    if not matching_groups:
        return None

    # Canonical gallery quality is grouped by sample_id@resolution.  Average
    # samples equally, but only if every matching sample has a finite successful
    # metric for this variant.  This prevents a damaged or missing sample from
    # being silently dropped and keeps the two resolution tracks disjoint.
    values: list[float] = []
    for group in matching_groups:
        value = metric_value(group)
        if value is None:
            return None
        values.append(value)
    return math.fsum(values) / len(values)


def _quality_mean(
    quality: Mapping[str, Any], resolution: str, variant: str, metric_name: str
) -> Optional[float]:
    return _quality_stat(quality, resolution, variant, metric_name, "mean")


def _quality_p95(
    quality: Mapping[str, Any], resolution: str, variant: str, metric_name: str
) -> Optional[float]:
    return _quality_stat(quality, resolution, variant, metric_name, "p95")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot summarize an empty sample list")
    position = (len(ordered) - 1) * percentile
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def _strict_finite_number(value: Any, *, field: str, positive: bool = False) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or (positive and float(value) <= 0)
        or (not positive and float(value) < 0)
    ):
        qualifier = "positive " if positive else "non-negative "
        raise ValueError(f"ROI diagnostic {field} must be a finite {qualifier}number")
    return float(value)


def _strict_metric_summary(cell: Mapping[str, Any], name: str) -> tuple[float, float]:
    metrics = cell.get("metrics")
    metric = metrics.get(name) if isinstance(metrics, Mapping) else None
    if not isinstance(metric, Mapping) or metric.get("status") != "ok":
        raise ValueError(f"ROI diagnostic metric {name} is not ok")
    samples = metric.get("samples")
    summary = metric.get("summary")
    if (
        not isinstance(samples, list)
        or len(samples) != EXPECTED_MEASURED
        or not isinstance(summary, Mapping)
        or summary.get("count") != EXPECTED_MEASURED
    ):
        raise ValueError(
            f"ROI diagnostic metric {name} must contain exactly {EXPECTED_MEASURED} samples"
        )
    for index, value in enumerate(samples):
        _strict_finite_number(value, field=f"{name}.samples[{index}]")
    p50 = _strict_finite_number(summary.get("p50"), field=f"{name}.summary.p50")
    p95 = _strict_finite_number(summary.get("p95"), field=f"{name}.summary.p95")
    return p50, p95


def _safe_run_directory(
    artifact_root: Path, run_id: Any, *, source: str = "ROI diagnostic"
) -> Path:
    text = str(run_id or "")
    if not text or Path(text).name != text or text in {".", ".."}:
        raise ValueError(f"{source} contains unsafe run_id {text!r}")
    root = artifact_root.resolve()
    directory = (root / text).resolve()
    if directory.parent != root or not directory.is_dir():
        raise ValueError(f"{source} run directory is missing: {directory}")
    return directory


def _load_json_object(
    path: Path, *, label: str, source: str = "ROI diagnostic"
) -> Mapping[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{source} cannot read {label}: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"{source} {label} must be a JSON object: {path}")
    return payload


def validate_roi_diagnostics(
    benchmark: Mapping[str, Any],
    diagnostics: Sequence[Mapping[str, Any]],
    *,
    artifact_root: Path,
) -> dict[str, Any]:
    """Validate and summarize synthetic ROI evidence without touching main winners."""

    if not diagnostics:
        return {}
    root = artifact_root.resolve()
    if not root.is_dir():
        raise ValueError(f"ROI diagnostic artifact root is not a directory: {root}")
    main_groups = benchmark.get("resolutions")
    if not isinstance(main_groups, Mapping):
        raise ValueError("main benchmark has no resolutions object")
    main_configuration = benchmark.get("configuration")
    if not isinstance(main_configuration, Mapping):
        raise ValueError("main benchmark has no configuration fingerprint")

    shared_fingerprint: Optional[dict[str, Any]] = None
    shared_artifact_fingerprint: Optional[dict[str, Any]] = None
    result: dict[str, Any] = {}
    for payload_index, payload in enumerate(diagnostics):
        validate_protocol(payload)
        groups = payload.get("resolutions")
        if not isinstance(groups, Mapping) or len(groups) != 1:
            raise ValueError("each --roi-diagnostic file must contain exactly one resolution")
        resolution, raw_group = next(iter(groups.items()))
        resolution = str(resolution)
        if resolution in result:
            raise ValueError(f"duplicate ROI diagnostic resolution {resolution}")
        if resolution not in main_groups:
            raise ValueError(f"ROI diagnostic resolution {resolution} is absent from main benchmark")
        if not isinstance(raw_group, Mapping):
            raise ValueError(f"ROI diagnostic resolution {resolution} is not an object")
        main_group = main_groups[resolution]
        if not isinstance(main_group, Mapping):
            raise ValueError(f"main benchmark resolution {resolution} is not an object")
        if _resolution_geometry(raw_group, resolution, source="ROI diagnostic") != (
            _resolution_geometry(main_group, resolution, source="main benchmark")
        ):
            raise ValueError(f"ROI diagnostic geometry mismatch for {resolution}")

        variants = raw_group.get("variants")
        if not isinstance(variants, Mapping) or set(variants) != set(ROI_DIAGNOSTIC_VARIANTS):
            raise ValueError("ROI diagnostic must contain only and exactly variants F/G/H/I")
        configuration = payload.get("configuration")
        if not isinstance(configuration, Mapping):
            raise ValueError("ROI diagnostic has no configuration fingerprint")
        fingerprint = {
            "avatar_id": str(configuration.get("avatar_id") or ""),
            "mask_revision": configuration.get("mask_revision"),
            "audio_sha256": _audio_sha256(payload, source="ROI diagnostic"),
            "prompt": str(configuration.get("prompt") or ""),
            "seed": configuration.get("seed"),
        }
        if not fingerprint["avatar_id"] or not fingerprint["prompt"]:
            raise ValueError("ROI diagnostic has an incomplete synthetic fingerprint")
        for integer_field in ("mask_revision", "seed"):
            value = fingerprint[integer_field]
            if isinstance(value, bool):
                raise ValueError(f"ROI diagnostic has invalid {integer_field}")
            try:
                fingerprint[integer_field] = int(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"ROI diagnostic has invalid {integer_field}") from exc
        if shared_fingerprint is None:
            shared_fingerprint = fingerprint
        elif shared_fingerprint != fingerprint:
            raise ValueError("ROI diagnostic files have different synthetic fingerprints")
        if fingerprint["avatar_id"] == str(main_configuration.get("avatar_id") or ""):
            raise ValueError("ROI diagnostic must use a distinct synthetic avatar")
        for field in ("audio_sha256", "prompt", "seed"):
            main_value = (
                _audio_sha256(benchmark, source="main benchmark")
                if field == "audio_sha256"
                else main_configuration.get(field)
            )
            if fingerprint[field] != main_value:
                raise ValueError(f"ROI diagnostic/main fingerprint mismatch: {field}")

        summarized_variants: dict[str, Any] = {}
        for code in ROI_DIAGNOSTIC_VARIANTS:
            cell = variants[code]
            if not isinstance(cell, Mapping) or cell.get("status") != "ok":
                raise ValueError(f"ROI diagnostic {resolution}/{code} is not ok")
            if cell.get("warmup_runs_discarded") != EXPECTED_WARMUPS:
                raise ValueError(f"ROI diagnostic {resolution}/{code} must discard 2 warmups")
            if cell.get("measured_run_count") != EXPECTED_MEASURED:
                raise ValueError(f"ROI diagnostic {resolution}/{code} must contain 20 measured runs")
            if cell.get("audio_sha256") != fingerprint["audio_sha256"]:
                raise ValueError(f"ROI diagnostic {resolution}/{code} has wrong audio SHA256")
            run_ids = cell.get("run_ids")
            if not isinstance(run_ids, list) or len(run_ids) != EXPECTED_MEASURED:
                raise ValueError(f"ROI diagnostic {resolution}/{code} must list 20 measured run ids")
            browser_batch = cell.get("browser_benchmark")
            if not isinstance(browser_batch, Mapping):
                raise ValueError(f"ROI diagnostic {resolution}/{code} has no browser batch proof")
            warmup_ids = browser_batch.get("warmup_run_ids")
            measured_ids = browser_batch.get("measured_run_ids")
            if not isinstance(warmup_ids, list) or len(warmup_ids) != EXPECTED_WARMUPS:
                raise ValueError(
                    f"ROI diagnostic {resolution}/{code} must list 2 discarded warmup ids"
                )
            if measured_ids != run_ids:
                raise ValueError(f"ROI diagnostic {resolution}/{code} measured run ids disagree")
            browser_p50, browser_p95 = _strict_metric_summary(cell, "browser_ttff")
            server_p50, server_p95 = _strict_metric_summary(cell, "server_emit")

            counter_samples: dict[str, list[float]] = {
                "full_tokens_per_latent": [],
                "tokens_per_latent": [],
                "roi_coverage_ppm": [],
                "kv_bytes_allocated": [],
                "peak_vram_bytes": [],
                "prepare_ms": [],
            }
            cell_artifact_fingerprint: Optional[dict[str, Any]] = None
            for run_id in run_ids:
                directory = _safe_run_directory(root, run_id)
                config = _load_json_object(directory / "config.json", label="config")
                metrics = _load_json_object(directory / "metrics.json", label="metrics")
                config_variant = config.get("variant")
                if not isinstance(config_variant, Mapping) or config_variant.get("code") != code:
                    raise ValueError(f"ROI diagnostic run {run_id} has wrong variant")
                if tuple(config.get("resolution") or ()) != tuple(raw_group.get("resolution") or ()):
                    raise ValueError(f"ROI diagnostic run {run_id} has wrong resolution")
                if config.get("prompt") != fingerprint["prompt"] or config.get("seed") != fingerprint["seed"]:
                    raise ValueError(f"ROI diagnostic run {run_id} has wrong prompt/seed")
                mask = config.get("mask_revision")
                if not isinstance(mask, Mapping):
                    raise ValueError(f"ROI diagnostic run {run_id} has no mask fingerprint")
                if (
                    mask.get("avatar_id") != fingerprint["avatar_id"]
                    or mask.get("revision") != fingerprint["mask_revision"]
                ):
                    raise ValueError(f"ROI diagnostic run {run_id} has wrong avatar/mask revision")
                mask_coverage = _strict_finite_number(
                    mask.get("coverage"), field=f"{run_id}.mask.coverage"
                )
                if mask_coverage > 1.0:
                    raise ValueError(f"ROI diagnostic run {run_id} mask coverage exceeds 1")
                mask_image_sha = str(mask.get("image_sha256") or "")
                mask_model_revision = str(mask.get("model_revision") or "")
                if not mask_image_sha or not mask_model_revision:
                    raise ValueError(f"ROI diagnostic run {run_id} has incomplete mask fingerprint")
                audio_path = directory / "input_audio.wav"
                avatar_path = directory / "input_avatar.png"
                mask_path = directory / f"mask-r{fingerprint['mask_revision']}.png"
                for artifact in (audio_path, avatar_path, mask_path):
                    if not artifact.is_file():
                        raise ValueError(f"ROI diagnostic input artifact is missing: {artifact}")
                audio_sha = _file_sha256(audio_path)
                if audio_sha != fingerprint["audio_sha256"]:
                    raise ValueError(f"ROI diagnostic run {run_id} has wrong audio SHA256")

                metadata = metrics.get("metadata")
                counters = metrics.get("counters")
                if not isinstance(metadata, Mapping) or not isinstance(counters, Mapping):
                    raise ValueError(f"ROI diagnostic run {run_id} has incomplete metrics")
                metric_variant = metadata.get("variant")
                if (
                    metrics.get("variant_code") != code
                    or not isinstance(metric_variant, Mapping)
                    or metric_variant.get("code") != code
                    or tuple(metrics.get("resolution") or ()) != tuple(raw_group.get("resolution") or ())
                ):
                    raise ValueError(f"ROI diagnostic run {run_id} metrics fingerprint mismatch")
                precompute = metadata.get("precompute")
                if not isinstance(precompute, Mapping):
                    raise ValueError(f"ROI diagnostic run {run_id} has no precompute metrics")
                for field in (
                    "full_tokens_per_latent",
                    "tokens_per_latent",
                    "roi_coverage_ppm",
                    "kv_bytes_allocated",
                    "peak_vram_bytes",
                ):
                    counter_samples[field].append(
                        _strict_finite_number(
                            counters.get(field), field=f"{run_id}.counters.{field}", positive=True
                        )
                    )
                counter_samples["prepare_ms"].append(
                    _strict_finite_number(
                        precompute.get("prepare_ms"), field=f"{run_id}.precompute.prepare_ms"
                    )
                )
                artifact_fingerprint = {
                    "avatar_sha256": _file_sha256(avatar_path),
                    "mask_sha256": _file_sha256(mask_path),
                    "mask_image_sha256": mask_image_sha,
                    "mask_model_revision": mask_model_revision,
                    "mask_coverage": mask_coverage,
                    "model_revision": str(metadata.get("model_revision") or ""),
                }
                if not artifact_fingerprint["model_revision"]:
                    raise ValueError(f"ROI diagnostic run {run_id} has no LiveAct model revision")
                if cell_artifact_fingerprint is None:
                    cell_artifact_fingerprint = artifact_fingerprint
                elif cell_artifact_fingerprint != artifact_fingerprint:
                    raise ValueError(f"ROI diagnostic {resolution}/{code} input artifacts disagree")

            assert cell_artifact_fingerprint is not None
            if shared_artifact_fingerprint is None:
                shared_artifact_fingerprint = cell_artifact_fingerprint
            elif shared_artifact_fingerprint != cell_artifact_fingerprint:
                raise ValueError("ROI diagnostic files/variants have different avatar or mask artifacts")
            summarized_variants[code] = {
                "browser_p50_ms": browser_p50,
                "browser_p95_ms": browser_p95,
                "server_p50_ms": server_p50,
                "server_p95_ms": server_p95,
                **{
                    field: _percentile(values, 0.5)
                    for field, values in counter_samples.items()
                    if field != "prepare_ms"
                },
                "prepare_p50_ms": _percentile(counter_samples["prepare_ms"], 0.5),
                "prepare_p95_ms": _percentile(counter_samples["prepare_ms"], 0.95),
            }
        assert shared_artifact_fingerprint is not None
        result[resolution] = {
            "resolution": list(raw_group.get("resolution") or ()),
            "fingerprint": dict(shared_fingerprint or {}),
            "artifact_fingerprint": dict(shared_artifact_fingerprint),
            "variants": summarized_variants,
            "source_index": payload_index,
        }
    return result


def _roi_diagnostic_section(summary: Mapping[str, Any], resolution: str) -> list[str]:
    group = summary.get(resolution)
    if not isinstance(group, Mapping):
        return []
    variants = group.get("variants")
    artifacts = group.get("artifact_fingerprint")
    if not isinstance(variants, Mapping) or not isinstance(artifacts, Mapping):
        return []
    mask_coverage = float(artifacts["mask_coverage"]) * 100.0
    lines = [
        "### 合成人物 ROI 诊断（非 canonical）",
        "",
        (
            "> **隔离证据：这是合成诊断头像，不属于 canonical TTFF/质量验收，"
            "不得与主矩阵合并、不得改变主 winner，也不得据此授予绿色质量徽标。**"
        ),
        f"> soft mask 原始覆盖率：{mask_coverage:.3f}%。",
        "",
        "| 版本 | compute tokens（覆盖） | KV | prepare p50/p95 | Browser p50/p95 | Server p50/p95 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for code in ROI_DIAGNOSTIC_VARIANTS:
        cell = variants[code]
        token_coverage = 100.0 * float(cell["tokens_per_latent"]) / float(
            cell["full_tokens_per_latent"]
        )
        lines.append(
            f"| {code} | {int(cell['tokens_per_latent'])}/{int(cell['full_tokens_per_latent'])} "
            f"({token_coverage:.3f}%) | {float(cell['kv_bytes_allocated']) / (1024 ** 3):.3f} GiB | "
            f"{float(cell['prepare_p50_ms']):.1f}/{float(cell['prepare_p95_ms']):.1f} ms | "
            f"{float(cell['browser_p50_ms']):.1f}/{float(cell['browser_p95_ms']):.1f} ms | "
            f"{float(cell['server_p50_ms']):.1f}/{float(cell['server_p95_ms']):.1f} ms |"
        )
    baseline = variants["F"]
    for code, label in (("H", "KV-only"), ("I", "完整 ROI Q/K/V/FFN")):
        cell = variants[code]
        token_reduction = 100.0 * (
            1.0 - float(cell["tokens_per_latent"]) / float(baseline["tokens_per_latent"])
        )
        kv_reduction = 100.0 * (
            1.0 - float(cell["kv_bytes_allocated"]) / float(baseline["kv_bytes_allocated"])
        )
        server_change = 100.0 * (
            float(baseline["server_p50_ms"]) - float(cell["server_p50_ms"])
        ) / float(baseline["server_p50_ms"])
        browser_change = 100.0 * (
            float(baseline["browser_p50_ms"]) - float(cell["browser_p50_ms"])
        ) / float(baseline["browser_p50_ms"])
        lines.append(
            f"- {label}（{code} vs F）：token 减少 {token_reduction:.3f}%，"
            f"KV 减少 {kv_reduction:.3f}%；server p50 变化 {server_change:+.2f}%，"
            f"Browser p50 变化 {browser_change:+.2f}%（正数表示延迟下降）。"
        )
    return lines


def _complete_numeric_summary(
    records: Sequence[Mapping[str, Any]],
    field: str,
    *,
    allow_negative: bool = False,
) -> Optional[dict[str, float]]:
    """Summarize a field only when every formal measured run records it."""

    if len(records) != EXPECTED_MEASURED:
        return None
    values: list[float] = []
    for record in records:
        value = record.get(field)
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or (not allow_negative and float(value) < 0)
        ):
            raise ValueError(f"browser audio field {field} contains an invalid value")
        values.append(float(value))
    return {
        "p50": _percentile(values, 0.50),
        "p95": _percentile(values, 0.95),
        "max": max(values),
        "sum": math.fsum(values),
    }


def _complete_boolean_count(
    records: Sequence[Mapping[str, Any]], field: str
) -> Optional[int]:
    if len(records) != EXPECTED_MEASURED:
        return None
    values: list[bool] = []
    for record in records:
        value = record.get(field)
        if value is None:
            return None
        if not isinstance(value, bool):
            raise ValueError(f"browser audio field {field} must be boolean")
        values.append(value)
    return sum(values)


def _browser_measured_run_ids(cell: Mapping[str, Any]) -> Optional[list[str]]:
    batch = cell.get("browser_benchmark")
    if not isinstance(batch, Mapping):
        return None
    raw_ids = batch.get("measured_run_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) != EXPECTED_MEASURED:
        return None
    if cell.get("measured_run_count") != EXPECTED_MEASURED:
        return None
    ids = [str(value or "") for value in raw_ids]
    if len(set(ids)) != EXPECTED_MEASURED or any(not value for value in ids):
        raise ValueError("browser benchmark measured run ids must be unique and non-empty")
    return ids


def _browser_audio_cell_summary(
    cell: Mapping[str, Any],
    *,
    artifact_root: Path,
    resolution: str,
    variant: str,
) -> dict[str, Any]:
    run_ids = _browser_measured_run_ids(cell)
    if run_ids is None:
        return {"status": "N/A", "reason": "no verified 20-run browser artifact set"}

    metric = cell.get("metrics", {}).get("browser_ttff", {})
    expected_ttff = metric.get("samples") if isinstance(metric, Mapping) else None
    if not isinstance(expected_ttff, list) or len(expected_ttff) != EXPECTED_MEASURED:
        return {"status": "N/A", "reason": "browser TTFF samples are incomplete"}

    browser_records: list[Mapping[str, Any]] = []
    final_media_records: list[Mapping[str, Any]] = []
    for index, run_id in enumerate(run_ids):
        directory = _safe_run_directory(
            artifact_root,
            run_id,
            source=f"main browser audio {resolution}/{variant}",
        )
        try:
            raw_browser = json.loads(
                (directory / "browser-metrics.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"cannot read browser audio metrics for run {run_id}"
            ) from exc
        if not isinstance(raw_browser, list) or len(raw_browser) != 1:
            raise ValueError(
                f"run {run_id} must contain exactly one browser metric sample"
            )
        sample = raw_browser[0]
        if not isinstance(sample, Mapping):
            raise ValueError(f"run {run_id} browser metric sample is not an object")
        actual_ttff = sample.get("browser_ttff_ms")
        expected = expected_ttff[index]
        if (
            isinstance(actual_ttff, bool)
            or not isinstance(actual_ttff, (int, float))
            or not math.isfinite(float(actual_ttff))
            or isinstance(expected, bool)
            or not isinstance(expected, (int, float))
            or not math.isclose(
                float(actual_ttff), float(expected), rel_tol=0.0, abs_tol=1e-6
            )
        ):
            raise ValueError(
                f"run {run_id} browser TTFF disagrees with the benchmark matrix"
            )
        browser_records.append(sample)

        metrics = _load_json_object(
            directory / "metrics.json",
            label="metrics",
            source=f"main browser audio {resolution}/{variant}",
        )
        if metrics.get("variant_code") not in {None, variant}:
            raise ValueError(f"run {run_id} metrics variant does not match {variant}")
        geometry = metrics.get("resolution")
        if geometry is not None:
            expected_geometry = [int(piece) for piece in resolution.split("x", 1)]
            if list(geometry) != expected_geometry:
                raise ValueError(f"run {run_id} metrics resolution does not match {resolution}")
        metadata = metrics.get("metadata")
        final_media = (
            metadata.get("final_video_media")
            if isinstance(metadata, Mapping)
            else None
        )
        final_media_records.append(
            final_media if isinstance(final_media, Mapping) else {}
        )

    def uniform_text(field: str) -> Optional[str]:
        values: list[str] = []
        for record in browser_records:
            value = record.get(field)
            if value is None:
                return None
            text = str(value).strip()
            if not text:
                return None
            values.append(text)
        unique = set(values)
        return values[0] if len(unique) == 1 else "mixed"

    def uniform_bool(field: str) -> Optional[bool | str]:
        count = _complete_boolean_count(browser_records, field)
        if count is None:
            return None
        if count == 0:
            return False
        if count == EXPECTED_MEASURED:
            return True
        return "mixed"

    audio_mode = uniform_text("audio_mode")
    hls_initial_alignment = _complete_numeric_summary(
        browser_records, "hls_initial_alignment_ms"
    )
    aligned_uploaded_audio = (
        audio_mode == "uploaded_audio_master" and hls_initial_alignment is not None
    )
    hard_corrections = (
        _complete_numeric_summary(browser_records, "audio_video_hard_corrections")
        if aligned_uploaded_audio
        else None
    )
    return {
        "status": "ok",
        "run_count": EXPECTED_MEASURED,
        "audio_mode": audio_mode,
        "audio_primed_count": _complete_boolean_count(browser_records, "audio_primed"),
        "audio_playback_blocked_count": _complete_boolean_count(
            browser_records, "audio_playback_blocked"
        ),
        "audio_playback_start_ms": _complete_numeric_summary(
            browser_records, "audio_playback_start_ms"
        ),
        "audio_sensitive_segment_ready_ms": _complete_numeric_summary(
            browser_records, "audio_sensitive_segment_ready_ms"
        ),
        "hls_initial_alignment_ms": hls_initial_alignment,
        "audio_video_max_drift_ms": (
            _complete_numeric_summary(browser_records, "audio_video_max_drift_ms")
            if aligned_uploaded_audio
            else None
        ),
        "audio_video_hard_corrections": hard_corrections,
        "audio_sensitive_first_frame_excluded": uniform_bool(
            "audio_sensitive_first_frame_excluded"
        ),
        "audio_sensitive_claim_scope": uniform_text(
            "audio_sensitive_claim_scope"
        ),
        "final_video_media": {
            "av_start_delta_seconds": _complete_numeric_summary(
                final_media_records,
                "av_start_delta_seconds",
                allow_negative=True,
            ),
            "av_duration_delta_seconds": _complete_numeric_summary(
                final_media_records,
                "av_duration_delta_seconds",
                allow_negative=True,
            ),
            "av_sync_within_250ms_count": _complete_boolean_count(
                final_media_records, "av_sync_within_250ms"
            ),
        },
    }


def validate_browser_audio_artifacts(
    benchmark: Mapping[str, Any], *, artifact_root: Path
) -> dict[str, Any]:
    """Read late browser audio updates without substituting them for visual TTFF."""

    root = artifact_root.resolve()
    if not root.is_dir():
        raise ValueError(f"main browser artifact root is not a directory: {root}")
    output: dict[str, Any] = {}
    resolutions = benchmark.get("resolutions")
    if not isinstance(resolutions, Mapping):
        raise ValueError("benchmark has no resolutions object")
    for resolution, raw_group in resolutions.items():
        group = raw_group if isinstance(raw_group, Mapping) else {}
        variants = group.get("variants")
        variants = variants if isinstance(variants, Mapping) else {}
        output[str(resolution)] = {
            code: _browser_audio_cell_summary(
                cell if isinstance(cell, Mapping) else {},
                artifact_root=root,
                resolution=str(resolution),
                variant=code,
            )
            for code in _ordered_report_variants(variants)
            for cell in [variants.get(code, {})]
        }
    return output


def _summary_pair(value: Any, *, unit: str = "ms") -> str:
    if not isinstance(value, Mapping):
        return NA
    p50 = value.get("p50")
    p95 = value.get("p95")
    if not all(
        isinstance(item, (int, float))
        and not isinstance(item, bool)
        and math.isfinite(float(item))
        for item in (p50, p95)
    ):
        return NA
    return f"{float(p50):.1f}/{float(p95):.1f} {unit}"


def _browser_audio_section(summary: Mapping[str, Any], resolution: str) -> list[str]:
    group = summary.get(resolution)
    group = group if isinstance(group, Mapping) else {}
    lines = [
        "### 浏览器声音启动与 A/V 同步审计",
        "",
        (
            "该表从同一组 20 个 measured run 的 `browser-metrics.json` late-upsert 与 "
            "`metrics.json.metadata.final_video_media` 读取；视觉 Browser TTFF 仍以 Canvas "
            "paint 为终点。字段未覆盖全部 20 次时显示 N/A，且不会被解释为首帧已受音频驱动。"
            "HLS initial alignment 字段定义为 click→HLS/audio 从共同 seekable 起点启动且"
            "真实偏差 ≤80 ms 的等待时间，不进入后续 250 ms "
            "监控的稳态 drift 或 hard-correction 统计；后二者只在 uploaded_audio_master "
            "且 20/20 均完成初始对齐时汇总，silent_benchmark 一律为 N/A。最终 MP4 的硬门槛为起点差 "
            "≤100 ms、音视频时长差 ≤250 ms。"
        ),
        "",
        "| 版本 | audio mode | 播放启动 p50/p95 | 音频敏感段就绪 p50/p95 | 首帧音频口径 | HLS 同步启动等待 p50/p95 | 稳态 max A/V drift p50/p95 | hard corrections（总/最大） | blocked | MP4 A/V 校验 |",
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for code in _ordered_report_variants(group):
        cell = group.get(code)
        cell = cell if isinstance(cell, Mapping) else {}
        if cell.get("status") != "ok":
            lines.append(
                f"| {code} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} |"
            )
            continue
        corrections = cell.get("audio_video_hard_corrections")
        if isinstance(corrections, Mapping):
            corrections_text = (
                f"{float(corrections['sum']):.0f} / "
                f"{float(corrections['max']):.0f}"
            )
        else:
            corrections_text = NA
        blocked = cell.get("audio_playback_blocked_count")
        blocked_text = (
            f"{int(blocked)}/{EXPECTED_MEASURED}"
            if isinstance(blocked, int) and not isinstance(blocked, bool)
            else NA
        )
        final_media = cell.get("final_video_media")
        if isinstance(final_media, Mapping):
            sync_count = final_media.get("av_sync_within_250ms_count")
            if isinstance(sync_count, int) and not isinstance(sync_count, bool):
                start = _summary_pair(
                    final_media.get("av_start_delta_seconds"), unit="s"
                )
                duration = _summary_pair(
                    final_media.get("av_duration_delta_seconds"), unit="s"
                )
                media_text = (
                    f"sync {sync_count}/{EXPECTED_MEASURED}; start delta {start}; "
                    f"duration delta {duration}"
                )
            else:
                media_text = NA
        else:
            media_text = NA
        excluded = cell.get("audio_sensitive_first_frame_excluded")
        if excluded is True:
            scope_prefix = "排除孤立首帧"
        elif excluded is False:
            scope_prefix = "包含首帧"
        elif excluded == "mixed":
            scope_prefix = "mixed"
        else:
            scope_prefix = NA
        claim_scope = cell.get("audio_sensitive_claim_scope")
        scope_text = (
            f"{scope_prefix}; {claim_scope}"
            if scope_prefix != NA and claim_scope
            else scope_prefix
        )
        lines.append(
            f"| {code} | {cell.get('audio_mode') or NA} | "
            f"{_summary_pair(cell.get('audio_playback_start_ms'))} | "
            f"{_summary_pair(cell.get('audio_sensitive_segment_ready_ms'))} | "
            f"{scope_text} | "
            f"{_summary_pair(cell.get('hls_initial_alignment_ms'))} | "
            f"{_summary_pair(cell.get('audio_video_max_drift_ms'))} | "
            f"{corrections_text} | {blocked_text} | {media_text} |"
        )
    return lines


def _canonical_resolution(value: Any) -> Optional[str]:
    if (
        isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
        and len(value) == 2
    ):
        try:
            width, height = int(value[0]), int(value[1])
        except (TypeError, ValueError):
            return None
        if width > 0 and height > 0:
            return f"{width}x{height}"
    if isinstance(value, str):
        pieces = value.lower().split("x", 1)
        if len(pieces) == 2:
            try:
                width, height = (int(piece) for piece in pieces)
            except ValueError:
                return None
            if width > 0 and height > 0:
                return f"{width}x{height}"
    return None


def _optional_nonnegative_number(value: Any) -> Optional[float]:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0
    ):
        return float(value)
    return None


def validate_audio_sensitivity_reports(
    benchmark: Mapping[str, Any], reports: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Validate paired-audio causal evidence independently of latency matrices."""

    benchmark_resolutions = benchmark.get("resolutions")
    if not isinstance(benchmark_resolutions, Mapping):
        raise ValueError("benchmark has no resolutions object")
    output: dict[str, Any] = {}
    for report in reports:
        if report.get("status") != "ok":
            # Failed diagnostic JSON is still a useful artifact, but contains no
            # result that can be promoted into the report.
            continue
        if report.get("schema_version") != 1:
            raise ValueError("audio sensitivity report has unsupported schema_version")
        preconditions = report.get("preconditions")
        if not isinstance(preconditions, Mapping):
            raise ValueError("audio sensitivity report has no preconditions")
        required_true = (
            "variant_e",
            "same_avatar_id",
            "same_mask_revision",
            "same_resolution",
            "same_seed",
            "same_prompt",
            "input_audio_sha256_different",
        )
        failed = [name for name in required_true if preconditions.get(name) is not True]
        if failed:
            raise ValueError(
                "audio sensitivity causal preconditions failed: " + ", ".join(failed)
            )
        runs = report.get("runs")
        if not isinstance(runs, Mapping):
            raise ValueError("audio sensitivity report has no paired runs")
        run_a = runs.get("a")
        run_b = runs.get("b")
        if not isinstance(run_a, Mapping) or not isinstance(run_b, Mapping):
            raise ValueError("audio sensitivity report paired runs are incomplete")
        if run_a.get("variant") != "E" or run_b.get("variant") != "E":
            raise ValueError("audio sensitivity report must compare two variant-E runs")
        resolution = _canonical_resolution(run_a.get("resolution"))
        if resolution is None or resolution != _canonical_resolution(run_b.get("resolution")):
            raise ValueError("audio sensitivity report has inconsistent resolution")
        if resolution not in benchmark_resolutions:
            raise ValueError(
                f"audio sensitivity report has unknown benchmark resolution {resolution}"
            )
        if resolution in output:
            raise ValueError(f"duplicate audio sensitivity report for {resolution}")

        first = report.get("first_frame")
        later = report.get("frames_2_plus")
        if not isinstance(first, Mapping) or not isinstance(later, Mapping):
            raise ValueError("audio sensitivity report has no frame comparisons")
        first_person = first.get("person")
        first_person = first_person if isinstance(first_person, Mapping) else {}
        later_person = later.get("person")
        later_person = later_person if isinstance(later_person, Mapping) else {}
        later_mae = later_person.get("normalized_mae")
        later_mae = later_mae if isinstance(later_mae, Mapping) else {}
        later_ratio = later_person.get("changed_pixel_ratio")
        later_ratio = later_ratio if isinstance(later_ratio, Mapping) else {}
        response = later.get("person_response")
        response = response if isinstance(response, Mapping) else {}
        exactly_identical = first.get("exactly_identical")
        if not isinstance(exactly_identical, bool):
            raise ValueError("audio sensitivity first-frame identity must be boolean")
        frame_count = later.get("frame_count")
        if isinstance(frame_count, bool) or not isinstance(frame_count, int) or frame_count < 0:
            raise ValueError("audio sensitivity frames_2_plus.frame_count is invalid")
        detected = response.get("detected")
        if detected is not None and not isinstance(detected, bool):
            raise ValueError("audio sensitivity person_response.detected is invalid")
        output[resolution] = {
            "run_a": str(run_a.get("run_id") or NA),
            "run_b": str(run_b.get("run_id") or NA),
            "first_exactly_identical": exactly_identical,
            "first_person_mae": _optional_nonnegative_number(
                first_person.get("normalized_mae")
            ),
            "first_person_changed_ratio": _optional_nonnegative_number(
                first_person.get("changed_pixel_ratio")
            ),
            "later_frame_count": frame_count,
            "later_person_mae_p95": _optional_nonnegative_number(later_mae.get("p95")),
            "later_person_mae_max": _optional_nonnegative_number(later_mae.get("max")),
            "later_person_changed_p95": _optional_nonnegative_number(
                later_ratio.get("p95")
            ),
            "later_person_changed_max": _optional_nonnegative_number(
                later_ratio.get("max")
            ),
            "person_response_detected": detected,
        }
    return output


def _audio_sensitivity_section(
    benchmark: Mapping[str, Any], summary: Mapping[str, Any]
) -> list[str]:
    lines = [
        "### 两段不同音频的因果敏感性检查",
        "",
        (
            "该检查只比较除输入音频外完全相同的两个 E run。第一帧与 frames 2+ 分开报告；"
            "后续人物区域有响应不能反推第一帧已响应音频。"
        ),
        "",
        "| 分辨率 | 首帧逐像素相同 | 首帧人物 MAE / changed ratio | frames 2+ | 人物 MAE p95/max | changed ratio p95/max | 检出人物响应 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    resolutions = benchmark.get("resolutions")
    resolution_keys = resolutions.keys() if isinstance(resolutions, Mapping) else ()
    for raw_resolution in resolution_keys:
        resolution = str(raw_resolution)
        cell = summary.get(resolution)
        if not isinstance(cell, Mapping):
            lines.append(
                f"| {resolution} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} |"
            )
            continue
        exact = "是" if cell["first_exactly_identical"] else "否"
        response = cell.get("person_response_detected")
        response_text = "是" if response is True else ("否" if response is False else NA)
        first_mae = cell.get("first_person_mae")
        first_ratio = cell.get("first_person_changed_ratio")
        later_mae_p95 = cell.get("later_person_mae_p95")
        later_mae_max = cell.get("later_person_mae_max")
        later_ratio_p95 = cell.get("later_person_changed_p95")
        later_ratio_max = cell.get("later_person_changed_max")
        first_text = (
            f"{first_mae:.6f} / {first_ratio:.6f}"
            if first_mae is not None and first_ratio is not None
            else NA
        )
        later_mae_text = (
            f"{later_mae_p95:.6f}/{later_mae_max:.6f}"
            if later_mae_p95 is not None and later_mae_max is not None
            else NA
        )
        later_ratio_text = (
            f"{later_ratio_p95:.6f}/{later_ratio_max:.6f}"
            if later_ratio_p95 is not None and later_ratio_max is not None
            else NA
        )
        lines.append(
            f"| {resolution} | {exact} | {first_text} | "
            f"{cell['later_frame_count']} | {later_mae_text} | {later_ratio_text} | "
            f"{response_text} |"
        )
    return lines


def validate_first_frame_plans(
    plans: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Extract static T1/T4 contracts while keeping them visibly non-measured."""

    modes: dict[str, dict[str, Any]] = {}

    def record(raw_name: Any, spec: Mapping[str, Any]) -> None:
        name = str(raw_name or spec.get("name") or "")
        if name not in FIRST_FRAME_CONTEXT_MODES:
            return
        candidate = {
            "dit_query_latents": spec.get("dit_query_latents"),
            "first_jpeg_decode_latents": spec.get("first_jpeg_decode_latents"),
            "full_chunk_decode_latents": spec.get("full_chunk_decode_latents"),
            "video_kv_source": str(spec.get("video_kv_source") or NA),
            "computes_future_video_latents_before_jpeg": spec.get(
                "computes_future_video_latents_before_jpeg"
            ),
        }
        existing = modes.setdefault(name, {})
        for key, value in candidate.items():
            if value is not None and value != NA:
                existing.setdefault(key, value)

    for plan in plans:
        if plan.get("schema_version") != 1:
            raise ValueError("first-frame plan has unsupported schema_version")
        recognized = False
        spec = plan.get("spec")
        if isinstance(spec, Mapping):
            record(spec.get("name"), spec)
            recognized = str(spec.get("name") or "") in FIRST_FRAME_CONTEXT_MODES
        raw_modes = plan.get("video_context_modes")
        if isinstance(raw_modes, Mapping):
            for name, raw_spec in raw_modes.items():
                if isinstance(raw_spec, Mapping):
                    record(name, raw_spec)
                    recognized = recognized or str(name) in FIRST_FRAME_CONTEXT_MODES
        arms = plan.get("four_latent_context_arms")
        if isinstance(arms, Sequence) and not isinstance(arms, (str, bytes)):
            for raw_arm in arms:
                if isinstance(raw_arm, Mapping):
                    name = raw_arm.get("video_context_mode")
                    record(name, raw_arm)
                    recognized = recognized or str(name) in FIRST_FRAME_CONTEXT_MODES
        if not recognized:
            raise ValueError("first-frame plan contains no recognized T1/T4 mode")
    return modes


def validate_first_frame_context_reports(
    benchmark: Mapping[str, Any], reports: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Index specialist results; invalid latency protocols remain present as N/A."""

    benchmark_resolutions = benchmark.get("resolutions")
    if not isinstance(benchmark_resolutions, Mapping):
        raise ValueError("benchmark has no resolutions object")
    output: dict[str, Any] = {}
    for report in reports:
        if report.get("schema_version") != 1:
            raise ValueError("first-frame context report has unsupported schema_version")
        inputs = report.get("inputs")
        if not isinstance(inputs, Mapping):
            raise ValueError("first-frame context report has no inputs object")
        resolution = _canonical_resolution(inputs.get("resolution"))
        if resolution is None or resolution not in benchmark_resolutions:
            raise ValueError("first-frame context report has an unknown resolution")
        if resolution in output:
            raise ValueError(f"duplicate first-frame context report for {resolution}")
        modes = report.get("modes")
        if not isinstance(modes, Mapping):
            raise ValueError("first-frame context report has no modes object")
        protocol = report.get("protocol")
        protocol = protocol if isinstance(protocol, Mapping) else {}
        warmups = protocol.get("warmups", protocol.get("warmup_runs"))
        measurements = protocol.get("measurements", protocol.get("measured_runs"))
        diagnostic_hooks = protocol.get(
            "diagnostic_hooks", protocol.get("diagnostic_hooks_enabled")
        )
        formal_protocol = (
            warmups == EXPECTED_WARMUPS
            and measurements == EXPECTED_MEASURED
            and protocol.get("compiled") is True
            and diagnostic_hooks is False
        )
        output[resolution] = {
            "report": report,
            "formal_protocol": formal_protocol,
            "protocol": {
                "warmups": warmups,
                "measurements": measurements,
                "compiled": protocol.get("compiled"),
                "diagnostic_hooks": diagnostic_hooks,
            },
        }
    return output


def _nested(source: Any, *path: str) -> Any:
    current = source
    for key in path:
        if not isinstance(current, Mapping):
            return None
        current = current.get(key)
    return current


def _context_timing_summary(
    indexed: Mapping[str, Any], mode: str, arm: str, field: str
) -> Optional[dict[str, float]]:
    if not _context_arm_formal(indexed, mode, arm):
        return None
    report = indexed.get("report")
    timing = _nested(report, "modes", mode, arm, "timings", field)
    if not isinstance(timing, Mapping) or timing.get("status") != "measured":
        return None
    if timing.get("unit") != "ms":
        return None
    samples = timing.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_MEASURED:
        return None
    values: list[float] = []
    for value in samples:
        parsed = _optional_nonnegative_number(value)
        if parsed is None:
            return None
        values.append(parsed)
    p50 = _percentile(values, 0.50)
    p95 = _percentile(values, 0.95)
    supplied_p50 = _optional_nonnegative_number(timing.get("p50"))
    supplied_p95 = _optional_nonnegative_number(timing.get("p95"))
    if (
        supplied_p50 is None
        or supplied_p95 is None
        or not math.isclose(p50, supplied_p50, rel_tol=0.0, abs_tol=1e-6)
        or not math.isclose(p95, supplied_p95, rel_tol=0.0, abs_tol=1e-6)
    ):
        return None
    return {"p50": p50, "p95": p95, "max": max(values)}


def _context_arm_formal(indexed: Mapping[str, Any], mode: str, arm: str) -> bool:
    if indexed.get("formal_protocol") is not True:
        return False
    payload = _nested(indexed.get("report"), "modes", mode, arm)
    return (
        isinstance(payload, Mapping)
        and payload.get("warmup_count") == EXPECTED_WARMUPS
        and payload.get("measurement_count") == EXPECTED_MEASURED
        and payload.get("latency_valid") is True
    )


def _context_mode_formal(indexed: Mapping[str, Any], mode: str) -> bool:
    return all(
        _context_arm_formal(indexed, mode, arm)
        for arm in FIRST_FRAME_AUDIO_ARMS
    )


def _context_peak_vram(indexed: Mapping[str, Any], mode: str, arm: str) -> str:
    if not _context_arm_formal(indexed, mode, arm):
        return NA
    value = _nested(indexed.get("report"), "modes", mode, arm, "peak_vram_bytes")
    parsed = _optional_nonnegative_number(value)
    if parsed is None or parsed <= 0:
        return NA
    return f"{parsed / (1024 ** 3):.2f} GiB"


def _context_final_media(indexed: Mapping[str, Any], mode: str, arm: str) -> str:
    if not _context_arm_formal(indexed, mode, arm):
        return NA
    media = _nested(indexed.get("report"), "modes", mode, arm, "final_mp4_audio")
    if not isinstance(media, Mapping):
        return NA
    start = _optional_nonnegative_number(media.get("av_start_delta_seconds"))
    duration = _optional_nonnegative_number(media.get("av_duration_delta_seconds"))
    if (
        start is None
        or duration is None
        or media.get("av_sync_within_250ms") is not True
        or media.get("aac_audio") is not True
    ):
        return NA
    return f"AAC; start delta {start:.3f}s; duration delta {duration:.3f}s; pass"


def _context_availability_summary(
    indexed: Mapping[str, Any], mode: str, payload: Any
) -> str:
    if not _context_mode_formal(indexed, mode) or not isinstance(payload, Mapping):
        return NA
    if payload.get("status") != "measured":
        return NA
    timing_field = payload.get("timing_field")
    if not isinstance(timing_field, str) or not timing_field:
        return NA
    # Availability p95 is only admissible if its source timing itself contains
    # all 20 formal samples for both strong-audio arms.
    if any(
        _context_timing_summary(indexed, mode, arm, timing_field) is None
        for arm in FIRST_FRAME_AUDIO_ARMS
    ):
        return NA
    p50 = _optional_nonnegative_number(payload.get("p50_ms"))
    p95 = _optional_nonnegative_number(payload.get("p95_ms"))
    if p50 is None or p95 is None:
        return NA
    return f"{p50:.1f}/{p95:.1f} ms"


def _first_frame_static_plan_section(plans: Mapping[str, Any]) -> list[str]:
    lines = [
        "### 首帧音频 / T4 静态机制合同（非性能实测）",
        "",
        (
            "静态 audit、GPU protocol 与 standalone plan 只证明实验定义；"
            "它们不能提供 TTFF、画质或音频响应结论。正式 R–I 矩阵保持不变。"
        ),
        "",
        "| mode | DiT query latents | 首 JPEG decode | full chunk decode | future video before JPEG | video K/V 来源 | 证据状态 |",
        "|---|---:|---:|---:|---|---|---|",
    ]
    for mode in FIRST_FRAME_CONTEXT_MODES:
        spec = plans.get(mode)
        if not isinstance(spec, Mapping):
            lines.append(f"| {mode} | {NA} | {NA} | {NA} | {NA} | {NA} | {NA} |")
            continue
        future = spec.get("computes_future_video_latents_before_jpeg")
        future_text = "是" if future is True else ("否" if future is False else NA)
        lines.append(
            f"| {mode} | {spec.get('dit_query_latents', NA)} | "
            f"{spec.get('first_jpeg_decode_latents', NA)} | "
            f"{spec.get('full_chunk_decode_latents', NA)} | {future_text} | "
            f"{spec.get('video_kv_source', NA)} | 设计/审计，非实测 |"
        )
    return lines


def _first_frame_context_section(
    benchmark: Mapping[str, Any], indexed_reports: Mapping[str, Any]
) -> list[str]:
    lines = [
        "### 首帧音频上下文 / T4 正式专项",
        "",
        (
            "只有 `warmups=2`、`measurements=20`、`compiled=true`、"
            "`diagnostic_hooks=false` 且 `latency_valid=true` 的 mode/audio arm 才展示 p50/p95。"
            "1–3 次未编译诊断 run、静态 audit 或缺样本结果一律显示 N/A。"
        ),
        "",
        "| 分辨率 | mode / audio | 协议 | visual ready p50/p95 | Wan stage0 p50/p95 | VAE first p50/p95 | JPEG+D2H p50/p95 | VAE full p50/p95 | first chunk host p50/p95 | bootstrap 21 p50/p95 | peak VRAM | standalone MP4 A/V |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    resolutions = benchmark.get("resolutions")
    resolution_keys = resolutions.keys() if isinstance(resolutions, Mapping) else ()
    timing_columns = (
        "visual_first_frame_ready_ms",
        "wan_stage0_ms",
        "vae_first_latent_ms",
        "jpeg_and_d2h_ms",
        "vae_full_chunk_ms",
        "first_chunk_host_ready_ms",
        "bootstrap_21_frames_ready_ms",
    )
    for raw_resolution in resolution_keys:
        resolution = str(raw_resolution)
        indexed = indexed_reports.get(resolution)
        indexed = indexed if isinstance(indexed, Mapping) else {}
        for mode in FIRST_FRAME_CONTEXT_MODES:
            for arm in FIRST_FRAME_AUDIO_ARMS:
                protocol_text = (
                    "formal 2+20" if _context_arm_formal(indexed, mode, arm) else NA
                )
                rendered = [
                    _summary_pair(_context_timing_summary(indexed, mode, arm, field))
                    for field in timing_columns
                ]
                lines.append(
                    f"| {resolution} | {mode} / {arm} | {protocol_text} | "
                    + " | ".join(rendered)
                    + f" | {_context_peak_vram(indexed, mode, arm)} | "
                    f"{_context_final_media(indexed, mode, arm)} |"
                )

    lines.extend(
        [
            "",
            "#### 同 mode、跨音频的首帧/起效时间",
            "",
            "| 分辨率 | mode | 首 JPEG SSIM(mean) | 首 JPEG full/person MAE | 首个人物敏感帧 | 连续敏感起点帧 | 首敏感画面可用 p50/p95 | 连续音频敏感段可用 p50/p95 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for raw_resolution in resolution_keys:
        resolution = str(raw_resolution)
        indexed = indexed_reports.get(resolution)
        indexed = indexed if isinstance(indexed, Mapping) else {}
        report = indexed.get("report") if indexed.get("formal_protocol") is True else {}
        comparisons = _nested(report, "within_mode_audio_comparisons")
        for mode in FIRST_FRAME_CONTEXT_MODES:
            comparison = (
                comparisons.get(mode)
                if isinstance(comparisons, Mapping)
                and _context_mode_formal(indexed, mode)
                else None
            )
            ssim = _optional_nonnegative_number(
                _nested(comparison, "first_frame", "cross_audio_ssim", "mean")
            )
            full_mae = _optional_nonnegative_number(
                _nested(
                    comparison,
                    "first_frame",
                    "full_frame_difference",
                    "normalized_mae",
                )
            )
            person_mae = _optional_nonnegative_number(
                _nested(
                    comparison,
                    "first_frame",
                    "person_difference",
                    "normalized_mae",
                )
            )
            first_frame = _nested(
                comparison,
                "person_audio_sensitivity",
                "first_audio_sensitive_frame_one_based",
            )
            continuous = _nested(
                comparison,
                "person_audio_sensitivity",
                "continuous_audio_sensitive_onset_one_based",
            )
            first_available = _context_availability_summary(
                indexed,
                mode,
                _nested(comparison, "first_audio_sensitive_visual_available"),
            )
            continuous_available = _context_availability_summary(
                indexed,
                mode,
                _nested(comparison, "continuous_audio_sensitive_segment_available"),
            )
            ssim_text = f"{ssim:.6f}" if ssim is not None else NA
            mae_text = (
                f"{full_mae:.6f}/{person_mae:.6f}"
                if full_mae is not None and person_mae is not None
                else NA
            )
            first_text = str(first_frame) if isinstance(first_frame, int) else NA
            continuous_text = str(continuous) if isinstance(continuous, int) else NA
            lines.append(
                f"| {resolution} | {mode} | {ssim_text} | {mae_text} | "
                f"{first_text} | {continuous_text} | {first_available} | "
                f"{continuous_available} |"
            )

    lines.extend(
        [
            "",
            "#### 候选 mode 相对 t1-control 的画面差异",
            "",
            "| 分辨率 | mode / audio | full-frame SSIM mean/p95 | first-frame normalized MAE | 21-frame mean normalized MAE |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for raw_resolution in resolution_keys:
        resolution = str(raw_resolution)
        indexed = indexed_reports.get(resolution)
        indexed = indexed if isinstance(indexed, Mapping) else {}
        report = indexed.get("report") if indexed.get("formal_protocol") is True else {}
        comparisons = _nested(report, "against_t1_control")
        for mode in FIRST_FRAME_CONTEXT_MODES:
            if mode == "t1-control":
                continue
            for arm in FIRST_FRAME_AUDIO_ARMS:
                comparison = (
                    _nested(comparisons, mode, arm)
                    if _context_arm_formal(indexed, mode, arm)
                    and _context_arm_formal(indexed, "t1-control", arm)
                    else None
                )
                mean_ssim = _optional_nonnegative_number(
                    _nested(comparison, "full_frame_ssim", "mean")
                )
                p95_ssim = _optional_nonnegative_number(
                    _nested(comparison, "full_frame_ssim", "p95")
                )
                first_mae = _optional_nonnegative_number(
                    _nested(comparison, "first_frame_difference", "normalized_mae")
                )
                mean_mae = _optional_nonnegative_number(
                    _nested(comparison, "mean_normalized_mae")
                )
                ssim_text = (
                    f"{mean_ssim:.6f}/{p95_ssim:.6f}"
                    if mean_ssim is not None and p95_ssim is not None
                    else NA
                )
                first_text = f"{first_mae:.6f}" if first_mae is not None else NA
                mean_text = f"{mean_mae:.6f}" if mean_mae is not None else NA
                lines.append(
                    f"| {resolution} | {mode} / {arm} | {ssim_text} | "
                    f"{first_text} | {mean_text} |"
                )
    return lines


def _fmt_ms(value: Optional[float]) -> str:
    return NA if value is None else f"{value:.1f} ms"


def _fmt_score(value: Optional[float], digits: int = 4) -> str:
    return NA if value is None else f"{value:.{digits}f}"


def _finite_ms(value: Any) -> Optional[float]:
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) >= 0.0
    ):
        return float(value)
    return None


def _timing_entry(entry: Any) -> Optional[str]:
    """Render an explicit millisecond value or auditable p50/p95 summary."""

    scalar = _finite_ms(entry)
    if scalar is not None:
        return _fmt_ms(scalar)
    if not isinstance(entry, Mapping) or entry.get("status") == "N/A":
        return None
    for key in (
        "value_ms",
        "milliseconds",
        "ms",
        "prepare_ms",
        "elapsed_ms",
        "avatar_upload_to_ready_ms",
        "first_complete_use_ms",
        "first_full_use_ms",
    ):
        scalar = _finite_ms(entry.get(key))
        if scalar is not None:
            return _fmt_ms(scalar)
    summary = entry.get("summary")
    if not isinstance(summary, Mapping):
        summary = entry.get("summary_ms")
    if isinstance(summary, Mapping):
        p50_ms = _finite_ms(summary.get("p50"))
        p95_ms = _finite_ms(summary.get("p95"))
        if p50_ms is not None and p95_ms is not None:
            return f"{p50_ms:.1f}/{p95_ms:.1f} ms（p50/p95）"
        mean_ms = _finite_ms(summary.get("mean"))
        if mean_ms is not None:
            return f"{mean_ms:.1f} ms（mean）"
    samples = entry.get("samples")
    if isinstance(samples, Sequence) and not isinstance(samples, (str, bytes)):
        finite = [_finite_ms(value) for value in samples]
        if len(finite) == 1 and finite[0] is not None:
            return _fmt_ms(finite[0])
    return None


def _metric_timing(cell: Mapping[str, Any], *names: str) -> Optional[str]:
    metrics = cell.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    for name in names:
        rendered = _timing_entry(metrics.get(name))
        if rendered is not None:
            return rendered
    return None


def _direct_timing(source: Any, *names: str) -> Optional[str]:
    if not isinstance(source, Mapping):
        return None
    for name in names:
        rendered = _timing_entry(source.get(name))
        if rendered is not None:
            return rendered
    return None


def _cold_compile_timing(cell: Mapping[str, Any]) -> str:
    preparation = cell.get("preparation")
    rendered = (
        _direct_timing(cell, "cold_compile_ms", "cold_compile")
        or _direct_timing(preparation, "cold_compile_ms", "cold_compile")
        or _metric_timing(cell, "cold_compile")
    )
    if rendered is not None:
        return rendered

    # Compilation normally happens during discarded warmups, so preserve those
    # observations instead of silently losing the one-time cost.
    observations = cell.get("warmup_observations_discarded")
    samples: list[float] = []
    if isinstance(observations, Sequence) and not isinstance(observations, (str, bytes)):
        for observation in observations:
            if isinstance(observation, Mapping):
                value = _finite_ms(observation.get("cold_compile"))
                if value is not None:
                    samples.append(value)
    if samples:
        values = "/".join(f"{value:.1f}" for value in samples)
        return f"{values} ms（discarded warmup）"
    return NA


def _run_cold_state(cell: Mapping[str, Any]) -> str:
    cold = cell.get("cold")
    return "COLD" if cold is True else "HOT" if cold is False else NA


def _compile_shape_timing(cell: Mapping[str, Any]) -> str:
    preparation = cell.get("preparation")
    metadata = cell.get("metadata")
    mapping = None
    for source in (cell, preparation, metadata):
        if isinstance(source, Mapping) and isinstance(
            source.get("compile_shape_ms"), Mapping
        ):
            mapping = source["compile_shape_ms"]
            break
    if isinstance(mapping, Mapping):
        samples: list[tuple[str, float]] = []
        for shape, raw_value in mapping.items():
            value = _finite_ms(raw_value)
            if value is not None:
                samples.append((str(shape), value))
        if samples:
            samples.sort(
                key=lambda item: (0, int(item[0]))
                if item[0].isdigit()
                else (1, item[0])
            )
            detail = " · ".join(f"T{shape}={value:.1f}" for shape, value in samples)
            return f"{sum(value for _, value in samples):.1f} ms（Σ；{detail}）"
    return _cold_compile_timing(cell)


def _avatar_ready_timing(
    benchmark: Mapping[str, Any],
    group: Mapping[str, Any],
    cell: Mapping[str, Any],
) -> str:
    preparation = cell.get("preparation")
    configuration = benchmark.get("configuration")
    avatar = benchmark.get("avatar")
    rendered = (
        _direct_timing(cell, "avatar_upload_to_ready_ms", "upload_to_ready_ms")
        or _direct_timing(preparation, "avatar_upload_to_ready_ms")
        or _metric_timing(cell, "avatar_upload_to_ready")
        or _direct_timing(group, "avatar_upload_to_ready_ms")
        or _direct_timing(configuration, "avatar_upload_to_ready_ms")
        or _direct_timing(avatar, "upload_to_ready_ms", "avatar_upload_to_ready_ms")
    )
    return rendered or NA


def _mask_model_prepare_timing(cell: Mapping[str, Any]) -> str:
    preparation = cell.get("preparation")
    rendered = (
        _direct_timing(cell, "mask_model_prepare_ms")
        or _direct_timing(preparation, "mask_model_prepare_ms")
        or _metric_timing(cell, "mask_model_prepare")
    )
    return rendered or NA


def _static_prepare_timing(cell: Mapping[str, Any]) -> str:
    preparation = cell.get("preparation")
    rendered = (
        _direct_timing(cell, "static_prepare_ms")
        or _direct_timing(preparation, "static_prepare_ms")
        or _metric_timing(cell, "static_prepare")
    )
    return rendered or NA


def _variant_prepare_timing(cell: Mapping[str, Any]) -> str:
    preparation = cell.get("preparation")
    rendered = (
        _direct_timing(preparation, "variant_prepare_ms", "prepare_ms")
        or _direct_timing(cell, "variant_prepare_ms", "prepare_ms")
        or _metric_timing(cell, "prepare_ms", "variant_prepare", "avatar_condition_prepare")
    )
    return rendered or NA


def _first_complete_use_timing(cell: Mapping[str, Any]) -> str:
    rendered = (
        _direct_timing(
            cell,
            "first_complete_use_ms",
            "first_full_use_ms",
            "first_complete_use",
        )
        or _metric_timing(cell, "first_complete_use", "first_full_use")
    )
    return rendered or NA


def _one_time_cost_table(
    benchmark: Mapping[str, Any], resolution: str
) -> list[str]:
    raw_group = benchmark.get("resolutions", {}).get(resolution, {})
    group = raw_group if isinstance(raw_group, Mapping) else {}
    lines = [
        "| 版本 | 运行态 | compile_shape_ms | Avatar upload→ready | Mask 模型 | static_prepare_ms | variant_prepare_ms | 首次完整使用耗时 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in _report_variants_for_resolution(benchmark, resolution):
        raw_cell = _variant_cell(benchmark, resolution, variant)
        cell = raw_cell if isinstance(raw_cell, Mapping) else {}
        lines.append(
            f"| {variant} | {_run_cold_state(cell)} | "
            f"{_compile_shape_timing(cell)} | "
            f"{_avatar_ready_timing(benchmark, group, cell)} | "
            f"{_mask_model_prepare_timing(cell)} | "
            f"{_static_prepare_timing(cell)} | "
            f"{_variant_prepare_timing(cell)} | "
            f"{_first_complete_use_timing(cell)} |"
        )
    return lines


def _comparison(
    benchmark: Mapping[str, Any],
    resolution: str,
    baseline: str,
    candidate: str,
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    baseline_value = _metric_p95(_variant_cell(benchmark, resolution, baseline))
    candidate_value = _metric_p95(_variant_cell(benchmark, resolution, candidate))
    if baseline_value is None or candidate_value is None or baseline_value <= 0:
        return baseline_value, candidate_value, None
    return baseline_value, candidate_value, (baseline_value - candidate_value) / baseline_value * 100.0


def _comparison_sentence(
    benchmark: Mapping[str, Any],
    resolution: str,
    baseline: str,
    candidate: str,
) -> str:
    before, after, gain = _comparison(benchmark, resolution, baseline, candidate)
    if gain is None:
        return f"{baseline}→{candidate}: {NA}（缺少同分辨率 browser TTFF p95）。"
    direction = "降低" if gain >= 0 else "增加"
    return (
        f"{baseline}→{candidate}: {_fmt_ms(before)} → {_fmt_ms(after)}，"
        f"延迟{direction} {abs(gain):.1f}%。"
    )


def _latency_verdict(benchmark: Mapping[str, Any], resolution: str, variant: str) -> str:
    value = _metric_p95(_variant_cell(benchmark, resolution, variant))
    if value is None:
        return f"{variant}: {NA}"
    verdict = "达到" if value <= 600.0 else "未达到"
    return f"{variant}: {_fmt_ms(value)}，{verdict} 600 ms"


def _overview_table(
    benchmark: Mapping[str, Any], quality: Mapping[str, Any], resolution: str
) -> list[str]:
    lines = [
        "| 版本 | Browser TTFF p95 | 延迟状态 | SSIM | LPIPS | ROI 外漂移 | 边缘差异 | 边界闪烁 |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for variant in _report_variants_for_resolution(benchmark, resolution):
        cell = _variant_cell(benchmark, resolution, variant)
        ttff = _metric_p95(cell)
        latency = NA if ttff is None else ("pass" if ttff <= 600.0 else "fail")
        values = [
            _quality_mean(quality, resolution, variant, "full_frame_ssim"),
            _quality_mean(quality, resolution, variant, "lpips"),
            _quality_mean(quality, resolution, variant, "outside_roi_drift"),
            _quality_mean(quality, resolution, variant, "edge_ring_difference"),
            _quality_mean(
                quality, resolution, variant, "first_completion_boundary_flicker"
            ),
        ]
        lines.append(
            f"| {variant} | {_fmt_ms(ttff)} | {latency} | "
            + " | ".join(_fmt_score(value) for value in values)
            + " |"
        )
    return lines


def _followup_section(
    benchmark: Mapping[str, Any], quality: Mapping[str, Any], resolution: str
) -> list[str]:
    group = benchmark.get("resolutions", {}).get(resolution, {})
    variants = group.get("variants") if isinstance(group, Mapping) else {}
    variants = variants if isinstance(variants, Mapping) else {}
    present = [code for code in FOLLOWUP_REPORT_VARIANTS if code in variants]
    if not present:
        return []

    lines = [
        "### 补充实验：6×1 latent bootstrap 与背景 v2/v3",
        "",
        (
            "J/K/L 将原先首个 6-latent bootstrap 拆成六次 1-latent 发布，"
            "分别使用 1/2/3-step。`六段边界闪烁` 汇总 transition index "
            "1/5/9/13/17/21；每个拼接点只与下一拼接点之前的普通帧比较。"
        ),
        "",
        "| 版本 | 对照（同分辨率） | Browser TTFF p95 | 600 ms | 六段边界闪烁 p95 |",
        "|---|---|---:|---|---:|",
    ]
    controls = {"J": "E", "K": "D", "L": "B"}
    comparisons = []
    for code in ("J", "K", "L"):
        if code not in variants:
            continue
        control = controls[code]
        ttff = _metric_p95(_variant_cell(benchmark, resolution, code))
        verdict = NA if ttff is None else ("pass" if ttff <= 600.0 else "fail")
        boundary = _quality_p95(
            quality, resolution, code, "bootstrap_boundary_flicker"
        )
        lines.append(
            f"| {code} | {control}→{code} | {_fmt_ms(ttff)} | {verdict} | "
            f"{_fmt_score(boundary)} |"
        )
        comparisons.append(_comparison_sentence(benchmark, resolution, control, code))
    if comparisons:
        lines.extend(["", *comparisons])

    if any(code in variants for code in ("M", "N")):
        lines.extend(
            [
                "",
                (
                    "M 使用 motion-safe 多层 mask 与 reference-video 背景锚定；"
                    "N 在 M 的基础上进一步执行人物 ROI Q/K/V/FFN。"
                ),
            ]
        )
        if "M" in variants:
            lines.extend(
                [
                    f"- M：{_latency_verdict(benchmark, resolution, 'M')}；"
                    f"{_comparison_sentence(benchmark, resolution, 'F', 'M')} "
                    f"{_comparison_sentence(benchmark, resolution, 'G', 'M')}",
                    (
                        "  上传头像静态背景漂移 / 边缘差异："
                        f"{_fmt_score(_quality_mean(quality, resolution, 'M', 'static_background_drift'))} / "
                        f"{_fmt_score(_quality_mean(quality, resolution, 'M', 'edge_ring_difference'))}；"
                        "legacy A-relative ROI 外差异（仅诊断）："
                        f"{_fmt_score(_quality_mean(quality, resolution, 'M', 'outside_roi_drift'))}。"
                    ),
                ]
            )
        if "N" in variants:
            lines.extend(
                [
                    f"- N：{_latency_verdict(benchmark, resolution, 'N')}；"
                    f"{_comparison_sentence(benchmark, resolution, 'M', 'N')}",
                    (
                        "  上传头像静态背景漂移 / 边缘差异："
                        f"{_fmt_score(_quality_mean(quality, resolution, 'N', 'static_background_drift'))} / "
                        f"{_fmt_score(_quality_mean(quality, resolution, 'N', 'edge_ring_difference'))}；"
                        "legacy A-relative ROI 外差异（仅诊断）："
                        f"{_fmt_score(_quality_mean(quality, resolution, 'N', 'outside_roi_drift'))}。"
                    ),
                ]
            )

    if any(code in variants for code in ("O", "P", "Q")):
        lines.extend(
            [
                "",
                (
                    "O 保留首个 stage 的全图计算，随后切换到紧凑矩形人物 ROI；"
                    "P 使用边界条带候选并在收益不足时 fail-closed 回退全图；"
                    "Q 使用非矩形人物 latent token，并且只让 active attention 读取人物 K/V。"
                ),
            ]
        )
        controls = {
            "O": ("N",),
            "P": ("O",),
            "Q": ("P", "O"),
        }
        for code in ("O", "P", "Q"):
            if code not in variants:
                continue
            comparisons = " ".join(
                _comparison_sentence(benchmark, resolution, control, code)
                for control in controls[code]
            )
            lines.extend(
                [
                    f"- {code}：{_latency_verdict(benchmark, resolution, code)}；{comparisons}",
                    (
                        "  上传头像静态背景漂移 / 边缘差异："
                        f"{_fmt_score(_quality_mean(quality, resolution, code, 'static_background_drift'))} / "
                        f"{_fmt_score(_quality_mean(quality, resolution, code, 'edge_ring_difference'))}；"
                        "legacy A-relative ROI 外差异（仅诊断）："
                        f"{_fmt_score(_quality_mean(quality, resolution, code, 'outside_roi_drift'))}。"
                    ),
                ]
            )
    return lines


def _optional_audio_sha256(payload: Mapping[str, Any]) -> str:
    try:
        return _audio_sha256(payload, source="report input")
    except ValueError:
        return NA


def _has_steady_group(payload: Mapping[str, Any], resolution: str) -> bool:
    resolutions = payload.get("resolutions")
    if not isinstance(resolutions, Mapping):
        return False
    group = resolutions.get(resolution)
    if not isinstance(group, Mapping):
        return False
    steady = group.get("steady")
    return isinstance(steady, Mapping) and steady.get("status") != "N/A" and bool(steady)


def _steady_protocol_notice(
    benchmark: Mapping[str, Any],
    steady_source: Mapping[str, Any],
    resolution: str,
    *,
    separate_steady_matrix: bool,
) -> list[str]:
    ttff_sha = _optional_audio_sha256(benchmark)
    if _has_steady_group(steady_source, resolution):
        steady_sha = _optional_audio_sha256(steady_source)
    else:
        steady_sha = NA
    lines = [
        "> **协议输入音频指纹（两类证据不得静默合并）**",
        f"> - TTFF 2 warmup + 20 measured（点击→Canvas 首帧）：`{ttff_sha}`",
        f"> - Steady ≥30 chunks（32 帧 chunk 吞吐）：`{steady_sha}`",
    ]
    if steady_sha == NA:
        lines.append("> ⚠️ 当前分辨率没有可用 steady 输入/结果，稳态吞吐显示 N/A。")
    elif ttff_sha == NA:
        lines.append("> ⚠️ TTFF audio SHA 缺失，无法证明两套协议的音频关系。")
    elif ttff_sha != steady_sha:
        lines.append(
            "> ⚠️ **两个 audio SHA 不同（允许）**：TTFF 音频只证明首帧延迟，"
            "steady 音频只证明持续 chunk 吞吐；不得跨协议归因。"
        )
    elif separate_steady_matrix:
        lines.append("> 两套独立协议使用相同 audio SHA，但样本与统计口径仍保持分离。")
    else:
        lines.append("> Steady 来自 benchmark 内嵌结果，与 TTFF 使用同一输入指纹。")
    return lines


def _steady_winner(
    benchmark: Mapping[str, Any], steady_source: Mapping[str, Any], resolution: str
) -> str:
    benchmark_group = benchmark.get("resolutions", {}).get(resolution, {})
    steady_group = steady_source.get("resolutions", {}).get(resolution, {})
    benchmark_winner = (
        benchmark_group.get("winner") if isinstance(benchmark_group, Mapping) else None
    )
    steady_winner = steady_group.get("winner") if isinstance(steady_group, Mapping) else None
    value = benchmark_winner if benchmark_winner not in {None, "N/A"} else steady_winner
    return str(value).upper() if value not in {None, "N/A"} else "N/A"


def _steady_line(
    steady_source: Mapping[str, Any], resolution: str, variant: str
) -> str:
    group = steady_source.get("resolutions", {}).get(resolution, {})
    steady = group.get("steady", {}) if isinstance(group, Mapping) else {}
    cell = steady.get(variant, {}) if isinstance(steady, Mapping) else {}
    if not isinstance(cell, Mapping) or cell.get("status") != "ok":
        return f"- {variant}: {NA}"
    samples = cell.get("samples_ms")
    count = cell.get("chunk_count")
    summary = cell.get("summary_ms")
    if (
        not isinstance(samples, list)
        or len(samples) < MIN_STEADY_CHUNKS
        or count != len(samples)
        or not isinstance(summary, Mapping)
        or summary.get("count") != len(samples)
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) <= 0
            for value in samples
        )
    ):
        return f"- {variant}: {NA}（不足 {MIN_STEADY_CHUNKS} 个有效 steady chunk）"
    p50_ms = summary.get("p50")
    p95_ms = summary.get("p95")
    if not all(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        and float(value) > 0
        for value in (p50_ms, p95_ms)
    ):
        return f"- {variant}: {NA}（steady summary 无效）"
    # Every steady LiveAct chunk emits 32 frames in both chunk plans.
    fps_at_p50_latency = 32_000.0 / float(p50_ms)
    fps_at_p95_latency = 32_000.0 / float(p95_ms)
    status = "达到" if fps_at_p95_latency >= 20.0 else "未达到"
    return (
        f"- {variant}: {len(samples)} chunks，chunk p50/p95 "
        f"{float(p50_ms):.1f}/{float(p95_ms):.1f} ms，"
        f"对应 {fps_at_p50_latency:.1f}/{fps_at_p95_latency:.1f} FPS，"
        f"p95 延迟口径{status} 20 FPS"
    )


def build_report(
    benchmark: Mapping[str, Any],
    quality: Optional[Mapping[str, Any]] = None,
    steady_matrix: Optional[Mapping[str, Any]] = None,
    roi_diagnostics: Optional[Sequence[Mapping[str, Any]]] = None,
    roi_artifact_root: Optional[Path] = None,
    main_artifact_root: Optional[Path] = None,
    audio_sensitivity_reports: Optional[Sequence[Mapping[str, Any]]] = None,
    first_frame_context_reports: Optional[Sequence[Mapping[str, Any]]] = None,
    first_frame_plans: Optional[Sequence[Mapping[str, Any]]] = None,
) -> str:
    validate_protocol(benchmark)
    quality = quality or {}
    separate_steady_matrix = bool(steady_matrix)
    if separate_steady_matrix:
        assert steady_matrix is not None
        validate_steady_matrix(benchmark, steady_matrix)
        steady_source: Mapping[str, Any] = steady_matrix
    else:
        steady_source = benchmark
    if roi_diagnostics:
        if roi_artifact_root is None:
            raise ValueError("ROI diagnostics require an explicit roi_artifact_root")
        roi_summary = validate_roi_diagnostics(
            benchmark, roi_diagnostics, artifact_root=roi_artifact_root
        )
    else:
        if roi_artifact_root is not None:
            raise ValueError("roi_artifact_root requires at least one ROI diagnostic matrix")
        roi_summary = {}
    browser_audio_summary = (
        validate_browser_audio_artifacts(
            benchmark, artifact_root=main_artifact_root
        )
        if main_artifact_root is not None
        else {}
    )
    audio_sensitivity_summary = validate_audio_sensitivity_reports(
        benchmark, audio_sensitivity_reports or ()
    )
    first_frame_context_summary = validate_first_frame_context_reports(
        benchmark, first_frame_context_reports or ()
    )
    first_frame_plan_summary = validate_first_frame_plans(first_frame_plans or ())
    resolutions = benchmark.get("resolutions", {})
    if not isinstance(resolutions, Mapping) or not resolutions:
        raise ValueError("benchmark contains no resolution results")

    lines = [
        "# SoulX-LiveAct 首帧加速实验报告",
        "",
        "协议：每个版本、每个分辨率独立执行 2 次预热并丢弃，随后执行 20 次测量；"
        "A 与该分辨率赢家的目标是另测至少 30 个稳态 chunk；下方只有实际样本数达标才展示。"
        "以下结果从不跨分辨率合并，没有实际测量的数据明确显示为 N/A。",
        "",
    ]
    for resolution in resolutions:
        lines.extend([f"## {resolution}", ""])
        lines.extend(_overview_table(benchmark, quality, resolution))
        lines.extend(
            [
                "",
                *_browser_audio_section(browser_audio_summary, resolution),
            ]
        )
        lines.extend(
            [
                "",
                "### 一次性准备成本与首次完整使用审计",
                "",
                *_one_time_cost_table(benchmark, resolution),
                "",
                (
                    "首次完整使用耗时只采纳显式记录的 upload→最终可用端到端值；"
                    "不会把热态 Browser TTFF 与若干准备项相加后伪装成实测。"
                    "任一未记录字段均显示为 N/A。"
                ),
            ]
        )
        winner = _steady_winner(benchmark, steady_source, resolution)
        steady_variants = ["A"]
        if winner not in {None, "N/A", "A"}:
            steady_variants.append(str(winner))
        lines.extend(
            [
                "",
                "### 稳态吞吐审计",
                "",
                *_steady_protocol_notice(
                    benchmark,
                    steady_source,
                    resolution,
                    separate_steady_matrix=separate_steady_matrix,
                ),
                "",
                *(_steady_line(steady_source, resolution, code) for code in steady_variants),
            ]
        )
        lines.extend(
            [
                "",
                "### 研究问题 1：首个 chunk 改为 1 latent 实际加速多少？",
                "",
                _comparison_sentence(benchmark, resolution, "A", "B"),
                "该比较只改变 native 6-latent 与 micro 1+5 调度，使用相同步数与单卡设置。",
                "",
                "### 研究问题 2：真正 1-step / 在线 1-step 是否达到 600 ms？",
                "",
                f"- 真正 1-step（E）：{_latency_verdict(benchmark, resolution, 'E')}",
                f"- 头像预计算后的在线 1-step（F）：{_latency_verdict(benchmark, resolution, 'F')}",
                "",
                "### 研究问题 3：锁定背景是否有收益？",
                "",
                _comparison_sentence(benchmark, resolution, "F", "G"),
                (
                    "ROI 外漂移（F→G）："
                    f"{_fmt_score(_quality_mean(quality, resolution, 'F', 'outside_roi_drift'))} → "
                    f"{_fmt_score(_quality_mean(quality, resolution, 'G', 'outside_roi_drift'))}。"
                ),
                "G 仍执行全图模型计算；即使端到端延迟变化，也只报告实测差异，不将其宣称为模型计算加速。",
                "",
                "### 研究问题 4：仅删除背景 K/V 与完整人物 ROI 各加速多少？",
                "",
                f"- KV-only（H）：{_comparison_sentence(benchmark, resolution, 'F', 'H')}",
                f"- 完整 ROI Q/K/V/FFN（I）：{_comparison_sentence(benchmark, resolution, 'F', 'I')}",
                (
                    "质量风险（H/I）：SSIM "
                    f"{_fmt_score(_quality_mean(quality, resolution, 'H', 'full_frame_ssim'))}/"
                    f"{_fmt_score(_quality_mean(quality, resolution, 'I', 'full_frame_ssim'))}，"
                    "边缘差异 "
                    f"{_fmt_score(_quality_mean(quality, resolution, 'H', 'edge_ring_difference'))}/"
                    f"{_fmt_score(_quality_mean(quality, resolution, 'I', 'edge_ring_difference'))}，"
                    "边界闪烁 "
                    f"{_fmt_score(_quality_mean(quality, resolution, 'H', 'first_completion_boundary_flicker'))}/"
                    f"{_fmt_score(_quality_mean(quality, resolution, 'I', 'first_completion_boundary_flicker'))}。"
                ),
                "",
            ]
        )
        followup_lines = _followup_section(benchmark, quality, resolution)
        if followup_lines:
            lines.extend([*followup_lines, ""])
        roi_lines = _roi_diagnostic_section(roi_summary, resolution)
        if roi_lines:
            lines.extend([*roi_lines, ""])
    lines.extend(
        [
            "## 声音响应与首帧上下文专项（独立证据）",
            "",
            *_audio_sensitivity_section(benchmark, audio_sensitivity_summary),
            "",
            *_first_frame_static_plan_section(first_frame_plan_summary),
            "",
            *_first_frame_context_section(benchmark, first_frame_context_summary),
            "",
        ]
    )
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--quality", type=Path)
    parser.add_argument(
        "--steady-matrix",
        type=Path,
        help=(
            "optional steady_only matrix; audio may differ from TTFF but all other "
            "configuration fingerprints must match"
        ),
    )
    parser.add_argument(
        "--roi-diagnostic",
        action="append",
        type=Path,
        default=[],
        help=(
            "synthetic ROI browser matrix for exactly one resolution; repeat for both tracks"
        ),
    )
    parser.add_argument(
        "--roi-artifact-root",
        type=Path,
        help="persisted experiment_runs root required by --roi-diagnostic",
    )
    parser.add_argument(
        "--main-artifact-root",
        type=Path,
        help=(
            "persisted experiment_runs root for late browser audio/A-V metrics; "
            "missing optional fields remain N/A"
        ),
    )
    parser.add_argument(
        "--audio-sensitivity",
        action="append",
        type=Path,
        default=[],
        help="paired variant-E audio sensitivity JSON; repeat for each resolution",
    )
    parser.add_argument(
        "--first-frame-context",
        action="append",
        type=Path,
        default=[],
        help=(
            "measured first-frame T1/T4 context probe JSON; repeat for each resolution"
        ),
    )
    parser.add_argument(
        "--first-frame-plan",
        action="append",
        type=Path,
        default=[],
        help=(
            "static first-frame audit/protocol/standalone plan JSON; repeat as needed"
        ),
    )
    parser.add_argument("--output", type=Path, default=Path("experiment_report.md"))
    args = parser.parse_args(argv)
    benchmark = _load_json(args.benchmark)
    quality = _load_json(args.quality)
    steady_matrix = _load_json(args.steady_matrix) if args.steady_matrix else None
    roi_diagnostics = [_load_json(path) for path in args.roi_diagnostic]
    audio_sensitivity_reports = [
        _load_json(path) for path in args.audio_sensitivity
    ]
    first_frame_context_reports = [
        _load_json(path) for path in args.first_frame_context
    ]
    first_frame_plans = [_load_json(path) for path in args.first_frame_plan]
    report = build_report(
        benchmark,
        quality,
        steady_matrix,
        roi_diagnostics=roi_diagnostics,
        roi_artifact_root=args.roi_artifact_root,
        main_artifact_root=args.main_artifact_root,
        audio_sensitivity_reports=audio_sensitivity_reports,
        first_frame_context_reports=first_frame_context_reports,
        first_frame_plans=first_frame_plans,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(report, encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
