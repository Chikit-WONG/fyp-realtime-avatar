#!/usr/bin/env python3
"""Audit four-case transition galleries and summarize temporal ROI safety.

This is an offline adapter.  It never calls the Demo API or a GPU.  The input
gallery matrices must already have been produced by ``gallery_matrix.py``.
Besides enforcing a same-input, same-revision transition cohort, the report
makes three often-confused facts explicit for every temporal-transition run:

* foreground-mask and selected-ROI coverage;
* stage-0 versus post-stage-0 token reduction; and
* whether the fail-closed full-frame fallback was taken.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gallery_quality_matrix import (  # noqa: E402
    _entry_identity,
    ensure_output_outside_gallery_root,
    load_gallery_entries,
    parse_resolution,
    resolution_key,
)


TRANSITION_COHORT = ("A", "F", "K", "N", "O")
TRANSITION_V2_COHORT = ("A", "F", "K", "N", "O", "P")
TRANSITION_V3_COHORT = ("A", "F", "K", "N", "O", "P", "Q")
COHORTS = {
    "transition": TRANSITION_COHORT,
    "transition-v2": TRANSITION_V2_COHORT,
    "transition-v3": TRANSITION_V3_COHORT,
}
TRANSITION_VARIANTS_BY_COHORT = {
    "transition": ("O",),
    "transition-v2": ("O", "P"),
    "transition-v3": ("O", "P", "Q"),
}
DEFAULT_EXPECTED_SAMPLES = 4


def _mapping(value: Any, *, field: str, source: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{source}: {field} must be an object")
    return value


def _finite_number(value: Any, *, field: str, source: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{source}: {field} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{source}: {field} must be a finite number")
    return number


def _positive_integer(value: Any, *, field: str, source: str) -> int:
    number = _finite_number(value, field=field, source=source)
    integer = int(number)
    if number != integer or integer <= 0:
        raise ValueError(f"{source}: {field} must be a positive integer")
    return integer


def _non_negative_integer(value: Any, *, field: str, source: str) -> int:
    number = _finite_number(value, field=field, source=source)
    integer = int(number)
    if number != integer or integer < 0:
        raise ValueError(f"{source}: {field} must be a non-negative integer")
    return integer


def _ppm_fraction(
    counters: Mapping[str, Any], name: str, *, source: str, required: bool = True
) -> float | None:
    value = counters.get(name)
    if value is None and not required:
        return None
    ppm = _finite_number(value, field=f"metrics.counters.{name}", source=source)
    if not 0.0 <= ppm <= 1_000_000.0:
        raise ValueError(f"{source}: metrics.counters.{name} is outside [0, 1e6]")
    return ppm / 1_000_000.0


def _runtime_diagnostics(
    entry: Mapping[str, Any], *, variant: str, resolution: tuple[int, int], source: str
) -> dict[str, Any]:
    metrics = _mapping(entry.get("metrics"), field="metrics", source=source)
    if str(metrics.get("run_id") or "") != str(entry.get("run_id") or ""):
        raise ValueError(f"{source}: metrics.run_id mismatch")
    if str(metrics.get("variant_code") or "").upper() != variant:
        raise ValueError(f"{source}: metrics.variant_code mismatch")
    if parse_resolution(metrics.get("resolution")) != resolution:
        raise ValueError(f"{source}: metrics.resolution mismatch")

    counters = _mapping(metrics.get("counters"), field="metrics.counters", source=source)
    metadata = _mapping(metrics.get("metadata"), field="metrics.metadata", source=source)
    mask_profile = _mapping(
        metadata.get("mask_profile_diagnostics"),
        field="metrics.metadata.mask_profile_diagnostics",
        source=source,
    )
    stage_scope = _mapping(
        metadata.get("stage_scope_execution"),
        field="metrics.metadata.stage_scope_execution",
        source=source,
    )

    mask_status = str(mask_profile.get("status") or "").strip()
    if mask_status not in {"ready", "fallback_full_frame"}:
        raise ValueError(f"{source}: unknown mask profile status {mask_status!r}")
    mask_coverage = _finite_number(
        mask_profile.get("coverage"),
        field="metrics.metadata.mask_profile_diagnostics.coverage",
        source=source,
    )
    if not 0.0 <= mask_coverage <= 1.0:
        raise ValueError(f"{source}: mask foreground coverage is outside [0, 1]")

    full_tokens = _positive_integer(
        counters.get("full_tokens_per_latent"),
        field="metrics.counters.full_tokens_per_latent",
        source=source,
    )
    stage0_tokens = _positive_integer(
        counters.get("stage0_tokens_per_latent"),
        field="metrics.counters.stage0_tokens_per_latent",
        source=source,
    )
    post_stage0_tokens = _positive_integer(
        counters.get("post_stage0_tokens_per_latent"),
        field="metrics.counters.post_stage0_tokens_per_latent",
        source=source,
    )
    if stage0_tokens > full_tokens or post_stage0_tokens > full_tokens:
        raise ValueError(f"{source}: compact token count exceeds the full frame")

    scope_fallback = stage_scope.get("full_frame_mask_fallback")
    if not isinstance(scope_fallback, bool):
        raise ValueError(
            f"{source}: stage_scope_execution.full_frame_mask_fallback must be boolean"
        )
    transition_after_stage0 = stage_scope.get("transition_after_stage0")
    if not isinstance(transition_after_stage0, bool):
        raise ValueError(
            f"{source}: stage_scope_execution.transition_after_stage0 must be boolean"
        )
    full_frame_fallback = scope_fallback or mask_status == "fallback_full_frame"
    token_reduction = 1.0 - post_stage0_tokens / full_tokens

    removed_value = counters.get("cache_transition_removed_tokens_per_latent")
    removed_tokens = None
    if removed_value is not None:
        removed_tokens = int(
            _finite_number(
                removed_value,
                field="metrics.counters.cache_transition_removed_tokens_per_latent",
                source=source,
            )
        )
        if removed_tokens < 0 or removed_tokens != full_tokens - post_stage0_tokens:
            raise ValueError(f"{source}: cache-transition removed-token counter mismatch")

    background_kv_retained = stage_scope.get(
        "background_kv_retained_in_active_attention_after_transition"
    )
    inactive_full_cache_used = stage_scope.get(
        "inactive_full_cache_used_after_transition"
    )

    indexed_selection: Mapping[str, Any] | None = None
    indexed_required_tokens: int | None = None
    indexed_bucket_tokens: int | None = None
    indexed_padding_tokens: int | None = None
    if variant == "Q":
        indexed_selection = _mapping(
            metadata.get("indexed_token_selection"),
            field="metrics.metadata.indexed_token_selection",
            source=source,
        )
        if indexed_selection.get("strategy") != "indexed_token_v4":
            raise ValueError(f"{source}: Q did not use indexed_token_v4")
        indexed_required_tokens = _non_negative_integer(
            counters.get("indexed_required_tokens_per_latent"),
            field="metrics.counters.indexed_required_tokens_per_latent",
            source=source,
        )
        indexed_padding_tokens = _non_negative_integer(
            counters.get("indexed_bucket_padding_tokens_per_latent"),
            field="metrics.counters.indexed_bucket_padding_tokens_per_latent",
            source=source,
        )
        indexed_bucket_tokens = post_stage0_tokens
        if indexed_required_tokens + indexed_padding_tokens != indexed_bucket_tokens:
            raise ValueError(f"{source}: Q required + padding does not equal compiled bucket")
        if (
            _non_negative_integer(
                indexed_selection.get("required_active_tokens_per_latent"),
                field="metrics.metadata.indexed_token_selection.required_active_tokens_per_latent",
                source=source,
            )
            != indexed_required_tokens
            or _positive_integer(
                indexed_selection.get("active_tokens_per_latent"),
                field="metrics.metadata.indexed_token_selection.active_tokens_per_latent",
                source=source,
            )
            != indexed_bucket_tokens
            or _non_negative_integer(
                indexed_selection.get("bucket_padding_tokens_per_latent"),
                field="metrics.metadata.indexed_token_selection.bucket_padding_tokens_per_latent",
                source=source,
            )
            != indexed_padding_tokens
        ):
            raise ValueError(f"{source}: Q indexed metadata/counters disagree")

    if variant in {"O", "P", "Q"}:
        if stage_scope.get("policy") != "full_stage0_then_person_roi":
            raise ValueError(
                f"{source}: {variant} did not use its stage-scope transition policy"
            )
        if stage0_tokens != full_tokens:
            raise ValueError(f"{source}: {variant} stage 0 was not full-frame")
        if full_frame_fallback:
            if post_stage0_tokens != full_tokens or transition_after_stage0:
                raise ValueError(
                    f"{source}: {variant} fallback still entered the compact transition"
                )
        else:
            if post_stage0_tokens >= full_tokens or not transition_after_stage0:
                raise ValueError(
                    f"{source}: {variant} did not enter a smaller post-stage-0 ROI"
                )
            if removed_tokens is None:
                raise ValueError(
                    f"{source}: {variant} transition omitted its removed-token counter"
                )
            if background_kv_retained is not False or inactive_full_cache_used is not False:
                raise ValueError(
                    f"{source}: {variant} retained or reused background K/V after transition"
                )

    fallback_reason = (
        (indexed_selection or {}).get("fallback_reason")
        or stage_scope.get("fallback_reason")
        or mask_profile.get("reason")
    )
    if full_frame_fallback and not fallback_reason:
        fallback_reason = "ROI selection resolved to the full-frame safety fallback"

    return {
        "run_id": str(entry["run_id"]),
        "mask_status": mask_status,
        "mask_foreground_coverage": mask_coverage,
        "semantic_soft_mask_mean_coverage": _ppm_fraction(
            counters, "mask_semantic_coverage_ppm", source=source, required=False
        ),
        "compute_mask_mean_coverage": _ppm_fraction(
            counters, "mask_compute_coverage_ppm", source=source, required=False
        ),
        "roi_coverage": _ppm_fraction(counters, "roi_coverage_ppm", source=source),
        "full_tokens_per_latent": full_tokens,
        "stage0_tokens_per_latent": stage0_tokens,
        "post_stage0_tokens_per_latent": post_stage0_tokens,
        "post_stage0_token_reduction": token_reduction,
        "cache_transition_removed_tokens_per_latent": removed_tokens,
        "full_frame_fallback": full_frame_fallback,
        "fallback_reason": fallback_reason,
        "transition_after_stage0": transition_after_stage0,
        "background_kv_retained_after_transition": background_kv_retained,
        "inactive_full_cache_used_after_transition": inactive_full_cache_used,
        "indexed_required_tokens_per_latent": indexed_required_tokens,
        "indexed_bucket_tokens_per_latent": indexed_bucket_tokens,
        "indexed_bucket_padding_tokens_per_latent": indexed_padding_tokens,
    }


def _stats(values: Sequence[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty metric list")
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": statistics.fmean(values),
        "p50": statistics.median(values),
    }


def build_transition_generalization_summary(
    entries: Sequence[Mapping[str, Any]],
    *,
    expected_samples: int = DEFAULT_EXPECTED_SAMPLES,
    cohort: str = "transition",
) -> dict[str, Any]:
    if not entries:
        raise ValueError("transition gallery inputs contain no entries")
    if expected_samples <= 0:
        raise ValueError("expected_samples must be positive")
    try:
        required_cohort = COHORTS[cohort]
    except KeyError as exc:
        raise ValueError(f"unknown transition cohort: {cohort!r}") from exc

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    identities: dict[tuple[str, str], dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        source = str(entry.get("_quality_adapter_label") or f"entries[{index}]")
        if entry.get("status") != "completed":
            raise ValueError(f"{source}: status must be completed")
        sample_id = str(entry.get("sample_id") or "").strip()
        sample_label = str(entry.get("sample_label") or sample_id).strip()
        if not sample_id or not sample_label:
            raise ValueError(f"{source}: missing sample identity")
        resolution = parse_resolution(entry.get("resolution"))
        resolution_text = resolution_key(resolution)
        variant = str(entry.get("variant") or "").upper()
        if variant not in required_cohort:
            raise ValueError(f"{source}: transition input contains non-cohort variant {variant!r}")

        key = (resolution_text, sample_id)
        identity = _entry_identity(entry, source=source)
        if key in identities and identities[key] != identity:
            differing = [
                field for field in identities[key] if identities[key][field] != identity[field]
            ]
            raise ValueError(
                f"{source}: {sample_id}@{resolution_text} is not a strict matched cohort: "
                f"{', '.join(differing)}"
            )
        identities.setdefault(key, identity)
        group = grouped.setdefault(
            key,
            {
                "sample_id": sample_id,
                "sample_label": sample_label,
                "resolution": list(resolution),
                "input_identity": identity,
                "variants": {},
            },
        )
        if group["sample_label"] != sample_label:
            raise ValueError(f"{source}: sample_label mismatch")
        if variant in group["variants"]:
            raise ValueError(f"{source}: duplicate transition cell {sample_id}/{variant}")
        group["variants"][variant] = _runtime_diagnostics(
            entry, variant=variant, resolution=resolution, source=source
        )

    resolutions: dict[str, dict[str, Any]] = {}
    sample_sets: dict[str, set[str]] = {}
    for (resolution_text, sample_id), group in sorted(grouped.items()):
        available = set(group["variants"])
        required = set(required_cohort)
        if available != required:
            missing = sorted(required - available)
            extra = sorted(available - required)
            raise ValueError(
                f"{sample_id}@{resolution_text}: transition cohort mismatch; "
                f"missing={missing}, extra={extra}"
            )
        group["variants"] = {
            code: group["variants"][code] for code in required_cohort
        }
        resolution_group = resolutions.setdefault(
            resolution_text, {"samples": []}
        )
        resolution_group["samples"].append(group)
        sample_sets.setdefault(resolution_text, set()).add(sample_id)

    for resolution_text, sample_ids in sample_sets.items():
        if len(sample_ids) != expected_samples:
            raise ValueError(
                f"{resolution_text}: expected {expected_samples} samples, found {len(sample_ids)}"
            )
    if len(sample_sets) > 1:
        expected_set = next(iter(sample_sets.values()))
        if any(sample_ids != expected_set for sample_ids in sample_sets.values()):
            raise ValueError("resolution tracks do not contain the same sample_id set")

    transition_variants = TRANSITION_VARIANTS_BY_COHORT[cohort]
    for resolution_text, group in resolutions.items():
        for transition_variant in transition_variants:
            rows = [
                sample["variants"][transition_variant] for sample in group["samples"]
            ]
            group[f"{transition_variant.lower()}_generalization"] = {
                "sample_count": len(rows),
                "mask_foreground_coverage": _stats(
                    [float(row["mask_foreground_coverage"]) for row in rows]
                ),
                "roi_coverage": _stats(
                    [float(row["roi_coverage"]) for row in rows]
                ),
                "post_stage0_token_reduction": _stats(
                    [float(row["post_stage0_token_reduction"]) for row in rows]
                ),
                "full_frame_fallback_count": sum(
                    bool(row["full_frame_fallback"]) for row in rows
                ),
                "transition_applied_count": sum(
                    bool(row["transition_after_stage0"]) for row in rows
                ),
                "background_kv_retained_count": sum(
                    row["background_kv_retained_after_transition"] is True
                    for row in rows
                ),
            }
        if cohort in {"transition-v2", "transition-v3"}:
            comparisons = []
            for sample in group["samples"]:
                o_row = sample["variants"]["O"]
                p_row = sample["variants"]["P"]
                comparisons.append(
                    {
                        "sample_id": sample["sample_id"],
                        "o_post_stage0_token_reduction": o_row[
                            "post_stage0_token_reduction"
                        ],
                        "p_post_stage0_token_reduction": p_row[
                            "post_stage0_token_reduction"
                        ],
                        "p_minus_o_token_reduction": float(
                            p_row["post_stage0_token_reduction"]
                        )
                        - float(o_row["post_stage0_token_reduction"]),
                        "o_full_frame_fallback": o_row["full_frame_fallback"],
                        "p_full_frame_fallback": p_row["full_frame_fallback"],
                    }
                )
            group["p_vs_o"] = {
                "samples": comparisons,
                "p_minus_o_token_reduction": _stats(
                    [
                        float(item["p_minus_o_token_reduction"])
                        for item in comparisons
                    ]
                ),
            }
        if cohort == "transition-v3":
            comparisons = []
            for sample in group["samples"]:
                o_row = sample["variants"]["O"]
                p_row = sample["variants"]["P"]
                q_row = sample["variants"]["Q"]
                q_reduction = float(q_row["post_stage0_token_reduction"])
                comparisons.append(
                    {
                        "sample_id": sample["sample_id"],
                        "q_post_stage0_token_reduction": q_reduction,
                        "q_minus_p_token_reduction": q_reduction
                        - float(p_row["post_stage0_token_reduction"]),
                        "q_minus_o_token_reduction": q_reduction
                        - float(o_row["post_stage0_token_reduction"]),
                        "q_full_frame_fallback": q_row["full_frame_fallback"],
                        "p_full_frame_fallback": p_row["full_frame_fallback"],
                        "o_full_frame_fallback": o_row["full_frame_fallback"],
                    }
                )
            group["q_vs_p_and_o"] = {
                "samples": comparisons,
                "q_minus_p_token_reduction": _stats(
                    [float(item["q_minus_p_token_reduction"]) for item in comparisons]
                ),
                "q_minus_o_token_reduction": _stats(
                    [float(item["q_minus_o_token_reduction"]) for item in comparisons]
                ),
            }

    return {
        "schema_version": 1,
        "kind": "liveact_transition_generalization_summary",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "cohort": cohort,
            "required_variants": list(required_cohort),
            "quality_reference_variant": "A",
            "transition_controls": [
                "F",
                "K",
                "N",
                *(
                    ["O", "P"]
                    if cohort == "transition-v3"
                    else ["O"]
                    if cohort == "transition-v2"
                    else []
                ),
            ],
            "grouping": "sample_id@resolution",
            "strict_matching_fields": [
                "avatar_sha256",
                "audio_sha256",
                "prompt",
                "seed",
                "mask revision/model/image hash",
                "LiveAct model revision",
                "clean Git revision",
            ],
            "resolution_aggregation": "forbidden",
            "expected_samples_per_resolution": expected_samples,
        },
        "resolutions": {key: resolutions[key] for key in sorted(resolutions)},
    }


def render_markdown(summary: Mapping[str, Any]) -> str:
    protocol = _mapping(summary.get("protocol"), field="protocol", source="summary")
    cohort = str(protocol.get("cohort") or "transition")
    required_variants = [str(value) for value in protocol.get("required_variants") or ()]
    transition_variants = TRANSITION_VARIANTS_BY_COHORT[cohort]
    lines = [
        f"# {' / '.join(transition_variants)} 四样例 latent ROI 泛化诊断",
        "",
        f"> {'/'.join(required_variants)} 在每个 sample×resolution 内严格匹配头像、音频、prompt、seed、"
        "mask、模型与干净 Git revision；不同分辨率不聚合。",
        "",
    ]
    for resolution, group in summary["resolutions"].items():
        lines.extend([f"## {resolution}", ""])
        for transition_variant in transition_variants:
            lines.extend(
                [
                    f"### {transition_variant}",
                    "",
                    "| 样例 | 原始人物 mask 覆盖率 | compute mask 均值覆盖率 | ROI 覆盖率 | "
                    "stage0 token | 后续 token | required/bucket/padding | 后续 token 减少 | 全图回退 | 背景 KV 仍参与 |",
                    "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- | --- |",
                ]
            )
            for sample in group["samples"]:
                row = sample["variants"][transition_variant]
                compute = row["compute_mask_mean_coverage"]
                compute_text = (
                    "N/A" if compute is None else f"{100.0 * float(compute):.2f}%"
                )
                background = row["background_kv_retained_after_transition"]
                background_text = (
                    "N/A" if background is None else ("是" if background else "否")
                )
                fallback = "是" if row["full_frame_fallback"] else "否"
                if row["fallback_reason"]:
                    fallback += f"（{row['fallback_reason']}）"
                indexed_scope = (
                    f"{row['indexed_required_tokens_per_latent']}/"
                    f"{row['indexed_bucket_tokens_per_latent']}/"
                    f"{row['indexed_bucket_padding_tokens_per_latent']}"
                    if transition_variant == "Q"
                    else "N/A"
                )
                lines.append(
                    f"| {sample['sample_label']} | "
                    f"{100.0 * float(row['mask_foreground_coverage']):.2f}% | "
                    f"{compute_text} | {100.0 * float(row['roi_coverage']):.2f}% | "
                    f"{row['stage0_tokens_per_latent']} | "
                    f"{row['post_stage0_tokens_per_latent']} | "
                    f"{indexed_scope} | "
                    f"{100.0 * float(row['post_stage0_token_reduction']):.2f}% | "
                    f"{fallback} | {background_text} |"
                )
            aggregate = group[f"{transition_variant.lower()}_generalization"]
            reduction = aggregate["post_stage0_token_reduction"]
            lines.extend(
                [
                    "",
                    f"- {transition_variant} 后续 token 减少：均值 "
                    f"{100.0 * float(reduction['mean']):.2f}%，范围 "
                    f"{100.0 * float(reduction['min']):.2f}%–"
                    f"{100.0 * float(reduction['max']):.2f}%。",
                    f"- 全图回退：{aggregate['full_frame_fallback_count']}/"
                    f"{aggregate['sample_count']}；成功切换 compact ROI："
                    f"{aggregate['transition_applied_count']}/{aggregate['sample_count']}；"
                    f"切换后背景 KV 仍参与：{aggregate['background_kv_retained_count']}/"
                    f"{aggregate['sample_count']}。",
                    "",
                ]
            )
        if cohort in {"transition-v2", "transition-v3"}:
            delta = group["p_vs_o"]["p_minus_o_token_reduction"]
            lines.extend(
                [
                    f"- P 相对 O 的后续 token 减少增量：均值 "
                    f"{100.0 * float(delta['mean']):.2f} 个百分点，范围 "
                    f"{100.0 * float(delta['min']):.2f}–"
                    f"{100.0 * float(delta['max']):.2f} 个百分点。",
                    "",
                ]
            )
        if cohort == "transition-v3":
            for baseline in ("P", "O"):
                delta = group["q_vs_p_and_o"][
                    f"q_minus_{baseline.lower()}_token_reduction"
                ]
                lines.extend(
                    [
                        f"- Q 相对 {baseline} 的后续 token 减少增量：均值 "
                        f"{100.0 * float(delta['mean']):.2f} 个百分点，范围 "
                        f"{100.0 * float(delta['min']):.2f}–"
                        f"{100.0 * float(delta['max']):.2f} 个百分点。",
                        "",
                    ]
                )
    return "\n".join(lines).rstrip() + "\n"


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="transition gallery matrix JSON")
    parser.add_argument("--output", required=True, type=Path, help="summary JSON")
    parser.add_argument("--markdown-output", type=Path, help="optional human-readable report")
    parser.add_argument(
        "--gallery-root",
        type=Path,
        default=REPO_ROOT / "gallery",
        help="outputs are refused inside the Demo gallery scan root",
    )
    parser.add_argument(
        "--expected-samples", type=int, default=DEFAULT_EXPECTED_SAMPLES
    )
    parser.add_argument(
        "--cohort",
        choices=tuple(COHORTS),
        default="transition",
        help="strict gallery cohort to audit (default: transition)",
    )
    args = parser.parse_args(argv)
    if args.expected_samples <= 0:
        parser.error("--expected-samples must be positive")
    try:
        output = ensure_output_outside_gallery_root(args.output, args.gallery_root)
        markdown_output = (
            ensure_output_outside_gallery_root(args.markdown_output, args.gallery_root)
            if args.markdown_output
            else None
        )
        entries = load_gallery_entries(args.inputs)
        summary = build_transition_generalization_summary(
            entries,
            expected_samples=args.expected_samples,
            cohort=args.cohort,
        )
        _atomic_write(
            output,
            json.dumps(
                summary,
                ensure_ascii=False,
                allow_nan=False,
                indent=2,
                sort_keys=True,
            ),
        )
        if markdown_output is not None:
            _atomic_write(markdown_output, render_markdown(summary))
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
