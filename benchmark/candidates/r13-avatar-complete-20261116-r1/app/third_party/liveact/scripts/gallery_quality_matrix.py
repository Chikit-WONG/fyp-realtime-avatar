#!/usr/bin/env python3
"""Convert canonical gallery entries into evaluator-compatible quality groups.

Gallery runs are intentionally split between single-GPU A-I/J-N/O/P/Q workers and
the two-GPU R worker.  This adapter joins those files only after proving that every
variant in a ``sample_id@resolution`` group used the same immutable inputs.
The resulting JSON can be passed directly to ``scripts/evaluate_quality.py``.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
SUPPORTED_RESOLUTIONS = ((256, 416), (416, 720))
CANONICAL_VARIANTS = tuple("RABCDEFGHI")
FOLLOWUP_VARIANTS = tuple("JKLMN")
TRANSITION_VARIANTS = ("O",)
TRANSITION_V2_VARIANTS = ("P",)
TRANSITION_V3_VARIANTS = ("Q",)
ALL_VARIANTS = (
    CANONICAL_VARIANTS
    + FOLLOWUP_VARIANTS
    + TRANSITION_VARIANTS
    + TRANSITION_V2_VARIANTS
    + TRANSITION_V3_VARIANTS
)
BASELINE_VARIANTS = frozenset({"A", "R"})
FOLLOWUP_CONTROL_VARIANTS = ("A", "B", "D", "E", "F", "G")
TRANSITION_CONTROL_VARIANTS = ("A", "F", "K", "N")
TRANSITION_V2_CONTROL_VARIANTS = ("A", "F", "K", "N", "O")
TRANSITION_V3_CONTROL_VARIANTS = ("A", "F", "K", "N", "O", "P")
REQUIRED_COHORTS = {
    # Existing interfaces retain their original meanings.
    "baseline": ("R", "A"),
    "canonical": CANONICAL_VARIANTS,
    # A is the quality reference; B/D/E are step-matched six-micro controls and
    # F/G are the background-v2 controls used by the report.
    "followup": FOLLOWUP_CONTROL_VARIANTS + FOLLOWUP_VARIANTS,
    # O is evaluated only against freshly rerun controls from the same source;
    # it must never make the frozen J-N follow-up report appear incomplete.
    "transition": TRANSITION_CONTROL_VARIANTS + TRANSITION_VARIANTS,
    # P requires a fresh O and fresh controls; never borrow or overwrite the
    # already-published A/F/K/N/O transition cohort.
    "transition-v2": TRANSITION_V2_CONTROL_VARIANTS + TRANSITION_V2_VARIANTS,
    # Q uses indexed non-rectangular tokens.  Fresh P/O controls isolate that
    # layout change without mutating either older transition gallery.
    "transition-v3": TRANSITION_V3_CONTROL_VARIANTS + TRANSITION_V3_VARIANTS,
    "all": ALL_VARIANTS,
}


def resolution_key(resolution: Sequence[int]) -> str:
    return f"{int(resolution[0])}x{int(resolution[1])}"


def parse_resolution(value: Any) -> tuple[int, int]:
    if isinstance(value, str):
        pieces = value.lower().replace("*", "x").split("x")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        pieces = list(value)
    else:
        raise ValueError(f"invalid resolution: {value!r}")
    if len(pieces) != 2:
        raise ValueError(f"invalid resolution: {value!r}")
    try:
        parsed = (int(pieces[0]), int(pieces[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid resolution: {value!r}") from exc
    if parsed not in SUPPORTED_RESOLUTIONS:
        raise ValueError(f"unsupported resolution: {resolution_key(parsed)}")
    return parsed


def _required_text(value: Any, *, field: str, source: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise ValueError(f"{source}: missing {field}")
    return text


def _coalesced(
    entry: Mapping[str, Any], configuration: Mapping[str, Any], field: str, *, source: str
) -> Any:
    top_value = entry.get(field)
    config_value = configuration.get(field)
    if top_value is not None and config_value is not None and top_value != config_value:
        raise ValueError(f"{source}: entry/configuration {field} mismatch")
    value = top_value if top_value is not None else config_value
    if value is None:
        raise ValueError(f"{source}: missing {field}")
    return value


def _sha256(value: Any, *, field: str, source: str) -> str:
    text = _required_text(value, field=field, source=source).lower()
    if len(text) != 64 or any(character not in "0123456789abcdef" for character in text):
        raise ValueError(f"{source}: {field} must be a 64-character SHA256")
    return text


def _entry_identity(entry: Mapping[str, Any], *, source: str) -> dict[str, Any]:
    configuration = entry.get("configuration")
    if not isinstance(configuration, Mapping):
        raise ValueError(f"{source}: missing configuration object")
    metrics = entry.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError(f"{source}: missing metrics object")
    metadata = metrics.get("metadata")
    if not isinstance(metadata, Mapping):
        raise ValueError(f"{source}: missing metrics.metadata object")
    model_revision = _required_text(
        metadata.get("model_revision"),
        field="metrics.metadata.model_revision",
        source=source,
    )
    git_revision = _required_text(
        metadata.get("git_revision"),
        field="metrics.metadata.git_revision",
        source=source,
    ).lower()
    if len(git_revision) != 40 or any(
        character not in "0123456789abcdef" for character in git_revision
    ):
        raise ValueError(f"{source}: metrics.metadata.git_revision must be a full Git SHA")
    if metadata.get("git_dirty") is not False:
        raise ValueError(
            f"{source}: metrics.metadata.git_dirty must be false for a formal cohort"
        )

    prompt = _required_text(
        _coalesced(entry, configuration, "prompt", source=source),
        field="prompt",
        source=source,
    )
    seed = _coalesced(entry, configuration, "seed", source=source)
    if isinstance(seed, bool):
        raise ValueError(f"{source}: seed must be an integer")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: seed must be an integer") from exc

    top_mask = entry.get("mask")
    config_mask = configuration.get("mask")
    if top_mask is not None and not isinstance(top_mask, Mapping):
        raise ValueError(f"{source}: mask must be an object")
    if config_mask is not None and not isinstance(config_mask, Mapping):
        raise ValueError(f"{source}: configuration.mask must be an object")
    masks = [mask for mask in (top_mask, config_mask) if isinstance(mask, Mapping)]
    if not masks:
        raise ValueError(f"{source}: missing mask fingerprint")

    mask_fields: dict[str, Any] = {}
    for field in ("revision", "image_sha256", "model_revision"):
        values = [mask[field] for mask in masks if mask.get(field) is not None]
        if not values:
            raise ValueError(f"{source}: missing mask.{field}")
        if any(value != values[0] for value in values[1:]):
            raise ValueError(f"{source}: entry/configuration mask.{field} mismatch")
        mask_fields[field] = values[0]
    if isinstance(mask_fields["revision"], bool):
        raise ValueError(f"{source}: mask.revision must be a non-negative integer")
    try:
        mask_revision = int(mask_fields["revision"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: mask.revision must be a non-negative integer") from exc
    if mask_revision < 0:
        raise ValueError(f"{source}: mask.revision must be a non-negative integer")

    resolution = parse_resolution(entry.get("resolution"))
    configured_resolution = configuration.get("resolution")
    if configured_resolution is None:
        raise ValueError(f"{source}: missing configuration.resolution")
    if parse_resolution(configured_resolution) != resolution:
        raise ValueError(f"{source}: entry/configuration resolution mismatch")

    return {
        "audio_sha256": _sha256(
            _coalesced(entry, configuration, "audio_sha256", source=source),
            field="audio_sha256",
            source=source,
        ),
        "avatar_sha256": _sha256(
            _coalesced(entry, configuration, "avatar_sha256", source=source),
            field="avatar_sha256",
            source=source,
        ),
        "prompt": prompt,
        "seed": seed,
        "model_revision": model_revision,
        "git_revision": git_revision,
        "git_dirty": False,
        "mask": {
            "revision": mask_revision,
            "image_sha256": _sha256(
                mask_fields["image_sha256"], field="mask.image_sha256", source=source
            ),
            "model_revision": _required_text(
                mask_fields["model_revision"], field="mask.model_revision", source=source
            ),
        },
    }


def load_gallery_entries(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load canonical ``entries`` payloads and annotate their source files."""

    if not paths:
        raise ValueError("at least one gallery JSON input is required")
    entries: list[dict[str, Any]] = []
    for raw_path in paths:
        path = Path(raw_path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping) or not isinstance(payload.get("entries"), list):
            raise ValueError(f"{path}: expected a JSON object containing entries[]")
        declared_resolution = payload.get("resolution")
        declared = parse_resolution(declared_resolution) if declared_resolution is not None else None
        for index, raw_entry in enumerate(payload["entries"]):
            source = f"{path.name}:entries[{index}]"
            if not isinstance(raw_entry, Mapping):
                raise ValueError(f"{source}: entry must be an object")
            entry = dict(raw_entry)
            if declared is not None and parse_resolution(entry.get("resolution")) != declared:
                raise ValueError(f"{source}: entry resolution differs from file resolution")
            entry["_quality_adapter_source"] = str(path)
            entry["_quality_adapter_label"] = source
            entries.append(entry)
    return entries


def build_quality_matrix(
    entries: Sequence[Mapping[str, Any]],
    *,
    require_complete: bool = False,
    expected_samples: int | None = None,
    required_cohort: str | None = None,
) -> dict[str, Any]:
    """Group gallery cells without permitting cross-sample reference leakage."""

    if not entries:
        raise ValueError("gallery inputs contain no entries")
    if require_complete and required_cohort not in {None, "canonical"}:
        raise ValueError(
            "require_complete is the legacy canonical R-I cohort and cannot be "
            "combined with a different required_cohort"
        )
    cohort = "canonical" if require_complete else (required_cohort or "baseline")
    if cohort not in REQUIRED_COHORTS:
        raise ValueError(
            f"unknown required cohort {cohort!r}; expected one of "
            f"{', '.join(REQUIRED_COHORTS)}"
        )
    groups: dict[str, dict[str, Any]] = {}
    identities: dict[str, dict[str, Any]] = {}

    for index, entry in enumerate(entries):
        source = str(entry.get("_quality_adapter_label") or f"entries[{index}]")
        if entry.get("status") != "completed":
            raise ValueError(f"{source}: status must be completed")
        sample_id = _required_text(entry.get("sample_id"), field="sample_id", source=source)
        sample_label = _required_text(
            entry.get("sample_label") or sample_id, field="sample_label", source=source
        )
        resolution = parse_resolution(entry.get("resolution"))
        resolution_text = resolution_key(resolution)
        variant = _required_text(entry.get("variant"), field="variant", source=source).upper()
        if variant not in ALL_VARIANTS:
            raise ValueError(f"{source}: unknown variant {variant!r}")
        run_id = _required_text(entry.get("run_id"), field="run_id", source=source)
        if Path(run_id).name != run_id or run_id in {".", ".."}:
            raise ValueError(f"{source}: unsafe run_id")

        key = f"{sample_id}@{resolution_text}"
        identity = _entry_identity(entry, source=source)
        previous_identity = identities.get(key)
        if previous_identity is not None and previous_identity != identity:
            differing = [
                field
                for field in (
                    "audio_sha256",
                    "avatar_sha256",
                    "prompt",
                    "seed",
                    "model_revision",
                    "git_revision",
                    "git_dirty",
                    "mask",
                )
                if previous_identity[field] != identity[field]
            ]
            raise ValueError(f"{source}: group {key} fingerprint mismatch: {', '.join(differing)}")
        identities.setdefault(key, identity)

        group = groups.setdefault(
            key,
            {
                "sample_id": sample_id,
                "sample_label": sample_label,
                "resolution": list(resolution),
                **identity,
                "variants": {},
            },
        )
        if group["sample_label"] != sample_label:
            raise ValueError(f"{source}: group {key} sample_label mismatch")
        if variant in group["variants"]:
            raise ValueError(f"{source}: duplicate gallery cell {key}/{variant}")
        group["variants"][variant] = {
            "run_id": run_id,
            "configuration_sha256": entry.get("configuration_sha256"),
            "source_file": str(entry.get("_quality_adapter_source") or ""),
        }

    observed_resolutions = {
        tuple(group["resolution"]) for group in groups.values()
    }
    expected_resolutions = set(SUPPORTED_RESOLUTIONS)
    if observed_resolutions != expected_resolutions:
        missing = sorted(resolution_key(item) for item in expected_resolutions - observed_resolutions)
        extra = sorted(resolution_key(item) for item in observed_resolutions - expected_resolutions)
        raise ValueError(f"gallery must contain both resolution tracks; missing={missing}, extra={extra}")

    sample_sets = {
        resolution: {
            group["sample_id"]
            for group in groups.values()
            if tuple(group["resolution"]) == resolution
        }
        for resolution in SUPPORTED_RESOLUTIONS
    }
    if sample_sets[SUPPORTED_RESOLUTIONS[0]] != sample_sets[SUPPORTED_RESOLUTIONS[1]]:
        raise ValueError("the two resolution tracks must contain the same sample_id set")
    sample_count = len(sample_sets[SUPPORTED_RESOLUTIONS[0]])
    if expected_samples is not None and sample_count != expected_samples:
        raise ValueError(f"expected {expected_samples} samples per resolution, found {sample_count}")

    required_variants = REQUIRED_COHORTS[cohort]
    required = set(required_variants)
    for key, group in groups.items():
        available = set(group["variants"])
        missing = sorted(required - available)
        if missing:
            raise ValueError(f"group {key} is missing required variants: {', '.join(missing)}")
        group["variants"] = {
            code: group["variants"][code]
            for code in ALL_VARIANTS
            if code in group["variants"]
        }

    return {
        "schema_version": 1,
        "kind": "liveact_gallery_quality_input",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "grouping": "sample_id@resolution",
            "reference_variant": "A",
            "r_reference": "A",
            "resolution_aggregation": "forbidden",
            "required_cohort": cohort,
            "required_variants": list(required_variants),
            "sample_count_per_resolution": sample_count,
        },
        "resolutions": {key: groups[key] for key in sorted(groups)},
    }


def ensure_output_outside_gallery_root(output: str | Path, gallery_root: str | Path) -> Path:
    """Refuse output that ``/api/gallery`` would mistake for gallery media rows."""

    target = Path(output).resolve()
    root = Path(gallery_root).resolve()
    if target == root or root in target.parents:
        raise ValueError(
            "refusing to write evaluator input inside gallery_root; /api/gallery scans every "
            "JSON there, so use a reports/ or experiment-reports/ path"
        )
    return target


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="canonical-single/R gallery JSON files")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--gallery-root",
        type=Path,
        default=REPO_ROOT / "gallery",
        help="demo gallery_root; output is refused inside this directory",
    )
    parser.add_argument(
        "--expected-samples",
        type=int,
        default=4,
        help="samples required in each resolution track (default: 4; use 0 to disable)",
    )
    cohort_group = parser.add_mutually_exclusive_group()
    cohort_group.add_argument(
        "--require-complete",
        action="store_true",
        help="legacy alias: require the canonical R-I cohort",
    )
    cohort_group.add_argument(
        "--required-cohort",
        choices=tuple(REQUIRED_COHORTS),
        help=(
            "explicit required cohort; followup requires paired controls "
            "A/B/D/E/F/G plus J-N; transition requires A/F/K/N plus O; "
            "transition-v2 requires fresh A/F/K/N/O plus P; transition-v3 "
            "requires fresh A/F/K/N/O/P plus Q; all requires R-Q"
        ),
    )
    args = parser.parse_args(argv)
    if args.expected_samples < 0:
        parser.error("--expected-samples must be non-negative")
    try:
        output = ensure_output_outside_gallery_root(args.output, args.gallery_root)
        entries = load_gallery_entries(args.inputs)
        matrix = build_quality_matrix(
            entries,
            require_complete=args.require_complete,
            expected_samples=args.expected_samples or None,
            required_cohort=args.required_cohort,
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(
            json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
            encoding="utf-8",
        )
        temporary.replace(output)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
