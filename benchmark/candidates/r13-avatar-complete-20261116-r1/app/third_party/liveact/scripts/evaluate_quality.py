#!/usr/bin/env python3
"""Evaluate benchmark videos without ever comparing different resolutions.

The final measured run in each benchmark cell is used as its representative
artifact.  Variant A is the fair single-GPU reference independently within
each resolution.  Missing, corrupt, or non-finite artifacts make only the
affected cell ``N/A``; the rest of the matrix is still written.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from liveact_experiments.quality import evaluate_quality  # noqa: E402
from liveact_experiments.model_storage import require_lpips_alexnet_asset  # noqa: E402


QUALITY_METRICS = (
    "full_frame_ssim",
    "lpips",
    "outside_roi_drift",
    "edge_ring_difference",
    "first_completion_boundary_flicker",
)
OPTIONAL_QUALITY_METRICS = (
    "bootstrap_boundary_flicker",
    "static_background_drift",
)
NATIVE_CHUNK_VARIANTS = frozenset({"R", "A", "C"})
SIX_MICRO_VARIANTS = frozenset({"J", "K", "L", "O", "P", "Q"})
SIX_MICRO_BOUNDARY_FRAMES = (1, 5, 9, 13, 17, 21)
KNOWN_VARIANTS = frozenset("RABCDEFGHIJKLMNOPQ")
DEFAULT_LPIPS_BATCH_SIZE = 2

VideoLoader = Callable[[Path], np.ndarray]
MaskLoader = Callable[[Path], np.ndarray]
QualityEvaluator = Callable[..., Any]


def not_available(reason: str) -> dict[str, Any]:
    return {"status": "N/A", "reason": reason}


def unavailable_metrics(reason: str) -> dict[str, dict[str, Any]]:
    return {
        name: {"name": name, "status": "N/A", "reason": reason}
        for name in QUALITY_METRICS
    }


def representative_run_id(cell: Mapping[str, Any]) -> Optional[str]:
    """Return the explicitly selected run or final measured run in a cell."""

    explicit = cell.get("representative_run_id")
    if explicit is not None and str(explicit).strip():
        return str(explicit)
    run_ids = cell.get("run_ids")
    if isinstance(run_ids, Sequence) and not isinstance(run_ids, (str, bytes)):
        for value in reversed(run_ids):
            if value is not None and str(value).strip():
                return str(value)
    single = cell.get("run_id")
    if single is not None and str(single).strip():
        return str(single)
    return None


def first_chunk_boundary_frame(variant: str) -> int:
    """Return the first newly emitted frame after each variant's initial chunk."""

    code = str(variant).strip().upper()
    if code not in KNOWN_VARIANTS:
        raise ValueError(f"unknown variant: {variant!r}")
    return 21 if code in NATIVE_CHUNK_VARIANTS else 1


def bootstrap_boundary_frames(variant: str) -> tuple[int, ...]:
    """Return zero-based transition indices for a variant's bootstrap joins.

    J/K/L emit cumulative frame counts ``1, 5, 9, 13, 17, 21`` before the
    steady 32-frame chunks.  Each cumulative endpoint is the first frame index
    on the far side of a join.  Other variants retain their established single
    boundary diagnostic.
    """

    code = str(variant).strip().upper()
    first_boundary = first_chunk_boundary_frame(code)
    if code in SIX_MICRO_VARIANTS:
        return SIX_MICRO_BOUNDARY_FRAMES
    return (first_boundary,)


def _safe_child(directory: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise ValueError(f"unsafe artifact path: {relative!r}")
    resolved_directory = directory.resolve()
    resolved = (resolved_directory / candidate).resolve()
    if resolved != resolved_directory and resolved_directory not in resolved.parents:
        raise ValueError(f"artifact escapes run directory: {relative!r}")
    return resolved


def resolve_run_directory(artifact_root: Path, run_id: str) -> Path:
    run_path = Path(run_id)
    if run_path.is_absolute() or len(run_path.parts) != 1 or run_id in {".", ".."}:
        raise ValueError(f"unsafe run id: {run_id!r}")
    root = artifact_root.resolve()
    directory = (root / run_id).resolve()
    if directory.parent != root:
        raise ValueError(f"run id escapes artifact root: {run_id!r}")
    if not directory.is_dir():
        raise FileNotFoundError(f"run artifact directory is missing: {directory}")
    return directory


def resolve_mask_snapshot(run_directory: Path) -> Path:
    """Resolve the immutable mask snapshot recorded by a completed run."""

    config_path = run_directory / "config.json"
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            relative = config.get("mask_snapshot")
            if isinstance(relative, str) and relative:
                path = _safe_child(run_directory, relative)
                if path.is_file():
                    return path
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    manifest_path = run_directory / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            files = manifest.get("files", ())
            if isinstance(files, Sequence) and not isinstance(files, (str, bytes)):
                for entry in files:
                    if isinstance(entry, Mapping) and entry.get("role") == "mask":
                        relative = entry.get("path")
                        if isinstance(relative, str):
                            path = _safe_child(run_directory, relative)
                            if path.is_file():
                                return path
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass

    candidates = sorted(run_directory.glob("mask-r*.png"))
    if candidates:
        return candidates[-1]
    raise FileNotFoundError(f"mask snapshot is missing from {run_directory}")


def resolve_avatar_snapshot(run_directory: Path) -> Path | None:
    """Resolve the immutable uploaded avatar when a historical run has one."""

    config_path = run_directory / "config.json"
    if not config_path.is_file():
        return None
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        relative = config.get("avatar_snapshot")
        if isinstance(relative, str) and relative:
            path = _safe_child(run_directory, relative)
            return path if path.is_file() else None
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    return None


def load_static_reference(path: Path, *, width: int, height: int) -> np.ndarray:
    """Apply the same bicubic cover resize and center crop as inference."""

    image = Image.open(path).convert("RGB")
    source_width, source_height = image.size
    scale = max(width / source_width, height / source_height)
    resized_width = int(round(source_width * scale))
    resized_height = int(round(source_height * scale))
    image = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    left = (resized_width - width) // 2
    top = (resized_height - height) // 2
    return np.asarray(image.crop((left, top, left + width, top + height)))


def load_video(path: Path) -> np.ndarray:
    """Decode an MP4 as RGB ``T x H x W x 3``; OpenCV stays optional at import."""

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on deployment extras
        raise RuntimeError("OpenCV is required to decode MP4 artifacts") from exc

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"unable to open video: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.ndim != 3 or frame.shape[-1] < 3:
                raise ValueError(f"decoder returned an invalid frame for {path}")
            frames.append(np.ascontiguousarray(frame[..., :3][..., ::-1]))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"video contains no decodable frames: {path}")
    video = np.stack(frames, axis=0)
    if not np.all(np.isfinite(video)):
        raise ValueError(f"video contains non-finite pixels: {path}")
    return video


def load_mask(path: Path) -> np.ndarray:
    """Read a mask snapshot as a single-channel array."""

    try:
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - deployment always installs Pillow
        raise RuntimeError("Pillow is required to read mask snapshots") from exc
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8)


def align_mask(mask: Any, *, height: int, width: int) -> np.ndarray:
    """Align a 2-D soft mask with dependency-free bilinear interpolation."""

    alpha = np.asarray(mask)
    if alpha.ndim == 3 and alpha.shape[-1] in (1, 3, 4):
        alpha = alpha[..., 0]
    if alpha.ndim != 2 or alpha.size == 0:
        raise ValueError("mask snapshot must be a non-empty 2-D image")
    if not np.issubdtype(alpha.dtype, np.number) or not np.all(np.isfinite(alpha)):
        raise ValueError("mask snapshot contains non-finite or non-numeric pixels")
    if alpha.shape != (height, width):
        source = alpha.astype(np.float64, copy=False)
        y = np.linspace(0.0, source.shape[0] - 1, height)
        y0 = np.floor(y).astype(np.int64)
        y1 = np.minimum(y0 + 1, source.shape[0] - 1)
        y_weight = (y - y0)[:, None]
        vertically_resized = (
            source[y0, :] * (1.0 - y_weight) + source[y1, :] * y_weight
        )
        x = np.linspace(0.0, source.shape[1] - 1, width)
        x0 = np.floor(x).astype(np.int64)
        x1 = np.minimum(x0 + 1, source.shape[1] - 1)
        x_weight = x - x0
        alpha = (
            vertically_resized[:, x0] * (1.0 - x_weight)[None, :]
            + vertically_resized[:, x1] * x_weight[None, :]
        )
    return alpha


def _validate_lpips_batch_size(value: Any) -> int:
    if isinstance(value, bool):
        raise ValueError("LPIPS batch size must be a positive integer")
    try:
        batch_size = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("LPIPS batch size must be a positive integer") from exc
    if batch_size < 1 or str(value).strip() != str(batch_size):
        raise ValueError("LPIPS batch size must be a positive integer")
    return batch_size


def _batched_lpips_forward(
    model: Any,
    reference: Any,
    candidate: Any,
    *,
    device: str,
    batch_size: int,
    concatenate: Optional[Callable[..., Any]] = None,
) -> Any:
    """Run LPIPS without ever moving the complete video tensor to the device."""

    batch_size = _validate_lpips_batch_size(batch_size)
    if not hasattr(reference, "shape") or not hasattr(candidate, "shape"):
        raise TypeError("LPIPS inputs must expose a batch dimension")
    reference_frames = int(reference.shape[0])
    candidate_frames = int(candidate.shape[0])
    if reference_frames < 1 or reference_frames != candidate_frames:
        raise ValueError("LPIPS inputs must have the same non-empty batch dimension")

    outputs = []
    for start in range(0, reference_frames, batch_size):
        end = min(start + batch_size, reference_frames)
        reference_batch = reference[start:end].to(device)
        candidate_batch = candidate[start:end].to(device)
        output = model(reference_batch, candidate_batch)
        if hasattr(output, "detach"):
            output = output.detach()
        if hasattr(output, "cpu"):
            output = output.cpu()
        outputs.append(output)
    if len(outputs) == 1:
        return outputs[0]
    if concatenate is None:
        import torch

        concatenate = torch.cat
    return concatenate(outputs, dim=0)


class _DevicePinnedLPIPS:
    """Pin LPIPS weights, but transfer and infer only a small frame batch at once."""

    def __init__(self, device: str, batch_size: int, model: Any = None):
        if model is None:
            require_lpips_alexnet_asset()
            import lpips

            model = lpips.LPIPS(net="alex")
        self.device = device
        self.batch_size = _validate_lpips_batch_size(batch_size)
        self.model = model.to(device) if hasattr(model, "to") else model
        if hasattr(self.model, "eval"):
            evaluated = self.model.eval()
            if evaluated is not None:
                self.model = evaluated

    def to(self, _ignored_device: str) -> "_DevicePinnedLPIPS":
        return self

    def eval(self) -> "_DevicePinnedLPIPS":
        if hasattr(self.model, "eval"):
            self.model.eval()
        return self

    def __call__(self, reference: Any, candidate: Any) -> Any:
        return _batched_lpips_forward(
            self.model,
            reference,
            candidate,
            device=self.device,
            batch_size=self.batch_size,
        )


class _UnavailableLPIPS:
    def __init__(self, reason: str):
        self.reason = reason

    def to(self, _device: str) -> "_UnavailableLPIPS":
        return self

    def eval(self) -> "_UnavailableLPIPS":
        return self

    def __call__(self, _reference: Any, _candidate: Any) -> Any:
        raise RuntimeError(self.reason)


def make_lpips_model(
    device: str, batch_size: int = DEFAULT_LPIPS_BATCH_SIZE
) -> Any:
    try:
        return _DevicePinnedLPIPS(device, batch_size)
    except Exception as exc:  # LPIPS must never make non-LPIPS metrics disappear.
        return _UnavailableLPIPS(f"{type(exc).__name__}: {exc}")


def _metric_has_nonfinite(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return not math.isfinite(float(value))
    if isinstance(value, Mapping):
        return any(_metric_has_nonfinite(item) for item in value.values())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return any(_metric_has_nonfinite(item) for item in value)
    return False


def sanitize_metrics(metrics: Any) -> dict[str, Any]:
    """Replace a non-finite or absent metric with a build-report-compatible N/A."""

    source = metrics if isinstance(metrics, Mapping) else {}
    result: dict[str, Any] = {}
    for name in QUALITY_METRICS:
        metric = source.get(name)
        if not isinstance(metric, Mapping):
            result[name] = {
                "name": name,
                "status": "N/A",
                "reason": "evaluator did not return this metric",
            }
        elif _metric_has_nonfinite(metric):
            result[name] = {
                "name": name,
                "status": "N/A",
                "reason": "metric contains a non-finite value",
            }
        else:
            result[name] = dict(metric)
    # Optional diagnostics are preserved when an evaluator explicitly emits
    # them, but are not synthesized for the established R-I schema.
    for name in OPTIONAL_QUALITY_METRICS:
        metric = source.get(name)
        if metric is None:
            continue
        if not isinstance(metric, Mapping):
            result[name] = {
                "name": name,
                "status": "N/A",
                "reason": "evaluator returned an invalid optional metric",
            }
        elif _metric_has_nonfinite(metric):
            result[name] = {
                "name": name,
                "status": "N/A",
                "reason": "metric contains a non-finite value",
            }
        else:
            result[name] = dict(metric)
    return result


def _evaluation_payload(evaluation: Any, *, include_per_frame: bool) -> dict[str, Any]:
    if hasattr(evaluation, "to_dict"):
        try:
            payload = evaluation.to_dict(include_per_frame=include_per_frame)
        except TypeError:
            payload = evaluation.to_dict()
    elif isinstance(evaluation, Mapping):
        payload = dict(evaluation)
    else:
        raise TypeError("quality evaluator must return a mapping or expose to_dict()")
    metrics = payload.get("metrics", payload)
    return sanitize_metrics(metrics)


def _resolution_geometry(group: Mapping[str, Any], key: str) -> Optional[tuple[int, int]]:
    resolution = group.get("resolution")
    if isinstance(resolution, Sequence) and not isinstance(resolution, (str, bytes)):
        if len(resolution) == 2:
            try:
                width, height = int(resolution[0]), int(resolution[1])
                if width > 0 and height > 0:
                    return width, height
            except (TypeError, ValueError):
                pass
    try:
        width_text, height_text = key.lower().split("x", 1)
        width, height = int(width_text), int(height_text)
        return (width, height) if width > 0 and height > 0 else None
    except (AttributeError, TypeError, ValueError):
        return None


def _input_provenance(
    cell: Mapping[str, Any], group: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Carry benchmark provenance into the derived quality evidence."""

    for raw in (cell.get("provenance"), group.get("cohort_provenance")):
        if isinstance(raw, Mapping):
            return dict(raw)
    if all(name in group for name in ("git_revision", "git_dirty", "model_revision")):
        return {
            "status": "ok",
            "git_revision": group["git_revision"],
            "git_dirty": group["git_dirty"],
            "model_revision": group["model_revision"],
        }
    return None


def evaluate_quality_matrix(
    benchmark: Mapping[str, Any],
    *,
    artifact_root: Path,
    enable_lpips: bool = False,
    device: str = "cpu",
    lpips_batch_size: int = DEFAULT_LPIPS_BATCH_SIZE,
    r_reference: str = "A",
    include_per_frame: bool = True,
    video_loader: VideoLoader = load_video,
    mask_loader: MaskLoader = load_mask,
    quality_evaluator: QualityEvaluator = evaluate_quality,
    lpips_model: Any = None,
) -> dict[str, Any]:
    """Build a quality matrix with an independent A reference per resolution."""

    if r_reference not in {"A", "self"}:
        raise ValueError("r_reference must be 'A' or 'self'")
    lpips_batch_size = _validate_lpips_batch_size(lpips_batch_size)
    resolutions = benchmark.get("resolutions")
    if not isinstance(resolutions, Mapping):
        raise ValueError("benchmark must contain a resolutions object")
    if enable_lpips:
        if lpips_model is None:
            lpips_model = make_lpips_model(device, lpips_batch_size)
        elif not isinstance(lpips_model, (_DevicePinnedLPIPS, _UnavailableLPIPS)):
            lpips_model = _DevicePinnedLPIPS(device, lpips_batch_size, model=lpips_model)

    result: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "reference_variant": "A",
            "representative_run": "last non-empty measured run id",
            "r_reference": r_reference,
            "resolution_aggregation": "forbidden",
            "lpips_enabled": bool(enable_lpips),
            "lpips_device": device if enable_lpips else "N/A",
            "lpips_batch_size": lpips_batch_size if enable_lpips else "N/A",
        },
        "resolutions": {},
    }

    video_cache: dict[str, np.ndarray] = {}

    def cached_video(run_id: str) -> tuple[np.ndarray, Path]:
        directory = resolve_run_directory(artifact_root, run_id)
        video_path = directory / "video.mp4"
        if not video_path.is_file():
            raise FileNotFoundError(f"video artifact is missing: {video_path}")
        if run_id not in video_cache:
            decoded = np.asarray(video_loader(video_path))
            if decoded.ndim != 4 or decoded.shape[0] < 1:
                raise ValueError("decoded video must have shape T x H x W x C")
            if not np.issubdtype(decoded.dtype, np.number) or not np.all(np.isfinite(decoded)):
                raise ValueError("decoded video contains non-finite or non-numeric pixels")
            video_cache[run_id] = decoded
        return video_cache[run_id], directory

    for resolution_key, raw_group in resolutions.items():
        key = str(resolution_key)
        group = raw_group if isinstance(raw_group, Mapping) else {}
        variants = group.get("variants")
        variant_cells = variants if isinstance(variants, Mapping) else {}
        baseline_cell = variant_cells.get("A")
        baseline_run = (
            representative_run_id(baseline_cell)
            if isinstance(baseline_cell, Mapping)
            else None
        )
        group_provenance = _input_provenance({}, group)
        output_variants: dict[str, Any] = {}
        geometry = _resolution_geometry(group, key)

        for raw_code, raw_cell in variant_cells.items():
            code = str(raw_code).upper()
            cell = raw_cell if isinstance(raw_cell, Mapping) else {}
            cell_provenance = _input_provenance(cell, group)
            candidate_run = representative_run_id(cell)
            chosen_reference = candidate_run if code == "R" and r_reference == "self" else baseline_run
            reference_variant = "R" if code == "R" and r_reference == "self" else "A"
            reference_meta = {
                "variant": reference_variant,
                "run_id": chosen_reference,
                "scope": "same resolution",
            }

            if candidate_run is None:
                reason = "benchmark cell has no representative measured run id"
                output_variants[code] = {
                    "status": "N/A",
                    "reason": reason,
                    "run_id": None,
                    "reference": reference_meta,
                    "metrics": unavailable_metrics(reason),
                }
                continue
            if chosen_reference is None:
                reason = "variant A has no representative measured run for this resolution"
                output_variants[code] = {
                    "status": "N/A",
                    "reason": reason,
                    "run_id": candidate_run,
                    "reference": reference_meta,
                    "metrics": unavailable_metrics(reason),
                }
                continue

            try:
                reference_video, reference_directory = cached_video(chosen_reference)
                candidate_video, candidate_directory = cached_video(candidate_run)
                if reference_video.shape[1:] != candidate_video.shape[1:]:
                    raise ValueError(
                        "reference and candidate spatial shapes differ within resolution: "
                        f"{reference_video.shape[1:]} != {candidate_video.shape[1:]}"
                    )
                if geometry is not None:
                    expected_width, expected_height = geometry
                    actual_height, actual_width = candidate_video.shape[1:3]
                    if (actual_width, actual_height) != (expected_width, expected_height):
                        raise ValueError(
                            f"decoded geometry {actual_width}x{actual_height} does not match "
                            f"resolution group {expected_width}x{expected_height}"
                        )

                common_frames = min(reference_video.shape[0], candidate_video.shape[0])
                if common_frames < 1:
                    raise ValueError("reference and candidate have no common complete frames")
                reference_cropped = reference_video[:common_frames]
                candidate_cropped = candidate_video[:common_frames]
                mask_path = resolve_mask_snapshot(candidate_directory)
                mask = align_mask(
                    mask_loader(mask_path),
                    height=candidate_video.shape[1],
                    width=candidate_video.shape[2],
                )
                boundary_frames = bootstrap_boundary_frames(code)
                evaluator_kwargs = dict(
                    mask=mask,
                    enable_lpips=enable_lpips,
                    lpips_model=lpips_model,
                    boundary_frame=boundary_frames[0],
                )
                avatar_path = resolve_avatar_snapshot(candidate_directory)
                if avatar_path is not None:
                    evaluator_kwargs["static_reference"] = load_static_reference(
                        avatar_path,
                        width=candidate_video.shape[2],
                        height=candidate_video.shape[1],
                    )
                if code in SIX_MICRO_VARIANTS:
                    evaluator_kwargs["boundary_frames"] = boundary_frames
                evaluation = quality_evaluator(
                    reference_cropped,
                    candidate_cropped,
                    **evaluator_kwargs,
                )
                metrics = _evaluation_payload(
                    evaluation, include_per_frame=include_per_frame
                )
                output_variants[code] = {
                    "status": "ok",
                    "run_id": candidate_run,
                    "reference": reference_meta,
                    "artifacts": {
                        "video": str(candidate_directory / "video.mp4"),
                        "mask_snapshot": str(mask_path),
                        "reference_video": str(reference_directory / "video.mp4"),
                        **(
                            {"static_reference": str(avatar_path)}
                            if avatar_path is not None
                            else {}
                        ),
                    },
                    "frames": {
                        "candidate": int(candidate_video.shape[0]),
                        "reference": int(reference_video.shape[0]),
                        "evaluated_common": int(common_frames),
                    },
                    "metrics": metrics,
                }
                if cell_provenance is not None:
                    output_variants[code]["provenance"] = cell_provenance
                configuration_sha256 = str(cell.get("configuration_sha256") or "")
                if configuration_sha256:
                    output_variants[code]["configuration_sha256"] = configuration_sha256
                if code in SIX_MICRO_VARIANTS:
                    output_variants[code]["bootstrap_boundaries"] = {
                        "frames": list(boundary_frames),
                        "semantics": (
                            "zero-based first frame emitted after each cumulative "
                            "bootstrap endpoint"
                        ),
                    }
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                output_variants[code] = {
                    "status": "N/A",
                    "reason": reason,
                    "run_id": candidate_run,
                    "reference": reference_meta,
                    "metrics": unavailable_metrics(reason),
                }

        result["resolutions"][key] = {
            "resolution": list(geometry) if geometry is not None else group.get("resolution"),
            **(
                {"sample_id": str(group.get("sample_id"))}
                if str(group.get("sample_id") or "").strip()
                else {}
            ),
            **(
                {"cohort_provenance": group_provenance}
                if group_provenance is not None
                else {}
            ),
            "reference": {
                "variant": "A",
                "run_id": baseline_run,
                "scope": "same resolution only",
            },
            "variants": output_variants,
        }
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", type=Path, help="benchmark_matrix.json")
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("quality_matrix.json"))
    parser.add_argument("--lpips", action="store_true", help="enable optional LPIPS")
    parser.add_argument("--device", default="cpu", help="LPIPS device, e.g. cpu or cuda:0")
    parser.add_argument(
        "--lpips-batch-size",
        type=int,
        default=DEFAULT_LPIPS_BATCH_SIZE,
        help=(
            "frames per LPIPS forward (default: 2); small batches avoid full-video "
            "activation OOM at 416x720"
        ),
    )
    parser.add_argument(
        "--r-reference",
        choices=("A", "self"),
        default="A",
        help="compare R to the same-resolution A run, or treat R as its own reference",
    )
    parser.add_argument(
        "--omit-per-frame",
        action="store_true",
        help="omit per-frame samples while retaining mean/p95 summaries",
    )
    args = parser.parse_args(argv)

    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    matrix = evaluate_quality_matrix(
        benchmark,
        artifact_root=args.artifact_root,
        enable_lpips=args.lpips,
        device=args.device,
        lpips_batch_size=args.lpips_batch_size,
        r_reference=args.r_reference,
        include_per_frame=not args.omit_per_frame,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(matrix, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
