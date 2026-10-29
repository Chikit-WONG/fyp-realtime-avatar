#!/usr/bin/env python3
"""Stream-compare two otherwise identical variant-E runs with different audio.

The command never loads a complete video or any frame onto a GPU.  It verifies
the causal comparison inputs, decodes both MP4s one frame at a time with OpenCV,
and reports soft-mask-weighted person/background differences.  Frame numbers in
the JSON are one-based; ``frames_2_plus`` therefore means the second decoded
frame and every common frame after it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import numpy as np


DEFAULT_PERSON_MAE_THRESHOLD = 1e-4
DEFAULT_PERSON_CHANGED_RATIO_THRESHOLD = 1e-3
DEFAULT_CHANGED_PIXEL_THRESHOLD = 1.0

FrameReader = Callable[[Path], Iterable[np.ndarray]]
MaskLoader = Callable[[Path], np.ndarray]


def not_available(reason: str) -> dict[str, Any]:
    return {"status": "N/A", "reason": reason}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _safe_child(directory: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or not candidate.parts or ".." in candidate.parts:
        raise ValueError(f"unsafe artifact path: {relative!r}")
    root = directory.resolve()
    result = (root / candidate).resolve()
    if result != root and root not in result.parents:
        raise ValueError(f"artifact escapes run directory: {relative!r}")
    return result


def _read_json(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"required JSON is missing: {path}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError(f"JSON root must be an object: {path}")
    return dict(payload)


def resolve_artifact(run_directory: Path, role: str, fallback_name: str) -> Path:
    manifest_path = run_directory / "manifest.json"
    if manifest_path.is_file():
        manifest = _read_json(manifest_path)
        files = manifest.get("files")
        if isinstance(files, Sequence) and not isinstance(files, (str, bytes)):
            for entry in files:
                if isinstance(entry, Mapping) and entry.get("role") == role:
                    relative = entry.get("path")
                    if isinstance(relative, str) and relative:
                        path = _safe_child(run_directory, relative)
                        if path.is_file():
                            return path
    fallback = run_directory / fallback_name
    if not fallback.is_file():
        raise FileNotFoundError(
            f"{role} artifact is missing from {run_directory} (fallback {fallback_name!r})"
        )
    return fallback


def _optional_mask_snapshot(run_directory: Path, config: Mapping[str, Any]) -> Optional[Path]:
    relative = config.get("mask_snapshot")
    if isinstance(relative, str) and relative:
        path = _safe_child(run_directory, relative)
        if path.is_file():
            return path
    try:
        return resolve_artifact(run_directory, "mask", "mask.png")
    except FileNotFoundError:
        return None


def _variant_code(config: Mapping[str, Any]) -> Optional[str]:
    variant = config.get("variant")
    if isinstance(variant, Mapping):
        variant = variant.get("code")
    if variant is None:
        variant = config.get("variant_code")
    return str(variant).strip().upper() if variant is not None else None


def _mask_revision(config: Mapping[str, Any]) -> Optional[int]:
    revision = config.get("mask_revision")
    if isinstance(revision, Mapping):
        revision = revision.get("revision")
    if isinstance(revision, bool):
        return None
    try:
        return int(revision) if revision is not None else None
    except (TypeError, ValueError):
        return None


def _avatar_id(config: Mapping[str, Any]) -> Optional[str]:
    revision = config.get("mask_revision")
    value = revision.get("avatar_id") if isinstance(revision, Mapping) else None
    if value is None:
        value = config.get("avatar_id")
    return str(value) if value is not None and str(value).strip() else None


def _resolution(config: Mapping[str, Any]) -> Optional[tuple[int, int]]:
    value = config.get("resolution")
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)) and len(value) == 2:
        try:
            result = (int(value[0]), int(value[1]))
        except (TypeError, ValueError):
            return None
        if all(dimension > 0 for dimension in result):
            return result
    return None


def _optional_avatar_sha(run_directory: Path) -> Optional[str]:
    try:
        path = resolve_artifact(run_directory, "input_avatar", "input_avatar.png")
    except FileNotFoundError:
        return None
    return sha256_file(path)


def _same_required(label: str, first: Any, second: Any, issues: list[str]) -> bool:
    same = first is not None and second is not None and first == second
    if not same:
        issues.append(f"{label} must be present and identical: {first!r} != {second!r}")
    return same


def validate_run_pair(
    run_a: Path, run_b: Path, mask_path: Path
) -> dict[str, Any]:
    run_a = run_a.resolve()
    run_b = run_b.resolve()
    mask_path = mask_path.resolve()
    if run_a == run_b:
        raise ValueError("run directories must be different")
    if not run_a.is_dir() or not run_b.is_dir():
        raise FileNotFoundError("both run inputs must be directories")
    if not mask_path.is_file():
        raise FileNotFoundError(f"mask is missing: {mask_path}")

    config_a = _read_json(run_a / "config.json")
    config_b = _read_json(run_b / "config.json")
    video_a = resolve_artifact(run_a, "video", "video.mp4")
    video_b = resolve_artifact(run_b, "video", "video.mp4")
    audio_a = resolve_artifact(run_a, "input_audio", "input_audio.wav")
    audio_b = resolve_artifact(run_b, "input_audio", "input_audio.wav")
    audio_sha_a = sha256_file(audio_a)
    audio_sha_b = sha256_file(audio_b)

    issues: list[str] = []
    variant_a = _variant_code(config_a)
    variant_b = _variant_code(config_b)
    variant_e = variant_a == "E" and variant_b == "E"
    if not variant_e:
        issues.append(f"both runs must use variant E: {variant_a!r}, {variant_b!r}")

    same_avatar = _same_required(
        "avatar_id", _avatar_id(config_a), _avatar_id(config_b), issues
    )
    same_mask_revision = _same_required(
        "mask revision", _mask_revision(config_a), _mask_revision(config_b), issues
    )
    same_resolution = _same_required(
        "resolution", _resolution(config_a), _resolution(config_b), issues
    )
    same_seed = _same_required("seed", config_a.get("seed"), config_b.get("seed"), issues)
    same_prompt = _same_required(
        "prompt", config_a.get("prompt"), config_b.get("prompt"), issues
    )
    audio_sha_different = audio_sha_a != audio_sha_b
    if not audio_sha_different:
        issues.append("input_audio SHA256 values are identical")

    avatar_sha_a = _optional_avatar_sha(run_a)
    avatar_sha_b = _optional_avatar_sha(run_b)
    avatar_snapshot_match: Optional[bool] = None
    if avatar_sha_a is not None and avatar_sha_b is not None:
        avatar_snapshot_match = avatar_sha_a == avatar_sha_b
        if not avatar_snapshot_match:
            issues.append("input_avatar snapshots differ")

    supplied_mask_sha = sha256_file(mask_path)
    snapshot_a = _optional_mask_snapshot(run_a, config_a)
    snapshot_b = _optional_mask_snapshot(run_b, config_b)
    snapshot_sha_a = sha256_file(snapshot_a) if snapshot_a is not None else None
    snapshot_sha_b = sha256_file(snapshot_b) if snapshot_b is not None else None
    supplied_mask_matches_runs: Optional[bool] = None
    if snapshot_sha_a is not None and snapshot_sha_b is not None:
        supplied_mask_matches_runs = (
            snapshot_sha_a == snapshot_sha_b == supplied_mask_sha
        )
        if not supplied_mask_matches_runs:
            issues.append("supplied mask does not byte-match both immutable run masks")

    preconditions = {
        "variant_e": variant_e,
        "same_avatar_id": same_avatar,
        "same_avatar_snapshot": avatar_snapshot_match if avatar_snapshot_match is not None else "N/A",
        "same_mask_revision": same_mask_revision,
        "supplied_mask_matches_run_snapshots": (
            supplied_mask_matches_runs if supplied_mask_matches_runs is not None else "N/A"
        ),
        "same_resolution": same_resolution,
        "same_seed": same_seed,
        "same_prompt": same_prompt,
        "input_audio_sha256_different": audio_sha_different,
    }
    if issues:
        raise ValueError("; ".join(issues))

    def run_payload(
        directory: Path,
        config: Mapping[str, Any],
        video: Path,
        audio: Path,
        audio_sha: str,
        avatar_sha: Optional[str],
        snapshot: Optional[Path],
        snapshot_sha: Optional[str],
    ) -> dict[str, Any]:
        return {
            "run_id": str(config.get("run_id") or directory.name),
            "directory": str(directory),
            "variant": _variant_code(config),
            "avatar_id": _avatar_id(config),
            "mask_revision": _mask_revision(config),
            "resolution": list(_resolution(config) or ()),
            "prompt": config.get("prompt"),
            "seed": config.get("seed"),
            "video": str(video),
            "input_audio": {"path": str(audio), "sha256": audio_sha},
            "input_avatar_sha256": avatar_sha or "N/A",
            "mask_snapshot": str(snapshot) if snapshot is not None else "N/A",
            "mask_snapshot_sha256": snapshot_sha or "N/A",
        }

    return {
        "config_a": config_a,
        "config_b": config_b,
        "video_a": video_a,
        "video_b": video_b,
        "preconditions": preconditions,
        "mask": {"path": str(mask_path), "sha256": supplied_mask_sha},
        "runs": {
            "a": run_payload(
                run_a,
                config_a,
                video_a,
                audio_a,
                audio_sha_a,
                avatar_sha_a,
                snapshot_a,
                snapshot_sha_a,
            ),
            "b": run_payload(
                run_b,
                config_b,
                video_b,
                audio_b,
                audio_sha_b,
                avatar_sha_b,
                snapshot_b,
                snapshot_sha_b,
            ),
        },
    }


def iter_video_frames(path: Path) -> Iterable[np.ndarray]:
    """Yield decoded BGR frames and always release the OpenCV capture."""

    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - deployment integration dependency
        raise RuntimeError("OpenCV is required to decode MP4 artifacts") from exc
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"unable to open video: {path}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame is None or frame.ndim != 3 or frame.shape[-1] < 3:
                raise ValueError(f"decoder returned an invalid frame for {path}")
            yield np.ascontiguousarray(frame[..., :3])
    finally:
        capture.release()


def load_mask(path: Path) -> np.ndarray:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - deployment integration dependency
        raise RuntimeError("OpenCV is required to decode the mask") from exc
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"unable to decode mask: {path}")
    return mask


def align_mask(mask: Any, *, height: int, width: int) -> np.ndarray:
    """Return a soft HxW alpha using dependency-free bilinear interpolation."""

    alpha = np.asarray(mask)
    if alpha.ndim == 3 and alpha.shape[-1] in (1, 3, 4):
        alpha = alpha[..., 0]
    if alpha.ndim != 2 or alpha.size == 0:
        raise ValueError("mask must be a non-empty 2-D image")
    if not np.issubdtype(alpha.dtype, np.number) or not np.all(np.isfinite(alpha)):
        raise ValueError("mask contains non-finite or non-numeric pixels")
    source = alpha.astype(np.float64, copy=False)
    if source.max(initial=0.0) > 1.0:
        source = source / 255.0
    source = np.clip(source, 0.0, 1.0)
    if source.shape == (height, width):
        return source

    y = np.linspace(0.0, source.shape[0] - 1, height)
    y0 = np.floor(y).astype(np.int64)
    y1 = np.minimum(y0 + 1, source.shape[0] - 1)
    y_weight = (y - y0)[:, None]
    vertical = source[y0, :] * (1.0 - y_weight) + source[y1, :] * y_weight
    x = np.linspace(0.0, source.shape[1] - 1, width)
    x0 = np.floor(x).astype(np.int64)
    x1 = np.minimum(x0 + 1, source.shape[1] - 1)
    x_weight = x - x0
    return (
        vertical[:, x0] * (1.0 - x_weight)[None, :]
        + vertical[:, x1] * x_weight[None, :]
    )


def _region_metrics(
    normalized_difference: np.ndarray,
    changed_pixels: np.ndarray,
    weights: np.ndarray,
) -> dict[str, Any]:
    denominator = float(weights.sum())
    if denominator <= 1e-12:
        return not_available("mask selects no pixels for this region")
    return {
        "status": "ok",
        "normalized_mae": float(np.sum(normalized_difference * weights) / denominator),
        "changed_pixel_ratio": float(np.sum(changed_pixels * weights) / denominator),
    }


def _frame_metrics(
    frame_a: np.ndarray,
    frame_b: np.ndarray,
    alpha: np.ndarray,
    *,
    frame_number: int,
    changed_pixel_threshold: float,
) -> dict[str, Any]:
    if frame_a.shape != frame_b.shape:
        raise ValueError(f"decoded frame shapes differ: {frame_a.shape} != {frame_b.shape}")
    if frame_a.ndim != 3 or frame_a.shape[-1] != 3:
        raise ValueError("decoded frames must have HxWx3 shape")
    if frame_a.shape[:2] != alpha.shape:
        raise ValueError("aligned mask shape does not match decoded frames")
    if not np.all(np.isfinite(frame_a)) or not np.all(np.isfinite(frame_b)):
        raise ValueError("decoded frame contains non-finite pixels")
    absolute = np.abs(frame_a.astype(np.float64) - frame_b.astype(np.float64))
    normalized = np.mean(absolute, axis=-1) / 255.0
    changed = np.any(absolute > changed_pixel_threshold, axis=-1).astype(np.float64)
    return {
        "frame_number": frame_number,
        "exactly_identical": bool(np.array_equal(frame_a, frame_b)),
        "person": _region_metrics(normalized, changed, alpha),
        "background": _region_metrics(normalized, changed, 1.0 - alpha),
    }


def _summary(records: Sequence[Mapping[str, Any]], region: str, metric: str) -> dict[str, Any]:
    values = []
    for record in records:
        region_payload = record.get(region)
        if isinstance(region_payload, Mapping) and region_payload.get("status") == "ok":
            value = region_payload.get(metric)
            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ):
                values.append(float(value))
    if not values:
        return not_available(f"no valid {region} {metric} samples")
    array = np.asarray(values, dtype=np.float64)
    return {
        "status": "ok",
        "count": len(values),
        "mean": float(array.mean()),
        "p95": float(np.percentile(array, 95)),
        "max": float(array.max()),
    }


def _validate_threshold(name: str, value: float, *, maximum: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0.0 <= float(value) <= maximum
    ):
        raise ValueError(f"{name} must be finite and between 0 and {maximum}")
    return float(value)


def analyze_audio_sensitivity(
    run_a: Path,
    run_b: Path,
    *,
    mask_path: Path,
    person_mae_threshold: float = DEFAULT_PERSON_MAE_THRESHOLD,
    person_changed_ratio_threshold: float = DEFAULT_PERSON_CHANGED_RATIO_THRESHOLD,
    changed_pixel_threshold: float = DEFAULT_CHANGED_PIXEL_THRESHOLD,
    frame_reader: FrameReader = iter_video_frames,
    mask_loader: MaskLoader = load_mask,
) -> dict[str, Any]:
    person_mae_threshold = _validate_threshold(
        "person_mae_threshold", person_mae_threshold, maximum=1.0
    )
    person_changed_ratio_threshold = _validate_threshold(
        "person_changed_ratio_threshold", person_changed_ratio_threshold, maximum=1.0
    )
    changed_pixel_threshold = _validate_threshold(
        "changed_pixel_threshold", changed_pixel_threshold, maximum=255.0
    )
    inputs = validate_run_pair(run_a, run_b, mask_path)
    raw_mask = mask_loader(mask_path)

    sentinel = object()
    per_frame: list[dict[str, Any]] = []
    count_a = 0
    count_b = 0
    expected_shape: Optional[tuple[int, int, int]] = None
    alpha: Optional[np.ndarray] = None
    for frame_a, frame_b in zip_longest(
        frame_reader(inputs["video_a"]),
        frame_reader(inputs["video_b"]),
        fillvalue=sentinel,
    ):
        if frame_a is not sentinel:
            count_a += 1
        if frame_b is not sentinel:
            count_b += 1
        if frame_a is sentinel or frame_b is sentinel:
            continue
        first = np.asarray(frame_a)
        second = np.asarray(frame_b)
        if expected_shape is None:
            if first.ndim != 3:
                raise ValueError("decoded frame must have HxWxC shape")
            expected_shape = tuple(int(value) for value in first.shape)
            alpha = align_mask(raw_mask, height=first.shape[0], width=first.shape[1])
        if tuple(first.shape) != expected_shape or tuple(second.shape) != expected_shape:
            raise ValueError("video resolution or channel count changed while decoding")
        assert alpha is not None
        per_frame.append(
            _frame_metrics(
                first,
                second,
                alpha,
                frame_number=len(per_frame) + 1,
                changed_pixel_threshold=changed_pixel_threshold,
            )
        )

    if not per_frame:
        raise ValueError("videos have no common decodable frames")
    assert alpha is not None and expected_shape is not None
    later = per_frame[1:]
    person_mae = _summary(later, "person", "normalized_mae")
    person_changed = _summary(later, "person", "changed_pixel_ratio")
    background_mae = _summary(later, "background", "normalized_mae")
    background_changed = _summary(later, "background", "changed_pixel_ratio")
    if person_mae.get("status") != "ok" or person_changed.get("status") != "ok":
        response: dict[str, Any] = not_available(
            "frames 2+ do not contain valid person-region samples"
        )
        response["detected"] = None
    else:
        detected = (
            float(person_mae["max"]) > person_mae_threshold
            and float(person_changed["max"]) > person_changed_ratio_threshold
        )
        response = {
            "status": "pass" if detected else "fail",
            "detected": detected,
            "criterion": (
                "frames_2_plus person max normalized_mae and max changed_pixel_ratio "
                "must both exceed their thresholds"
            ),
            "observed_max_normalized_mae": person_mae["max"],
            "observed_max_changed_pixel_ratio": person_changed["max"],
            "person_mae_threshold": person_mae_threshold,
            "person_changed_ratio_threshold": person_changed_ratio_threshold,
        }

    result = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "ok",
        "protocol": {
            "decoder": "OpenCV streaming; one paired frame resident at a time",
            "compute_device": "cpu",
            "frame_numbering": "one-based",
            "mae": "mean absolute channel error normalized by 255, soft-mask weighted",
            "changed_pixel": (
                "a pixel changes when any decoded 8-bit channel difference is greater "
                f"than {changed_pixel_threshold}"
            ),
            "changed_pixel_threshold_8bit": changed_pixel_threshold,
            "frames_2_plus": "second common decoded frame onward",
        },
        "preconditions": inputs["preconditions"],
        "runs": inputs["runs"],
        "mask": {
            **inputs["mask"],
            "decoded_shape": list(np.asarray(raw_mask).shape),
            "aligned_shape": list(alpha.shape),
            "soft_person_coverage": float(alpha.mean()),
        },
        "frames": {
            "run_a_decoded": count_a,
            "run_b_decoded": count_b,
            "evaluated_common": len(per_frame),
            "same_frame_count": count_a == count_b,
            "per_frame": per_frame,
        },
        "first_frame": {
            "status": "ok",
            "exactly_identical": per_frame[0]["exactly_identical"],
            "person": per_frame[0]["person"],
            "background": per_frame[0]["background"],
        },
        "frames_2_plus": {
            "status": "ok" if later else "N/A",
            "frame_count": len(later),
            "person": {
                "normalized_mae": person_mae,
                "changed_pixel_ratio": person_changed,
            },
            "background": {
                "normalized_mae": background_mae,
                "changed_pixel_ratio": background_changed,
            },
            "person_response": response,
        },
    }
    return result


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )


def main(
    argv: Optional[Sequence[str]] = None,
    *,
    analyzer: Callable[..., dict[str, Any]] = analyze_audio_sensitivity,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_a", type=Path, help="first completed variant-E run directory")
    parser.add_argument("run_b", type=Path, help="second completed variant-E run directory")
    parser.add_argument("--mask", type=Path, required=True, help="shared person soft mask")
    parser.add_argument("--output", type=Path, default=Path("audio_sensitivity.json"))
    parser.add_argument(
        "--person-mae-threshold",
        type=float,
        default=DEFAULT_PERSON_MAE_THRESHOLD,
        help="required frames-2+ maximum person normalized MAE (default: 1e-4)",
    )
    parser.add_argument(
        "--person-changed-ratio-threshold",
        type=float,
        default=DEFAULT_PERSON_CHANGED_RATIO_THRESHOLD,
        help="required frames-2+ maximum changed-person ratio (default: 1e-3)",
    )
    parser.add_argument(
        "--changed-pixel-threshold",
        type=float,
        default=DEFAULT_CHANGED_PIXEL_THRESHOLD,
        help="8-bit channel delta above which a pixel counts as changed (default: 1)",
    )
    parser.add_argument(
        "--require-person-response",
        action="store_true",
        help="exit 3 when frames 2+ do not exceed both person-response thresholds",
    )
    args = parser.parse_args(argv)

    try:
        result = analyzer(
            args.run_a,
            args.run_b,
            mask_path=args.mask,
            person_mae_threshold=args.person_mae_threshold,
            person_changed_ratio_threshold=args.person_changed_ratio_threshold,
            changed_pixel_threshold=args.changed_pixel_threshold,
        )
    except Exception as exc:
        result = {
            "schema_version": 1,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }
        _write_json(args.output, result)
        print(args.output)
        print(result["error"], file=sys.stderr)
        return 2

    response = result.get("frames_2_plus", {}).get("person_response", {})
    detected = response.get("detected") is True if isinstance(response, Mapping) else False
    requirement_passed = not args.require_person_response or detected
    result["requirement"] = {
        "require_person_response": bool(args.require_person_response),
        "passed": requirement_passed,
    }
    _write_json(args.output, result)
    print(args.output)
    return 0 if requirement_passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
