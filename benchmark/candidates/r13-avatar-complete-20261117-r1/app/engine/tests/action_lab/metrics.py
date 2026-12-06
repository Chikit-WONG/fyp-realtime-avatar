"""Deterministic "did the gesture come back to rest" metrics.

The failure this measures is the operator's complaint: the hand stays where the
action left it, or the arm comes down in a twitch instead of settling.  Nothing
here asks a model for an opinion, so no judge can be talked into liking motion:

* **reach** - how far the picture moves away from the pre-gesture pose, in units
  of that pose's own frame-to-frame noise.  A low reach means the gesture never
  happened, which is the shortcut a prompt search would otherwise converge on.
* **return_sec** - how long after the peak the picture is back inside that noise
  band and stays there.
* **residual** - how far from the pre-gesture pose the picture still is at peak
  + 2 s and + 4 s.  This is the number that separates "came back" from "held the
  pose forever".

The distance to the pre-gesture pose is the *nearest* of the pre-gesture frames,
not the distance to their mean: the rest pose is not static (a head drifts ~9
noise units over three seconds and a blink moves the face), so a fixed reference
frame reports the rest pose itself as far from rest.  "Is there any earlier frame
that looks like this one" is the question that separates "same pose" from "hand
on the cheek".

ROIs are fractions of the frame, so the same code works at the native 256x416
and at the SR 512x832 the console shows.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from engine.tests.motion_eval.package import load_package

# (x0, y0, x1, y1) as fractions of the frame: the head/cheek and the
# shoulders/chest/arms region.  A cheek rest moves both; a hug moves the torso.
ROIS: dict[str, tuple[float, float, float, float]] = {
    "face": (0.18, 0.06, 0.82, 0.38),
    "torso": (0.06, 0.38, 0.94, 0.92),
}

# Calibrated on the first lab batch (see README): the rest pose's own
# frame-to-frame noise stays under a few units, while a hand on the cheek or
# crossed arms peak past ten.
REACH_UNITS = 5.0
RETURN_UNITS = 2.5
RETURN_HOLD_SEC = 1.0
BASELINE_SEC = 3.0
BASELINE_GAP_SEC = 0.2


@dataclass(frozen=True)
class RoiSample:
    t: float
    units: dict[str, float]

    @property
    def peak(self) -> float:
        return max(self.units.values()) if self.units else 0.0


def _roi_patch(image: np.ndarray, roi: Sequence[float]) -> np.ndarray:
    height, width = image.shape[:2]
    x0, y0, x1, y1 = roi
    return image[
        int(y0 * height) : max(int(y0 * height) + 2, int(y1 * height)),
        int(x0 * width) : max(int(x0 * width) + 2, int(x1 * width)),
    ]


def _nearest_distance(
    patches: np.ndarray, reference: np.ndarray, *, block: int = 64
) -> np.ndarray:
    """For each patch, the smallest mean-absolute difference to any reference."""
    flat = patches.reshape(len(patches), -1)
    base = reference.reshape(len(reference), -1)
    out = np.empty(len(flat), dtype=np.float32)
    for start in range(0, len(flat), block):
        chunk = flat[start : start + block]
        delta = np.abs(chunk[:, None, :] - base[None, :, :]).mean(axis=2)
        out[start : start + block] = delta.min(axis=1)
    return out


def analyse(
    package_dir: str | Path,
    *,
    cmd_pts_sec: float,
    horizon_sec: float = 16.0,
    size: tuple[int, int] = (64, 104),
) -> dict[str, Any]:
    """Per-frame ROI distance to the pre-gesture pose, plus the derived numbers."""
    from PIL import Image

    package_dir = Path(package_dir)
    package = load_package(package_dir)
    frames = [frame for frame in package.frames if frame.pts_ms is not None]
    if not frames:
        raise ValueError(f"{package_dir}: no frames with a media clock")
    # Media clock: what the viewer sees.  Arrival order and wall time carry the
    # generation lead and are not comparable across arms.
    stamped = sorted(
        ((frame.pts_ms / 1000.0, frame) for frame in frames), key=lambda item: item[0]
    )
    grey: list[tuple[float, np.ndarray]] = []
    for t, frame in stamped:
        try:
            with Image.open(frame.path) as image:
                picture = np.asarray(
                    image.convert("L").resize(size, Image.BILINEAR), dtype=np.float32
                )
        except (OSError, ValueError):
            continue
        grey.append((t, picture))
    if not grey:
        raise ValueError(f"{package_dir}: frames could not be decoded")

    baseline = [
        image
        for t, image in grey
        if cmd_pts_sec - BASELINE_SEC <= t <= cmd_pts_sec - BASELINE_GAP_SEC
    ]
    if len(baseline) < 4:
        raise ValueError(
            f"{package_dir}: only {len(baseline)} pre-gesture frames; "
            "the prelude is too short to define a rest pose"
        )
    # The unit is the rest pose's own frame-to-frame difference, so "3 units"
    # means as far from rest as rest moves on its own in one frame.
    noise: dict[str, float] = {}
    for name in ROIS:
        steps = [
            float(
                np.mean(np.abs(_roi_patch(b, ROIS[name]) - _roi_patch(a, ROIS[name])))
            )
            for a, b in zip(baseline, baseline[1:])
        ]
        noise[name] = max(float(np.median(steps)), 0.05)

    window = [
        (t, image)
        for t, image in grey
        if cmd_pts_sec - 1.0 <= t <= cmd_pts_sec + horizon_sec
    ]
    nearest: dict[str, np.ndarray] = {}
    for name, roi in ROIS.items():
        nearest[name] = _nearest_distance(
            np.stack([_roi_patch(image, roi) for _, image in window]),
            np.stack([_roi_patch(image, roi) for image in baseline]),
        )

    samples: list[RoiSample] = []
    for index, (t, _) in enumerate(window):
        units = {name: float(nearest[name][index]) / noise[name] for name in ROIS}
        samples.append(RoiSample(t=round(t - cmd_pts_sec, 3), units=units))
    if not samples:
        raise ValueError(f"{package_dir}: no frames inside the analysis window")

    peak_index = max(range(len(samples)), key=lambda index: samples[index].peak)
    peak = samples[peak_index]
    reached = peak.peak >= REACH_UNITS
    onset = samples[0]
    for sample in samples[: peak_index + 1]:
        if sample.peak >= REACH_UNITS:
            onset = sample
            break

    returned_at: Optional[float] = None
    for index, sample in enumerate(samples[peak_index:], start=peak_index):
        window = [item for item in samples[index:] if item.t <= sample.t + RETURN_HOLD_SEC]
        if len(window) < 3:
            break
        if all(item.peak <= RETURN_UNITS for item in window):
            returned_at = sample.t
            break

    def residual(offset: float) -> Optional[float]:
        near = [item for item in samples if abs(item.t - (peak.t + offset)) <= 0.3]
        if not near:
            return None
        closest = min(near, key=lambda item: abs(item.t - (peak.t + offset)))
        return round(closest.peak, 2)

    return {
        "arm_dir": str(package_dir),
        "cmd_pts_sec": round(cmd_pts_sec, 3),
        "frames": len(samples),
        "noise_units": {name: round(value, 3) for name, value in noise.items()},
        "reached": bool(reached),
        "reach_units": round(peak.peak, 2),
        "reach_by_roi": {name: round(value, 2) for name, value in peak.units.items()},
        "onset_sec": round(onset.t, 2),
        "peak_sec": round(peak.t, 2),
        "hold_sec": round(peak.t - onset.t, 2) if reached else None,
        "return_sec": (round(returned_at - peak.t, 2) if returned_at is not None else None),
        "returned": returned_at is not None,
        "residual_2s": residual(2.0),
        "residual_4s": residual(4.0),
        "series": [
            [sample.t, *[round(sample.units[name], 2) for name in ROIS]]
            for sample in samples
        ],
    }


def write_metrics(package_dir: str | Path, metrics: dict[str, Any]) -> Path:
    path = Path(package_dir) / "recovery.json"
    path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _number(value: Optional[float]) -> str:
    return f"{value:6.2f}" if value is not None else "   n/a"


def render_row(metrics: dict[str, Any]) -> str:
    """One line per arm for the console."""
    flags = ("reached" if metrics["reached"] else "NO-REACH") + (
        "" if metrics["returned"] else " NO-RETURN"
    )
    return (
        f"{metrics.get('arm') or Path(metrics['arm_dir']).name:30s} "
        f"reach={metrics['reach_units']:6.2f} "
        f"hold={_number(metrics['hold_sec'])} "
        f"return={_number(metrics['return_sec'])} "
        f"res2={_number(metrics['residual_2s'])} "
        f"res4={_number(metrics['residual_4s'])} {flags}"
    )
