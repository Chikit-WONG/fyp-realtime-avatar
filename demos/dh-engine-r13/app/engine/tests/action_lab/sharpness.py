"""How sharp is the hand, at the resolution the DiT actually produced.

    python3 -m engine.tests.action_lab.sharpness --sweep DIR [--only a,b,c]

Motion blur is the one hand defect a general VLM *is* sensitive to (asked about
five crops it flagged only the blurred one), and it is also the failure mode the
open-arms hug produced: a hand rushing at the lens comes out as a smear.  Unlike
the landmark channels this needs no detector, so it also works on frames where
the hand model loses the hand.

Sharpness is the mean absolute Laplacian inside the hand crop, in JPEG levels.
It is only comparable between arms recorded by the same worker at the same
resolution, and motion blur inside one gesture varies frame to frame, so the
median over the hand-up frames is reported alongside the maximum.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from engine.tests.action_lab import channels as ch
from engine.tests.action_lab.run import anchor_times

UP_CHANNELS = ("hand_up", "hand_face", "hand_chest")
HAND_BOX = (0.30, 0.38)  # width, height as fractions of the frame


def hand_sharpness(package: Path, *, phase: str = "all") -> dict | None:
    """Sharpness inside the hand crop.

    ``phase='all'`` averages every hand-up frame; ``phase='hold'`` keeps only the
    last 40% of them.  The distinction matters: a hand that sweeps into place is
    motion-blurred by construction, so the last frames are the ones that say
    whether the *pose* is drawn sharp (``thumbsup`` reads 4.3 over all frames but
    7.0 at its sharpest).
    """
    from PIL import Image

    signals = ch.load_signals(package / "signals.json")
    cmd_sec, window_end = anchor_times(package)
    rows = [
        json.loads(line)
        for line in (package / "frames.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_time = {round(row["pts_ms"] / 1000.0, 3): row for row in rows}
    candidates = [
        item
        for item in signals
        if cmd_sec <= item["t"] <= window_end + 3.0
        and any(item.get(name) for name in UP_CHANNELS)
    ]
    if phase == "hold" and candidates:
        keep = max(3, int(round(len(candidates) * 0.4)))
        candidates = candidates[-keep:]
    values: list[float] = []
    for item in candidates:
        palm = item.get("palm")
        if not palm:
            continue
        row = by_time.get(round(item["t"], 3))
        if row is None:
            continue
        with Image.open(package / row["file"]) as image:
            picture = image.convert("L")
            width, height = picture.size
            box_width, box_height = int(HAND_BOX[0] * width), int(HAND_BOX[1] * height)
            left = max(0, min(width - box_width, int(palm[0] * width - box_width / 2)))
            top = max(0, min(height - box_height, int(palm[1] * height - box_height / 2)))
            patch = np.asarray(
                picture.crop((left, top, left + box_width, top + box_height)),
                dtype=np.float32,
            )
        laplacian = np.abs(np.diff(patch, axis=0)).mean() + np.abs(
            np.diff(patch, axis=1)
        ).mean()
        values.append(float(laplacian) / 2.0)
    if not values:
        return None
    return {
        "frames": len(values),
        "median": round(statistics.median(values), 2),
        "max": round(max(values), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument(
        "--phase",
        choices=("all", "hold"),
        default="all",
        help="hold = only the last 40%% of the hand-up frames (the pose, not the sweep)",
    )
    args = parser.parse_args(argv)
    sweep = Path(args.sweep)
    wanted = {name.strip() for name in args.only.split(",") if name.strip()}
    print(f"{'arm':24s} {'frames':>7s} {'median':>8s} {'max':>7s}")
    for package in sorted(sweep.iterdir()):
        if not (package / "signals.json").exists():
            continue
        if wanted and package.name not in wanted:
            continue
        result = hand_sharpness(package, phase=args.phase)
        if result is None:
            continue
        print(
            f"{package.name:24s} {result['frames']:7d} {result['median']:8.2f} "
            f"{result['max']:7.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
