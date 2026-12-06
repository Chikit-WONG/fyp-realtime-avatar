"""Lay recorded arms out over time, one row per arm, so a pose can be *looked* at.

    python3 -m engine.tests.action_lab.sheet \
        --sweep /data/dh-engine-lab/action-lab/arms-release \
        --arms thumbsup_n4,thumbsup_legacy,thumbsup_relprod \
        --out /data/dh-engine-lab/action-lab/thumbsup_arc.png

Why this exists: every duration metric in this lab (``up``, ``hold``, ``down``)
answers "is the hand still there", and none of them answers "what did the pose
turn into".  A four-block thumbs-up measured the longest and most stable hold of
the three windows - and looked like an open palm on its last two blocks, which
the operator spotted in one glance and the numbers could not.  Any decision that
changes *how long* a prompt holds therefore needs this sheet next to the report.

Two ways to sample a row:

* ``--offsets`` - frames at fixed seconds after the gesture command.  Use this
  when the question is "what happens at the end of the window" (raise, hold,
  release are all somewhere in a 1.2 → 3.2 s row).
* ``--hold`` - four frames spread across the hand-up run itself.  Use this when
  the question is "is the held pose the same throughout".

Nothing here ships in the image (``deploy/Dockerfile.dockerignore`` excludes
``engine/tests/``); the sheet is a picture for a human, not a metric.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from engine.tests.action_lab.run import anchor_times

DEFAULT_OUT = Path("/data/dh-engine-lab/action-lab/sheet.png")
FONT = None  # PIL's default bitmap font; the labels are short


def _frames(package: Path) -> list[tuple[float, str]]:
    """The package's frames as (media seconds, path relative to the package)."""
    rows = []
    for line in (package / "frames.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        rows.append((item["pts_ms"] / 1000.0, item["file"]))
    rows.sort()
    return rows


def _signals(package: Path) -> list[dict]:
    path = package / "signals.json"
    if not path.exists():
        raise SystemExit(
            f"{package}: no signals.json - the landmarks step did not run, so the "
            "'--hold' sampling has nothing to anchor on (use --offsets instead)"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def hold_span(package: Path) -> tuple[float, float] | None:
    """The longest hand-up run that belongs to this gesture, in media seconds."""
    command, window_end = anchor_times(package)
    runs: list[tuple[float, float]] = []
    start = None
    for item in _signals(package):
        up = bool(item.get("hand_up") or item.get("hand_face"))
        if up and start is None:
            start = item["t"]
        elif not up and start is not None:
            runs.append((start, item["t"]))
            start = None
    inside = [r for r in runs if r[1] >= command - 1.0 and r[0] <= window_end + 8.0]
    return max(inside, key=lambda r: r[1] - r[0]) if inside else None


def pick(frames: list[tuple[float, str]], target: float) -> tuple[float, str]:
    return min(frames, key=lambda item: abs(item[0] - target))


def samples(package: Path, offsets: list[float] | None, hold: bool) -> list[tuple[float, str]]:
    """The frames to show for one arm, with the time each was taken at."""
    frames = _frames(package)
    if hold:
        span = hold_span(package)
        if span is None:
            raise SystemExit(f"{package}: no hand-up run found inside the gesture window")
        low, high = span
        low, high = low + (high - low) * 0.15, low + (high - low) * 0.85
        return [pick(frames, low + (high - low) * f) for f in (0.0, 0.33, 0.66, 1.0)]
    command, _ = anchor_times(package)
    return [pick(frames, command + off) for off in (offsets or [])]


def render(rows: list[tuple[str, float, list[tuple[float, str]]]], out: Path, cell: int) -> Path:
    from PIL import Image, ImageDraw

    width = cell * max(len(row[2]) for row in rows)
    sheet = Image.new("RGB", (width, cell * len(rows)), (18, 18, 18))
    draw = ImageDraw.Draw(sheet)
    for index, (label, command, picks) in enumerate(rows):
        for column, (moment, relative) in enumerate(picks):
            with Image.open(relative) as source:
                tile = source.convert("RGB").resize((cell, cell))
            sheet.paste(tile, (column * cell, index * cell))
            draw.text(
                (column * cell + 4, index * cell + 4),
                f"{label} +{moment - command:.2f}s",
                fill=(255, 255, 0),
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return out


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sweep",
        default="",
        help="directory of packages; use with --arms, or pass --packages",
    )
    parser.add_argument(
        "--arms",
        default="",
        help="comma-separated package or arm names inside --sweep, in row order",
    )
    parser.add_argument(
        "--packages",
        nargs="*",
        default=[],
        help="explicit package directories, in row order",
    )
    parser.add_argument(
        "--offsets",
        default="1.2,1.6,2.0,2.4,2.8,3.2",
        help="seconds after the gesture command, comma separated (default: the "
        "raise/hold/release spread)",
    )
    parser.add_argument(
        "--hold",
        action="store_true",
        help="sample across the hand-up run instead of fixed offsets",
    )
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--cell", type=int, default=280, help="pixels per frame")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    packages: list[Path] = []
    if args.sweep:
        sweep = Path(args.sweep)
        wanted = [name.strip() for name in args.arms.split(",") if name.strip()]
        if not wanted:
            raise SystemExit("--sweep needs --arms (or use --packages)")
        for name in wanted:
            directory = sweep / name
            if not directory.is_dir():
                raise SystemExit(f"{directory} is not a package directory")
            packages.append(directory)
    packages += [Path(item) for item in args.packages]
    if not packages:
        raise SystemExit("nothing to draw: pass --sweep/--arms or --packages")

    offsets = [float(item) for item in args.offsets.split(",") if item.strip()]
    rows = []
    for package in packages:
        label = package.name
        command, _ = anchor_times(package)
        picks = [(moment, package / relative) for moment, relative in samples(package, offsets, args.hold)]
        rows.append((label, command, picks))
    out = render(rows, Path(args.out), args.cell)
    print(out)
    for label, _, picks in rows:
        print(f"  {label:28s} {' '.join(f'{moment:.2f}' for moment, _ in picks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
