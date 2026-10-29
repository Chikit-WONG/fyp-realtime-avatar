#!/usr/bin/env python3
"""Emit a CPU-only audit of the legacy LiveAct two-card token split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liveact_experiments.sequence_parallel import audit_many_shapes  # noqa: E402


TRACKS = {
    "416x720": {
        "full": (45, 26),
        "roi_buckets": ((23, 13), (29, 18), (35, 22), (45, 26)),
    },
    "256x416": {
        "full": (26, 16),
        "roi_buckets": ((13, 8), (17, 11), (21, 13), (26, 16)),
    },
}
LATENT_SHAPES = (1, 5, 6, 8)


def build_audit(resolution: str, world_size: int) -> dict[str, object]:
    track = TRACKS[resolution]
    buckets = [("full", track["full"])] + [
        (f"roi_{height}x{width}", (height, width))
        for height, width in track["roi_buckets"]
        if (height, width) != track["full"]
    ]
    rows = []
    for name, (height, width) in buckets:
        for audit in audit_many_shapes(
            LATENT_SHAPES,
            token_height=height,
            token_width=width,
            world_size=world_size,
        ):
            row = audit.to_dict()
            row["bucket"] = name
            # Shape alignment is necessary but not sufficient.  The checked-in
            # model rejects every compact cache and only implements full-grid
            # native 6/8-latent indexing.
            row["legacy_model_supported"] = bool(
                name == "full" and audit.compatible_with_legacy_native_shape
            )
            rows.append(row)
    return {
        "schema_version": 1,
        "resolution": resolution,
        "world_size": world_size,
        "latent_shapes": list(LATENT_SHAPES),
        "finding": (
            "Only full-grid native T=6/T=8 shards satisfy the checked-in "
            "reference model. T=1/T=5 and all compact ROI paths require the "
            "experimental sequence-parallel rewrite."
        ),
        "required_rewrite": [
            "explicit absolute (t,h,w) coordinates for every local Q/K token",
            "padding plus valid-Q/valid-K masks for unequal compact ROI shards",
            "per-rank cache write/valid ranges and active-range FP8",
            "coordinate-based audio context selection and first-frame residual policy",
            "coordinate-aware all-gather reorder before unpatchify",
            "world-size 1/2 numerical parity and 1/20/32 frame-count validation",
        ],
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resolution", choices=tuple(TRACKS), default="416x720")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.world_size <= 0:
        parser.error("--world-size must be positive")
    payload = build_audit(args.resolution, args.world_size)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
