#!/usr/bin/env python3
"""Audit or safely repair audio in MP4s referenced by fixed gallery reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liveact_experiments.artifacts import DEFAULT_ARTIFACT_CAPACITY_BYTES  # noqa: E402
from liveact_experiments.gallery_audio_repair import (  # noqa: E402
    GalleryAudioRepairError,
    run_gallery_audio_repair,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        help="explicit canonical gallery, benchmark, or quality JSON files",
    )
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument(
        "--apply",
        action="store_true",
        help="generate validated replacements; default is ffprobe-only dry-run",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="new, non-overwritten audit journal; required with --apply",
    )
    parser.add_argument(
        "--capacity-bytes",
        type=int,
        default=DEFAULT_ARTIFACT_CAPACITY_BYTES,
        help="artifact-root hard budget (default: 10 GiB)",
    )
    args = parser.parse_args(argv)
    if args.apply and args.manifest is None:
        parser.error("--apply requires --manifest")
    try:
        payload = run_gallery_audio_repair(
            args.sources,
            artifact_root=args.artifact_root,
            apply=args.apply,
            capacity_bytes=args.capacity_bytes,
            manifest_path=args.manifest,
        )
    except (GalleryAudioRepairError, OSError, ValueError) as exc:
        parser.exit(2, f"repair aborted: {exc}\n")
    json.dump(payload, sys.stdout, ensure_ascii=False, allow_nan=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
