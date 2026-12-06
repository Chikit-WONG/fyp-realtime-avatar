"""Apply the production SR pass to a recorded package, offline.

    cd third_party/Roadmap/third_party/liveact
    /home/ai_researcher/miniconda3/envs/soulx-liveact-exp/bin/python \
        /home/longman/dh-engine/engine/tests/action_lab/upscale.py \
        --package /data/dh-engine-lab/action-lab/spoken1/cheek_speakarms \
        --out /data/dh-engine-lab/action-lab/spoken1-sr/cheek_speakarms \
        --weights /data/models/liveact/sr_weights/realesr-finetune-v2.pth --blend 0.7

The lab records the DiT's native 256x416 frames, but the console shows the SR
512x832 output, so a judgement about "does the hand look real" has to be made on
the pixels the user sees.  Running SR over the *same* frames keeps the comparison
clean: no second run, no run-to-run variance, only the upscaler changes.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import torch
from PIL import Image

log = logging.getLogger("action_lab.upscale")

# The frames arrive as 8-bit JPEGs; SR wants floats in [-1, 1].
JPEG_TO_SIGNED = 2.0 / 255.0


def load_frames(package_dir: Path) -> list[Path]:
    rows = [
        json.loads(line)
        for line in (package_dir / "frames.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    return [package_dir / row["file"] for row in rows]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--kind", default="compact")
    parser.add_argument("--scale", type=int, default=2)
    parser.add_argument("--blend", type=float, default=0.7)
    parser.add_argument("--chunk", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    from fast_sr import FastSR

    package = Path(args.package)
    out = Path(args.out)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    paths = load_frames(package)
    log.info("%d frames", len(paths))
    sr = FastSR(
        args.weights,
        kind=args.kind,
        scale=args.scale,
        blend=args.blend,
        compile=False,
    )
    written: list[str] = []
    for start in range(0, len(paths), args.chunk):
        batch = paths[start : start + args.chunk]
        arrays = []
        for path in batch:
            with Image.open(path) as image:
                arrays.append(np.asarray(image.convert("RGB"), dtype=np.float32))
        tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2)
        tensor = tensor * JPEG_TO_SIGNED - 1.0
        upscaled = sr(tensor, signed=True)
        pictures = upscaled.clamp(-1, 1).add(1).mul(127.5).round().byte()
        pictures = pictures.permute(0, 2, 3, 1).cpu().numpy()
        for offset, picture in enumerate(pictures):
            name = f"frames/{start + offset:06d}.jpg"
            Image.fromarray(picture).save(out / name, quality=95)
            written.append(name)
    # Keep the rest of the package so the metrics can be re-derived on the SR
    # frames with the same event timeline.
    for name in ("frames.jsonl", "events.jsonl", "meta.json"):
        source = package / name
        if name == "frames.jsonl":
            rows = [
                json.loads(line)
                for line in source.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for index, row in enumerate(rows):
                row["file"] = written[index]
            (out / name).write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
        else:
            (out / name).write_bytes(source.read_bytes())
    log.info("wrote %d upscaled frames to %s", len(written), out)
    print(json.dumps({"frames": len(written), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
