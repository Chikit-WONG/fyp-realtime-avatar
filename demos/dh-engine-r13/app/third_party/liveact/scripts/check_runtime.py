#!/usr/bin/env python3
"""Check required installed packages without importing Torch or loading a GPU."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import shutil
import sys

PINNED = {
    "torch": "2.8.0", "torchaudio": "2.8.0", "torchvision": "0.23.0",
    "transformers": "4.57.3", "vllm": "0.11.0", "xfuser": "0.4.5",
    "lightx2v": "0.1.0",
}
REQUIRED = ("Flask", "numpy", "scipy", "Pillow", "safetensors", "einops")


def inspect(version=importlib.metadata.version, which=shutil.which):
    installed, errors = {}, []
    for name in (*PINNED, *REQUIRED):
        try:
            value = version(name)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"missing package: {name}")
            continue
        installed[name] = value
        expected = PINNED.get(name)
        if expected and value.split("+", 1)[0] != expected:
            errors.append(f"{name}: expected {expected}, found {value}")
    for command in ("ffmpeg", "ffprobe"):
        if not which(command):
            errors.append(f"missing command: {command}")
    return {"ok": not errors, "packages": installed, "errors": errors,
            "scope": "package/binary availability only; no GPU or model validation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    result = inspect()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print("Runtime dependencies ready" if result["ok"] else "Runtime dependencies incomplete")
        for error in result["errors"]:
            print(f"  {error}")
        if not result["ok"]:
            print("See docs/ENVIRONMENT.md; LightX2V requires the pinned source installation.")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
