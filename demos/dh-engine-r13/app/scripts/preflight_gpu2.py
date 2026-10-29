#!/usr/bin/env python3
"""Fail fast when a GPU2 deployment is missing an external artifact."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="deploy/gpu2-artifacts.example.json")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / args.manifest).read_text(encoding="utf-8"))
    failures: list[str] = []
    for item in manifest["artifacts"]:
        raw = os.environ.get(item.get("path_env", ""), item.get("path", ""))
        if not raw:
            failures.append(f"{item['name']}: set {item['path_env']}")
            continue
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = root / path
        valid = path.is_dir() if item["kind"] == "directory" else path.is_file()
        if not valid:
            failures.append(f"{item['name']}: missing {item['kind']} {path}")
            continue
        expected = item.get("sha256")
        if expected and sha256(path) != expected:
            failures.append(f"{item['name']}: SHA256 mismatch for {path}")
    if failures:
        print("GPU2 preflight failed:")
        for failure in failures:
            print(f"- {failure}")
        return 1
    print("GPU2 artifact preflight passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
