"""Verify the pinned IndicConformer model tree without modifying its files."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys


MODEL_PATH = Path("/data/models/indicconformer-600m")
EXPECTED_SHA256 = "2645309074c15e218ce97f419bfb6d0a23a07d1441a58c476cb00ccb6e72ce25"
EXCLUDED = frozenset({".cache", "pip-cache", "__pycache__"})


def snapshot_digest(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file()
                   and not EXCLUDED.intersection(path.relative_to(root).parts))
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def verify(root: Path = MODEL_PATH) -> None:
    actual = snapshot_digest(root)
    if actual != EXPECTED_SHA256:
        raise RuntimeError(f"IndicConformer snapshot hash mismatch: {root}")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else MODEL_PATH)
