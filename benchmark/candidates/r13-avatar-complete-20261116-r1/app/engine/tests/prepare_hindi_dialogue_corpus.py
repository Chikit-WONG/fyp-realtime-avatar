"""Download, validate and normalize the pinned Hindi dialogue corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

from hindi_dialogue_corpus import DEFAULT_CACHE_ROOT, DEFAULT_MANIFEST, default_endpoint, prepare_corpus


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE_ROOT)
    parser.add_argument("--endpoint", default=default_endpoint())
    args = parser.parse_args()
    root = prepare_corpus(args.manifest, args.cache_root, args.endpoint)
    print(root)
    print(f"preview: python3 -m http.server 8765 --directory {root}")
    print("open: http://127.0.0.1:8765/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
