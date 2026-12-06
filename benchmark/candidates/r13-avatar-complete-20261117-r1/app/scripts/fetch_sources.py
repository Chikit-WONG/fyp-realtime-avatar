#!/usr/bin/env python3
"""Fetch pinned auxiliary source dependencies; never overwrite an existing checkout.

The main LiveAct repository is managed separately as a Git submodule.
Only an explicit invocation of this script accesses the network.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, cwd: Path | None = None) -> str:
    command = ["git"]
    mirror = os.environ.get("ROADMAP_GIT_MIRROR_PREFIX", "")
    if mirror:
        if not mirror.startswith("https://") or not mirror.endswith("/"):
            raise ValueError("ROADMAP_GIT_MIRROR_PREFIX must be an HTTPS prefix ending in /")
        command += ["-c", f"url.{mirror}.insteadOf=https://github.com/"]
    result = subprocess.run(command + list(args), cwd=cwd, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def verify(target: Path, revision: str) -> None:
    if git("rev-parse", "HEAD", cwd=target) != revision:
        raise RuntimeError(f"{target}: revision differs from sources.lock.json; existing checkout preserved")
    if git("status", "--porcelain", cwd=target):
        raise RuntimeError(f"{target}: checkout has local changes; existing checkout preserved")


def fetch(source: dict) -> Path:
    target = ROOT / source["path"]
    if target.exists():
        verify(target, source["revision"])
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fetch-", dir=target.parent) as temp:
            checkout = Path(temp) / "checkout"
            git("clone", "--filter=blob:none", "--no-checkout", source["url"], str(checkout))
            git("checkout", "--detach", source["revision"], cwd=checkout)
            git("submodule", "update", "--init", "--recursive", cwd=checkout)
            verify(checkout, source["revision"])
            for child in source.get("submodules", []):
                verify(checkout / child["path"], child["revision"])
            checkout.rename(target)
    for child in source.get("submodules", []):
        verify(target / child["path"], child["revision"])
    return target


def main() -> None:
    manifest = json.loads((ROOT / "sources.lock.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--component", choices=sorted(manifest["sources"]), default="cosyvoice")
    args = parser.parse_args()
    try:
        target = fetch(manifest["sources"][args.component])
    except (subprocess.CalledProcessError, RuntimeError, ValueError) as error:
        # Avoid echoing remote messages that might contain authentication data.
        if isinstance(error, subprocess.CalledProcessError):
            parser.exit(1, "Git command failed; checkout was not replaced. Check connectivity and access.\n")
        parser.exit(1, f"{error}\n")
    print(f"Pinned source ready: {target}")


if __name__ == "__main__":
    main()
