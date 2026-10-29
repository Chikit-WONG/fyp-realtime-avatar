"""Best-effort source provenance for experiment artifacts."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path


def collect_git_metadata(repo_dir, *, runner=subprocess.run):
    """Return a full Git revision and dirty flag without blocking startup."""

    repo_dir = str(Path(repo_dir).resolve())
    safe_directory = f"safe.directory={repo_dir}"

    def run(*args):
        return runner(
            ["git", "-c", safe_directory, *args],
            cwd=repo_dir,
            check=False,
            capture_output=True,
            text=True,
        )

    try:
        revision_result = run("rev-parse", "HEAD")
        revision = revision_result.stdout.strip().lower()
        if revision_result.returncode or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
            return {"git_revision": None, "git_dirty": None}
        status_result = run("status", "--porcelain=v1", "--untracked-files=normal")
        dirty = bool(status_result.stdout.strip()) if status_result.returncode == 0 else None
        return {"git_revision": revision, "git_dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"git_revision": None, "git_dirty": None}


__all__ = ["collect_git_metadata"]
