"""Artifact manifests and the non-destructive 10 GiB admission check."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping, Optional, Tuple


DEFAULT_ARTIFACT_CAPACITY_BYTES = 80 * 1024**3


def _safe_relative_path(value: str | os.PathLike[str]) -> str:
    text = os.fspath(value).replace("\\", "/")
    path = PurePosixPath(text)
    if not text or path.is_absolute() or ".." in path.parts:
        raise ValueError("artifact paths must be safe relative paths")
    return path.as_posix()


@dataclass(frozen=True)
class ArtifactFile:
    role: str
    path: str
    size_bytes: int
    media_type: Optional[str] = None
    sha256: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.role:
            raise ValueError("artifact role must not be empty")
        object.__setattr__(self, "path", _safe_relative_path(self.path))
        if isinstance(self.size_bytes, bool) or not isinstance(self.size_bytes, int) or self.size_bytes < 0:
            raise ValueError("artifact size_bytes must be a non-negative integer")
        if self.sha256 is not None and (
            len(self.sha256) != 64
            or any(character not in "0123456789abcdefABCDEF" for character in self.sha256)
        ):
            raise ValueError("sha256 must be a 64-character hexadecimal digest")

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "role": self.role,
            "path": self.path,
            "size_bytes": self.size_bytes,
        }
        if self.media_type is not None:
            result["media_type"] = self.media_type
        if self.sha256 is not None:
            result["sha256"] = self.sha256.lower()
        return result

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArtifactFile":
        return cls(
            role=str(payload["role"]),
            path=str(payload["path"]),
            size_bytes=int(payload["size_bytes"]),
            media_type=payload.get("media_type"),
            sha256=payload.get("sha256"),
        )


@dataclass
class ArtifactManifest:
    run_id: str
    variant_code: str
    files: list[ArtifactFile] = field(default_factory=list)
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = 1

    def __post_init__(self) -> None:
        if not self.run_id or not self.variant_code:
            raise ValueError("run_id and variant_code must not be empty")
        self.files = [
            item if isinstance(item, ArtifactFile) else ArtifactFile.from_dict(item)
            for item in self.files
        ]
        self._ensure_unique_paths()

    @property
    def total_bytes(self) -> int:
        return sum(item.size_bytes for item in self.files)

    def add(self, artifact: ArtifactFile) -> None:
        if not isinstance(artifact, ArtifactFile):
            raise TypeError("artifact must be an ArtifactFile")
        if any(existing.path == artifact.path for existing in self.files):
            raise ValueError(f"duplicate artifact path: {artifact.path}")
        self.files.append(artifact)

    def add_path(
        self,
        root: str | os.PathLike[str],
        relative_path: str | os.PathLike[str],
        *,
        role: str,
        media_type: Optional[str] = None,
        sha256: Optional[str] = None,
    ) -> ArtifactFile:
        safe_path = _safe_relative_path(relative_path)
        full_path = Path(root).resolve() / Path(safe_path)
        if not full_path.is_file():
            raise FileNotFoundError(full_path)
        artifact = ArtifactFile(
            role=role,
            path=safe_path,
            size_bytes=full_path.stat().st_size,
            media_type=media_type,
            sha256=sha256,
        )
        self.add(artifact)
        return artifact

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "variant_code": self.variant_code,
            "created_at_utc": self.created_at_utc,
            "total_bytes": self.total_bytes,
            "files": [item.to_dict() for item in sorted(self.files, key=lambda item: item.path)],
            "metadata": self.metadata,
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(
            self.to_dict(), allow_nan=False, ensure_ascii=False, indent=indent, sort_keys=True
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ArtifactManifest":
        return cls(
            schema_version=int(payload.get("schema_version", 1)),
            run_id=str(payload["run_id"]),
            variant_code=str(payload["variant_code"]),
            created_at_utc=str(payload["created_at_utc"]),
            files=[ArtifactFile.from_dict(item) for item in payload.get("files", ())],
            metadata=dict(payload.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, payload: str) -> "ArtifactManifest":
        return cls.from_dict(json.loads(payload))

    def _ensure_unique_paths(self) -> None:
        paths = [item.path for item in self.files]
        if len(paths) != len(set(paths)):
            raise ValueError("artifact manifest contains duplicate paths")


class ArtifactCapacityExceeded(RuntimeError):
    """Raised when a new run would exceed the artifact directory budget."""


@dataclass(frozen=True)
class CapacityCheck:
    root: str
    capacity_bytes: int
    used_bytes: int
    requested_bytes: int
    file_count: int

    @property
    def available_bytes(self) -> int:
        return max(0, self.capacity_bytes - self.used_bytes)

    @property
    def projected_bytes(self) -> int:
        return self.used_bytes + self.requested_bytes

    @property
    def can_accept(self) -> bool:
        return self.projected_bytes <= self.capacity_bytes

    def ensure_available(self) -> "CapacityCheck":
        if not self.can_accept:
            raise ArtifactCapacityExceeded(
                f"artifact budget exceeded: used={self.used_bytes}, "
                f"requested={self.requested_bytes}, capacity={self.capacity_bytes}"
            )
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "capacity_bytes": self.capacity_bytes,
            "used_bytes": self.used_bytes,
            "requested_bytes": self.requested_bytes,
            "projected_bytes": self.projected_bytes,
            "available_bytes": self.available_bytes,
            "file_count": self.file_count,
            "can_accept": self.can_accept,
        }


def _directory_usage(root: Path) -> Tuple[int, int]:
    if not root.exists():
        return 0, 0
    if not root.is_dir():
        raise NotADirectoryError(root)
    used_bytes = 0
    file_count = 0
    for path in root.rglob("*"):
        # Do not traverse or count a symlink target outside the artifact root.
        if path.is_symlink() or not path.is_file():
            continue
        used_bytes += path.stat().st_size
        file_count += 1
    return used_bytes, file_count


def _artifact_root_usage(root: Path) -> tuple[int, int, dict[str, tuple[int, int]]]:
    """Scan an artifact root once and attribute files to direct child directories.

    The per-child snapshot lets a long-running service reconcile a run that was
    already present at startup without adding its bytes to the root total twice.
    Symlinks retain the same non-following semantics as :func:`_directory_usage`.
    """

    if not root.exists():
        return 0, 0, {}
    if not root.is_dir():
        raise NotADirectoryError(root)
    used_bytes = 0
    file_count = 0
    children: dict[str, list[int]] = {}
    for path in root.rglob("*"):
        if path.is_symlink():
            continue
        try:
            relative = path.relative_to(root)
        except ValueError:  # defensive: rglob should never escape its root
            continue
        if not relative.parts:
            continue
        top_level = relative.parts[0]
        if path.is_dir():
            if len(relative.parts) == 1:
                children.setdefault(top_level, [0, 0])
            continue
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            # A concurrently removed temporary file did not contribute to the
            # stable usage at the end of this best-effort startup snapshot.
            continue
        used_bytes += size
        file_count += 1
        direct_child = root / top_level
        if len(relative.parts) > 1 and direct_child.is_dir() and not direct_child.is_symlink():
            usage = children.setdefault(top_level, [0, 0])
            usage[0] += size
            usage[1] += 1
    return (
        used_bytes,
        file_count,
        {name: (usage[0], usage[1]) for name, usage in children.items()},
    )


@dataclass(frozen=True)
class _TrackedDirectoryUsage:
    directory: str
    used_bytes: int
    file_count: int


class ArtifactCapacityLedger:
    """Thread-safe, non-destructive capacity accounting for experiment runs.

    The expensive root traversal happens exactly once during construction.
    Admissions thereafter are O(1): each run atomically reserves a conservative
    byte estimate, then terminal runs replace that estimate with the actual size
    of only their own directory.  Late mutable artifacts (notably browser
    metrics) can reconcile that same directory without rescanning other runs.
    """

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        capacity_bytes: int = DEFAULT_ARTIFACT_CAPACITY_BYTES,
    ) -> None:
        _validate_capacity_integer("capacity_bytes", capacity_bytes)
        self.root = Path(root).resolve()
        used_bytes, file_count, child_usage = _artifact_root_usage(self.root)
        self.capacity_bytes = capacity_bytes
        self._committed_bytes = used_bytes
        self._committed_file_count = file_count
        self._reservations: dict[str, int] = {}
        self._tracked: dict[str, _TrackedDirectoryUsage] = {
            name: _TrackedDirectoryUsage(
                directory=str((self.root / name).resolve()),
                used_bytes=usage[0],
                file_count=usage[1],
            )
            for name, usage in child_usage.items()
        }
        self._lock = threading.RLock()
        self._run_locks: dict[str, threading.RLock] = {}

    @property
    def committed_bytes(self) -> int:
        with self._lock:
            return self._committed_bytes

    @property
    def reserved_bytes(self) -> int:
        with self._lock:
            return sum(self._reservations.values())

    @property
    def reservations(self) -> dict[str, int]:
        with self._lock:
            return dict(self._reservations)

    def check(self, *, requested_bytes: int = 0) -> CapacityCheck:
        """Return an in-memory capacity snapshot without touching the filesystem."""

        _validate_capacity_integer("requested_bytes", requested_bytes)
        with self._lock:
            return CapacityCheck(
                root=str(self.root),
                capacity_bytes=self.capacity_bytes,
                used_bytes=self._committed_bytes + sum(self._reservations.values()),
                requested_bytes=requested_bytes,
                file_count=self._committed_file_count,
            )

    def reserve(self, run_id: str, requested_bytes: int) -> CapacityCheck:
        """Atomically reserve capacity for one new run or reject it."""

        run_id = _validate_run_id(run_id)
        _validate_capacity_integer("requested_bytes", requested_bytes)
        with self._lock:
            if run_id in self._reservations or run_id in self._tracked:
                raise ValueError(f"artifact capacity already tracks run id: {run_id}")
            check = CapacityCheck(
                root=str(self.root),
                capacity_bytes=self.capacity_bytes,
                used_bytes=self._committed_bytes + sum(self._reservations.values()),
                requested_bytes=requested_bytes,
                file_count=self._committed_file_count,
            ).ensure_available()
            self._reservations[run_id] = requested_bytes
            return check

    def release(self, run_id: str) -> int:
        """Release an unmaterialized run reservation; repeated calls are harmless."""

        run_id = _validate_run_id(run_id)
        run_lock = self._run_lock(run_id)
        with run_lock, self._lock:
            return self._reservations.pop(run_id, 0)

    def forget(self, run_id: str) -> int:
        """Drop a tracked run after its directory has been deleted."""

        run_id = _validate_run_id(run_id)
        with self._lock:
            previous = self._tracked.pop(run_id, None)
            self._reservations.pop(run_id, None)
            if previous is None:
                return 0
            self._committed_bytes = max(0, self._committed_bytes - previous.used_bytes)
            self._committed_file_count = max(0, self._committed_file_count - previous.file_count)
            return previous.used_bytes

    def settle(
        self, run_id: str, directory: str | os.PathLike[str]
    ) -> CapacityCheck:
        """Replace a reservation with the run directory's current actual usage.

        This method is idempotent.  It is safe to call for both ``completed``
        and ``failed`` terminal paths; a second call adjusts rather than adds.
        """

        run_id = _validate_run_id(run_id)
        resolved = self._validate_run_directory(run_id, directory)
        run_lock = self._run_lock(run_id)
        with run_lock:
            actual_bytes, actual_files = _directory_usage(resolved)
            with self._lock:
                self._reservations.pop(run_id, None)
                self._replace_tracked_usage(
                    run_id, resolved, used_bytes=actual_bytes, file_count=actual_files
                )
                return self._snapshot_locked()

    def reconcile(
        self, run_id: str, directory: str | os.PathLike[str]
    ) -> CapacityCheck:
        """Refresh one run after a late artifact mutation.

        An in-flight reservation remains conservative and is only enlarged when
        observed bytes exceed it.  A terminal or startup-existing run updates its
        committed actual usage.
        """

        run_id = _validate_run_id(run_id)
        resolved = self._validate_run_directory(run_id, directory)
        run_lock = self._run_lock(run_id)
        with run_lock:
            actual_bytes, actual_files = _directory_usage(resolved)
            with self._lock:
                if run_id in self._reservations:
                    self._reservations[run_id] = max(
                        self._reservations[run_id], actual_bytes
                    )
                else:
                    self._replace_tracked_usage(
                        run_id,
                        resolved,
                        used_bytes=actual_bytes,
                        file_count=actual_files,
                    )
                return self._snapshot_locked()

    def _run_lock(self, run_id: str) -> threading.RLock:
        with self._lock:
            return self._run_locks.setdefault(run_id, threading.RLock())

    def _validate_run_directory(
        self, run_id: str, directory: str | os.PathLike[str]
    ) -> Path:
        resolved = Path(directory).resolve()
        if resolved.parent != self.root or resolved.name != run_id:
            raise ValueError("run artifact directory must be a direct child matching run_id")
        return resolved

    def _replace_tracked_usage(
        self,
        run_id: str,
        directory: Path,
        *,
        used_bytes: int,
        file_count: int,
    ) -> None:
        previous = self._tracked.get(run_id)
        if previous is not None and previous.directory != str(directory):
            raise ValueError(f"run id {run_id} is already tracked at another directory")
        previous_bytes = previous.used_bytes if previous is not None else 0
        previous_files = previous.file_count if previous is not None else 0
        self._committed_bytes += used_bytes - previous_bytes
        self._committed_file_count += file_count - previous_files
        self._tracked[run_id] = _TrackedDirectoryUsage(
            directory=str(directory),
            used_bytes=used_bytes,
            file_count=file_count,
        )

    def _snapshot_locked(self) -> CapacityCheck:
        return CapacityCheck(
            root=str(self.root),
            capacity_bytes=self.capacity_bytes,
            used_bytes=self._committed_bytes + sum(self._reservations.values()),
            requested_bytes=0,
            file_count=self._committed_file_count,
        )


def _validate_capacity_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")


def _validate_run_id(run_id: str) -> str:
    value = str(run_id)
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ValueError("run_id must be a safe non-empty path component")
    return value


def check_artifact_capacity(
    root: str | os.PathLike[str],
    *,
    requested_bytes: int = 0,
    capacity_bytes: int = DEFAULT_ARTIFACT_CAPACITY_BYTES,
) -> CapacityCheck:
    """Take a read-only capacity snapshot; this function never deletes files."""

    for name, value in (("requested_bytes", requested_bytes), ("capacity_bytes", capacity_bytes)):
        _validate_capacity_integer(name, value)
    resolved = Path(root).resolve()
    used_bytes, file_count = _directory_usage(resolved)
    return CapacityCheck(
        root=str(resolved),
        capacity_bytes=capacity_bytes,
        used_bytes=used_bytes,
        requested_bytes=requested_bytes,
        file_count=file_count,
    )


def ensure_artifact_capacity(
    root: str | os.PathLike[str],
    *,
    requested_bytes: int = 0,
    capacity_bytes: int = DEFAULT_ARTIFACT_CAPACITY_BYTES,
) -> CapacityCheck:
    """Reject a run when it would exceed the budget, without auto-cleanup."""

    return check_artifact_capacity(
        root, requested_bytes=requested_bytes, capacity_bytes=capacity_bytes
    ).ensure_available()
