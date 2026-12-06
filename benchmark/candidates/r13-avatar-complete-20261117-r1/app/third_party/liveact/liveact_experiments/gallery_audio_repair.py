"""Auditable, non-destructive-by-default repair of referenced gallery MP4 audio.

The repair scope comes exclusively from explicitly supplied gallery/report JSON
files.  The artifact root is never scanned for candidate run IDs.  This is
important because benchmark roots also contain warmups, failed runs, and user
uploads which must not be rewritten merely because they happen to contain a
``video.mp4`` file.

Dry-run is the default.  Applying a repair keeps the original MP4 under a
content-addressed backup name, validates the temporary replacement with
``validate_final_mp4_audio`` before switching it into place, and writes an
external journal manifest.  Nothing in this module deletes historical media.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .artifacts import DEFAULT_ARTIFACT_CAPACITY_BYTES, check_artifact_capacity
from .media import MediaValidationError, probe_media_streams, validate_final_mp4_audio


REPAIR_MANIFEST_KIND = "liveact_gallery_audio_repair"
REPAIR_MANIFEST_SCHEMA_VERSION = 1
REPAIR_TEMP_ALLOWANCE_BYTES = 8 * 1024**2


class GalleryAudioRepairError(RuntimeError):
    """Raised when a referenced artifact cannot be safely audited or repaired."""


@dataclass(frozen=True)
class ReferencedRun:
    """One safe run ID and every exact JSON location which references it."""

    run_id: str
    references: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "references": list(self.references)}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_run_id(value: Any, *, location: str) -> str:
    text = str(value or "").strip()
    candidate = Path(text)
    if (
        not text
        or candidate.is_absolute()
        or len(candidate.parts) != 1
        or candidate.name != text
        or text in {".", ".."}
    ):
        raise ValueError(f"{location} contains unsafe run_id {text!r}")
    return text


def _append_run_id(
    references: dict[str, list[str]], value: Any, *, location: str
) -> None:
    if value is None or str(value).strip() == "":
        return
    run_id = _safe_run_id(value, location=location)
    locations = references.setdefault(run_id, [])
    if location not in locations:
        locations.append(location)


def _append_run_ids(
    references: dict[str, list[str]], values: Any, *, location: str
) -> None:
    if values is None:
        return
    if not isinstance(values, list):
        raise ValueError(f"{location} must be an array of run IDs")
    for index, value in enumerate(values):
        _append_run_id(references, value, location=f"{location}[{index}]")


def _parse_gallery_entries(
    payload: Mapping[str, Any], *, source_label: str
) -> dict[str, list[str]]:
    raw_entries = payload.get("entries")
    if not isinstance(raw_entries, list):
        raise ValueError(f"{source_label}: gallery payload must contain entries[]")
    references: dict[str, list[str]] = {}
    for index, raw_entry in enumerate(raw_entries):
        if not isinstance(raw_entry, Mapping):
            raise ValueError(f"{source_label}: entries[{index}] must be an object")
        _append_run_id(
            references,
            raw_entry.get("run_id"),
            location=f"{source_label}:entries[{index}].run_id",
        )
    return references


def _parse_resolution_reports(
    payload: Mapping[str, Any], *, source_label: str
) -> dict[str, list[str]]:
    """Parse benchmark, canonical-quality-input, and quality-result schemas.

    Only documented identity fields are visited.  A nested diagnostic object
    containing an unrelated ``run_id`` is intentionally ignored.
    """

    resolutions = payload.get("resolutions")
    if not isinstance(resolutions, Mapping):
        raise ValueError(f"{source_label}: report must contain resolutions{{}}")
    references: dict[str, list[str]] = {}
    for resolution_key, raw_group in resolutions.items():
        group_location = f"{source_label}:resolutions[{resolution_key!r}]"
        if not isinstance(raw_group, Mapping):
            raise ValueError(f"{group_location} must be an object")

        group_reference = raw_group.get("reference")
        if group_reference is not None:
            if not isinstance(group_reference, Mapping):
                raise ValueError(f"{group_location}.reference must be an object")
            _append_run_id(
                references,
                group_reference.get("run_id"),
                location=f"{group_location}.reference.run_id",
            )

        variants = raw_group.get("variants")
        if variants is not None:
            if not isinstance(variants, Mapping):
                raise ValueError(f"{group_location}.variants must be an object")
            for code, raw_cell in variants.items():
                cell_location = f"{group_location}.variants[{code!r}]"
                if not isinstance(raw_cell, Mapping):
                    raise ValueError(f"{cell_location} must be an object")
                _append_run_id(
                    references,
                    raw_cell.get("run_id"),
                    location=f"{cell_location}.run_id",
                )
                _append_run_id(
                    references,
                    raw_cell.get("representative_run_id"),
                    location=f"{cell_location}.representative_run_id",
                )
                _append_run_ids(
                    references,
                    raw_cell.get("warmup_run_ids"),
                    location=f"{cell_location}.warmup_run_ids",
                )
                _append_run_ids(
                    references,
                    raw_cell.get("run_ids"),
                    location=f"{cell_location}.run_ids",
                )
                browser_batch = raw_cell.get("browser_benchmark")
                if browser_batch is not None:
                    if not isinstance(browser_batch, Mapping):
                        raise ValueError(
                            f"{cell_location}.browser_benchmark must be an object"
                        )
                    _append_run_ids(
                        references,
                        browser_batch.get("warmup_run_ids"),
                        location=(
                            f"{cell_location}.browser_benchmark.warmup_run_ids"
                        ),
                    )
                    _append_run_ids(
                        references,
                        browser_batch.get("measured_run_ids"),
                        location=(
                            f"{cell_location}.browser_benchmark.measured_run_ids"
                        ),
                    )
                cell_reference = raw_cell.get("reference")
                if cell_reference is not None:
                    if not isinstance(cell_reference, Mapping):
                        raise ValueError(f"{cell_location}.reference must be an object")
                    _append_run_id(
                        references,
                        cell_reference.get("run_id"),
                        location=f"{cell_location}.reference.run_id",
                    )

        steady = raw_group.get("steady")
        if steady is not None and isinstance(steady, Mapping):
            # A not-available steady object has status/reason instead of variant
            # cells and therefore contributes no run IDs.
            for code, raw_cell in steady.items():
                if code in {"status", "reason"}:
                    continue
                cell_location = f"{group_location}.steady[{code!r}]"
                if not isinstance(raw_cell, Mapping):
                    raise ValueError(f"{cell_location} must be an object")
                _append_run_id(
                    references,
                    raw_cell.get("run_id"),
                    location=f"{cell_location}.run_id",
                )
                _append_run_ids(
                    references,
                    raw_cell.get("run_ids"),
                    location=f"{cell_location}.run_ids",
                )
    return references


def referenced_runs_from_payload(
    payload: Any, *, source_label: str
) -> tuple[ReferencedRun, ...]:
    """Extract only run IDs referenced by a supported fixed-gallery schema."""

    if not isinstance(payload, Mapping):
        raise ValueError(f"{source_label}: expected a JSON object")
    kind = str(payload.get("kind") or "")
    if kind == "liveact_gallery_matrix" or isinstance(payload.get("entries"), list):
        parsed = _parse_gallery_entries(payload, source_label=source_label)
    elif isinstance(payload.get("resolutions"), Mapping):
        parsed = _parse_resolution_reports(payload, source_label=source_label)
    else:
        raise ValueError(
            f"{source_label}: unsupported gallery/report schema; refusing recursive run_id scan"
        )
    return tuple(
        ReferencedRun(run_id, tuple(locations))
        for run_id, locations in sorted(parsed.items())
    )


def load_referenced_runs(paths: Sequence[str | Path]) -> tuple[ReferencedRun, ...]:
    if not paths:
        raise ValueError("at least one explicit gallery/report JSON is required")
    merged: dict[str, list[str]] = {}
    for raw_path in paths:
        path = Path(raw_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read JSON source {path}: {exc}") from exc
        for referenced in referenced_runs_from_payload(
            payload, source_label=str(path)
        ):
            locations = merged.setdefault(referenced.run_id, [])
            for location in referenced.references:
                if location not in locations:
                    locations.append(location)
    if not merged:
        raise ValueError("supplied gallery/report files reference no run IDs")
    return tuple(
        ReferencedRun(run_id, tuple(locations))
        for run_id, locations in sorted(merged.items())
    )


def _safe_run_directory(artifact_root: Path, run_id: str) -> Path:
    run_id = _safe_run_id(run_id, location="artifact lookup")
    root = artifact_root.resolve()
    directory = (root / run_id).resolve()
    if directory.parent != root or directory.name != run_id:
        raise ValueError(f"run id escapes artifact root: {run_id!r}")
    return directory


def _stream_duration(probe: Mapping[str, Any], stream_type: str) -> float:
    streams = probe.get("streams")
    if not isinstance(streams, list):
        raise GalleryAudioRepairError(f"ffprobe returned no streams for {stream_type}")
    for stream in streams:
        if not isinstance(stream, Mapping) or stream.get("codec_type") != stream_type:
            continue
        try:
            duration = float(stream["duration"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GalleryAudioRepairError(
                f"{stream_type} stream has no finite duration"
            ) from exc
        if not math.isfinite(duration) or duration <= 0:
            raise GalleryAudioRepairError(
                f"{stream_type} stream has no finite duration"
            )
        return duration
    raise GalleryAudioRepairError(f"media has no {stream_type} stream")


def _fingerprint(path: Path) -> dict[str, Any]:
    return {
        "path": path.name,
        "size_bytes": path.stat().st_size,
        "sha256": file_sha256(path),
    }


def audit_referenced_run(
    artifact_root: str | Path,
    referenced: ReferencedRun,
    *,
    probe_runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """ffprobe one referenced ``video.mp4`` and its preserved input audio."""

    root = Path(artifact_root).resolve()
    directory = _safe_run_directory(root, referenced.run_id)
    video_path = directory / "video.mp4"
    audio_path = directory / "input_audio.wav"
    record: dict[str, Any] = {
        **referenced.to_dict(),
        "run_directory": referenced.run_id,
        "video_path": f"{referenced.run_id}/video.mp4",
        "audio_path": f"{referenced.run_id}/input_audio.wav",
        "audited_at_utc": utc_now(),
    }
    missing = [
        path.name for path in (video_path, audio_path) if not path.is_file()
    ]
    if missing:
        record.update(
            status="blocked",
            needs_repair=False,
            error=f"missing required artifacts: {', '.join(missing)}",
        )
        return record
    try:
        video_probe = probe_media_streams(video_path, runner=probe_runner)
        audio_probe = probe_media_streams(audio_path, runner=probe_runner)
        video_duration = _stream_duration(video_probe, "video")
        audio_duration = _stream_duration(audio_probe, "audio")
        target_duration = min(video_duration, audio_duration)
        current_validation = None
        current_error = None
        try:
            current_validation = validate_final_mp4_audio(
                video_path, runner=probe_runner
            )
        except MediaValidationError as exc:
            current_error = str(exc)
        video_fingerprint = _fingerprint(video_path)
        audio_fingerprint = _fingerprint(audio_path)
        needs_repair = current_validation is None
        backup_name = (
            f"video.pre-gallery-audio-repair-{video_fingerprint['sha256'][:12]}.mp4"
        )
        backup_path = directory / backup_name
        if needs_repair and backup_path.exists():
            record.update(
                status="blocked",
                needs_repair=False,
                original_video=video_fingerprint,
                source_audio=audio_fingerprint,
                original_video_probe=video_probe,
                source_audio_probe=audio_probe,
                current_validation=current_validation,
                current_validation_error=current_error,
                error=f"refusing to overwrite existing backup {backup_name}",
            )
            return record
        record.update(
            status="repair_required" if needs_repair else "valid",
            needs_repair=needs_repair,
            original_video=video_fingerprint,
            source_audio=audio_fingerprint,
            original_video_probe=video_probe,
            source_audio_probe=audio_probe,
            current_validation=current_validation,
            current_validation_error=current_error,
            video_duration_seconds=video_duration,
            source_audio_duration_seconds=audio_duration,
            target_duration_seconds=target_duration,
            target_duration_policy="min(video_stream_duration, source_audio_stream_duration)",
            planned_backup_path=(
                f"{referenced.run_id}/{backup_name}" if needs_repair else None
            ),
            estimated_additional_bytes=(
                video_fingerprint["size_bytes"]
                + audio_fingerprint["size_bytes"]
                + REPAIR_TEMP_ALLOWANCE_BYTES
            ) if needs_repair else 0,
        )
    except Exception as exc:
        record.update(
            status="blocked",
            needs_repair=False,
            error=f"{type(exc).__name__}: {exc}",
        )
    return record


def build_ffmpeg_repair_command(
    video_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
    *,
    target_duration_seconds: float,
) -> tuple[str, ...]:
    try:
        duration = float(target_duration_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("target duration must be positive and finite") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("target duration must be positive and finite")
    return (
        "ffmpeg",
        "-y",
        "-loglevel",
        "warning",
        "-i",
        str(Path(video_path)),
        "-i",
        str(Path(audio_path)),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-af",
        "aresample=async=1:first_pts=0",
        "-t",
        f"{duration:.6f}",
        "-shortest",
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+faststart",
        str(Path(output_path)),
    )


def _fsync_file(path: Path) -> None:
    # Windows rejects fsync on a read-only descriptor.  ``rb+`` does not mutate
    # the file but gives both Windows and POSIX a flushable descriptor.
    with path.open("rb+") as handle:
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    """Persist directory-entry changes on POSIX; Windows has no equivalent fd."""

    if os.name == "nt":
        return
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(path, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _verified_original_available(
    video_path: Path,
    backup_path: Path,
    *,
    expected_sha256: str,
) -> bool:
    """Return whether either recovery name still contains the audited original."""

    for candidate in (video_path, backup_path):
        try:
            if candidate.is_file() and file_sha256(candidate) == expected_sha256:
                return True
        except OSError:
            # A second path may still preserve the original.  The caller turns a
            # false result into a fail-closed transaction error.
            continue
    return False


def _restore_original_backup(
    video_path: Path,
    backup_path: Path,
    *,
    expected_sha256: str,
) -> None:
    """Atomically restore a verified original hardlink over the candidate."""

    if not backup_path.is_file() or file_sha256(backup_path) != expected_sha256:
        raise GalleryAudioRepairError("verified original backup is unavailable")
    try:
        os.replace(backup_path, video_path)
        _fsync_directory(video_path.parent)
    except BaseException as exc:
        # A same-filesystem replace is atomic: on interruption either the source
        # link remains or the destination names the original inode.  Make that
        # invariant explicit before propagating an otherwise unsafe failure.
        if not _verified_original_available(
            video_path, backup_path, expected_sha256=expected_sha256
        ):
            raise GalleryAudioRepairError(
                "atomic rollback failed and no verified original remains"
            ) from exc
        raise
    if not video_path.is_file() or file_sha256(video_path) != expected_sha256:
        raise GalleryAudioRepairError("restored primary does not match original SHA256")


def _repair_one(
    artifact_root: Path,
    record: Mapping[str, Any],
    *,
    ffmpeg_runner: Callable[..., Any],
    probe_runner: Callable[..., Any],
) -> dict[str, Any]:
    if record.get("status") != "repair_required":
        raise GalleryAudioRepairError("repair called for an ineligible audit record")
    run_id = str(record["run_id"])
    directory = _safe_run_directory(artifact_root, run_id)
    video_path = directory / "video.mp4"
    audio_path = directory / "input_audio.wav"
    expected_video_sha = str((record.get("original_video") or {}).get("sha256") or "")
    expected_audio_sha = str((record.get("source_audio") or {}).get("sha256") or "")
    if file_sha256(video_path) != expected_video_sha:
        raise GalleryAudioRepairError(f"{run_id}: video changed after dry-run audit")
    if file_sha256(audio_path) != expected_audio_sha:
        raise GalleryAudioRepairError(f"{run_id}: input audio changed after dry-run audit")

    backup_name = f"video.pre-gallery-audio-repair-{expected_video_sha[:12]}.mp4"
    backup_path = directory / backup_name
    if backup_path.exists():
        raise GalleryAudioRepairError(
            f"{run_id}: refusing to overwrite existing backup {backup_name}"
        )
    temporary_path = directory / f".video.gallery-audio-repair-{uuid.uuid4().hex}.tmp.mp4"
    command = build_ffmpeg_repair_command(
        video_path,
        audio_path,
        temporary_path,
        target_duration_seconds=float(record["target_duration_seconds"]),
    )
    try:
        ffmpeg_runner(command, check=True, capture_output=True, text=True)
        if not temporary_path.is_file() or temporary_path.stat().st_size <= 0:
            raise GalleryAudioRepairError(
                f"{run_id}: ffmpeg did not create a non-empty candidate"
            )
        _fsync_file(temporary_path)
        candidate_validation = validate_final_mp4_audio(
            temporary_path, runner=probe_runner
        )
        candidate_fingerprint = _fingerprint(temporary_path)
        # Recheck after the comparatively long ffmpeg/ffprobe phase to catch a
        # change which already happened.  This is not a writer lock: operators
        # must stop every process which can mutate experiment_runs before using
        # --apply because a hardlink is a second name for the original inode,
        # not a copy/snapshot.
        if file_sha256(video_path) != expected_video_sha:
            raise GalleryAudioRepairError(f"{run_id}: video changed before atomic switch")
        if file_sha256(audio_path) != expected_audio_sha:
            raise GalleryAudioRepairError(f"{run_id}: input audio changed before atomic switch")

        # Keep the historical primary continuously addressable.  A hardlink is
        # required so the only primary-path mutation is the single atomic
        # candidate replace below.  There is deliberately no two-rename or copy
        # fallback: unsupported filesystems fail closed before touching video.mp4.
        try:
            os.link(video_path, backup_path)
            _fsync_file(backup_path)
            _fsync_directory(directory)
            if file_sha256(backup_path) != expected_video_sha:
                raise GalleryAudioRepairError(f"{run_id}: original backup hash mismatch")
        except BaseException as backup_exc:
            # video.mp4 has not been mutated in this phase.  Never unlink a
            # partially-created backup in an error path: another writer could
            # otherwise win a hash/unlink TOCTOU and remove the last original
            # name.  A leftover backup intentionally blocks a later apply for
            # operator inspection.
            if not _verified_original_available(
                video_path, backup_path, expected_sha256=expected_video_sha
            ):
                raise GalleryAudioRepairError(
                    f"{run_id}: hardlink backup failed and no verified original remains"
                ) from backup_exc
            raise

        # There is exactly one candidate-to-primary switch.  On every failure,
        # including KeyboardInterrupt/SystemExit and an exception raised after
        # os.replace has already committed, restore through the verified hardlink.
        try:
            os.replace(temporary_path, video_path)
            _fsync_directory(directory)
            final_validation = validate_final_mp4_audio(video_path, runner=probe_runner)
            repaired_fingerprint = _fingerprint(video_path)
            if repaired_fingerprint["sha256"] != candidate_fingerprint["sha256"]:
                raise GalleryAudioRepairError(
                    f"{run_id}: candidate hash changed during atomic switch"
                )
            if file_sha256(backup_path) != expected_video_sha:
                raise GalleryAudioRepairError(f"{run_id}: original backup hash mismatch")
        except BaseException as switch_exc:
            # Any post-switch verification failure or user interrupt restores
            # the exact original with one atomic replace.  The candidate is
            # disposable; the historical input is not.
            try:
                if (
                    video_path.is_file()
                    and file_sha256(video_path) == expected_video_sha
                ):
                    # The candidate replace failed before committing.  Avoid a
                    # redundant same-inode replace (which differs across OSes).
                    # Keep the verified backup: failure paths never unlink it.
                    pass
                else:
                    _restore_original_backup(
                        video_path,
                        backup_path,
                        expected_sha256=expected_video_sha,
                    )
            except BaseException as rollback_exc:
                if not _verified_original_available(
                    video_path, backup_path, expected_sha256=expected_video_sha
                ):
                    raise GalleryAudioRepairError(
                        f"{run_id}: rollback left no verified original primary or backup"
                    ) from rollback_exc
                if hasattr(switch_exc, "add_note"):
                    switch_exc.add_note(
                        f"rollback attempt also failed, but a verified original remains: "
                        f"{type(rollback_exc).__name__}: {rollback_exc}"
                    )
            raise
        return {
            **dict(record),
            "status": "repaired",
            "repaired_at_utc": utc_now(),
            "ffmpeg_command": list(command),
            "backup": {
                "path": f"{run_id}/{backup_name}",
                "size_bytes": backup_path.stat().st_size,
                "sha256": expected_video_sha,
            },
            "repaired_video": repaired_fingerprint,
            "candidate_validation": candidate_validation,
            "final_validation": final_validation,
            "source_indexes_are_historical": True,
            "source_index_note": (
                "gallery/report JSON hashes are not rewritten; this repair manifest "
                "is the authoritative old-to-new hash overlay"
            ),
        }
    except (OSError, subprocess.CalledProcessError, MediaValidationError) as exc:
        raise GalleryAudioRepairError(f"{run_id}: repair failed: {exc}") from exc
    finally:
        # This path is generated by this invocation and is never a historical
        # artifact.  Leave original/candidate backups untouched.
        pending_exception = sys.exc_info()[1]
        try:
            temporary_path.unlink(missing_ok=True)
        except BaseException as cleanup_exc:
            if pending_exception is None:
                raise
            if hasattr(pending_exception, "add_note"):
                pending_exception.add_note(
                    f"temporary candidate cleanup also failed: "
                    f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                )


def _write_new_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
    ) + "\n"
    try:
        with path.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
    except FileExistsError as exc:
        raise GalleryAudioRepairError(f"refusing to overwrite manifest {path}") from exc


def _replace_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    rendered = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True
    ) + "\n"
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(rendered)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _manifest_path_outside_artifacts(
    artifact_root: Path, manifest_path: str | Path
) -> Path:
    target = Path(manifest_path).resolve()
    root = artifact_root.resolve()
    if target == root or root in target.parents:
        raise ValueError("repair manifest must be outside the artifact root")
    return target


def run_gallery_audio_repair(
    source_paths: Sequence[str | Path],
    *,
    artifact_root: str | Path,
    apply: bool = False,
    capacity_bytes: int = DEFAULT_ARTIFACT_CAPACITY_BYTES,
    manifest_path: str | Path | None = None,
    probe_runner: Callable[..., Any] = subprocess.run,
    ffmpeg_runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Audit exact references and optionally perform journaled atomic repairs."""

    root = Path(artifact_root).resolve()
    if not root.is_dir():
        raise NotADirectoryError(root)
    if isinstance(capacity_bytes, bool) or not isinstance(capacity_bytes, int) or capacity_bytes <= 0:
        raise ValueError("capacity_bytes must be a positive integer")
    sources = [Path(path).resolve() for path in source_paths]
    referenced = load_referenced_runs(sources)
    source_records = [
        {"path": str(path), "size_bytes": path.stat().st_size, "sha256": file_sha256(path)}
        for path in sources
    ]
    records = [
        audit_referenced_run(root, item, probe_runner=probe_runner)
        for item in referenced
    ]
    requested_bytes = sum(
        int(record.get("estimated_additional_bytes") or 0)
        for record in records
        if record.get("status") == "repair_required"
    )
    capacity = check_artifact_capacity(
        root, requested_bytes=requested_bytes, capacity_bytes=capacity_bytes
    )
    payload: dict[str, Any] = {
        "schema_version": REPAIR_MANIFEST_SCHEMA_VERSION,
        "kind": REPAIR_MANIFEST_KIND,
        "mode": "apply" if apply else "dry-run",
        "status": "audited",
        "created_at_utc": utc_now(),
        "artifact_root": str(root),
        "sources": source_records,
        "scope": {
            "selection": "exact run_id fields from explicitly supplied supported schemas",
            "artifact_root_scanned_for_run_ids": False,
            "referenced_run_count": len(referenced),
            "referenced_run_ids": [item.run_id for item in referenced],
        },
        "capacity": capacity.to_dict(),
        "records": records,
        "summary": {
            "valid": sum(record.get("status") == "valid" for record in records),
            "repair_required": sum(
                record.get("status") == "repair_required" for record in records
            ),
            "blocked": sum(record.get("status") == "blocked" for record in records),
            "repaired": 0,
        },
    }

    journal_path = None
    if manifest_path is not None:
        journal_path = _manifest_path_outside_artifacts(root, manifest_path)
        _write_new_json(journal_path, payload)

    if not apply:
        payload["status"] = "dry_run_complete"
        payload["completed_at_utc"] = utc_now()
        if journal_path is not None:
            _replace_json(journal_path, payload)
        return payload

    if journal_path is None:
        raise ValueError("--apply requires a new --manifest path outside artifact root")
    blocked = [record for record in records if record.get("status") == "blocked"]
    if blocked:
        payload["status"] = "blocked"
        payload["error"] = "one or more referenced runs failed preflight"
        _replace_json(journal_path, payload)
        raise GalleryAudioRepairError(payload["error"])
    try:
        capacity.ensure_available()
    except Exception as exc:
        payload["status"] = "blocked"
        payload["error"] = str(exc)
        _replace_json(journal_path, payload)
        raise

    payload["status"] = "applying"
    _replace_json(journal_path, payload)
    for index, record in enumerate(list(payload["records"])):
        if record.get("status") != "repair_required":
            continue
        try:
            repaired = _repair_one(
                root,
                record,
                ffmpeg_runner=ffmpeg_runner,
                probe_runner=probe_runner,
            )
        except BaseException as exc:
            failed = {**record, "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
            payload["records"][index] = failed
            payload["status"] = "failed"
            payload["error"] = failed["error"]
            payload["failed_at_utc"] = utc_now()
            try:
                _replace_json(journal_path, payload)
            except BaseException as journal_exc:
                # Never replace a user interrupt or transaction exception with a
                # secondary journal error.  The media transaction has already
                # restored, or retained a verified hardlink to, the original.
                if hasattr(exc, "add_note"):
                    exc.add_note(
                        f"failure journal update also failed: "
                        f"{type(journal_exc).__name__}: {journal_exc}"
                    )
            raise
        payload["records"][index] = repaired
        payload["summary"]["repair_required"] -= 1
        payload["summary"]["repaired"] += 1
        _replace_json(journal_path, payload)

    payload["status"] = "complete"
    payload["completed_at_utc"] = utc_now()
    payload["final_capacity"] = check_artifact_capacity(
        root, requested_bytes=0, capacity_bytes=capacity_bytes
    ).to_dict()
    _replace_json(journal_path, payload)
    return payload


__all__ = [
    "GalleryAudioRepairError",
    "ReferencedRun",
    "REPAIR_MANIFEST_KIND",
    "audit_referenced_run",
    "build_ffmpeg_repair_command",
    "file_sha256",
    "load_referenced_runs",
    "referenced_runs_from_payload",
    "run_gallery_audio_repair",
]
