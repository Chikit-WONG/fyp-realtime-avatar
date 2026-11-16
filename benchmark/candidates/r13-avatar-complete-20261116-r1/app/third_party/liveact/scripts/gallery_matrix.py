#!/usr/bin/env python3
"""Generate a resumable fixed-resolution LiveAct gallery through the HTTP API."""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from liveact_experiments.artifacts import (  # noqa: E402
    DEFAULT_ARTIFACT_CAPACITY_BYTES,
    check_artifact_capacity,
)
from liveact_experiments.variants import VARIANTS  # noqa: E402


DEFAULT_RUN_RESERVATION_BYTES = 256 * 1024**2
DEFAULT_AVATAR_RESERVATION_BYTES = 64 * 1024**2


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def resolution_key(resolution: Sequence[int]) -> str:
    if len(resolution) != 2 or any(int(value) <= 0 for value in resolution):
        raise ValueError("resolution must be positive WIDTHxHEIGHT")
    return f"{int(resolution[0])}x{int(resolution[1])}"


def parse_resolution(value: Any) -> tuple[int, int]:
    if isinstance(value, str):
        pieces = value.lower().replace("*", "x").split("x")
    elif isinstance(value, (list, tuple)):
        pieces = list(value)
    else:
        raise ValueError("resolution must be WIDTHxHEIGHT or [width, height]")
    if len(pieces) != 2:
        raise ValueError("resolution must contain exactly two dimensions")
    resolution = tuple(int(piece) for piece in pieces)
    if resolution not in {(256, 416), (416, 720)}:
        raise ValueError("resolution must be 256x416 or 416x720")
    return resolution


@dataclass(frozen=True)
class GallerySample:
    sample_id: str
    sample_label: str
    avatar_path: Path
    audio_path: Path
    prompt: str
    seed: int
    avatar_sha256: str
    audio_sha256: str


@dataclass(frozen=True)
class GalleryConfig:
    resolution: tuple[int, int]
    variants: tuple[str, ...]
    samples: tuple[GallerySample, ...]
    source_path: Path


def load_gallery_config(path: str | Path) -> GalleryConfig:
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError("gallery config must contain a JSON object")
    if int(payload.get("schema_version", 1)) != 1:
        raise ValueError("unsupported gallery config schema_version")
    resolution = parse_resolution(payload.get("resolution"))
    raw_variants = payload.get("variants")
    if not isinstance(raw_variants, list) or not raw_variants:
        raise ValueError("variants must be a non-empty array")
    variants = tuple(str(code).upper() for code in raw_variants)
    if len(set(variants)) != len(variants):
        raise ValueError("variants must not contain duplicates")
    unknown = [code for code in variants if code not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")

    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise ValueError("samples must be a non-empty array")
    samples: list[GallerySample] = []
    seen_ids: set[str] = set()
    for index, raw in enumerate(raw_samples):
        if not isinstance(raw, Mapping):
            raise ValueError(f"sample {index} must be an object")
        sample_id = str(raw.get("sample_id") or "").strip()
        if (
            not sample_id
            or sample_id in {".", ".."}
            or "/" in sample_id
            or "\\" in sample_id
        ):
            raise ValueError(f"sample {index} has an unsafe sample_id")
        if sample_id in seen_ids:
            raise ValueError(f"duplicate sample_id: {sample_id}")
        seen_ids.add(sample_id)
        avatar_path = (source.parent / str(raw.get("avatar") or "")).resolve()
        audio_path = (source.parent / str(raw.get("audio") or "")).resolve()
        if not avatar_path.is_file():
            raise FileNotFoundError(avatar_path)
        if not audio_path.is_file():
            raise FileNotFoundError(audio_path)
        prompt = str(raw.get("prompt") or "").strip()
        if not prompt:
            raise ValueError(f"sample {sample_id} has an empty prompt")
        seed_value = raw.get("seed")
        if isinstance(seed_value, bool):
            raise ValueError(f"sample {sample_id} seed must be an integer")
        seed = int(seed_value)
        samples.append(
            GallerySample(
                sample_id=sample_id,
                sample_label=str(raw.get("sample_label") or sample_id).strip() or sample_id,
                avatar_path=avatar_path,
                audio_path=audio_path,
                prompt=prompt,
                seed=seed,
                avatar_sha256=file_sha256(avatar_path),
                audio_sha256=file_sha256(audio_path),
            )
        )
    return GalleryConfig(resolution, variants, tuple(samples), source)


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _multipart_body(
    fields: Mapping[str, Any], file_field: str, file_path: Path
) -> tuple[bytes, str]:
    boundary = f"----LiveActGallery{uuid.uuid4().hex}"
    body = bytearray()

    def line(value: bytes = b"") -> None:
        body.extend(value)
        body.extend(b"\r\n")

    for name, value in fields.items():
        if value is None:
            continue
        rendered = (
            json.dumps(value, ensure_ascii=False, separators=(",", ":"))
            if isinstance(value, (dict, list, tuple))
            else str(value)
        )
        line(f"--{boundary}".encode("ascii"))
        line(f'Content-Disposition: form-data; name="{name}"'.encode("utf-8"))
        line()
        line(rendered.encode("utf-8"))
    media_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    line(f"--{boundary}".encode("ascii"))
    line(
        (
            f'Content-Disposition: form-data; name="{file_field}"; '
            f'filename="{file_path.name}"'
        ).encode("utf-8")
    )
    line(f"Content-Type: {media_type}".encode("ascii"))
    line()
    body.extend(file_path.read_bytes())
    line()
    line(f"--{boundary}--".encode("ascii"))
    return bytes(body), boundary


class GalleryHttpError(RuntimeError):
    def __init__(self, code: int, url: str, body: str):
        super().__init__(f"HTTP {code} for {url}: {body}")
        self.code = int(code)


class GalleryHttpClient:
    def __init__(self, base_url: str, *, timeout_seconds: float = 3600.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    def _url(self, path: str) -> str:
        return path if path.startswith(("http://", "https://")) else f"{self.base_url}{path}"

    def _open(self, request: urllib.request.Request):
        try:
            return urllib.request.urlopen(request, timeout=self.timeout_seconds)
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise GalleryHttpError(exc.code, request.full_url, body) from exc

    def _request_json(
        self, method: str, path: str, payload: Optional[Mapping[str, Any]] = None
    ) -> dict[str, Any]:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            self._url(path), data=body, headers=headers, method=method
        )
        with self._open(request) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{path} did not return a JSON object")
        return parsed

    def _request_multipart(
        self,
        path: str,
        fields: Mapping[str, Any],
        file_field: str,
        file_path: Path,
    ) -> dict[str, Any]:
        body, boundary = _multipart_body(fields, file_field, file_path)
        request = urllib.request.Request(
            self._url(path),
            data=body,
            headers={
                "Accept": "application/json",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        with self._open(request) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError(f"{path} did not return a JSON object")
        return parsed

    def health(self) -> dict[str, Any]:
        return self._request_json("GET", "/api/health")

    def upload_avatar(self, avatar_path: Path) -> dict[str, Any]:
        response = self._request_multipart("/api/avatars", {}, "image", avatar_path)
        avatar = response.get("avatar")
        status_url = response.get("status_url")
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            if isinstance(avatar, Mapping):
                status = str(avatar.get("status") or "").lower()
                if status == "ready":
                    return dict(avatar)
                if status in {"failed", "error"}:
                    raise RuntimeError(str(avatar.get("error") or "avatar preparation failed"))
            if time.monotonic() >= deadline:
                raise TimeoutError("avatar mask did not become ready")
            if not status_url:
                avatar_id = avatar.get("avatar_id") if isinstance(avatar, Mapping) else None
                if not avatar_id:
                    raise RuntimeError("avatar upload response omitted avatar id/status URL")
                status_url = f"/api/avatars/{avatar_id}"
            time.sleep(0.25)
            response = self._request_json("GET", str(status_url))
            avatar = response.get("avatar", response)

    def prepare_variant(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        response = self._request_json("POST", "/api/preparations", payload)
        preparation_id = response.get("preparation_id") or response.get("id")
        status_url = response.get("status_url")
        if not preparation_id:
            raise RuntimeError("preparation response omitted preparation_id")
        status_url = status_url or f"/api/preparations/{preparation_id}"
        deadline = time.monotonic() + self.timeout_seconds
        while True:
            try:
                status_payload = self._request_json("GET", str(status_url))
            except GalleryHttpError as exc:
                # The enqueue acknowledgement can win a small race with the
                # worker creating its in-memory preparation status record.
                if exc.code == 404 and time.monotonic() < deadline:
                    time.sleep(0.25)
                    continue
                raise
            record = status_payload.get("preparation", status_payload)
            if not isinstance(record, Mapping):
                raise RuntimeError("preparation status is not an object")
            status = str(record.get("status") or "").lower()
            if status in {"ready", "completed", "complete", "done"}:
                return {**dict(record), "preparation_id": str(preparation_id)}
            if status in {"failed", "error"}:
                raise RuntimeError(str(record.get("error") or "preparation failed"))
            if time.monotonic() >= deadline:
                raise TimeoutError(f"preparation {preparation_id} did not become ready")
            time.sleep(0.25)

    def _wait_for_completed(self, run_id: str) -> dict[str, Any]:
        request = urllib.request.Request(
            self._url(f"/api/runs/{run_id}/events"),
            headers={"Accept": "text/event-stream"},
        )
        event_name = "message"
        data_lines: list[str] = []
        with self._open(request) as response:
            while True:
                raw = response.readline()
                if not raw:
                    break
                line = raw.decode("utf-8").rstrip("\r\n")
                if not line:
                    if data_lines:
                        payload = json.loads("\n".join(data_lines))
                        name = str(payload.get("event") or event_name)
                        if name == "failed":
                            raise RuntimeError(str(payload.get("error") or "run failed"))
                        if name == "completed":
                            return payload
                    event_name = "message"
                    data_lines = []
                elif line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
        raise RuntimeError(f"run {run_id} event stream ended before completion")

    def _verify_mp4(self, path: str) -> dict[str, Any]:
        request = urllib.request.Request(self._url(path), headers={"Accept": "video/mp4"})
        digest = hashlib.sha256()
        total = 0
        prefix = bytearray()
        with self._open(request) as response:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                if len(prefix) < 32:
                    prefix.extend(block[: 32 - len(prefix)])
                digest.update(block)
                total += len(block)
        if total < 12 or bytes(prefix[4:8]) != b"ftyp":
            raise ValueError(f"{path} is not a valid ISO BMFF/MP4 artifact")
        return {"url": path, "size_bytes": total, "sha256": digest.hexdigest()}

    def _verify_run_artifacts(
        self, run_id: str, *, variant: str, resolution: tuple[int, int]
    ) -> dict[str, Any]:
        metrics_url = f"/api/runs/{run_id}/metrics.json"
        video_url = f"/api/runs/{run_id}/video.mp4"
        metrics = self._request_json("GET", metrics_url)
        if str(metrics.get("run_id") or "") != run_id:
            raise ValueError("metrics run_id mismatch")
        if str(metrics.get("variant_code") or "").upper() != variant:
            raise ValueError("metrics variant mismatch")
        if tuple(int(value) for value in metrics.get("resolution", ())) != resolution:
            raise ValueError("metrics resolution mismatch")
        if not isinstance(metrics.get("timings"), Mapping) or not metrics["timings"]:
            raise ValueError("metrics contains no timing records")
        video = self._verify_mp4(video_url)
        return {
            "run_id": run_id,
            "metrics": metrics,
            "artifacts": {
                "video_url": video_url,
                "first_frame_url": f"/api/runs/{run_id}/first-frame.jpg",
                "metrics_url": metrics_url,
                "video_size_bytes": video["size_bytes"],
                "video_sha256": video["sha256"],
            },
        }

    def run_once_verified(
        self, payload: Mapping[str, Any], *, variant: str, resolution: tuple[int, int]
    ) -> dict[str, Any]:
        fields = {key: value for key, value in payload.items() if key != "audio_path"}
        response = self._request_multipart(
            "/api/runs", fields, "audio", Path(str(payload["audio_path"]))
        )
        run_id = str(response.get("run_id") or response.get("id") or "")
        if not run_id:
            raise RuntimeError("run response omitted run_id")
        self._wait_for_completed(run_id)
        return self._verify_run_artifacts(run_id, variant=variant, resolution=resolution)

    def verify_entry(self, entry: Mapping[str, Any]) -> dict[str, Any]:
        run_id = str(entry.get("run_id") or "")
        variant = str(entry.get("variant") or "").upper()
        resolution = parse_resolution(entry.get("resolution"))
        if not run_id or variant not in VARIANTS:
            raise ValueError("gallery entry has invalid run identity")
        return self._verify_run_artifacts(run_id, variant=variant, resolution=resolution)


def _entry_key(entry: Mapping[str, Any]) -> tuple[str, str, str]:
    return (
        str(entry.get("sample_id") or ""),
        str(entry.get("resolution") or ""),
        str(entry.get("variant") or "").upper(),
    )


def _load_output(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "kind": "liveact_gallery_matrix", "entries": []}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(payload, dict)
        or payload.get("kind") != "liveact_gallery_matrix"
        or not isinstance(payload.get("entries"), list)
    ):
        raise ValueError("existing output is not a gallery matrix state file")
    keys = [_entry_key(item) for item in payload["entries"] if isinstance(item, Mapping)]
    if len(keys) != len(set(keys)):
        raise ValueError("existing gallery output contains duplicate entries")
    return payload


def _configuration_fingerprint(
    sample: GallerySample,
    variant: str,
    config: GalleryConfig,
    health: Mapping[str, Any],
    avatar: Mapping[str, Any],
) -> tuple[str, dict[str, Any]]:
    mask = {
        "avatar_id": str(avatar.get("avatar_id") or ""),
        "revision": int(avatar.get("revision")),
        "image_sha256": str(avatar.get("image_sha256") or ""),
        "model_revision": str(avatar.get("model_revision") or ""),
    }
    if not mask["avatar_id"] or not mask["image_sha256"] or not mask["model_revision"]:
        raise ValueError("ready avatar omitted its mask fingerprint")
    payload = {
        "schema_version": 1,
        "sample_id": sample.sample_id,
        "avatar_sha256": sample.avatar_sha256,
        "audio_sha256": sample.audio_sha256,
        "prompt": sample.prompt,
        "seed": sample.seed,
        "variant": VARIANTS[variant].to_dict(),
        "resolution": list(config.resolution),
        "engine_world_size": int(health["engine_world_size"]),
        "mask": mask,
    }
    return stable_sha256(payload), payload


def run_gallery_matrix(
    client: Any,
    config: GalleryConfig,
    *,
    output_path: str | Path,
    artifact_root: str | Path,
    capacity_bytes: int = DEFAULT_ARTIFACT_CAPACITY_BYTES,
    reservation_bytes: int = DEFAULT_RUN_RESERVATION_BYTES,
    force: bool = False,
) -> dict[str, Any]:
    output = Path(output_path).resolve()
    artifacts = Path(artifact_root).resolve()
    if not artifacts.is_dir():
        raise NotADirectoryError(artifacts)
    health = client.health()
    worker_resolution = tuple(int(value) for value in health.get("engine_resolution", ()))
    if worker_resolution != config.resolution:
        raise ValueError(
            f"worker resolution {resolution_key(worker_resolution)} does not match "
            f"config {resolution_key(config.resolution)}"
        )
    world_size = int(health.get("engine_world_size", 0))
    incompatible = [code for code in config.variants if VARIANTS[code].world_size != world_size]
    if incompatible:
        raise ValueError(f"worker world size {world_size} cannot run variants {incompatible}")

    initial_capacity = check_artifact_capacity(
        artifacts, requested_bytes=0, capacity_bytes=capacity_bytes
    ).ensure_available()
    state = _load_output(output)
    previous_resolution = state.get("resolution")
    key_text = resolution_key(config.resolution)
    if previous_resolution not in {None, key_text}:
        raise ValueError("existing output belongs to another fixed-resolution worker")
    target_keys = {
        (sample.sample_id, key_text, variant)
        for sample in config.samples
        for variant in config.variants
    }
    entries = {
        _entry_key(entry): dict(entry)
        for entry in state.get("entries", ())
        if isinstance(entry, Mapping) and _entry_key(entry) in target_keys
    }
    state.update(
        {
            "schema_version": 1,
            "kind": "liveact_gallery_matrix",
            "resolution": key_text,
            "worker": {
                "engine_resolution": list(config.resolution),
                "engine_world_size": world_size,
            },
            "config_path": str(config.source_path),
            "artifact_capacity": initial_capacity.to_dict(),
            "entries": list(entries.values()),
            "updated_at_utc": utc_now(),
        }
    )
    _atomic_json(output, state)
    skipped = 0
    executed = 0

    def persist() -> None:
        state["entries"] = sorted(
            entries.values(), key=lambda item: _entry_key(item)
        )
        completed = sum(item.get("status") == "completed" for item in entries.values())
        failed = sum(item.get("status") == "failed" for item in entries.values())
        state["progress"] = {
            "total": len(target_keys),
            "completed": completed,
            "failed": failed,
            "skipped_this_invocation": skipped,
            "executed_this_invocation": executed,
        }
        state["updated_at_utc"] = utc_now()
        _atomic_json(output, state)

    for sample in config.samples:
        avatar_capacity = check_artifact_capacity(
            artifacts,
            requested_bytes=max(
                DEFAULT_AVATAR_RESERVATION_BYTES,
                sample.avatar_path.stat().st_size * 8,
            ),
            capacity_bytes=capacity_bytes,
        )
        state["artifact_capacity"] = avatar_capacity.to_dict()
        persist()
        avatar_capacity.ensure_available()
        avatar = client.upload_avatar(sample.avatar_path)
        for variant in config.variants:
            key = (sample.sample_id, key_text, variant)
            config_hash, fingerprint = _configuration_fingerprint(
                sample, variant, config, health, avatar
            )
            existing = entries.get(key)
            if (
                not force
                and existing is not None
                and existing.get("status") == "completed"
                and existing.get("configuration_sha256") == config_hash
            ):
                try:
                    verified = client.verify_entry(existing)
                except Exception:
                    verified = None
                if verified is not None:
                    existing.update(
                        {
                            "metrics": verified["metrics"],
                            "artifacts": verified["artifacts"],
                            "verified_at_utc": utc_now(),
                        }
                    )
                    skipped += 1
                    persist()
                    continue

            capacity = check_artifact_capacity(
                artifacts,
                requested_bytes=reservation_bytes,
                capacity_bytes=capacity_bytes,
            )
            state["artifact_capacity"] = capacity.to_dict()
            persist()
            capacity.ensure_available()
            preparation_payload = {
                "avatar_id": fingerprint["mask"]["avatar_id"],
                "mask_revision": fingerprint["mask"]["revision"],
                "variant": variant,
                "resolution": key_text,
                "prompt": sample.prompt,
                "seed": sample.seed,
            }
            try:
                preparation = client.prepare_variant(preparation_payload)
                run = client.run_once_verified(
                    {
                        **preparation_payload,
                        "audio_path": str(sample.audio_path),
                    },
                    variant=variant,
                    resolution=config.resolution,
                )
                entry = {
                    "status": "completed",
                    "sample_id": sample.sample_id,
                    "sample_label": sample.sample_label,
                    "resolution": key_text,
                    "variant": variant,
                    "run_id": run["run_id"],
                    "configuration_sha256": config_hash,
                    "configuration": fingerprint,
                    "audio_sha256": sample.audio_sha256,
                    "avatar_sha256": sample.avatar_sha256,
                    "mask": fingerprint["mask"],
                    "prompt": sample.prompt,
                    "seed": sample.seed,
                    "preparation": preparation,
                    "metrics": run["metrics"],
                    "artifacts": run["artifacts"],
                    "video_url": run["artifacts"]["video_url"],
                    "first_frame_url": run["artifacts"]["first_frame_url"],
                    "metrics_url": run["artifacts"]["metrics_url"],
                    "mask_url": (
                        f"/api/avatars/{fingerprint['mask']['avatar_id']}/mask.png"
                        f"?r={fingerprint['mask']['revision']}"
                    ),
                    "quality_status": "pending",
                    "latency_status": "N/A",
                    "completed_at_utc": utc_now(),
                }
                entries[key] = entry
                executed += 1
                persist()
            except Exception as exc:
                entries[key] = {
                    "status": "failed",
                    "sample_id": sample.sample_id,
                    "sample_label": sample.sample_label,
                    "resolution": key_text,
                    "variant": variant,
                    "configuration_sha256": config_hash,
                    "configuration": fingerprint,
                    "error": f"{type(exc).__name__}: {exc}",
                    "failed_at_utc": utc_now(),
                }
                persist()
                raise
    persist()
    return state


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:5001")
    parser.add_argument("--artifact-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--capacity-bytes", type=int, default=DEFAULT_ARTIFACT_CAPACITY_BYTES)
    parser.add_argument("--reservation-bytes", type=int, default=DEFAULT_RUN_RESERVATION_BYTES)
    parser.add_argument("--force", action="store_true", help="rerun matching completed entries")
    args = parser.parse_args(argv)
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.capacity_bytes <= 0 or args.reservation_bytes < 0:
        parser.error("capacity must be positive and reservation non-negative")
    config = load_gallery_config(args.config)
    client = GalleryHttpClient(args.base_url, timeout_seconds=args.timeout)
    run_gallery_matrix(
        client,
        config,
        output_path=args.output,
        artifact_root=args.artifact_root,
        capacity_bytes=args.capacity_bytes,
        reservation_bytes=args.reservation_bytes,
        force=args.force,
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
