#!/usr/bin/env python3
"""Validate a running, explicitly selected LiveAct GPU service; never start it."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from pathlib import Path

SCHEDULES = ((1, 5, 2), (1, 2), (1, 2, 4))
TERMINAL = {"completed", "failed", "cancelled"}
FRAME_HEADER = struct.Struct("!4sIIHHI")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audio_duration(path):
    try:
        with wave.open(str(path), "rb") as stream:
            return stream.getnframes() / stream.getframerate()
    except (wave.Error, EOFError):
        output = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            check=True, capture_output=True, text=True,
        )
        return float(output.stdout.strip())


class HttpClient:
    def __init__(self, base_url, request_timeout=60.0):
        parsed = urllib.parse.urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("--base-url must be an explicit http(s) service URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("--base-url cannot contain credentials, query or fragment")
        self.base_url = base_url.rstrip("/")
        self.request_timeout = request_timeout

    def url(self, path):
        if path.startswith(("http://", "https://")):
            if urllib.parse.urlsplit(path).netloc != urllib.parse.urlsplit(self.base_url).netloc:
                raise ValueError("artifact URL points outside the selected service")
            return path
        return self.base_url + "/" + path.lstrip("/")

    def _open(self, method, path, body=None, headers=None):
        request = urllib.request.Request(self.url(path), data=body, method=method, headers=headers or {})
        try:
            return urllib.request.urlopen(request, timeout=self.request_timeout)
        except urllib.error.HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            raise RuntimeError(f"{method} {path}: HTTP {exc.code}: {detail}") from exc

    def json(self, method, path, payload=None):
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        with self._open(method, path, body, {"Content-Type": "application/json"}) as response:
            return json.load(response)

    def upload(self, path, field, source):
        boundary = "LiveActValidation" + uuid.uuid4().hex
        # Fixed filename avoids quoting problems with arbitrary local names.
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; '
                'filename="validation-input.bin"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()
        body += Path(source).read_bytes() + f"\r\n--{boundary}--\r\n".encode()
        with self._open("POST", path, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}) as response:
            return json.load(response)

    def download(self, path, destination):
        destination = Path(destination)
        partial = destination.with_suffix(destination.suffix + ".partial")
        with self._open("GET", path) as response, partial.open("wb") as stream:
            for block in iter(lambda: response.read(1024 * 1024), b""):
                stream.write(block)
        partial.replace(destination)
        if destination.stat().st_size == 0:
            raise ValueError(f"downloaded artifact is empty: {path}")
        return destination


def wait_ready(client, path, timeout, poll_interval, *, wrapper=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        payload = client.json("GET", path)
        record = payload.get(wrapper, payload) if wrapper else payload
        if record.get("status") == "ready":
            return record
        if record.get("status") in {"failed", "cancelled"}:
            raise RuntimeError(f"preparation failed: {record.get('error', record)}")
        time.sleep(poll_interval)
    raise TimeoutError(f"preparation timeout: {path}")


def collect_run_events(client, run_id, directory, timeout, poll_interval):
    deadline = time.monotonic() + timeout
    events, cursor = [], 0
    while time.monotonic() < deadline:
        snapshot = client.json("GET", f"/api/runs/{run_id}/events.json?after={cursor}")
        for raw in snapshot["events"]:
            event = dict(raw)
            sequence = int(event["sequence"])
            if sequence != cursor + 1:
                raise ValueError(f"event history has a gap: {cursor} -> {sequence}")
            # The JPEG is downloaded separately; retain transport sizes in trace.
            event.pop("inline_jpeg_base64", None)
            events.append(event)
            cursor = sequence
        write_json(directory / "trace.json", events)
        write_json(directory / "status.json", snapshot["run"])
        if any(event.get("event") in TERMINAL for event in events):
            return events
        time.sleep(poll_interval)
    raise TimeoutError(f"run {run_id} timed out; inspect saved trace and cancel explicitly if needed")


def validate_trace(events, schedule, min_compressions=3):
    terminal = [event for event in events if event.get("event") in TERMINAL]
    if len(terminal) != 1 or terminal[0]["event"] != "completed":
        raise ValueError(f"run did not complete successfully: {terminal}")
    first = [event for event in events if event.get("event") == "first_frame"]
    chunks = [event for event in events if event.get("event") == "chunk"]
    if len(first) != 1 or not chunks or first[0]["sequence"] >= chunks[0]["sequence"]:
        raise ValueError("first frame must be emitted once before the first completed chunk")
    latent_cursor = frame_cursor = compressions = 0
    for index, event in enumerate(chunks):
        expected_latents = schedule[min(index, len(schedule) - 1)]
        expected_frames = 1 if index == 0 else 4 * expected_latents
        if event.get("index") != index or event.get("latent_count") != expected_latents:
            raise ValueError(f"chunk {index}: wrong index or latent count: {event}")
        span = event.get("generated_latents", {})
        if span.get("start") != latent_cursor or span.get("end") != latent_cursor + expected_latents:
            raise ValueError(f"chunk {index}: latent gap or overlap")
        if event.get("frames") != expected_frames:
            raise ValueError(f"chunk {index}: expected {expected_frames} output frames")
        allowed_steps = {1, 2} if index == 0 and tuple(schedule) == (1, 5, 2) else {2}
        if event.get("denoise_steps") not in allowed_steps:
            raise ValueError(f"chunk {index}: unexpected denoising steps")
        compressions += bool(event.get("compress_before"))
        latent_cursor += expected_latents
        frame_cursor += expected_frames
    if compressions < min_compressions:
        raise ValueError(f"only {compressions} compressions; need {min_compressions}; use longer audio")
    return {"chunk_count": len(chunks), "latent_count": latent_cursor,
            "generated_frames": frame_cursor, "compressions": compressions,
            "latent_counts": [event["latent_count"] for event in chunks],
            "first_frame_precedes_chunks": True}


def validate_frames(path, expected_frames, fps=20):
    count = 0
    with Path(path).open("rb") as stream:
        while True:
            header = stream.read(FRAME_HEADER.size)
            if len(header) != FRAME_HEADER.size:
                raise ValueError("frame stream ended without a complete end marker")
            magic, index, pts_ms, width, height, length = FRAME_HEADER.unpack(header)
            if magic != b"AVF1":
                raise ValueError("invalid frame stream magic")
            if index == 0xFFFFFFFF:
                if stream.read(1):
                    raise ValueError("unexpected bytes after frame end marker")
                break
            if index != count or pts_ms != round(index * 1000 / fps):
                raise ValueError(f"frame discontinuity: expected {count}, got {index} at {pts_ms} ms")
            if width <= 0 or height <= 0 or length <= 0 or len(stream.read(length)) != length:
                raise ValueError("invalid or incomplete JPEG frame")
            count += 1
    if count != expected_frames:
        raise ValueError(f"frame transport has {count} frames, trace says {expected_frames}")
    return {"frames": count, "contiguous_indices": True, "pts_interval_ms": 1000 / fps}


def validate_service(client, image, audio, output_dir, *, seed=42, prompt="A person is speaking naturally.",
                     timeout=3600, poll_interval=1, min_compressions=3):
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "review-summary.json").exists():
        raise ValueError("output directory already contains a review-summary.json; use a new directory")
    image, audio = Path(image).resolve(), Path(audio).resolve()
    duration = audio_duration(audio)
    if not math.isfinite(duration) or not 8 <= duration <= 25:
        raise ValueError("use 8–25 seconds of audio (about 10 seconds recommended) to cover repeated compression and retained frame history")
    summary = {"status": "running", "base_url": client.base_url, "seed": seed,
               "image_sha256": file_sha256(image), "audio_sha256": file_sha256(audio),
               "audio_seconds": duration, "runs": [], "validation_scope": "GPU execution and transport, not perceptual quality or browser TTFF"}
    summary_path = output_dir / "review-summary.json"
    write_json(summary_path, summary)
    try:
        health = client.json("GET", "/api/health")
        if health.get("engine_world_size") != 1 or health.get("queued_or_live_runs", 0):
            raise ValueError("validation requires an idle single-Wan-rank service")
        write_json(output_dir / "service-health.json", health)
        resolution = "x".join(str(value) for value in health["engine_resolution"])
        uploaded = client.upload("/api/avatars", "image", image)
        avatar = wait_ready(client, uploaded["status_url"], timeout, poll_interval, wrapper="avatar")
        audio_record = client.upload("/api/audios", "audio", audio)["audio"]
        if audio_record["sha256"] != summary["audio_sha256"]:
            raise ValueError("uploaded audio hash mismatch")
        common = {"avatar_id": avatar["avatar_id"], "mask_revision": avatar["revision"],
                  "variant": "V", "resolution": resolution, "seed": seed, "prompt": prompt,
                  "first_frame_audio_mode": "legacy-muted"}
        for schedule in SCHEDULES:
            directory = output_dir / ("chunk-" + "-".join(map(str, schedule)))
            directory.mkdir(exist_ok=False)
            params = {**common, "chunk_schedule": list(schedule)}
            write_json(directory / "request.json", {**params, "audio_id": audio_record["audio_id"]})
            print(f"Preparing schedule {schedule}", flush=True)
            prepared = client.json("POST", "/api/preparations", params)
            ready = wait_ready(client, prepared["status_url"], timeout, poll_interval)
            write_json(directory / "preparation.json", ready)
            accepted = client.json("POST", "/api/runs", {**params, "audio_id": audio_record["audio_id"], "browser_audio_mode": "visual_only"})
            write_json(directory / "accepted.json", accepted)
            run_id = accepted["run_id"]
            entry = {"run_id": run_id, "chunk_schedule": list(schedule), "status": "running", "output_dir": str(directory)}
            summary["runs"].append(entry)
            write_json(summary_path, summary)
            client.download(f"/api/runs/{run_id}/config.json", directory / "config.json")
            print(f"Running {run_id}", flush=True)
            events = collect_run_events(client, run_id, directory, timeout, poll_interval)
            checked = validate_trace(events, schedule, min_compressions)
            for name in ("metrics.json", "manifest.json"):
                client.download(f"/api/runs/{run_id}/{name}", directory / name)
            config = json.loads((directory / "config.json").read_text())
            if config["chunk_schedule"] != list(schedule) or config["seed"] != seed or config["audio_sha256"] != summary["audio_sha256"]:
                raise ValueError("persisted run inputs disagree with the requested comparison")
            metrics = json.loads((directory / "metrics.json").read_text())
            first_chunk = next(event for event in events if event.get("event") == "chunk")
            if first_chunk["denoise_steps"] == 1 and not metrics.get("metadata", {}).get("precompute", {}).get("cache_hit"):
                raise ValueError("one online first-frame step requires a recorded preparation cache hit")
            for name in ("first-frame.jpg", "video.mp4"):
                entry[name + "_url"] = client.url(f"/api/runs/{run_id}/{name}")
                client.download(f"/api/runs/{run_id}/{name}", directory / name)
            frames = client.download(f"/api/runs/{run_id}/frames", directory / "frames.avf")
            checked["frame_transport"] = validate_frames(frames, checked["generated_frames"])
            # Keep readable frame evidence; the full JPEG transport duplicates MP4.
            frames.unlink()
            entry.update(status="passed", checks=checked, video_path=str(directory / "video.mp4"))
            write_json(directory / "checks.json", checked)
            write_json(summary_path, summary)
            print(f"Passed {run_id}: {checked['chunk_count']} chunks / {checked['compressions']} compressions", flush=True)
        summary["status"] = "passed"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = str(exc)
        if summary["runs"] and summary["runs"][-1]["status"] == "running":
            summary["runs"][-1]["status"] = "failed"
        raise
    finally:
        write_json(summary_path, summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--audio", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", default="A person is speaking naturally.")
    parser.add_argument("--timeout", type=float, default=3600, help="per preparation/run timeout in seconds")
    parser.add_argument("--poll-interval", type=float, default=1)
    parser.add_argument("--min-compressions", type=int, default=3)
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.poll_interval <= 0 or args.min_compressions < 2:
        parser.error("timeout/poll interval must be positive; min-compressions must be at least 2")
    try:
        result = validate_service(HttpClient(args.base_url), args.image, args.audio, args.output_dir,
                                  seed=args.seed, prompt=args.prompt, timeout=args.timeout,
                                  poll_interval=args.poll_interval, min_compressions=args.min_compressions)
    except Exception as exc:
        print(f"VALIDATION FAILED: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
