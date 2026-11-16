"""Media-container validation used by the experiment demo.

The realtime HLS path intentionally carries video only so audio muxing cannot
delay the JPEG/Canvas TTFF path.  The archival MP4 is different: it must retain
the uploaded audio as an AAC stream.  Keeping this probe dependency-free makes
the contract straightforward to unit test without importing the GPU runtime.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


class MediaValidationError(RuntimeError):
    """Raised when an experiment media artifact violates its stream contract."""


FINAL_MP4_MAX_START_DELTA_SECONDS = 0.100
FINAL_MP4_MAX_DURATION_DELTA_SECONDS = 0.250


def inline_jpeg_event_fields(payload: bytes | bytearray | memoryview) -> dict[str, Any]:
    """Encode one JPEG for the first-frame SSE event.

    The artifact URL remains a separate fallback.  Keeping the inline payload
    as explicit MIME/encoding/size fields avoids a data-URL parser in the
    browser and makes the actual transport auditable in persisted metrics.
    """

    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("inline JPEG payload must be bytes-like")
    jpeg = bytes(payload)
    if not jpeg:
        raise ValueError("inline JPEG payload must not be empty")
    return {
        "inline_jpeg_base64": base64.b64encode(jpeg).decode("ascii"),
        "inline_jpeg_encoding": "base64",
        "inline_jpeg_mime_type": "image/jpeg",
        "inline_jpeg_bytes": len(jpeg),
    }


def ffmpeg_audio_duration_limit_args(audio_duration_seconds: float) -> tuple[str, str]:
    """Return an explicit output-duration cap for an audio-backed MP4.

    ``-shortest`` alone can leave a rawvideo stream longer than its AAC stream
    because frames are already queued on the pipe when the audio input ends.
    An output-scoped ``-t`` makes the uploaded source duration authoritative.
    """

    if isinstance(audio_duration_seconds, bool):
        raise ValueError("audio duration must be a positive finite number")
    try:
        duration = float(audio_duration_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("audio duration must be a positive finite number") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("audio duration must be a positive finite number")
    return "-t", f"{duration:.6f}"


def probe_media_streams(
    path: str | Path,
    *,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Return a compact, auditable ffprobe description for ``path``."""

    media_path = Path(path)
    command: Sequence[str] = (
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        (
            "stream=index,codec_type,codec_name,sample_rate,channels,start_time,duration:"
            "format=start_time,duration"
        ),
        "-of",
        "json",
        str(media_path),
    )
    try:
        result = runner(command, check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise MediaValidationError(f"ffprobe failed for {media_path}: {exc}") from exc

    try:
        payload = json.loads(result.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise MediaValidationError(f"ffprobe returned invalid JSON for {media_path}") from exc
    if not isinstance(payload, Mapping):
        raise MediaValidationError(f"ffprobe returned a non-object for {media_path}")

    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise MediaValidationError(f"ffprobe returned no stream list for {media_path}")
    normalized = []
    for stream in streams:
        if not isinstance(stream, Mapping):
            continue
        normalized.append({
            key: stream[key]
            for key in (
                "index", "codec_type", "codec_name", "sample_rate", "channels",
                "start_time", "duration",
            )
            if key in stream
        })
    return {
        "path": media_path.name,
        "start_time_seconds": (payload.get("format") or {}).get("start_time"),
        "duration_seconds": (payload.get("format") or {}).get("duration"),
        "streams": normalized,
    }


def _required_stream_time(stream: Mapping[str, Any], key: str, label: str) -> float:
    try:
        value = float(stream[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise MediaValidationError(f"final MP4 {label} stream has no finite {key}") from exc
    if not math.isfinite(value) or (key == "duration" and value <= 0):
        raise MediaValidationError(f"final MP4 {label} stream has no finite {key}")
    return value


def validate_final_mp4_audio(
    path: str | Path,
    *,
    runner: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Require one video stream and an AAC audio stream in the final MP4."""

    probe = probe_media_streams(path, runner=runner)
    streams = probe["streams"]
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if not video_streams:
        raise MediaValidationError("final MP4 has no video stream")
    if not audio_streams:
        raise MediaValidationError("final MP4 has no audio stream")
    aac_streams = [
        stream for stream in audio_streams
        if str(stream.get("codec_name", "")).lower() == "aac"
    ]
    if not aac_streams:
        codecs = ", ".join(str(stream.get("codec_name") or "unknown") for stream in audio_streams)
        raise MediaValidationError(f"final MP4 audio is not AAC (found: {codecs})")

    video_stream = video_streams[0]
    audio_stream = aac_streams[0]
    video_start = _required_stream_time(video_stream, "start_time", "video")
    audio_start = _required_stream_time(audio_stream, "start_time", "AAC audio")
    video_duration = _required_stream_time(video_stream, "duration", "video")
    audio_duration = _required_stream_time(audio_stream, "duration", "AAC audio")
    start_delta = abs(video_start - audio_start)
    duration_delta = abs(video_duration - audio_duration)
    if start_delta > FINAL_MP4_MAX_START_DELTA_SECONDS:
        raise MediaValidationError(
            "final MP4 A/V start delta "
            f"{start_delta:.6f}s exceeds {FINAL_MP4_MAX_START_DELTA_SECONDS:.3f}s"
        )
    if duration_delta > FINAL_MP4_MAX_DURATION_DELTA_SECONDS:
        raise MediaValidationError(
            "final MP4 A/V duration delta "
            f"{duration_delta:.6f}s exceeds {FINAL_MP4_MAX_DURATION_DELTA_SECONDS:.3f}s"
        )
    return {
        **probe,
        "video_stream_count": len(video_streams),
        "audio_stream_count": len(audio_streams),
        "aac_audio": True,
        "selected_video_stream_index": video_stream.get("index"),
        "selected_audio_stream_index": audio_stream.get("index"),
        "av_start_delta_seconds": start_delta,
        "av_duration_delta_seconds": duration_delta,
        "av_sync_within_250ms": True,
    }
