"""Reject a TTS reference clip longer than the supported limit.

The flow decoder prefills the whole reference audio, so every extra second turns
into flow prompt tokens on the critical path: gpu2 answers in 0.14-0.36 s with
its 3.48 s CosyVoice prompt (100 tokens), while the earlier 28 s reference cost
700 tokens and pushed the first chunk past 1.6 s. Keep the reference at or below
`MAX_REFERENCE_SEC`; the TTS entrypoint runs this before starting the model so a
long clip fails the container instead of shipping the slow profile.

Usage (inside the image, where the module lives next to the assets):

    /opt/engine/bin/python /app/engine/check_voice_ref.py \\
        /app/engine/assets/voice_ref.wav [max seconds]
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

MAX_REFERENCE_SEC = 4.0
_PCM, _FLOAT = 1, 3


def duration_sec(path: str | Path) -> float:
    """Length of a RIFF/WAVE file, accepting PCM and IEEE-float samples."""
    raw = Path(path).read_bytes()
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError("not a RIFF/WAVE file")
    channels = rate = bits = None
    pos = 12
    while pos + 8 <= len(raw):
        chunk_id = raw[pos : pos + 4]
        size = struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body = raw[pos + 8 : pos + 8 + size]
        if chunk_id == b"fmt ":
            tag, channels, rate, _, _, bits = struct.unpack("<HHIIHH", body[:16])
            if tag not in (_PCM, _FLOAT):
                raise ValueError(f"unsupported wav format tag {tag}")
        elif chunk_id == b"data":
            if not channels or not rate or not bits:
                raise ValueError("data chunk before fmt chunk")
            return len(body) / (channels * bits / 8) / rate
        pos += 8 + size + (size & 1)
    raise ValueError("no data chunk")


def check(path: str | Path, limit: float = MAX_REFERENCE_SEC) -> float:
    seconds = duration_sec(path)
    if seconds > limit:
        raise SystemExit(
            f"voice reference too long: {path} is {seconds:.2f}s, limit {limit:.1f}s "
            f"(flow prompt tokens grow with the clip and delay the first chunk)"
        )
    return seconds


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = sys.argv[1]
    limit = float(sys.argv[2]) if len(sys.argv) > 2 else MAX_REFERENCE_SEC
    try:
        seconds = check(path, limit)
    except FileNotFoundError:
        raise SystemExit(f"voice reference not found: {path}")
    except ValueError as exc:
        raise SystemExit(f"voice reference is not a readable wav: {path}: {exc}")
    print(f"voice reference ok: {path} {seconds:.2f}s (limit {limit:.1f}s)")


if __name__ == "__main__":
    main()
