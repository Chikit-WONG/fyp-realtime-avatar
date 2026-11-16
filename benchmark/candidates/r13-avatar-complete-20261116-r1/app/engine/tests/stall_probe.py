"""Measure the end-of-turn stall on the audio track, without a browser.

`bot_done` means the server has sent every PCM packet, so no further audio can
arrive and the track must return immediately once its queued speech drains. It
used to sleep on the full GAPLESS_WAIT_SEC instead, which left the browser
concealing ~1.5 s of audio on every reply while `AvatarVideoTrack.recv()`
blocked on `wait_if_stalled()` and froze the picture with it.

Run from the repository root:

    python -m engine.tests.stall_probe

Or inside the deployed gateway container, where the package is `engine`. The
script derives the repository root from its own location, so keep it two levels
below `/app` instead of dropping it in `/tmp`:

    docker exec <container> mkdir -p /app/engine/tests
    docker cp engine/tests/stall_probe.py <container>:/app/engine/tests/
    docker exec -e PYTHONPATH=/app <container> /opt/engine/bin/python \\
        /app/engine/tests/stall_probe.py /app/engine/assets/avatar.jpeg

A healthy run keeps every `recv` at roughly the 20 ms frame period; the last
line reports RED when any single call blocks for more than 300 ms.
"""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/app")
_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
try:  # deployed gateway layout
    from engine.media import AvatarVideoTrack, PcmAudioTrack, SessionTransport
except ImportError:  # repository layout
    from engine.media import AvatarVideoTrack, PcmAudioTrack, SessionTransport

POSTER = Path(__file__).resolve().parents[1] / "assets" / "avatar.jpeg"
STALL_LIMIT_MS = 300


class Socket:
    """Stand-in for the gateway websocket: keeps every forwarded message."""

    def __init__(self) -> None:
        self.messages: list[dict] = []

    async def send_text(self, payload: str) -> None:
        self.messages.append(json.loads(payload))


async def measure(poster: Path) -> tuple[list[int], float, float]:
    audio = PcmAudioTrack()
    video = AvatarVideoTrack(poster, clock=lambda: audio.position, audio=audio)
    transport = SessionTransport(Socket(), audio, video)
    per_frame: list[int] = []
    worst = 0.0
    try:
        # A turn whose speech has been released, with nothing further to come.
        audio.gapless = True
        tone = np.full(2880, 1000, dtype="<i2")  # 60 ms at 48 kHz
        audio.put(tone.tobytes(), 48_000)
        await transport.send_text(json.dumps({"type": "bot_done", "audio_sec": 0.06}))

        started = time.monotonic()
        for _ in range(6):
            before = time.monotonic()
            await asyncio.wait_for(audio.recv(), 3.0)
            took = (time.monotonic() - before) * 1000
            per_frame.append(round(took))
            worst = max(worst, took)
        total = (time.monotonic() - started) * 1000
    finally:
        transport.close()
    return per_frame, worst, total


def main() -> int:
    poster = Path(sys.argv[1]) if len(sys.argv) > 1 else POSTER
    per_frame, worst, total = asyncio.run(measure(poster))
    print(f"audio recv ms per frame: {per_frame}")
    print(f"total ms: {round(total)}  worst single recv ms: {round(worst)}")
    stalled = worst > STALL_LIMIT_MS
    print(f"verdict: {'RED (stalled)' if stalled else 'GREEN (no stall)'}")
    return 1 if stalled else 0


if __name__ == "__main__":
    raise SystemExit(main())
