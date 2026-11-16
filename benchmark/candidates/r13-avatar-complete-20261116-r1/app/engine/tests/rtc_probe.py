"""Measure avatar frame continuity over a real WebRTC connection.

The smoke check only proves the tracks exist. This probe speaks one turn into
the session and reports how the picture actually moved: arrival rhythm plus how
long the same frame stayed on screen, which is what a stalling avatar looks
like from a browser.

    python engine/tests/rtc_probe.py wss://host/ws [seconds]
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import time
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import websockets
from aiortc import AudioStreamTrack, RTCConfiguration, RTCIceServer, RTCPeerConnection, RTCSessionDescription
from av import AudioFrame

SAMPLE_RATE = 48_000
FRAME_SAMPLES = 960
VOICE = Path(__file__).resolve().parents[1] / "assets" / "voice.wav"


def speech_samples(path: Path, seconds: float = 0.0) -> np.ndarray:
    with wave.open(str(path)) as source:
        if source.getsampwidth() != 2:
            raise ValueError("The probe needs a signed 16-bit WAV")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        if source.getnchannels() > 1:
            samples = samples.reshape(-1, source.getnchannels())[:, 0]
        rate = source.getframerate()
    if seconds > 0:
        # A long utterance keeps barging in on its own reply, so the probe only
        # says the opening words and then listens.
        samples = samples[:int(seconds * rate)]
    if rate == SAMPLE_RATE:
        return samples
    size = round(len(samples) * SAMPLE_RATE / rate)
    source_x = np.arange(len(samples), dtype=np.float64)
    target_x = np.arange(size, dtype=np.float64) * rate / SAMPLE_RATE
    return np.interp(target_x, source_x, samples).astype(np.int16)


class Microphone(AudioStreamTrack):
    """Play one utterance, then stay silent like a listening user."""

    def __init__(self, samples: np.ndarray) -> None:
        super().__init__()
        self._samples = samples
        self._offset = 0
        self._pts = 0
        self._started_at: float | None = None

    async def recv(self) -> AudioFrame:
        if self._started_at is None:
            self._started_at = time.monotonic()
        delay = self._started_at + self._pts / SAMPLE_RATE - time.monotonic()
        if delay > 0:
            await asyncio.sleep(delay)
        chunk = self._samples[self._offset:self._offset + FRAME_SAMPLES]
        self._offset += FRAME_SAMPLES
        payload = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        payload[:len(chunk)] = chunk
        frame = AudioFrame.from_ndarray(payload.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, SAMPLE_RATE)
        self._pts += FRAME_SAMPLES
        return frame


async def gathering_complete(peer: RTCPeerConnection) -> None:
    if peer.iceGatheringState == "complete":
        return
    ready = asyncio.Event()

    @peer.on("icegatheringstatechange")
    def changed() -> None:
        if peer.iceGatheringState == "complete":
            ready.set()

    await asyncio.wait_for(ready.wait(), timeout=15)


async def drain(track) -> None:
    """Keep pulling sound so the receiver never applies back pressure."""
    while True:
        await track.recv()


async def collect_video(track, seconds: float) -> list[tuple[float, int]]:
    """Return ``(arrival, picture hash)`` for every decoded frame."""
    samples = []
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            frame = await asyncio.wait_for(track.recv(), timeout=5)
        except asyncio.TimeoutError:
            break
        picture = frame.to_ndarray(format="rgb24")
        samples.append((time.monotonic(), hash(picture.tobytes())))
    return samples


def report(samples: list[tuple[float, int]], fps: float) -> dict:
    if len(samples) < 2:
        return {"frames": len(samples)}
    arrivals = [arrival for arrival, _ in samples]
    gaps = [later - earlier for earlier, later in zip(arrivals, arrivals[1:])]
    worst = max(range(len(gaps)), key=gaps.__getitem__)
    still = longest = 1
    for earlier, later in zip(samples, samples[1:]):
        still = still + 1 if earlier[1] == later[1] else 1
        longest = max(longest, still)
    span = arrivals[-1] - arrivals[0]
    return {
        "frames": len(samples),
        "seconds": round(span, 2),
        "fps": round(len(samples) / span, 2) if span else 0,
        "p99_gap_ms": round(sorted(gaps)[int(len(gaps) * 0.99)] * 1000),
        "max_gap_ms": round(gaps[worst] * 1000),
        "max_gap_at_s": round(arrivals[worst] - arrivals[0], 1),
        "distinct_pictures": len({picture for _, picture in samples}),
        "longest_still_ms": round(longest / fps * 1000),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8080/ws")
    parser.add_argument("seconds", nargs="?", type=float, default=25.0)
    parser.add_argument("--voice", type=Path, default=VOICE)
    parser.add_argument("--speak-seconds", type=float, default=3.0)
    parser.add_argument("--fps", type=float, default=20.0)
    options = parser.parse_args()

    peer = None
    events: list[tuple[float, str]] = []
    video_task = None
    try:
        async with websockets.connect(options.url, max_size=None) as socket:
            started = time.monotonic()
            hello = json.loads(await socket.recv())
            if hello.get("type") != "hello":
                raise RuntimeError(f"unexpected greeting: {hello}")
            servers = [RTCIceServer(**server) for server in hello.get("ice_servers", [])]
            peer = RTCPeerConnection(RTCConfiguration(iceServers=servers))
            tracks: dict[str, object] = {}

            @peer.on("track")
            def track_available(track) -> None:
                tracks[track.kind] = track

            peer.addTrack(Microphone(speech_samples(options.voice, options.speak_seconds)))
            peer.addTransceiver("video", direction="recvonly")
            await peer.setLocalDescription(await peer.createOffer())
            await gathering_complete(peer)
            await socket.send(json.dumps({"type": "offer", "sdp": peer.localDescription.sdp}))

            async def signalling() -> None:
                interesting = {"asr_final", "llm_done", "bot_done", "avatar_status",
                               "avatar_audio_start", "avatar_stopped", "cut_audio", "interrupt", "error"}
                while True:
                    message = json.loads(await socket.recv())
                    kind = message.get("type")
                    if kind == "answer":
                        await peer.setRemoteDescription(RTCSessionDescription(message["sdp"], "answer"))
                    elif kind in interesting:
                        detail = message.get("text") or message.get("state") or ""
                        events.append((time.monotonic() - started, f"{kind} {detail}".strip()))

            reader = asyncio.ensure_future(signalling())
            deadline = time.monotonic() + 20
            while "video" not in tracks or "audio" not in tracks:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"missing remote tracks: {set(tracks)}")
                await asyncio.sleep(0.05)
            audio_task = asyncio.ensure_future(drain(tracks["audio"]))
            video_task = asyncio.ensure_future(collect_video(tracks["video"], options.seconds))
            samples = await video_task
            audio_task.cancel()
            reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(audio_task, reader)
    finally:
        if peer is not None:
            await peer.close()
    for elapsed, event in events:
        print(f"{elapsed:6.2f}s  {event}")
    print(json.dumps(report(samples, options.fps), ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
