"""Prove that one scripted voice message is one turn.

The console marks the frames of a ready-made clip (`conversation.audio` with
`scripted`), the engine holds the floor while they arrive, and the padding behind
the clip ends exactly one turn. This probe drives that path over a real session,
without the platform: it opens an internal socket, offers a peer connection, plays
one shipped sample in, and reports the recognised lines and the replies.

    docker exec -e DH_INTERNAL_API_KEY=... <engine container> \
      /opt/engine/bin/python /app/engine/tests/scripted_probe.py \
      ws://127.0.0.1:8080/internal/ws hi/15.wav --expect-lines 1

Add `--unmarked` to send the same clip without the marker: the detector then
endpoints the clip's own pauses and the probe reports the several lines and the
self-interruption that used to happen.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import inspect
import json
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import websockets
from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

FRAME_SAMPLES = 1280
FRAME_MS = 80
LEAD_FRAMES = 5
TAIL_FRAMES = 15
SAMPLES = Path(__file__).resolve().parents[1] / "assets" / "samples"


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path)) as source:
        if source.getframerate() != 16000 or source.getsampwidth() != 2:
            raise ValueError("a sample is 16 kHz mono int16")
        samples = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2")
        if source.getnchannels() > 1:
            samples = samples.reshape(-1, source.getnchannels())[:, 0]
    return samples


async def run(args: argparse.Namespace) -> int:
    pcm = read_wav(SAMPLES / args.sample)
    peer = RTCPeerConnection(RTCConfiguration(iceServers=[]))
    peer.addTransceiver("audio", direction="recvonly")
    peer.addTransceiver("video", direction="recvonly")
    query = f"?lang={args.lang}&image_id=img_native_default&voice_id=voice_native_hi"
    lines: list[tuple[str, str]] = []
    actions: list[str] = []
    errors: list[str] = []
    answered = asyncio.Event()

    # websockets renamed the header argument in 14.0; the image carries both.
    header_kwarg = "additional_headers" if "additional_headers" in inspect.signature(websockets.connect).parameters else "extra_headers"
    async with websockets.connect(
        args.url + query,
        max_size=None,
        **{header_kwarg: {"Authorization": f"Bearer {args.key}"}},
    ) as socket:
        async def reader() -> None:
            async for raw in socket:
                packet = json.loads(raw)
                kind = packet.get("type")
                if kind == "answer":
                    await peer.setRemoteDescription(RTCSessionDescription(sdp=packet["sdp"], type="answer"))
                    answered.set()
                elif kind == "action":
                    actions.append(str(packet.get("name")))
                elif kind in {"asr_final", "llm_done"}:
                    lines.append((kind, str(packet.get("text") or "")))
                    print(f"  {kind}: {packet.get('text')!r}", flush=True)
                elif kind == "command.error":
                    errors.append(str(packet.get("message")))
                    print(f"  command.error: {packet.get('message')}", flush=True)

        reading = asyncio.create_task(reader())
        await peer.setLocalDescription(await peer.createOffer())
        await socket.send(json.dumps({"type": "offer", "sdp": peer.localDescription.sdp}))
        await asyncio.wait_for(answered.wait(), 60)
        print(f"playing {args.sample} ({len(pcm) / 16000:.2f}s, marked={not args.unmarked})", flush=True)

        silence = np.zeros(FRAME_SAMPLES, dtype="<i2")
        body = [pcm[index : index + FRAME_SAMPLES] for index in range(0, len(pcm), FRAME_SAMPLES)]
        plan = [silence] * LEAD_FRAMES + body + [silence] * TAIL_FRAMES
        started = time.monotonic()
        for index, frame in enumerate(plan):
            marked = not args.unmarked and LEAD_FRAMES <= index < LEAD_FRAMES + len(body)
            if frame.size < FRAME_SAMPLES:
                frame = np.pad(frame, (0, FRAME_SAMPLES - frame.size))
            command = {"type": "audio", "command_id": f"frame-{index}",
                       "pcm": base64.b64encode(frame.astype("<i2").tobytes()).decode()}
            if marked:
                command["scripted"] = True
            await socket.send(json.dumps(command))
            due = started + (index + 1) * FRAME_MS / 1000
            await asyncio.sleep(max(0.0, due - time.monotonic()))
        played_at = time.monotonic()

        # The turn commits inside the trailing silence; give the reply time to start.
        await asyncio.sleep(args.wait)
        reading.cancel()

    heard = [text for kind, text in lines if kind == "asr_final"]
    replies = [text for kind, text in lines if kind == "llm_done"]
    interruptions = [name for name in actions if name == "INTERRUPT"]
    print(f"lines={len([t for t in heard if t])} replies={len([t for t in replies if t])} "
          f"interruptions={len(interruptions)} errors={len(errors)}", flush=True)
    if args.unmarked:
        # The control: the same clip without the marker is exactly what the
        # console used to live with — several recognised lines, each answered,
        # and the host cutting itself off in between.
        split = len([t for t in heard if t]) > 1 and len([t for t in replies if t]) >= 1
        failed = not split or not interruptions
    else:
        failed = (
            len([t for t in heard if t]) != args.expect_lines
            or len([t for t in replies if t]) != args.expect_replies
            or len(errors) != 0
            or bool(interruptions)
        )
    print("FAIL" if failed else "PASS", flush=True)
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url", nargs="?", default="ws://127.0.0.1:8080/internal/ws")
    parser.add_argument("sample", nargs="?", default="hi/15.wav")
    parser.add_argument("--lang", default="hi")
    parser.add_argument("--key", default=os.environ.get("DH_INTERNAL_API_KEY", ""))
    parser.add_argument("--expect-lines", type=int, default=1)
    parser.add_argument("--expect-replies", type=int, default=1)
    parser.add_argument("--wait", type=float, default=12.0)
    # Without the marker the clip's own pauses are endpointed, which is what the
    # console used to see: several lines, several replies, self-interruption.
    parser.add_argument("--unmarked", action="store_true")
    args = parser.parse_args()
    if not args.key:
        print("DH_INTERNAL_API_KEY is required", file=sys.stderr)
        return 2
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
