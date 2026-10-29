"""Keep an isolated Agora engine session open and inject one real voice turn."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
import json
import os
from pathlib import Path
from urllib.parse import urlencode
import uuid
import wave

import websockets


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("credentials", type=Path)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--lang", choices=("zh", "hi"), default="zh")
    parser.add_argument("--viewer-join-seconds", type=float, default=12)
    parser.add_argument("--observe-idle-seconds", type=float, default=12)
    args = parser.parse_args()
    key = os.environ.get("DH_INTERNAL_API_KEY")
    if not key:
        for source in (Path("/data/dh-engine/deploy/.env"),
                       Path("/data/dh-engine/deploy/network.env")):
            if not source.is_file():
                continue
            for line in source.read_text().splitlines():
                if line.startswith("DH_INTERNAL_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"\'')
                    break
    if not key:
        raise SystemExit("DH_INTERNAL_API_KEY is required")
    credentials = json.loads(args.credentials.read_text())
    query = urlencode({
        "publish": "agora", "lang": args.lang,
        "agora_app_id": credentials["app_id"],
        "agora_channel": credentials["channel"],
        "agora_token": credentials["publisher_token"],
        "agora_uid": credentials["publisher_uid"],
    })
    uri = f"ws://127.0.0.1:{args.port}/internal/ws?{query}"
    counts = Counter()
    ready = asyncio.Event()
    async with websockets.connect(
        uri, additional_headers={"Authorization": f"Bearer {key}"},
        max_size=2**22,
    ) as socket:
        async def read() -> None:
            async for raw in socket:
                if not isinstance(raw, str):
                    continue
                try:
                    message = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                kind = message.get("type", "unknown")
                counts[kind] += 1
                if kind == "hello":
                    ready.set()

        reader = asyncio.create_task(read())
        try:
            await asyncio.wait_for(ready.wait(), 30)
            await asyncio.sleep(args.viewer_join_seconds)
            with wave.open(str(args.wav), "rb") as source:
                if source.getframerate() != 16000 or source.getnchannels() != 1 or source.getsampwidth() != 2:
                    raise ValueError("the sample must be 16 kHz mono int16 WAV")
                speech = source.readframes(source.getnframes())
            frame_bytes = 1280 * 2
            frames = (
                [(b"\0" * frame_bytes, False)] * 5
                + [(speech[pos:pos + frame_bytes].ljust(frame_bytes, b"\0"), True)
                   for pos in range(0, len(speech), frame_bytes)]
                + [(b"\0" * frame_bytes, False)] * 15
            )
            loop = asyncio.get_running_loop()
            started = loop.time()
            for index, (pcm, scripted) in enumerate(frames):
                await socket.send(json.dumps({
                    "type": "audio", "command_id": uuid.uuid4().hex,
                    "pcm": base64.b64encode(pcm).decode(), "scripted": scripted,
                }))
                await asyncio.sleep(max(0, started + (index + 1) * 0.08 - loop.time()))
            await asyncio.sleep(args.observe_idle_seconds)
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
    print(json.dumps({kind: counts[kind] for kind in
                      ("hello", "command.accepted", "asr_final", "bot_speaking", "bot_done", "command.error")}))


if __name__ == "__main__":
    asyncio.run(main())
