#!/usr/bin/env python3
"""Compare LiveAct speech-feed strategies for first mouth-chunk latency."""
from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import struct
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _tone(sr: int, sec: float, freq: float = 180.0, amp: float = 0.22) -> bytes:
    n = int(round(sr * sec))
    return b"".join(
        struct.pack("<h", int(amp * 32767 * math.sin(2 * math.pi * freq * i / sr)))
        for i in range(n)
    )


STRATEGIES = (
    {"name": "no_pad", "pad": "0", "real_min": "0.80", "burst": "0", "admit": "", "batch": 0.40},
    {"name": "pad_0.4", "pad": "1", "real_min": "0.40", "burst": "0", "admit": "", "batch": 0.40},
    {"name": "pad_0.3", "pad": "1", "real_min": "0.30", "burst": "0", "admit": "", "batch": 0.30},
    {"name": "pad_0.8", "pad": "1", "real_min": "0.80", "burst": "0", "admit": "", "batch": 0.40},
    {"name": "pad_0.2", "pad": "1", "real_min": "0.20", "burst": "0", "admit": "", "batch": 0.20},
    {"name": "burst24_pad_0.4", "pad": "1", "real_min": "0.40", "burst": "1", "admit": "", "batch": 0.40},
)


async def _wait_chunk(turn, timeout: float = 10.0) -> float:
    deadline = time.monotonic() + timeout
    while turn.first_chunk_at <= 0:
        if time.monotonic() >= deadline:
            raise TimeoutError("no speech-covering chunk")
        await asyncio.sleep(0.02)
    return turn.first_chunk_at


async def _drip(live, total_sec: float, batch_sec: float, pace: float) -> None:
    """Feed `total_sec` of tone in `batch_sec` packets, wall-paced at `pace` x realtime."""
    sent = 0.0
    while sent < total_sec - 1e-3:
        piece = min(batch_sec, total_sec - sent)
        t0 = time.monotonic()
        await live.feed(_tone(live.sr, piece))
        sent += piece
        wait = piece / pace - (time.monotonic() - t0)
        if wait > 0:
            await asyncio.sleep(wait)


async def main() -> None:
    os.chdir(ROOT)
    os.environ.setdefault("LIVEACT_TURN_CHUNK_BURST_PATTERN", "2,4")
    os.environ.setdefault("LIVEACT_EXACT_AUDIO_BOUNDARY", "1")

    from server.avatar.live import AvatarLive
    from server.avatar.liveact_client import LiveActClient

    settings_path = ROOT / "avatar_settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    avatar_id = settings.get("avatar_id") or os.environ["LIVEACT_AVATAR_ID"]
    prompt = os.environ.get("LIVEACT_PROMPT") or (
        "A person looking at the camera, holding still, both arms hanging "
        "relaxed straight down at the sides, hands empty and lowered."
    )
    client = LiveActClient(
        os.environ.get("LIVEACT_BASE_URL", "http://127.0.0.1:5011"),
        avatar_id,
        int(settings.get("mask_revision") or 0),
        variant=os.environ.get("LIVEACT_VARIANT", "V"),
        resolution=os.environ.get("LIVEACT_RESOLUTION", "256x416"),
        stage1_audio_frames=int(os.environ.get("LIVEACT_STAGE1_AUDIO_FRAMES", "29")),
        prompt=prompt.strip("'"),
        chunk_schedule=os.environ.get("LIVEACT_CHUNK_SCHEDULE", "1,2,4"),
    )

    async def noop(*_a, **_k):
        return None

    live = AvatarLive(
        client, sr=24000, fps=20, sid="probe",
        send_json=noop, send_bytes=noop, on_playback_start=noop,
    )
    rows: list[dict] = []
    wanted = [a for a in sys.argv[1:] if not a.startswith("-")]
    strategies = [s for s in STRATEGIES if not wanted or s["name"] in wanted]
    if wanted and len(strategies) != len(wanted):
        known = ", ".join(s["name"] for s in STRATEGIES)
        raise SystemExit(f"unknown strategy in {wanted}; known: {known}")
    try:
        await live.ensure_started()
        await live.wait_until_warm()
        print(f"warm run={live.run_id} video={live.video_frames / live.fps:.2f}s", flush=True)
        reps = max(1, int(os.environ.get("PROBE_REPS", "2")))
        order = []
        for rep in range(reps):
            names = [s["name"] for s in strategies]
            order.extend(names if rep % 2 == 0 else list(reversed(names)))
        by_name = {s["name"]: s for s in strategies}
        for i, name in enumerate(order):
            spec = by_name[name]
            os.environ["LIVEACT_SPEECH_LOOKAHEAD_PAD"] = spec["pad"]
            os.environ["LIVEACT_SPEECH_REAL_MIN_SEC"] = spec["real_min"]
            os.environ["LIVEACT_TURN_CHUNK_BURST"] = spec["burst"]
            if spec["admit"]:
                os.environ["LIVEACT_SPEECH_ADMIT_SEC"] = spec["admit"]
            else:
                os.environ.pop("LIVEACT_SPEECH_ADMIT_SEC", None)
            play_q: asyncio.Queue = asyncio.Queue()
            turn = await live.begin_turn(play_q)
            t_pcm = time.monotonic()
            feeder = asyncio.create_task(_drip(live, total_sec=2.0, batch_sec=spec["batch"], pace=1.7))
            try:
                t_chunk = await _wait_chunk(turn, timeout=12.0)
                liveact_ms = (t_chunk - t_pcm) * 1000
                begin_ms = (t_chunk - turn.began_at) * 1000
            except TimeoutError:
                liveact_ms = begin_ms = None
                t_chunk = 0.0
            row = {
                "i": i,
                "name": name,
                "liveact_ms": None if liveact_ms is None else round(liveact_ms),
                "begin_ms": None if begin_ms is None else round(begin_ms),
                "pad": round(turn.lookahead_pad_sec, 2),
                "real": round(max(0.0, turn.real_end_sec - turn.offset_sec), 2),
                "video": round(live.video_frames / live.fps, 2),
            }
            rows.append(row)
            print(row, flush=True)
            if not feeder.done():
                await asyncio.sleep(0.4)
            feeder.cancel()
            await asyncio.gather(feeder, return_exceptions=True)
            await live.end_turn()
            await asyncio.sleep(1.6)
    finally:
        await live.close()
        await client.aclose()

    print("\n=== medians ===", flush=True)
    best = None
    for name in [s["name"] for s in strategies]:
        vals = [r["liveact_ms"] for r in rows if r["name"] == name and r["liveact_ms"] is not None]
        if not vals:
            print(f"{name}: no samples")
            continue
        med = statistics.median(vals)
        print(f"{name}: n={len(vals)} median={med:.0f} mean={statistics.mean(vals):.0f} vals={vals}")
        if best is None or med < best[1]:
            best = (name, med)
    if best:
        print(f"WINNER {best[0]} median_liveact_ms={best[1]:.0f}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
