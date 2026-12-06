"""Compare same-run 2+2 and 2+4 bursts on a real LiveAct GPU.

The two arms share the avatar, seed, 1,2,4 base schedule, audio bytes and
pre-roll condition. No LLM, TTS or browser is involved: this measures the
specific chunk-scheduling question, not whole-conversation latency.
"""
from __future__ import annotations

import argparse
import asyncio
import audioop
import json
import os
from pathlib import Path
import time
import wave

from server.avatar.live import AvatarLive
from server.avatar.liveact_client import FRAME_HEADER, FRAME_HEADER_SIZE, FRAME_END_INDEX, LiveActClient
from server.config import ModelCfg


def load_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("benchmark WAV must be 16 kHz mono 16-bit PCM")
        source = wav.readframes(wav.getnframes())
    converted, _ = audioop.ratecv(source, 2, 1, 16000, 24000, None)
    return converted


def load_raw_pcm(path: Path, start_sec: float, duration_sec: float) -> bytes:
    """Read a 24 kHz mono int16 segment captured from a real LiveAct run."""
    if start_sec < 0 or duration_sec <= 0:
        raise ValueError("PCM start must be nonnegative and duration positive")
    with path.open("rb") as handle:
        handle.seek(round(start_sec * 48000))
        pcm = handle.read(round(duration_sec * 48000))
    if len(pcm) < round(duration_sec * 48000):
        raise ValueError("PCM source is shorter than requested segment")
    return pcm


async def trial(client: LiveActClient, *, arm: str, pcm: bytes, label: str,
                warm_frames: int, timeout: float) -> dict:
    frames: list[tuple[float, int, float]] = []
    chunks: list[tuple[float, int, int]] = []
    audio_start: list[float] = []

    async def send_json(message: dict) -> None:
        now = time.monotonic()
        if message.get("type") == "avatar_audio_start":
            audio_start.append(now)
        elif message.get("type") == "avatar_chunk":
            chunks.append((now, int(message.get("index") or 0), int(message.get("frames") or 0)))

    async def send_bytes(record: bytes) -> None:
        if len(record) < FRAME_HEADER_SIZE:
            return
        _, index, pts_ms, _, _, _ = FRAME_HEADER.unpack_from(record, 0)
        if index != FRAME_END_INDEX:
            frames.append((time.monotonic(), index, pts_ms / 1000))

    async def noop() -> None:
        return None

    live = AvatarLive(client, sr=24000, fps=20, sid=label,
                      send_json=send_json, send_bytes=send_bytes,
                      on_playback_start=noop)
    try:
        await live.ensure_started()
        await asyncio.wait_for(live.wait_until_warm(), timeout=timeout)
        deadline = time.monotonic() + timeout
        while live.video_frames < warm_frames:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"warm video only {live.video_frames} frames")
            await asyncio.sleep(0.02)
        warm_video_frames = live.video_frames
        warm_fed_sec = live.fed_sec
        await asyncio.sleep(0.1)
        os.environ["LIVEACT_TURN_CHUNK_BURST"] = "0" if arm == "off" else "1"
        os.environ["LIVEACT_TURN_CHUNK_BURST_PATTERN"] = arm if arm != "off" else "2,2"
        play_q: asyncio.Queue[bytes | None] = asyncio.Queue()
        started = time.monotonic()
        turn = await live.begin_turn(play_q)
        offset = turn.offset_sec
        await live.feed(pcm)
        await play_q.put(pcm)
        await play_q.put(None)
        await live.end_turn()

        def first_at(delta: float) -> float | None:
            rows = [t for t, _, pts in frames if t >= started and pts + 0.001 >= offset + delta]
            return min(rows) if rows else None

        def contiguous_at(duration: float) -> float | None:
            # The browser needs every 20 fps frame from the speech offset,
            # not just a late PTS beyond the requested threshold.
            received: dict[int, float] = {}
            for at, _, pts in frames:
                frame = round((pts - offset) * 20)
                if at >= started and frame >= 0:
                    received[frame] = min(at, received.get(frame, at))
            needed = int(duration * 20 + 0.999)
            if any(frame not in received for frame in range(needed)):
                return None
            return max(received[frame] for frame in range(needed))

        deadline = started + timeout
        while (contiguous_at(1.6) is None or not audio_start) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        def ms(value: float | None) -> float | None:
            return round((value - started) * 1000, 1) if value is not None else None

        relevant = [(t, idx, pts) for t, idx, pts in frames
                    if t >= started and offset - 0.05 <= pts < offset + 1.65]
        stage_rows = [(round((t - started) * 1000, 1), idx, count)
                      for t, idx, count in chunks if t >= started]
        return {
            "label": label, "arm": arm, "run_id": live.run_id,
            "warm_video_frames": warm_video_frames,
            "warm_fed_sec": round(warm_fed_sec, 3),
            "offset_sec": round(offset, 3),
            "pcm_sec": round(len(pcm) / 48000, 3),
            "first_offset_frame_ms": ms(first_at(0)),
            "first_0_4s_coverage_ms": ms(first_at(0.35)),
            "first_0_8s_coverage_ms": ms(first_at(0.75)),
            "contiguous_0_95s_ms": ms(contiguous_at(0.95)),
            "contiguous_1_6s_ms": ms(contiguous_at(1.6)),
            "first_1_6s_coverage_ms": ms(first_at(1.55)),
            "audio_start_event_ms": ms(audio_start[0] if audio_start else None),
            "speech_frame_count": len(relevant),
            "speech_frame_first_pts": relevant[0][2] if relevant else None,
            "stage_chunks": stage_rows[:10],
        }
    finally:
        await live.close()


async def main(args: argparse.Namespace) -> None:
    cfg = ModelCfg()
    if cfg.liveact_chunk_schedule != "1,2,4":
        raise ValueError("A/B requires the same 1,2,4 base schedule in both arms")
    avatar = json.loads(Path("avatar_settings.json").read_text())
    client = LiveActClient(
        cfg.liveact_base_url, avatar["avatar_id"], int(avatar.get("mask_revision") or 0),
        cfg.liveact_variant, cfg.liveact_resolution, cfg.liveact_stage1_audio_frames,
        prompt=cfg.liveact_prompt, chunk_schedule=cfg.liveact_chunk_schedule,
    )
    pcm = (load_raw_pcm(args.pcm_source, args.pcm_start, args.pcm_duration)
           if args.pcm_source else load_pcm(args.wav))
    results = []
    try:
        if args.prime:
            for arm in ("2,2", "2,4"):
                print(f"priming {arm} shape (excluded from A/B)", flush=True)
                await trial(client, arm=arm, pcm=pcm,
                            label=f"prime-{arm}", warm_frames=args.warm_frames,
                            timeout=args.timeout)
        for i, arm in enumerate(args.order.split(";")):
            if arm not in {"off", "2,2", "2,4"}:
                raise ValueError("order entries must be off, 2,2 or 2,4")
            row = await trial(client, arm=arm, pcm=pcm,
                              label=f"ab-{i + 1}-{arm}", warm_frames=args.warm_frames,
                              timeout=args.timeout)
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        await client.aclose()
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wav", type=Path, default=Path("web/hi_samples/10.wav"))
    parser.add_argument("--pcm-source", type=Path,
                        help="24 kHz mono int16 PCM captured from a real LiveAct run")
    parser.add_argument("--pcm-start", type=float, default=0.0)
    parser.add_argument("--pcm-duration", type=float, default=4.5)
    parser.add_argument("--order", default="2,2;2,4;2,4;2,2")
    parser.add_argument("--warm-frames", type=int, default=69)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--prime", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
