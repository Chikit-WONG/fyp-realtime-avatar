"""Replay web/hi_samples through /ws?lang=hi in real time and summarise turn latency.

Not part of the offline suite; needs a running app, LLM, Chatterbox and LiveAct.

    python scripts/integration/bench_hi_latency.py --url ws://127.0.0.1:8100/ws?lang=hi \
        --repeat 2 --out /tmp/hi_bench.jsonl
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import struct
import time
import wave
from pathlib import Path

import websockets

ROOT = Path(__file__).resolve().parents[2] / "web" / "hi_samples"
FRAME_HEADER = struct.Struct("!4sIIHHI")
FRAME = 1280 * 2  # 80 ms of 16 kHz int16
SILENCE = b"\x00" * FRAME
KEYS = (
    "speech_end_to_commit_ms", "commit_to_asr_final_ms", "llm_first_to_first_sentence_ms",
    "tts_request_to_first_pcm_ms", "spec_sent_to_pcm_ms", "speech_end_to_first_audio_ms",
    "liveact_ms", "first_chunk_ms", "speculative_hit",
    "speech_end_to_spec_start_ms",
)


def load_frames(path: Path, *, pre: int = 5, post: int = 25) -> tuple[list[bytes], int]:
    with wave.open(str(path)) as handle:
        if handle.getframerate() != 16000 or handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError(f"{path} must be 16 kHz mono int16")
        pcm = handle.readframes(handle.getnframes())
    speech = [pcm[i:i + FRAME].ljust(FRAME, b"\x00") for i in range(0, len(pcm), FRAME)]
    return [SILENCE] * pre + speech + [SILENCE] * post, pre + len(speech)


async def connect(url: str):
    for _ in range(20):
        ws = await websockets.connect(url, max_size=32 << 20)
        hello = json.loads(await asyncio.wait_for(ws.recv(), 20))
        if hello.get("type") != "busy":
            return ws, hello.get("sid")
        await ws.close()
        await asyncio.sleep(4)
    raise RuntimeError("server stayed busy")


async def one_turn(ws, name: str, timeout: float) -> dict:
    frames, speech_end_idx = load_frames(ROOT / name)
    started = time.perf_counter()
    speech_end_at = started + speech_end_idx * 0.08

    async def send():
        for i, frame in enumerate(frames):
            await ws.send(frame)
            delay = (i + 1) * 0.08 - (time.perf_counter() - started)
            if delay > 0:
                await asyncio.sleep(delay)

    sender = asyncio.create_task(send())
    row: dict = {"file": name}
    audio_sec = 0.0
    video_offset_ms: int | None = None
    video_frames: dict[int, float] = {}
    raw_video_frames: list[tuple[int, float]] = []
    bot_done_at: float | None = None
    metrics_done = False

    def video_coverage_ms(nframes: int = 19) -> int | None:
        if video_offset_ms is None:
            return None
        needed = range(nframes)
        if any(index not in video_frames for index in needed):
            return None
        return round((max(video_frames[index] for index in needed) - speech_end_at) * 1000)

    try:
        while time.perf_counter() - started < timeout:
            raw = await asyncio.wait_for(ws.recv(), timeout - (time.perf_counter() - started))
            if isinstance(raw, (bytes, bytearray)):
                if len(raw) >= FRAME_HEADER.size:
                    magic, index, pts_ms, _, _, _ = FRAME_HEADER.unpack_from(raw)
                    if magic == b"AVF1" and index != 0xFFFFFFFF:
                        at = time.perf_counter()
                        raw_video_frames.append((pts_ms, at))
                        if video_offset_ms is not None:
                            slot = round((pts_ms - video_offset_ms) / 50)
                            if slot >= 0:
                                video_frames.setdefault(slot, at)
                if bot_done_at is not None and metrics_done and video_coverage_ms(19) is not None:
                    break
                continue
            msg = json.loads(raw)
            kind = msg.get("type")
            now = time.perf_counter()
            if kind == "asr_final":
                row["asr"] = msg.get("text")
            elif kind == "pcm" and not msg.get("backchannel") and "client_first_pcm_ms" not in row:
                row["client_first_pcm_ms"] = round((now - speech_end_at) * 1000)
            elif kind == "avatar_stream_ready":
                await ws.send(json.dumps({"type": "avatar_play_ready", "run_id": msg.get("run_id")}))
            elif kind == "avatar_audio_start":
                video_offset_ms = int(msg.get("pts_offset_ms") or 0)
                row["avatar_audio_start_ms"] = round((now - speech_end_at) * 1000)
                for pts_ms, at in raw_video_frames:
                    slot = round((pts_ms - video_offset_ms) / 50)
                    if slot >= 0:
                        video_frames.setdefault(slot, at)
            elif kind == "metrics" and msg.get("final"):
                row.update({k: msg.get(k) for k in KEYS})
                row["src"] = msg.get("first_sentence_source") or msg.get("audio_source")
                row["hit"] = msg.get("speculative_hit")
                metrics_done = True
            elif kind == "bot_done":
                audio_sec = float(msg.get("audio_sec") or 0.0)
                bot_done_at = now
            elif kind == "log" and "empty or fragment" in msg.get("msg", ""):
                row["dropped"] = True
                break
            if bot_done_at is not None and metrics_done and (
                video_coverage_ms(19) is not None or now - bot_done_at > 3.0
            ):
                break
    except asyncio.TimeoutError:
        row["timeout"] = True
    if not sender.done():
        await asyncio.wait_for(sender, 10)
    if video_frames:
        row["first_video_frame_ms"] = round((min(video_frames.values()) - speech_end_at) * 1000)
    row.setdefault("video_0_40s_ms", video_coverage_ms(8))
    row.setdefault("video_0_80s_ms", video_coverage_ms(16))
    row.setdefault("video_0_95s_ms", video_coverage_ms(19))
    # Let the (virtual) playback finish so the next turn starts from LISTENING.
    await asyncio.sleep(audio_sec + 0.3)
    await ws.send(json.dumps({"type": "playback_done"}))
    await asyncio.sleep(1.5)
    return row


def pct(values, q):
    values = sorted(v for v in values if isinstance(v, (int, float)))
    if not values:
        return None
    return values[min(len(values) - 1, round(q / 100 * (len(values) - 1)))]


async def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="ws://127.0.0.1:8100/ws?lang=hi")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--samples", default="", help="comma-separated WAV names; default is all")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    items = ([name.strip() for name in args.samples.split(",") if name.strip()]
             if args.samples else [item["file"] for item in json.loads((ROOT / "index.json").read_text())["items"]])
    ws, sid = await connect(args.url)
    rows = []
    try:
        for rep in range(args.repeat):
            for name in items:
                try:
                    row = await one_turn(ws, name, args.timeout)
                except websockets.exceptions.ConnectionClosed:
                    ws, sid = await connect(args.url)
                    row = await one_turn(ws, name, args.timeout)
                row.update(rep=rep, label=args.label, sid=sid)
                rows.append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
    finally:
        await ws.close()

    if args.out:
        with open(args.out, "a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    good = [r for r in rows if r.get("speech_end_to_first_audio_ms") is not None]
    print(f"\n{args.label or 'run'}: {len(good)}/{len(rows)} turns with audio, "
          f"hits {sum(1 for r in good if r.get('hit'))}")
    for key in KEYS + ("client_first_pcm_ms", "avatar_audio_start_ms",
                       "first_video_frame_ms", "video_0_40s_ms", "video_0_80s_ms", "video_0_95s_ms"):
        vals = [r.get(key) for r in good]
        n = sum(isinstance(v, (int, float)) for v in vals)
        if n:
            print(f"  {key:32s} n={n:2d} p50={pct(vals, 50):6} p90={pct(vals, 90):6} "
                  f"mean={statistics.mean(v for v in vals if isinstance(v, (int, float))):7.0f}")


if __name__ == "__main__":
    asyncio.run(main())
