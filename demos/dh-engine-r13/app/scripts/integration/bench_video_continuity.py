"""Record one AVF1/PCM trial, or replay a recorded trace without a server.

This models the current persistent push player's supply deadlines. It does
not observe actual JPEG decode, canvas presentation, AudioContext suspension,
or main-thread stalls. No network/model work occurs on import or in analyze.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
from bisect import bisect_right, insort
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import struct
import time
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit
import wave


HEADER = struct.Struct(">4sIIHHI")
END_INDEX = 0xFFFFFFFF
EPS = 1e-7


@dataclass(frozen=True)
class PlayerModel:
    fps: float = 20.0
    pcm_start_min_sec: float = 0.16
    lips_lookahead_sec: float = 0.95
    lips_timeout_sec: float = 2.8
    scheduling_lead_sec: float = 0.02
    default_first_lead_sec: float = 0.08
    decode_delay_ms: float = 0.0
    deadline_grace_ms: float = 20.0


def unpack_frame(raw: bytes, received: float, run_id=None) -> dict:
    if len(raw) < HEADER.size:
        raise ValueError("AVF1 record is shorter than its header")
    magic, index, pts, width, height, payload_size = HEADER.unpack_from(raw)
    if magic != b"AVF1" or len(raw) != HEADER.size + payload_size:
        raise ValueError("AVF1 magic or payload length mismatch")
    return {
        "kind": "frame_end" if index == END_INDEX else "frame", "t": received,
        "received_monotonic": received, "run_id": run_id,
        "index": index, "pts_ms": pts, "width": width, "height": height,
        "jpeg_bytes": payload_size,
    }


def audio_starts(events):
    return [e for e in events if e.get("kind") == "message"
            and e.get("message", {}).get("type") == "avatar_audio_start"]


def selected_frames(events, start):
    run_id = start["message"].get("run_id")
    # AVF1 has no run id. The collector records the latest run id announced
    # on this websocket; unknown frames are explicitly counted in the report.
    return [e for e in events if e.get("kind") == "frame"
            and e.get("run_id") in (None, run_id)]


def replay_audio(events, model=PlayerModel(), *, as_of=None):
    starts = audio_starts(events)
    if len(starts) != 1:
        return {"error": f"expected one audio_start, observed {len(starts)}", "segments": []}
    start = starts[0]
    offset = start["message"].get("pts_offset_ms", 0) / 1000
    lead = start["message"].get("lead_ms", model.default_first_lead_sec * 1000) / 1000
    end_of_capture = max((e["t"] for e in events if "t" in e), default=0)
    if as_of is not None:
        end_of_capture = max(end_of_capture, as_of)
    ordered = []
    for i, event in enumerate(events):
        if event.get("kind") == "pcm" and event["t"] >= start["t"]:
            ordered.append((event["t"], i, "pcm", event))
    for i, event in enumerate(selected_frames(events, start)):
        ordered.append((event["t"] + model.decode_delay_ms / 1000, i, "frame", event))
    ordered.sort(key=lambda row: (row[0], row[1]))
    available, held, segments, gaps = [], [], [], []
    play_head = 0.0
    origin = None
    timer = None
    gate_reason = None
    total_content = 0.0

    def held_sec():
        return sum(e["duration_sec"] for e in held)

    def lips_ready():
        if not available:
            return False
        has_start = False
        covered_until = offset
        for i, pts in enumerate(available):
            end = pts + 1 / model.fps
            if end <= offset + 1e-6:
                continue
            if not has_start:
                if pts > offset + 0.06:
                    return False
                has_start = True
            elif pts > covered_until + 0.01:
                break
            covered_until = max(covered_until, end)
            if covered_until + 1e-6 >= offset + model.lips_lookahead_sec:
                return True
        return False

    def schedule(packet, now, reason):
        nonlocal play_head, origin, gate_reason, total_content
        when = max(play_head, now + model.scheduling_lead_sec)
        if origin is None:
            when = max(when, now + lead)
            origin, gate_reason = when, reason
        elif when > play_head + EPS:
            gaps.append({"start": play_head, "end": when, "duration_ms": (when - play_head) * 1000})
        duration = packet["duration_sec"]
        segments.append({
            "start": when, "end": when + duration, "received": packet["t"],
            "content_start_sec": total_content, "duration_sec": duration,
        })
        total_content += duration
        play_head = when + duration

    def flush(now, reason):
        nonlocal timer
        packets = list(held)
        held.clear()
        timer = None
        for packet in packets:
            schedule(packet, now, reason)

    for now, _order, kind, event in ordered:
        if now > end_of_capture + EPS:
            break
        if timer is not None and timer <= now:
            flush(timer, "timeout_force_flush")
        if kind == "frame":
            insort(available, event["pts_ms"] / 1000)
            # app.js calls flushHeldPcm after JPEG decode; it still requires
            # both minimum held PCM and contiguous lip-frame lookahead.
            if (origin is None and held and
                    held_sec() >= model.pcm_start_min_sec - EPS and lips_ready()):
                flush(now, "frame_lips_ready")
        elif origin is not None:
            schedule(event, now, "already_started")
        elif lips_ready() and held_sec() + event["duration_sec"] >= model.pcm_start_min_sec - EPS:
            flush(now, "pcm_lips_ready")
            schedule(event, now, "pcm_lips_ready")
        else:
            held.append(event)
            if timer is None:
                timer = now + model.lips_timeout_sec
    if timer is not None and timer <= end_of_capture:
        flush(timer, "timeout_force_flush")
    return {
        "offset_sec": offset, "audio_start_received": start["t"],
        "play_origin": origin, "audio_end": play_head if segments else None,
        "gate_reason": gate_reason, "segments": segments, "gaps": gaps,
        "audio_content_sec": total_content, "held_pcm_sec": held_sec(),
    }


def _contiguous_margin(pts, target, frame_sec):
    i = bisect_right(pts, target + EPS) - 1
    if i < 0:
        return -frame_sec
    end = pts[i] + frame_sec
    if end < target - EPS:
        return end - target
    while i + 1 < len(pts) and pts[i + 1] <= end + 0.001:
        i += 1
        end = max(end, pts[i] + frame_sec)
    return end - target


def analyze(events, model=PlayerModel()):
    playback = replay_audio(events, model)
    report = {
        "measurement": "receiver_supply_simulation_not_actual_canvas_playback",
        "player_model": asdict(model), "audio_start_count": len(audio_starts(events)),
        "limitations": [
            "JPEG decode delay is assumed; actual browser decode/RAF/GC is not observed.",
            "The model retains received speech frames; it does not emulate idle-ring eviction.",
            "The receiver path must match the user's tunnel/browser path for network comparison.",
            "No second LiveAct or TTS model is loaded; recording itself is one normal session.",
        ],
    }
    if playback.get("error"):
        return {**report, "valid": False, "reason": playback["error"]}
    origin = playback["play_origin"]
    if origin is None:
        return {**report, "valid": False, "reason": "PCM never passed the simulated start gate", "audio": playback}
    start = audio_starts(events)[0]
    frames = selected_frames(events, start)
    offset, duration = playback["offset_sec"], playback["audio_content_sec"]
    frame_sec = 1 / model.fps
    audio_end = playback["audio_end"]
    pcm = [e for e in events if e.get("kind") == "pcm" and e["t"] >= start["t"]]
    frames_in_arrival_order = sorted(frames, key=lambda e: e["t"])
    backwards = sum(b["pts_ms"] < a["pts_ms"] for a, b in zip(frames_in_arrival_order, frames_in_arrival_order[1:]))
    duplicate_indices = len(frames) - len({e["index"] for e in frames})
    duplicate_pts = len(frames) - len({e["pts_ms"] for e in frames})
    ready_by_slot = {}
    off_grid = 0
    for event in frames:
        pts = event["pts_ms"] / 1000
        slot = round(pts / frame_sec)
        if abs(slot * frame_sec - pts) > 0.001:
            off_grid += 1
        ready = event["t"] + model.decode_delay_ms / 1000
        ready_by_slot[slot] = min(ready_by_slot.get(slot, math.inf), ready)
    # Content coverage includes the frame containing the first/final sample.
    first_slot = math.floor((offset + EPS) / frame_sec)
    final_slot = math.ceil((offset + duration - EPS) / frame_sec)
    content_slots = list(range(first_slot, final_slot))
    missing_content = [slot for slot in content_slots if slot not in ready_by_slot]
    deadline_rows = []
    for slot in range(first_slot, math.ceil((offset + audio_end - origin - EPS) / frame_sec)):
        deadline = max(origin, origin + slot * frame_sec - offset)
        ready = ready_by_slot.get(slot)
        deadline_rows.append({
            "pts_ms": round(slot * frame_sec * 1000, 3),
            "deadline": deadline, "ready": ready,
            "late_ms": None if ready is None else max(0.0, (ready - deadline) * 1000),
        })
    grace = model.deadline_grace_ms
    late = [r for r in deadline_rows if r["ready"] is None or r["late_ms"] > grace + EPS]
    frame_schedule = sorted((e["t"] + model.decode_delay_ms / 1000, e["pts_ms"] / 1000, e["index"]) for e in frames)
    pcm_schedule = sorted((e["t"], e["duration_sec"]) for e in pcm)
    available_pts, available_ids = [], {}
    fi = pi = 0
    received_pcm = 0.0
    previous_id = object()
    held_since = origin
    holds = []
    samples = []
    initial_video = initial_pcm = None
    # Sample the media clock at the source's 20fps cadence. Normal holds of
    # one source-frame duration are expected; only excess is freeze risk.
    for tick in range(max(1, math.ceil((audio_end - origin - EPS) / frame_sec))):
        now = origin + tick * frame_sec
        target = offset + now - origin
        while fi < len(frame_schedule) and frame_schedule[fi][0] <= now + EPS:
            _, pts, index = frame_schedule[fi]
            if pts not in available_ids:
                insort(available_pts, pts)
            available_ids[pts] = index
            fi += 1
        while pi < len(pcm_schedule) and pcm_schedule[pi][0] <= now + EPS:
            received_pcm += pcm_schedule[pi][1]
            pi += 1
        i = bisect_right(available_pts, target + EPS) - 1
        selected = available_ids[available_pts[max(0, i)]] if available_pts else None
        if selected != previous_id:
            if tick:
                holds.append({"index": previous_id, "start": held_since, "end": now,
                              "excess_ms": max(0.0, (now - held_since - frame_sec) * 1000)})
            held_since, previous_id = now, selected
        video_margin = _contiguous_margin(available_pts, target, frame_sec)
        audio_margin = received_pcm - min(duration, max(0.0, now - origin))
        if initial_video is None:
            initial_video, initial_pcm = video_margin, received_pcm
        samples.append({"t": now, "target_pts_ms": target * 1000,
                        "video_buffer_ms": video_margin * 1000,
                        "pcm_supply_margin_ms": audio_margin * 1000,
                        "drawn_index": selected})
    holds.append({"index": previous_id, "start": held_since, "end": audio_end,
                  "excess_ms": max(0.0, (audio_end - held_since - frame_sec) * 1000)})
    speech_pts = sorted({e["pts_ms"] / 1000 for e in frames if offset - frame_sec <= e["pts_ms"] / 1000 < offset + duration})
    max_gap = max((b - a for a, b in zip(speech_pts, speech_pts[1:])), default=0.0)
    arrival_gap = max((b["t"] - a["t"] for a, b in zip(frames_in_arrival_order, frames_in_arrival_order[1:])), default=0.0)
    gap_ms = sum(g["duration_ms"] for g in playback["gaps"])
    interrupted = [e for e in events if e.get("kind") == "message" and e["t"] >= start["t"]
                   and e["message"].get("type") in {"cut_audio", "interrupt", "avatar_stopped", "error", "avatar_error"}]
    capture_end = max(e["t"] for e in events if "t" in e)
    complete_capture = capture_end >= audio_end - EPS
    bot_done = any(e.get("message", {}).get("type") == "bot_done" for e in events)
    capture_errors = [e for e in events if e.get("kind") == "capture_end" and e.get("reason") == "error"]
    report.update({
        "valid": not interrupted and not capture_errors and not off_grid and complete_capture and bot_done,
        "capture_complete": complete_capture, "bot_done_observed": bot_done,
        "interrupt_or_error_count": len(interrupted) + len(capture_errors),
        "audio": {k: v for k, v in playback.items() if k != "segments"},
        "audio_segments": playback["segments"],
        "initial_video_buffer_ms": initial_video * 1000,
        "initial_pcm_buffer_ms": initial_pcm * 1000,
        "min_video_buffer_ms": min(s["video_buffer_ms"] for s in samples),
        "min_pcm_supply_margin_ms": min(s["pcm_supply_margin_ms"] for s in samples),
        "audio_supply_gap_count": len(playback["gaps"]),
        "audio_supply_gap_total_ms": gap_ms,
        "audio_supply_gap_max_ms": max((g["duration_ms"] for g in playback["gaps"]), default=0.0),
        "audio_video_epoch_drift_ms": gap_ms,
        "video_deadline_late_or_missing_count": len(late),
        "video_deadline_max_lateness_ms": max((r["late_ms"] for r in deadline_rows if r["late_ms"] is not None), default=0.0),
        "video_missing_content_frames": len(missing_content),
        "video_covers_all_audio_content": not missing_content and duration > 0,
        "video_covers_full_playback_clock": all(r["ready"] is not None for r in deadline_rows),
        "video_pts_backwards_count": backwards, "video_duplicate_indices": duplicate_indices,
        "video_duplicate_pts": duplicate_pts, "video_pts_off_grid_count": off_grid,
        "video_unknown_run_id_frames": sum(e.get("run_id") is None for e in frames),
        "max_media_frame_gap_ms": max_gap * 1000,
        "max_arrival_gap_ms_diagnostic_only": arrival_gap * 1000,
        "freeze_risk_excess_max_ms": max(h["excess_ms"] for h in holds),
        "freeze_risk_excess_total_ms": sum(h["excess_ms"] for h in holds),
        "freeze_risk_events": [h for h in holds if h["excess_ms"] > EPS],
        "deadline_failures": late, "buffer_samples": samples,
    })
    report["supply_check_passed"] = bool(report["valid"] and not late and not backwards
                                          and not duplicate_indices and not duplicate_pts and gap_ms < 1)
    return report


def load_trace(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def analyze_idle_supply(events):
    """Measure generated idle media against wall time, without audio-model assumptions."""
    frames = [e for e in events if e.get("kind") == "frame"]
    if len(frames) < 2:
        return {"valid": False, "reason": "fewer than two video frames"}
    first, last = frames[0], frames[-1]
    wall = last["t"] - first["t"]
    media = (last["pts_ms"] - first["pts_ms"]) / 1000
    gaps = sorted(((b["t"] - a["t"]) * 1000 for a, b in zip(frames, frames[1:])))
    return {
        "valid": wall > 0 and media > 0,
        "frames": len(frames), "wall_sec": wall, "media_sec": media,
        "supply_ratio": media / wall if wall > 0 else None,
        "arrival_gap_p95_ms": gaps[min(len(gaps) - 1, int(.95 * len(gaps)))],
        "arrival_gap_max_ms": gaps[-1],
        "first_index": first["index"], "last_index": last["index"],
    }


def save_report(path, events, model):
    report = analyze(events, model)
    Path(path).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    concise = {k: v for k, v in report.items() if k not in {
        "audio", "audio_segments", "deadline_failures", "buffer_samples", "freeze_risk_events", "limitations",
    }}
    print(json.dumps(concise, ensure_ascii=False), flush=True)
    return report


async def collect(args, model):
    import websockets  # Optional dependency, imported only on explicit collect.

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    events, pcm_hash = [], hashlib.sha256()
    cumulative_pcm = 0.0
    current_run = None
    pump = None
    fields = urlsplit(args.url)
    query = dict(parse_qsl(fields.query))
    query["lang"] = args.lang
    url = urlunsplit((fields.scheme, fields.netloc, fields.path, urlencode(query), fields.fragment))
    started = time.monotonic()
    trace_path = Path(str(output) + ".events.jsonl")
    with trace_path.open("w") as trace:
        def record(event):
            event.setdefault("t", time.monotonic())
            event["elapsed_ms"] = (event["t"] - started) * 1000
            events.append(event)
            trace.write(json.dumps(event, ensure_ascii=False) + "\n")
            trace.flush()

        record({"kind": "meta", "label": args.label, "lang": args.lang,
                "player_model": asdict(model), "receiver_host": fields.hostname,
                "input_kind": "voice" if args.input_wav else "idle" if args.idle_seconds else "text"})
        try:
            async with websockets.connect(url, max_size=32 << 20, close_timeout=5) as ws:
                hello = json.loads(await asyncio.wait_for(ws.recv(), timeout=10))
                record({"kind": "message", "message": hello})
                if hello.get("type") != "hello":
                    raise RuntimeError("server did not accept the benchmark session")
                if args.input_wav:
                    with wave.open(args.input_wav) as wav:
                        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
                            raise ValueError("input WAV must already be 16kHz mono int16")
                        voice = wav.readframes(wav.getnframes())

                    async def send_voice():
                        raw = bytes(12800) + voice + bytes(64000)
                        input_start = time.monotonic()
                        record({"kind": "input_plan", "t": input_start,
                                "planned_speech_end": input_start + 0.4 + len(voice) / 32000})
                        for n, pos in enumerate(range(0, len(raw), 2560)):
                            await ws.send(raw[pos:pos + 2560].ljust(2560, b"\0"))
                            record({"kind": "input_block", "sample_offset": pos // 2,
                                    "sample_count": 1280})
                            await asyncio.sleep(max(0, input_start + (n + 1) * 0.08 - time.monotonic()))
                    pump = asyncio.create_task(send_voice())
                elif not args.idle_seconds:
                    message = {"type": "text", "text": args.prompt}
                    await ws.send(json.dumps(message, ensure_ascii=False))
                    record({"kind": "submitted", "message": message})
                reason = "timeout"
                while time.monotonic() - started < args.timeout:
                    if pump and pump.done() and pump.exception() is not None:
                        raise pump.exception()
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=0.5)
                    except asyncio.TimeoutError:
                        raw = None
                    now = time.monotonic()
                    if isinstance(raw, bytes):
                        if raw.startswith(b"AVF1"):
                            record(unpack_frame(raw, now, current_run))
                        else:
                            record({"kind": "unexpected_binary", "t": now, "bytes": len(raw)})
                    elif raw is not None:
                        message = json.loads(raw)
                        kind = message.get("type")
                        if message.get("run_id"):
                            current_run = message["run_id"]
                        if kind == "pcm":
                            pcm = base64.b64decode(message["data"], validate=True)
                            sr = int(message.get("sr") or 24000)
                            if len(pcm) % 2 or sr <= 0:
                                raise ValueError("invalid PCM alignment/sample rate")
                            duration = len(pcm) / 2 / sr
                            cumulative_pcm += duration
                            pcm_hash.update(pcm)
                            record({"kind": "pcm", "t": now, "received_monotonic": now,
                                    "bytes": len(pcm), "sr": sr, "duration_sec": duration,
                                    "cumulative_sec": cumulative_pcm,
                                    "backchannel": bool(message.get("backchannel"))})
                        else:
                            record({"kind": "message", "t": now, "message": message})
                    if args.idle_seconds and now - started >= args.idle_seconds:
                        reason = "idle_interval_complete"
                        break
                    if any(e.get("message", {}).get("type") == "bot_done" for e in events):
                        playback = replay_audio(events, model, as_of=now)
                        if playback.get("audio_end") and now >= playback["audio_end"] + args.tail_sec:
                            reason = "simulated_playback_drained"
                            await ws.send(json.dumps({"type": "playback_done"}))
                            break
                record({"kind": "capture_end", "reason": reason, "pcm_sha256": pcm_hash.hexdigest()})
        except Exception as exc:
            record({"kind": "capture_end", "reason": "error", "error_type": type(exc).__name__, "error": str(exc)})
            raise
        finally:
            if pump:
                pump.cancel()
                await asyncio.gather(pump, return_exceptions=True)
            if args.idle_seconds:
                Path(str(output) + ".summary.json").write_text(
                    json.dumps(analyze_idle_supply(events), ensure_ascii=False, indent=2) + "\n")
                print(json.dumps(analyze_idle_supply(events), ensure_ascii=False), flush=True)
            else:
                save_report(Path(str(output) + ".summary.json"), events, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("analyze", "collect"):
        p = sub.add_parser(command)
        p.add_argument("--output", required=True, help="report path for analyze; file prefix for collect")
        p.add_argument("--decode-delay-ms", type=float, default=0.0)
        p.add_argument("--deadline-grace-ms", type=float, default=20.0)
        p.add_argument("--relay", action="store_true", help="mirror frontend trycloudflare/lhr gating")
        if command == "analyze":
            p.add_argument("--trace", required=True)
        else:
            p.add_argument("--url", default="ws://127.0.0.1:8000/ws")
            p.add_argument("--lang", choices=("hi", "zh"), default="hi")
            p.add_argument("--label", required=True, help="e.g. whole_sentence or natural_phrase")
            inputs = p.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--prompt")
            inputs.add_argument("--input-wav")
            inputs.add_argument("--idle-seconds", type=float)
            p.add_argument("--timeout", type=float, default=90)
            p.add_argument("--tail-sec", type=float, default=0.5)
    args = parser.parse_args()
    if args.decode_delay_ms < 0 or args.deadline_grace_ms < 0:
        parser.error("delay and grace must be nonnegative")
    model = PlayerModel(
        decode_delay_ms=args.decode_delay_ms, deadline_grace_ms=args.deadline_grace_ms,
        lips_lookahead_sec=1.25 if args.relay else 0.95,
        lips_timeout_sec=3.5 if args.relay else 2.8,
    )
    if args.command == "analyze":
        save_report(args.output, load_trace(args.trace), model)
    else:
        asyncio.run(collect(args, model))


if __name__ == "__main__":
    main()
