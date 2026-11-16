"""Join one Native browser session with its isolated DH_AV_TRACE engine log."""

from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path


def key(run: str, index: int) -> tuple[int, int]:
    return zlib.crc32(run.encode()) & 0xFFFF, index


def display_continuity(frames: list[dict]) -> dict:
    """Audit every browser presentation after the first valid AVF1 frame."""
    first = next((i for i, frame in enumerate(frames) if frame.get("marker")), None)
    displayed = frames[first:] if first is not None else []
    gaps = []
    verified_gaps = []
    missed_callbacks = 0
    complete = bool(displayed)
    for left, right in zip(displayed, displayed[1:]):
        left_at, right_at = left.get("expectedDisplayTime"), right.get("expectedDisplayTime")
        left_count, right_count = left.get("presentedFrames"), right.get("presentedFrames")
        if not all(isinstance(value, (int, float)) for value in
                   (left_at, right_at, left_count, right_count)):
            complete = False
            continue
        if right_count <= left_count or right_at <= left_at:
            complete = False
        missed_callbacks += max(0, right_count - left_count - 1)
        gap = right_at - left_at
        gaps.append(gap)
        if right_count == left_count + 1:
            verified_gaps.append(gap)
        if not right.get("marker"):
            complete = False
    if len(displayed) < 2 or missed_callbacks:
        complete = False
    maximum = round(max(verified_gaps), 2) if verified_gaps else None
    confirmed_stalls = sum(gap > 100 for gap in verified_gaps)
    content_diffs = [frame.get("contentDiffMean") for frame in displayed[1:]
                     if isinstance(frame.get("contentDiffMean"), (int, float))]
    return {
        "status": "fail" if confirmed_stalls else "not_verified" if not complete else "pass",
        "measured_gaps": len(verified_gaps), "max_gap_ms": maximum,
        "gaps_over_100_ms": confirmed_stalls,
        "callback_max_gap_ms": round(max(gaps), 2) if gaps else None,
        "missed_callback_frames": missed_callbacks,
        "first_valid_frame_index": first,
        "content_pairs_measured": len(content_diffs),
        "identical_content_pairs": sum(value == 0 for value in content_diffs),
        "content_motion_status": "sampled_only" if len(content_diffs) == len(displayed) - 1
                                 and content_diffs else "not_verified",
    }


def analyze(session: dict, log_lines: list[str]) -> dict:
    events = []
    for line in log_lines:
        _, separator, payload = line.partition("avtrace ")
        if separator:
            events.append(json.loads(payload))
    source = {key(event["run"], event["index"]) for event in events
              if event.get("stage") == "source" and event.get("run") is not None}
    emitted = {key(event["run"], event["index"]): event for event in events
               if event.get("stage") == "emitted" and event.get("run") is not None}
    frames = session.get("browser", {}).get("frames", [])
    missing_marker = sum(frame.get("marker") is None for frame in frames)
    missing_source = 0
    missing_emitted = 0
    duplicates = []
    seen = set()
    for frame in frames:
        marker = frame.get("marker")
        if marker is None:
            continue
        identity = (marker["runCode"], marker["index"])
        missing_source += identity not in source
        missing_emitted += identity not in emitted
        if identity in seen:
            duplicates.append(frame["atMs"])
        seen.add(identity)
    complete = bool(frames) and not (missing_marker or missing_source or missing_emitted)
    turn_results = []
    turns = session.get("turns", [])
    for index, turn in enumerate(turns):
        start = turn["input"]["start"]
        end = turns[index + 1]["input"]["start"] if index + 1 < len(turns) else float("inf")
        asr = next((event["at"] for event in turn.get("events", [])
                    if event["type"] == "asr_final"), None)
        bot_done = next((event["at"] for event in turn.get("events", [])
                         if event["type"] == "bot_done"), end)
        first_reply = None
        if asr is not None:
            for frame in frames:
                if not (asr <= frame["atMs"] < end) or not frame.get("marker"):
                    continue
                identity = (frame["marker"]["runCode"], frame["marker"]["index"])
                if emitted.get(identity, {}).get("mode") == "sync":
                    first_reply = frame["atMs"]
                    break
        reply_frames = [frame for frame in frames if asr is not None
                        and asr <= frame["atMs"] <= bot_done]
        gaps = [right["atMs"] - left["atMs"]
                for left, right in zip(reply_frames, reply_frames[1:])]
        turn_results.append({
            "first_video_ms": round(first_reply - turn["input"]["speechEnd"])
            if first_reply is not None and first_reply >= turn["input"]["speechEnd"] else None,
            "video_stalls": sum(gap > 150 for gap in gaps) if reply_frames else None,
            "duplicate_avf1_frames": sum(start <= at < end for at in duplicates),
        })
    continuity = display_continuity(frames)
    if not complete and continuity["status"] != "fail":
        continuity["status"] = "not_verified"
    return {"trace_complete": complete, "display_continuity": continuity,
            "av_sync": {"status": "not_verified",
                        "reason": "No shared source audio/video content timestamp is available at browser playback."},
            "displayed_frames": len(frames),
            "unreadable_frames": missing_marker, "missing_source": missing_source,
            "missing_emitted": missing_emitted, "duplicate_frames": len(duplicates),
            "turns": turn_results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session_evidence", type=Path)
    parser.add_argument("server_log", type=Path, help="isolated engine log for this session")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    session = json.loads(args.session_evidence.read_text())
    result = analyze(session, args.server_log.read_text().splitlines())
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"trace_complete={result['trace_complete']} frames={result['displayed_frames']}")
    return 0 if result["trace_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
