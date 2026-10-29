"""Summarize microphone probe evidence without inventing AV acceptance."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zlib


def summarize(probe: dict) -> dict:
    if probe.get("inputs"):
        raise ValueError("Playlist evidence requires per-input reporting, not single-input latency")
    source = probe["input"]
    if source.get("transport") != "microphone_rtp" or source.get("mode") != "unmarked":
        raise ValueError("Expected unmarked microphone RTP evidence")
    start, end = source["start"], source["end"]
    if end <= start:
        raise ValueError("Invalid input interval")
    events = probe["events"]
    finals = [e for e in events if e["type"] == "asr_final" and e["at"] >= start]
    replies = [e for e in events if e["type"] == "llm_done" and e["at"] >= start]
    frames = probe["frames"]
    gaps = [b["atMs"] - a["atMs"] for a, b in zip(frames, frames[1:])]
    source_jumps = []
    for left, right in zip(frames, frames[1:]):
        a, b = left.get("marker"), right.get("marker")
        if a and b and a["runCode"] == b["runCode"] and b["index"] != a["index"] + 1:
            source_jumps.append({"at_ms": right["atMs"], "from_index": a["index"],
                                 "to_index": b["index"], "index_increment": b["index"] - a["index"]})
    audible = next((a for a in probe["audio"] if a["at"] >= end and a["rms"] >= .01), None)
    latest_metrics = {}
    for event in events:
        if event["type"] == "metrics" and event["at"] >= start:
            latest_metrics[event.get("turn_seq")] = event
    gap_details = []
    for left, right in zip(frames, frames[1:]):
        if right["atMs"] - left["atMs"] <= 100.1:
            continue
        before, after = left["atMs"], right["atMs"]
        # A missing JS callback is not proof that the video stopped displaying.
        presented = (right["presentedFrames"] - left["presentedFrames"]
                     if "presentedFrames" in left and "presentedFrames" in right else None)
        gap_details.append({
            "from_ms": before, "to_ms": after,
            "callback_gap_ms": round(after - before, 1),
            "presented_frame_increment": presented,
            "display_gap_status": "observed" if presented == 1 else "not_verified",
            "events": [e for e in events if before - 900 <= e["at"] <= after + 100
                       and (e["type"] in ("avatar_chunk", "avatar_status", "avatar_audio_start")
                            or e["type"] == "action" and e.get("name") in
                            ("USER_SPEECH_RESUME", "CANCEL_SPECULATIVE", "COMMIT"))],
            "video_receiver_stats": [s for s in probe.get("receiverStats", [])
                                     if s.get("kind", s.get("mediaType")) == "video"
                                     and before - 1000 <= s["atMs"] <= after + 1000],
        })
    return {
        "scope": "Single unmarked microphone input; WAV-end timing, not annotated speech-end timing",
        "errors": probe["errors"],
        "asr_finals": [e.get("text", "") for e in finals],
        "replies": [e.get("text", "") for e in replies],
        "finals_before_wav_end": sum(e["at"] < end for e in finals),
        "wav_end_to_audible_ms": round(audible["at"] - end, 1) if audible else None,
        "display_callbacks": len(frames),
        "max_callback_gap_ms": round(max(gaps), 1) if gaps else None,
        "callback_gaps_over_100ms": sum(g > 100.1 for g in gaps),
        "source_index_jumps": source_jumps,
        "source_jump_observation": "available" if frames and all(f.get("marker") for f in frames) else "not_verified",
        "gap_details": gap_details,
        "source_identity_status": "not_verified",
        "av_sync_status": "not_verified",
        "semantic_correctness_status": "not_verified",
        "long_conversation_status": "not_verified",
        "metrics": list(latest_metrics.values()),
    }


def summarize_playlist(probe: dict) -> dict:
    inputs = probe.get("inputs", [])
    if not inputs:
        raise ValueError("Missing playlist inputs")
    # Reuse the session-level diagnostics without treating the entire playlist
    # as one user utterance or reporting a last-input/global-first latency.
    session = summarize({**probe, "inputs": []})
    session.pop("wav_end_to_audible_ms")
    session.pop("finals_before_wav_end")
    session["scope"] = "Same-session microphone playlist; per-input WAV boundaries, not annotated speech boundaries"
    session["turns"] = []
    previous_end = float("-inf")
    for index, item in enumerate(inputs):
        start, end = item["start"], item["end"]
        if end <= start or start < previous_end:
            raise ValueError("Invalid or overlapping input intervals")
        previous_end = end
        stop = inputs[index + 1]["start"] if index + 1 < len(inputs) else probe["observationEnd"]
        events = [e for e in probe["events"] if start <= e["at"] < stop]
        finals = [e for e in events if e["type"] == "asr_final"]
        replies = [e for e in events if e["type"] == "llm_done"]
        starts = [e for e in events if e["type"] == "avatar_audio_start" and not e.get("feedback")]
        feedback = [e for e in events if e["type"] == "avatar_audio_start" and e.get("feedback")]
        unambiguous = len(finals) == len(replies) == len(starts) == 1
        audible = next((a for a in probe["audio"] if
                        max(end, starts[0]["at"]) <= a["at"] < stop and a["rms"] >= .01), None) if unambiguous else None
        first_picture = None
        if unambiguous and isinstance(starts[0].get("run_id"), str) and "pts_offset_ms" in starts[0]:
            code = zlib.crc32(starts[0]["run_id"].encode()) & 65535
            offset = starts[0]["pts_offset_ms"]
            # Select the reply's source boundary, not the first listening
            # frame displayed after avatar_audio_start. Identity/content still
            # require joining the gateway trace and captured source PCM.
            first_picture = next((f for f in probe["frames"]
                                  if start <= f["atMs"] < stop and f.get("marker")
                                  and f["marker"]["runCode"] == code
                                  and f["marker"]["index"] * 50 >= offset), None)
        session["turns"].append({
            "id": item["id"], "expected_text": item.get("text", ""),
            "speaker_id": item["speaker_id"], "kind": item.get("kind", "unspecified"),
            "asr_finals": [e.get("text", "") for e in finals],
            "replies": [e.get("text", "") for e in replies],
            "finals_before_wav_end": sum(e["at"] < end for e in finals),
            "reply_epoch_count": len(starts),
            "feedback_epoch_count": len(feedback),
            "association_status": "single_reply_epoch" if unambiguous else "ambiguous_or_missing",
            "wav_end_to_audible_ms": round(audible["at"] - end, 1) if audible else None,
            "audible_attribution_status": "threshold_only_not_content_verified",
            "wav_end_to_reply_source_frame_ms": round(first_picture["atMs"] - end, 1) if first_picture else None,
            "reply_source_frame_status": "source_boundary_observed_not_content_verified" if first_picture else "not_verified",
        })
    return session


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probes", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for path in args.probes:
        probe = json.loads(path.read_text())
        report = summarize_playlist(probe) if probe.get("inputs") else summarize(probe)
        rows.append({"file": str(path), **report})
    args.output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    for row in rows:
        print(json.dumps({k: v for k, v in row.items() if k != "metrics"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
