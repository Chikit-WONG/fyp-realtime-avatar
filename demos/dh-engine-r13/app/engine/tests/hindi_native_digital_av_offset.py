"""Estimate Native browser audio/video offset from matched source content.

This is a browser clock estimate only. It does not verify screen presentation,
speaker output, or physical audio/video synchronization.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import zlib
from pathlib import Path


def _percentile(values: list[float], percent: float) -> float:
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percent / 100
    low = math.floor(rank)
    high = math.ceil(rank)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def _one(events: list[dict], stage: str, turn: str) -> dict:
    found = [event for event in events if event.get("stage") == stage
             and event.get("turn") == turn]
    if len(found) != 1:
        raise ValueError(f"expected one {stage} event for turn")
    return found[0]


def analyze(source: dict, correlation: dict, session: dict, log_lines: list[str]) -> dict:
    result = {"status": "not_verified", "scope": "browser_estimated_digital_av_offset",
              "av_sync_status": "not_verified", "physical_playback_status": "not_verified"}
    try:
        turn, run = source["turn"], source["run"]
        if (correlation.get("status") != "content_matched" or
                correlation.get("turn") != turn or correlation.get("run") != run or
                correlation.get("matched_windows", 0) < 2):
            raise ValueError("PCM content match for this turn and run is missing")
        windows = [window for window in correlation["windows"]
                   if window["correlation"] >= 0.65 and window["peak_margin"] >= 0.05]
        if len(windows) < 2:
            raise ValueError("two independent PCM match windows are missing")
        scales = [window["time_scale"] for window in windows]
        offsets = [window["origin_offset_ms"] for window in windows]
        if max(scales) - min(scales) > 0.005 or max(offsets) - min(offsets) > 20:
            raise ValueError("PCM clock scale or offset varies across matched windows")
        scale = statistics.median(scales)
        receiver_zero_ms = correlation["receiver_matched_at_ms"]
        if not math.isfinite(receiver_zero_ms):
            raise ValueError("browser receiver clock estimate missing")
        blocks = source["blocks"]
        if not blocks or blocks[0]["content_start_sample"] != 0:
            raise ValueError("source PCM content sample zero is missing")
        sample_rate = source["sample_rate"]
        if sample_rate != 48_000:
            raise ValueError("source PCM sample rate does not match audio trace")
        first_rtp = blocks[0]["rtp_pts"]
        source_samples = max(block["rtp_pts"] - first_rtp
                             + block["content_end_sample"] - block["content_start_sample"]
                             for block in blocks)
        events = [json.loads(line.partition("avtrace ")[2]) for line in log_lines
                  if "avtrace " in line]
        opened = _one(events, "playback_open", turn)
        release = _one(events, "pcm_release", turn)
        if (opened.get("run") != run or opened["mono_ns"] >= release["mono_ns"] or
                abs(opened["offset_ms"] - source["pts_offset_ms"]) > 1 or
                abs(release["offset_ms"] - source["pts_offset_ms"]) > 1):
            raise ValueError("turn, run, or source PTS offset does not match playback trace")
        audio_events = sorted((event for event in events if event.get("stage") == "audio_output"),
                              key=lambda event: event["mono_ns"])
        before = [event for event in audio_events if event["mono_ns"] < release["mono_ns"]]
        if len(before) < 2 or before[-1]["rtp_pts"] - before[-2]["rtp_pts"] != 960:
            raise ValueError("audio RTP position at PCM release is not traceable")
        release_rtp = before[-1]["rtp_pts"] + 960
        first_content = next((event for event in audio_events
                              if event.get("turn") == turn and
                              event.get("content_start_sample") == 0), None)
        if (first_content is None or not first_content["rtp_pts"] <= first_rtp
                < first_content["rtp_pts"] + 960 or first_rtp < release_rtp):
            raise ValueError("source PCM sample zero does not match audio output trace")
        queued_ms = (first_rtp - release_rtp) * 1000 / sample_rate
        first_content_pts_ms = release["offset_ms"] - release["lead_ms"] + queued_ms
        source_list = [event for event in events if event.get("stage") == "source"
                       and event.get("run") == run]
        source_frames = {(event["run"], event["index"]): event for event in source_list}
        if len(source_frames) != len(source_list):
            raise ValueError("source AVF1 identity repeats within the run")
        emitted = [event for event in events if event.get("stage") == "emitted"
                   and event.get("turn") == turn and event.get("mode") == "sync"]
        run_code = zlib.crc32(run.encode()) & 0xFFFF
        if any(other != run and zlib.crc32(other.encode()) & 0xFFFF == run_code
               for other in {event.get("run") for event in events
                             if isinstance(event.get("run"), str)}):
            raise ValueError("browser AVF1 run code collides with another traced run")
        if len({event["index"] for event in emitted}) != len(emitted):
            raise ValueError("sync AVF1 identity repeats within the turn")
        displayed = {}
        for frame in session.get("browser", {}).get("frames", []):
            marker = frame.get("marker")
            if marker and marker.get("runCode") == run_code:
                displayed.setdefault(marker["index"], []).append(frame)
        offsets_ms = []
        rows = []
        excluded = {"outside_pcm_capture": 0, "missing_identity_or_display": 0}
        for event in emitted:
            identity = (run, event["index"])
            pts = event.get("source_pts_ms")
            content_ms = pts - first_content_pts_ms if isinstance(pts, (int, float)) else None
            if content_ms is None or not 0 <= content_ms <= source_samples * 1000 / sample_rate:
                excluded["outside_pcm_capture"] += 1
                continue
            source_event = source_frames.get(identity)
            frames = displayed.get(event["index"], [])
            if (source_event is None or source_event.get("pts_ms") != pts or len(frames) != 1 or
                    not isinstance(frames[0].get("expectedDisplayTime"), (int, float))):
                excluded["missing_identity_or_display"] += 1
                continue
            video_at = frames[0]["expectedDisplayTime"]
            audio_at = receiver_zero_ms + content_ms * scale
            offset = audio_at - video_at
            rows.append({"index": event["index"], "source_pts_ms": pts,
                         "video_expected_display_ms": round(video_at, 2),
                         "audio_receiver_estimate_ms": round(audio_at, 2),
                         "video_lead_estimate_ms": round(offset, 2)})
            offsets_ms.append(offset)
        if not offsets_ms:
            raise ValueError("no same-turn AVF1 frames overlap matched PCM capture")
        result.update({"status": "browser_estimate_available", "turn": turn, "run": run,
                       "mapping": {"pcm_release_rtp_pts": release_rtp,
                                   "first_content_rtp_pts": first_rtp,
                                   "queued_or_waited_ms": round(queued_ms, 2),
                                   "first_content_source_pts_ms": round(first_content_pts_ms, 2),
                                   "receiver_time_scale": round(scale, 4)},
                       "coverage": {"sync_emitted": len(emitted), "paired_frames": len(rows),
                                    "excluded": excluded},
                       "video_lead_estimate_ms": {
                           "p50": round(_percentile(offsets_ms, 50), 2),
                           "p95": round(_percentile(offsets_ms, 95), 2),
                           "min": round(min(offsets_ms), 2), "max": round(max(offsets_ms), 2)},
                       "frames": rows,
                       "limitation": "Web Audio receiver output clock and requestVideoFrameCallback expectedDisplayTime are estimates; no calibrated speaker or screen capture"})
    except (KeyError, TypeError, ValueError) as error:
        result["reason"] = str(error)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_pcm", type=Path)
    parser.add_argument("correlation", type=Path)
    parser.add_argument("session_evidence", type=Path)
    parser.add_argument("engine_log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(json.loads(args.source_pcm.read_text()),
                     json.loads(args.correlation.read_text()),
                     json.loads(args.session_evidence.read_text()),
                     args.engine_log.read_text().splitlines())
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['status']}: {result.get('reason', result.get('coverage', {}))}")


if __name__ == "__main__":
    main()
