"""Join diagnostic AVF1 events with browser frame callback records."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from engine.av_trace import run_code


def analyze(
    server_events: list[dict], browser_frames: list[dict], *, require_agora: bool = True
) -> dict:
    sources = {(run_code(event["run"]), event["index"]): event
               for event in server_events if event["stage"] == "source"}
    emitted = {(run_code(event["run"]), event["index"]): event
               for event in server_events if event["stage"] == "emitted"}
    sent = {(run_code(event["run"]), event["index"]): event
            for event in server_events if event["stage"] == "agora_send"
            and event.get("run") is not None and event.get("index") is not None
            and event["send_code"] == 0}
    visible = [frame for frame in browser_frames if frame.get("marker")]
    keys = [(frame["marker"]["runCode"], frame["marker"]["index"])
            for frame in visible]
    gaps = [right["atMs"] - left["atMs"]
            for left, right in zip(browser_frames, browser_frames[1:])]
    return {
        "source_frames": len(sources),
        "displayed_frames": len(browser_frames),
        "unreadable": len(browser_frames) - len(visible),
        "duplicate_displayed": len(keys) - len(set(keys)),
        "missing_source": sum(key not in sources for key in keys),
        "missing_emit": sum(key not in emitted for key in keys),
        "missing_agora_send": sum(
            key not in sent or key not in emitted
            or sent[key]["rtp_pts"] != emitted[key]["rtp_pts"]
            for key in keys
        ) if require_agora else 0,
        "max_display_gap_ms": round(max(gaps, default=0)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("server_log", type=Path)
    parser.add_argument("browser_json", type=Path)
    parser.add_argument("--max-gap-ms", type=int, default=150)
    parser.add_argument("--transport", choices=("agora", "native"), default="agora")
    args = parser.parse_args()
    events = []
    for line in args.server_log.read_text().splitlines():
        _, separator, payload = line.partition("avtrace ")
        if separator:
            events.append(json.loads(payload))
    result = analyze(events, json.loads(args.browser_json.read_text()),
                     require_agora=args.transport == "agora")
    print(json.dumps(result, sort_keys=True))
    return int(any(result[key] for key in (
        "unreadable", "duplicate_displayed", "missing_source", "missing_emit",
        "missing_agora_send",
    )) or result["max_display_gap_ms"] > args.max_gap_ms)


if __name__ == "__main__":
    raise SystemExit(main())
