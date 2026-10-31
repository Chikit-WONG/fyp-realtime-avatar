"""Measure precomputed pictures that reach the browser after a confirmed interruption.

Usage: python -m benchmark.r13_commit_window JOB_DIRECTORY [--out REPORT.json]
Uses a finished, source-stamped capture and its reviewed call identities.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median

from .r13_handoff import align, frame_time


def picture(event):
    return event["run"], event["generation"], event["index"]


def audit_call(row, browser, trace):
    if not row.get("accepted") or not row.get("genuine_barge"):
        return {"usable": False, "reason": "no verified spoken interruption"}
    barge = row["barge"]
    turn = barge["old_trace_turn"]
    notice = barge["interrupt_message_ms"]
    opens = [e for e in trace if e["stage"] == "playback_open" and e["turn"] == turn]
    if len(opens) != 1:
        return {"usable": False, "reason": "old playback opening ambiguous"}
    opened = opens[0]
    following = [e["mono_ns"] for e in trace if e["stage"] == "playback_open"
                 and e["run"] == opened["run"] and e["mono_ns"] > opened["mono_ns"]]
    if not following:
        return {"usable": False, "reason": "no subsequent playback opening"}
    retirements = [e for e in trace if e["stage"] == "speech_retiring"
                   and opened["mono_ns"] <= e["mono_ns"] < min(following)]
    if len(retirements) != 1:
        return {"usable": False, "reason": "retirement not uniquely attributable"}
    server_cut = retirements[0]["mono_ns"]
    sent = [e for e in trace if e["stage"] == "emitted" and e["mono_ns"] <= server_cut]
    head = max(sent, key=lambda e: e["mono_ns"], default=None)
    if head is None or head.get("turn") != turn or head["run"] != opened["run"]:
        return {"usable": False, "reason": "cut does not follow the measured turn"}
    ready = {picture(e): e for e in trace if e["stage"] == "source" and
             e["run"] == head["run"] and e["generation"] == head["generation"] and
             e["mono_ns"] <= server_cut and e["index"] > head["index"]}
    lead = [e["pts_ms"] - head["source_pts_ms"] for e in ready.values()]
    later_turns = [t for t in row["turns"] if t.get("input_start_ms") is not None
                   and t["input_start_ms"] >= barge["scheduled_start_ms"]]
    until = later_turns[0].get("first_attributed_ms") if later_turns else None
    if until is None or notice is None or until <= notice:
        return {"usable": False, "reason": "replacement picture could not be attributed"}
    joined, _ = align(browser["frames"], trace)
    period = [(frame_time(f), e) for f, e in joined if notice <= frame_time(f) < until]
    if not period or any(e is None for _, e in period):
        return {"usable": False, "reason": "missing presented identities after interrupt notice"}
    reused = [(t, e) for t, e in period if picture(e) in ready and e["mono_ns"] >= server_cut]
    exit_step = None
    if reused:
        last_time, previous = reused[-1]
        later = next(((t, e) for t, e in period if t > last_time and picture(e) not in ready), None)
        if later:
            next_time, following = later
            same_generation = picture(previous)[:2] == picture(following)[:2]
            exit_step = {
                "before_index": previous["index"], "after_index": following["index"],
                "same_run_generation": same_generation,
                "next_display_gap_ms": round(next_time - last_time, 1),
                "source_step_ms": round(following["source_pts_ms"] - previous["source_pts_ms"], 1)
                                  if same_generation else None,
            }
    return {
        "usable": True,
        "observed_ahead_frames": len(ready),
        "observed_ahead_span_ms": round(max(lead, default=0), 1),
        "distinct_precomputed_pictures_presented_after_notice": len({picture(e) for _, e in reused}),
        "latest_precomputed_presentation_after_notice_ms":
            round(reused[-1][0] - notice, 1) if reused else None,
        "precomputed_presentations_by_transport_mode": dict(Counter(e["mode"] for _, e in reused)),
        "first_picture_after_precomputed_tail": exit_step,
        "spoken_to_interrupt_notice_s": barge["spoken_to_interrupt_notice_s"],
        "spoken_to_first_distinct_after_old_picture_s": barge["spoken_to_next_distinct_picture_s"],
    }


def report(job):
    review = job / "review"
    calls = json.loads((review / "calls.json").read_text(encoding="utf-8"))
    result = {}
    for arm, phases in calls.items():
        with gzip.open(job / arm / "trace.jsonl.gz", "rt", encoding="utf-8") as stream:
            trace = [json.loads(line) for line in stream]
        measures = result[arm] = {}
        for tag, row in phases.items():
            if tag == "warmup":
                continue
            originals = sorted((job / arm / "captures" / tag).glob("[0-9]*.json"))
            if len(originals) != 1:
                measures[tag] = {"usable": False, "reason": "no unique recording"}
                continue
            data = json.loads(originals[0].read_text(encoding="utf-8"))
            measures[tag] = audit_call(row, data, trace)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    measures = report(args.job)
    output = args.out or args.job / "review" / "commit-window.json"
    output.write_text(json.dumps(measures, indent=2) + "\n", encoding="utf-8")
    for arm, rows in measures.items():
        values = [r for tag, r in rows.items() if tag.startswith("pair-") and r.get("usable")]
        print(arm, "formal:", len(values), "median precomputed frames later visible:",
              median(r["distinct_precomputed_pictures_presented_after_notice"] for r in values)
              if values else None)


if __name__ == "__main__":
    main()
