"""Compare displayed source transitions across playback modes using the same interruption window."""
import argparse
import gzip
import json
from pathlib import Path
import re

from .r13_handoff import align, frame_time


def identity(event):
    return event["run"], event["generation"]


def window(joined, start_ms, end_ms):
    """Keep missing identities and source resets separate from fast forward cuts."""
    observations = [(frame_time(f), e) for f, e in joined if start_ms <= frame_time(f) <= end_ms]
    rapid = []
    all_forward = []
    generation_changes = 0
    run_changes = 0
    reverse_steps = 0
    repeats = 0
    cross_generation_reversals = []
    for (t0, old), (t1, new) in zip(observations, observations[1:]):
        if old is None or new is None:
            continue
        changed = identity(old) != identity(new)
        generation_changes += changed
        if old['run'] != new['run']:
            run_changes += 1
            continue
        source_ms = new["source_pts_ms"] - old["source_pts_ms"]
        repeats += not changed and new["index"] == old["index"]
        reverse_steps += not changed and source_ms < 0
        if changed and source_ms < 0:
            cross_generation_reversals.append(dict(source_delta_ms=round(source_ms,3),
                display_gap_ms=round(t1-t0,3),after_notice_ms=round(t1-start_ms,3),
                source_indices=[old['index'],new['index']]))
        if source_ms > 0:
            row = {
                "source_advance_ms": round(source_ms, 3),
                "display_gap_ms": round(t1 - t0, 3),
                "after_notice_ms": round(t1 - start_ms, 3),
                "source_indices": [old["index"], new["index"]],
                "generation_changed": changed,
                "server_emit_gap_ms": (round((new["mono_ns"]-old["mono_ns"])/1e6, 3)
                                       if "mono_ns" in old and "mono_ns" in new else None),
            }
            all_forward.append(row)
            # Preserve the previous fast-cut definition as a separate metric.
            if not changed and 0 < t1 - t0 <= 100:
                rapid.append(row)
    clock = [start_ms, *[t for t, _ in observations], end_ms]
    known = [None, *[e is not None for _, e in observations], None]
    gaps = [dict(start_after_notice_ms=round(a-start_ms,3),end_after_notice_ms=round(b-start_ms,3),
                 display_gap_ms=round(b-a,3),from_identity_known=known[i],to_identity_known=known[i+1],
                 boundary=('leading' if i==0 else 'trailing' if i==len(clock)-2 else 'interior'))
            for i,(a,b) in enumerate(zip(clock,clock[1:])) if b-a>=250]
    return {
        "callback_gaps_at_least_250_ms": gaps,
        "cross_generation_reverse_steps": cross_generation_reversals,
        "duration_ms": round(end_ms - start_ms, 3),
        "callbacks": len(observations),
        "unmatched_callbacks": sum(e is None for _, e in observations),
        "max_callback_gap_ms": round(max(b-a for a, b in zip(clock, clock[1:])), 3),
        "source_generation_changes": generation_changes,
        "source_run_changes": run_changes,
        "largest_source_advance": max(all_forward, key=lambda r: r["source_advance_ms"]) if all_forward else None,
        "source_advances_at_least_500_ms": [r for r in all_forward if r["source_advance_ms"] >= 500],
        "same_run_freezes_at_least_250_ms": [r for r in all_forward if r["display_gap_ms"] >= 250],
        "reverse_source_steps": reverse_steps,
        "repeated_source_callbacks": repeats,
        "largest_source_advance_within_100_ms":
            max(rapid, key=lambda r: r["source_advance_ms"]) if rapid else None,
        "forward_cuts_at_least_500_ms": sum(r["source_advance_ms"] >= 500 for r in rapid),
    }


def report(job):
    metrics = json.loads((job / "review/metrics.json").read_text(encoding="utf8"))
    results = {}
    for arm, group in metrics.items():
        path = job / arm / "trace.jsonl.gz"
        if not path.is_file():
            results[arm] = {"unavailable": "source trace missing"}
            continue
        with gzip.open(path, "rt", encoding="utf8") as stream:
            trace = [json.loads(line) for line in stream]
        cases = results[arm] = {}
        for tag, phase in group["phases"].items():
            if tag == "warmup":
                continue
            measured = phase.get("metrics") or {}
            barge = measured.get("barge") or {}
            start = barge.get("interrupt_message_ms")
            onset = barge.get("estimated_spoken_start_ms")
            entry = cases[tag] = {"qualified": False}
            if (start is None or onset is None or start < onset - 20
                    or not barge.get("old_trace_turn") or not (phase.get("attempt") or {}).get("passed")):
                entry["reason"] = "no complete recording with a verified spoken interruption"
                continue
            candidates = [t for t in measured["turns"]
                          if t["input_start_ms"] >= barge["scheduled_start_ms"]]
            end = candidates[0].get("first_attributed_ms") if candidates else None
            if end is None or end <= start:
                entry["reason"] = "replacement reply could not be attributed"
                continue
            if not re.fullmatch(r"[0-9]{17}", measured["run"]):
                raise ValueError("Unexpected recording identifier")
            browser = json.loads((job / arm / "captures" / tag / (measured["run"] + ".json")).read_text(encoding="utf8"))
            joined, coverage = align(browser["frames"], trace)
            entry.update(qualified=True, capture_identity_coverage=coverage,
                         first_1500_ms=window(joined, start, min(start + 1500, end)),
                         until_replacement=window(joined, start, end),
                         spoken_to_interrupt_notice_s=barge.get("spoken_to_interrupt_notice_s"),
                         spoken_to_old_audio_stop_estimate_s=barge.get("spoken_to_last_old_decoded_estimate_s"))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    args = p.parse_args()
    data = report(args.job)
    (args.job / "review/display-path.json").write_text(json.dumps(data, indent=2)+"\n", encoding="utf8")
    print({a: sum(bool(r.get("qualified")) for r in cases.values() if isinstance(r, dict))
           for a, cases in data.items()})


if __name__ == "__main__":
    main()
