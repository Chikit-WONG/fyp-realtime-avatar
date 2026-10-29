#!/usr/bin/env python3
"""Score reviewed Hindi mid-turn holds against browser-observed COMMIT events."""

import argparse
import json
import math
from pathlib import Path


SAMPLE_RATE = 16000
EDGE_MS = 80


def validate_review(candidates, review):
    if candidates.get("schema") != "hindi-native-pause-candidates/v1":
        raise ValueError("unexpected candidate schema")
    if review.get("schema") != "hindi-native-pause-review/v1":
        raise ValueError("unexpected review schema")
    if review.get("review_kind") != "human_approved_by_user" or review.get("gold_eligible") is not True:
        raise ValueError("review is not user-approved gold")
    if review.get("legacy_manifest_sha256") != candidates.get("legacy_manifest_sha256"):
        raise ValueError("legacy manifest hash mismatch")
    if not review.get("reviewer"):
        raise ValueError("reviewer is required")
    cases = candidates.get("cases")
    if not isinstance(cases, list) or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("candidate cases missing or duplicated")
    expected = {case["id"] + ":terminal" for case in cases}
    for case in cases:
        expected.update(pause["id"] for pause in case["pauses"])
    decisions = review.get("decisions")
    if not isinstance(decisions, dict) or set(decisions) != expected:
        raise ValueError("review decision IDs do not match candidates")
    if any(value not in {"yes", "no", "unclear"} for value in decisions.values()):
        raise ValueError("invalid review decision")
    approval = review.get("approval")
    if (review.get("human_audio_listening") != "user_attested_unverified"
            or not isinstance(approval, dict)
            or not isinstance(approval.get("source_user_instruction"), str)
            or not approval["source_user_instruction"].strip()
            or approval.get("approved_decision_count") != len(expected)):
        raise ValueError("user approval provenance is incomplete")


def percentile(values, percent):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percent / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def load_sessions(paths):
    sessions = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        case_id = data.get("case_id")
        if not case_id or case_id in sessions:
            raise ValueError(f"missing or duplicate session case ID: {case_id}")
        sessions[case_id] = data
    return sessions


def observed_turn(session, duration_ms):
    if not session or not session.get("browser_connected"):
        return None
    turns = session.get("turns")
    if not isinstance(turns, list) or len(turns) != 1:
        return None
    turn = turns[0]
    source = turn.get("input", {})
    start = source.get("start")
    length = source.get("durationMs")
    events = turn.get("events")
    if not isinstance(start, (int, float)) or not isinstance(length, (int, float)) or not isinstance(events, list):
        return None
    if not math.isfinite(start) or not math.isfinite(length) or length <= 0 or length > duration_ms + 100:
        return None
    if not any(event.get("type") == "action" for event in events):
        return None
    event_times = [event.get("at") for event in events]
    if not event_times or any(not isinstance(at, (int, float)) or not math.isfinite(at)
                              for at in event_times):
        return None
    commits = []
    for event in events:
        if event.get("type") == "action" and event.get("name") == "COMMIT":
            at = event.get("at")
            if not isinstance(at, (int, float)) or not math.isfinite(at):
                return None
            commits.append(at - start)
    return {"turn": turn, "commits": commits, "input_length_ms": length,
            "last_event_ms": max(event_times) - start,
            "complete_input": abs(length - duration_ms) <= 100}


def pause_outcome(pause, commits):
    start = pause["start_sample"] * 1000 / SAMPLE_RATE
    end = pause["end_sample"] * 1000 / SAMPLE_RATE
    if any(start + EDGE_MS < commit < end - EDGE_MS for commit in commits):
        return "false_cut"
    if any(start - EDGE_MS <= commit <= end + EDGE_MS for commit in commits):
        return "ambiguous"
    return "clear"


def score(candidates, review, sessions):
    validate_review(candidates, review)
    known = {case["id"] for case in candidates["cases"]}
    ignored_session_count = len(set(sessions) - known)
    decisions = review["decisions"]
    rows = []
    terminal_waits = []
    terminal_counts = {"reviewed_complete": 0, "measured": 0, "missing": 0, "early_cut": 0}
    for case in candidates["cases"]:
        observation = observed_turn(sessions.get(case["id"]), case["duration_seconds"] * 1000)
        commits = observation["commits"] if observation else []
        case_rows = []
        for pause in case["pauses"]:
            if decisions[pause["id"]] != "yes":
                continue
            outcome = pause_outcome(pause, commits) if observation else "missing"
            if outcome == "clear":
                end_ms = pause["end_sample"] * 1000 / SAMPLE_RATE
                if (observation["input_length_ms"] < end_ms + EDGE_MS or
                        observation["last_event_ms"] < end_ms + EDGE_MS):
                    outcome = "missing"
            row = {"case_id": case["id"], "pause_id": pause["id"],
                   "duration_ms": pause["duration_ms"], "outcome": outcome}
            rows.append(row)
            case_rows.append(row)
        if decisions[case["id"] + ":terminal"] != "yes":
            continue
        terminal_counts["reviewed_complete"] += 1
        speech_end = observation["turn"]["input"].get("speechEnd") if observation else None
        start = observation["turn"]["input"]["start"] if observation else None
        valid_speech_end = (isinstance(speech_end, (int, float)) and
                            math.isfinite(speech_end) and start <= speech_end)
        early_commit = (valid_speech_end and
                        any(commit < speech_end - start for commit in commits))
        if (any(row["outcome"] in {"false_cut", "ambiguous"} for row in case_rows)
                or early_commit):
            terminal_counts["early_cut"] += 1
            continue
        wait = (observation["turn"].get("measurements", {}).get("server_speech_end_to_commit_ms")
                if observation else None)
        if (not observation or not observation["complete_input"] or not valid_speech_end or
                not commits or any(row["outcome"] == "missing" for row in case_rows) or
                not isinstance(wait, (int, float)) or not math.isfinite(wait) or wait < 0):
            terminal_counts["missing"] += 1
            continue
        terminal_waits.append(wait)
        terminal_counts["measured"] += 1

    def summary(selected):
        counts = {name: sum(row["outcome"] == name for row in selected)
                  for name in ("false_cut", "ambiguous", "missing", "clear")}
        total = len(selected)
        return {"reviewed_hold": total, **counts,
                "fcr_lower_bound": counts["false_cut"] / total if total else None,
                "fcr_upper_bound": (counts["false_cut"] + counts["ambiguous"] + counts["missing"]) / total if total else None}

    return {"schema": "hindi-pause-fcr/v1", "edge_ms": EDGE_MS,
            "ignored_nonreviewed_sessions": ignored_session_count,
            "overall": summary(rows),
            "by_duration_ms": {
                "200-499": summary([row for row in rows if row["duration_ms"] < 500]),
                "500-799": summary([row for row in rows if 500 <= row["duration_ms"] < 800]),
                "800-999": summary([row for row in rows if 800 <= row["duration_ms"] < 1000]),
                "1000+": summary([row for row in rows if row["duration_ms"] >= 1000]),
            }, "terminal": {**terminal_counts,
                             "speech_end_to_commit_ms_p50": percentile(terminal_waits, 50),
                             "speech_end_to_commit_ms_p95": percentile(terminal_waits, 95)},
            "pauses": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("sessions", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.candidates.read_text()), json.loads(args.review.read_text()),
                   load_sessions(args.sessions))
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end="")


if __name__ == "__main__":
    main()
