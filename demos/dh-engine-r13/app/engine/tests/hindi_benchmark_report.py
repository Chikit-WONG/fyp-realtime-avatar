"""Aggregate verified browser evidence for the fixed Hindi benchmark corpus.

Evidence is produced by a platform-session browser runner, not by the direct
engine WebSocket probes. Missing measurements remain missing in the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_MODE = {
    "language": "hi",
    "transport": "native",
    "session": "platform",
    "receiver": "browser",
    "input": "natural_microphone",
    "speaker_verification": True,
}
LATENCIES = ("first_audio_ms", "first_video_ms", "end_of_speech_to_first_audio_ms")
COUNTS = ("audio_stalls", "video_stalls", "duplicate_avf1_frames")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * fraction
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * (rank - lower), 2)


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0


def _video_displayed(evidence: dict, evidence_dir: Path, measurements: dict) -> bool:
    if evidence.get("video_displayed") is True or _number(measurements.get("first_video_ms")):
        return True
    name = evidence.get("session_evidence_file")
    if not isinstance(name, str) or Path(name).name != name:
        return False
    path = evidence_dir / name
    if not path.is_file():
        return False
    session = json.loads(path.read_text())
    turns = session.get("turns") or []
    index = evidence.get("turn_index", 0) - 1
    if not isinstance(index, int) or index < 0 or index >= len(turns):
        return False
    start = (turns[index].get("input") or {}).get("start")
    if not _number(start):
        return False
    end = ((turns[index + 1].get("input") or {}).get("start")
           if index + 1 < len(turns) else float("inf"))
    return any(start <= frame.get("atMs", -1) < end
               for frame in (session.get("browser") or {}).get("frames") or [])


def build_report(manifest_path: Path, evidence_dir: Path, server: str, turns_path: Path | None = None) -> dict:
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    if manifest.get("schema") != "hindi-native-benchmark/v1":
        raise ValueError("unsupported Hindi benchmark manifest schema")
    legacy_ids = list(manifest["legacy_corpus"]["case_ids"])
    snorbyte_ids = [case["id"] for case in manifest["snorbyte"]["cases"]]
    ids = legacy_ids + snorbyte_ids
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("manifest must contain unique case IDs")
    if any(not isinstance(case_id, str) or not case_id or Path(case_id).name != case_id for case_id in ids):
        raise ValueError("case IDs must be safe file names")
    turns_path = turns_path or manifest_path.with_name("turns.json")
    raw_turns = turns_path.read_bytes()
    turns = json.loads(raw_turns)
    if turns.get("schema") != "hindi-native-derived-turns/v1":
        raise ValueError("unsupported Hindi derived turns schema")
    manifest_hash = hashlib.sha256(raw_manifest).hexdigest()
    if turns.get("benchmark_manifest_sha256") != manifest_hash:
        raise ValueError("turns manifest hash mismatch")
    by_recording = {case_id: [] for case_id in snorbyte_ids}
    for turn in turns["turns"]:
        recording_id = turn["recording_id"]
        if recording_id not in by_recording:
            raise ValueError(f"unknown Snorbyte recording: {recording_id}")
        by_recording[recording_id].append(turn)
    if any(not turns_for_case for turns_for_case in by_recording.values()):
        raise ValueError("each Snorbyte recording needs at least one derived turn")
    expected = [(case_id, case_id, "legacy", None) for case_id in legacy_ids]
    expected.extend(
        (turn["id"], case_id, "snorbyte", turn["review_status"])
        for case_id in snorbyte_ids for turn in by_recording[case_id]
    )
    evidence_ids = [item[0] for item in expected]
    if len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("benchmark turn IDs must be unique")
    if any(not isinstance(item_id, str) or not item_id or Path(item_id).name != item_id for item_id in evidence_ids):
        raise ValueError("benchmark turn IDs must be safe file names")
    results = []
    failed_recordings = set()
    for item_id, case_id, source, review_status in expected:
        path = evidence_dir / f"{item_id}.json"
        if not path.is_file():
            results.append({"id": item_id, "case_id": case_id, "source": source,
                            "review_status": review_status, "status": "missing_evidence",
                            "problems": ["browser evidence file missing"]})
            continue
        evidence = json.loads(path.read_text())
        turn = evidence.get("turn") or {}
        problems = []
        if evidence.get("case_id") != item_id:
            problems.append("case_id mismatch")
        if evidence.get("server") != server:
            problems.append("server mismatch")
        for key, required_value in REQUIRED_MODE.items():
            if evidence.get("mode", {}).get(key) != required_value:
                problems.append(f"mode.{key} must be {required_value!r}")
        if evidence.get("browser_connected") is not True:
            problems.append("browser connection not verified")
        if evidence.get("status") not in ("recorded", "failed"):
            problems.append("browser case outcome missing")
        if evidence.get("platform_session_deleted") is not True:
            problems.append("platform session deletion not verified")
        if evidence.get("resource_released") is not True:
            problems.append("engine slot release not verified")
        if problems:
            results.append({"id": item_id, "case_id": case_id, "source": source,
                            "review_status": review_status, "status": "invalid_evidence",
                            "problems": problems, "raw_evidence": evidence})
            continue
        if case_id in failed_recordings and not turn.get("input"):
            results.append({"id": item_id, "case_id": case_id, "source": source,
                            "review_status": review_status,
                            "status": "skipped_after_prior_failure",
                            "problems": ["prior turn ended the source session"],
                            "raw_evidence": evidence})
            continue
        prior_turn_succeeded = (
            evidence["status"] == "failed" and turn.get("status") != "failed" and
            _number((turn.get("measurements") or {}).get("first_audio_ms")) and
            any(event.get("type") == "bot_done" for event in turn.get("events") or [])
        )
        if evidence["status"] == "failed" and not prior_turn_succeeded:
            failed_recordings.add(case_id)
            results.append({"id": item_id, "case_id": case_id, "source": source,
                            "review_status": review_status, "status": "product_failure",
                            "problems": [evidence.get("error") or "browser case failed"],
                            "raw_evidence": evidence})
            continue
        measurements = evidence.get("measurements") or {}
        missing = [key for key in LATENCIES + COUNTS if not _number(measurements.get(key))]
        video_displayed = _video_displayed(evidence, evidence_dir, measurements)
        trace_complete = evidence.get("avf1_index_trace_complete") is True
        problems = [f"missing or invalid measurements.{key}" for key in missing]
        if video_displayed and not trace_complete:
            problems.append("AVF1 source-to-browser trace incomplete")
        if video_displayed and not _number(measurements.get("duplicate_avf1_frames")):
            problems.append("AVF1 duplicate count missing")
        no_reply_video = (
            video_displayed and trace_complete and
            not _number(measurements.get("first_video_ms")) and
            all(_number(measurements.get(key)) for key in LATENCIES + COUNTS
                if key != "first_video_ms") and
            any(event.get("type") == "bot_done" for event in turn.get("events") or [])
        )
        if no_reply_video:
            results.append({"id": item_id, "case_id": case_id, "source": source,
                            "review_status": review_status, "status": "product_failure",
                            "failure_reason": "no_reply_video",
                            "problems": ["reply audio received but no reply video frame"],
                            "measurements": measurements, "raw_evidence": evidence})
            continue
        results.append({"id": item_id, "case_id": case_id, "source": source,
                        "review_status": review_status,
                        "status": "success" if not problems else "partial_evidence",
                        "problems": problems, "measurements": measurements,
                        "raw_evidence": evidence})

    successful = [result for result in results if result["status"] in ("success", "partial_evidence")]
    failures = [result for result in results if result["status"] == "product_failure"]
    valid = successful + failures
    skipped = [result for result in results if result["status"] == "skipped_after_prior_failure"]
    accounted = valid + skipped
    measured = [result for result in successful
                if any(_number(result["measurements"].get(key)) for key in LATENCIES + COUNTS)]
    verified = [result for result in results if result["status"] == "success"]
    covered_cases = {case_id for case_id in ids if all(
        result in accounted for result in results if result["case_id"] == case_id
    )}
    successful_cases = {case_id for case_id in ids if all(
        result in successful for result in results if result["case_id"] == case_id
    )}
    verified_cases = {case_id for case_id in ids if all(
        result in verified for result in results if result["case_id"] == case_id
    )}
    performance_cases = {case_id for case_id in ids if all(
        result in measured
        for result in results if result["case_id"] == case_id
    )}
    metrics = {}
    for key in LATENCIES + COUNTS:
        values = [result["measurements"][key] for result in measured
                  if _number(result["measurements"].get(key))]
        metrics[key] = {
            "measured_turns": len(values),
            "coverage": round(len(values) / len(expected), 4),
            "missing_turns": len(expected) - len(values),
            "p50": percentile(values, 0.5),
            "p95": percentile(values, 0.95),
        }
        if key in COUNTS:
            metrics[key]["total"] = sum(values) if values else None
    trace_missing = any(
        "AVF1 source-to-browser trace incomplete" in result.get("problems", []) or
        "AVF1 duplicate count missing" in result.get("problems", [])
        for result in results
    )
    duplicate_failures = sum(
        _number(result.get("measurements", {}).get("duplicate_avf1_frames")) and
        result["measurements"]["duplicate_avf1_frames"] > 0
        for result in successful + failures if "measurements" in result
    )
    sessions = {}
    for result in results:
        evidence = result.get("raw_evidence") or {}
        name = evidence.get("session_evidence_file")
        if isinstance(name, str) and Path(name).name == name:
            path = evidence_dir / name
            if path.is_file() and name not in sessions:
                sessions[name] = json.loads(path.read_text())
    continuity = [(session.get("avf1_trace") or {}).get("display_continuity") or {}
                  for session in sessions.values()]
    continuity_statuses = [item.get("status", "not_verified") for item in continuity]
    continuity_status = ("fail" if "fail" in continuity_statuses else
                         "pass" if len(sessions) == len(ids) and continuity_statuses
                         and all(status == "pass" for status in continuity_statuses)
                         else "not_verified")
    maximum_gaps = [item["max_gap_ms"] for item in continuity
                    if _number(item.get("max_gap_ms"))]
    return {
        "schema_version": 1,
        "benchmark": "hindi-fixed",
        "status": ("executed_complete" if failures else "complete") if len(accounted) == len(expected) and not trace_missing else "incomplete",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": manifest_hash,
        "turns_sha256": hashlib.sha256(raw_turns).hexdigest(),
        "server": server,
        "expected_cases": len(ids),
        "measured_cases": len(verified_cases),
        "valid_cases": len(covered_cases),
        "successful_cases": len(successful_cases),
        "failed_cases": len(covered_cases - successful_cases),
        "performance_covered_cases": len(performance_cases),
        "expected_turns": len(expected),
        "measured_turns": len(measured),
        "fully_verified_turns": len(verified),
        "successful_turns": len(successful),
        "failed_turns": len(failures),
        "skipped_turns": len(skipped),
        "success_rate": round(len(successful) / len(valid), 4) if valid else None,
        "failure_rate": round(len(failures) / len(valid), 4) if valid else None,
        "duplicate_frame_failure_turns": duplicate_failures,
        "hard_gate_passed": False if duplicate_failures else None if trace_missing else True,
        "acceptance_status": ("fail" if duplicate_failures or continuity_status == "fail"
                              else "incomplete"),
        "display_continuity": {
            "status": continuity_status,
            "limit_ms": 100, "scope": "all browser frames after first valid AVF1 display",
            "verified_sessions": continuity_statuses.count("pass") + continuity_statuses.count("fail"),
            "expected_sessions": len(ids),
            "max_gap_ms": max(maximum_gaps) if maximum_gaps else None,
            "gaps_over_100_ms": sum(item.get("gaps_over_100_ms", 0) for item in continuity),
            "missed_callback_frames": sum(item.get("missed_callback_frames", 0) for item in continuity),
        },
        "av_sync": {
            "status": "not_verified", "p95_audio_lead_limit_ms": 45,
            "p95_video_lead_limit_ms": 125, "single_audio_lead_limit_ms": 90,
            "single_video_lead_limit_ms": 185,
            "reason": "No shared source audio/video content timestamp is available at browser playback.",
        },
        "content_motion": {
            "status": "sampled_only" if continuity and all(
                item.get("content_motion_status") == "sampled_only" for item in continuity)
                else "not_verified",
            "sampled_pairs": sum(item.get("content_pairs_measured", 0) for item in continuity),
            "identical_pairs": sum(item.get("identical_content_pairs", 0) for item in continuity),
            "description": "24x36 RGB content samples exclude the diagnostic watermark; "
                           "identical pixels indicate a static candidate, not lip-sync quality.",
        },
        "coverage": {
            "cases": round(len(covered_cases) / len(ids), 4),
            "turns": round(len(valid) / len(expected), 4),
            "valid_execution_turns": len(valid),
            "successful_turns": len(successful),
            "failed_turns": len(failures),
            "skipped_after_prior_failure": len(skipped),
            "performance_cases": round(len(performance_cases) / len(ids), 4),
            "performance_turns": round(len(measured) / len(expected), 4),
            "missing_evidence": sum(result["status"] == "missing_evidence" for result in results),
            "invalid_evidence": sum(result["status"] == "invalid_evidence" for result in results),
            "missing_avf1_trace": sum(
                "AVF1 source-to-browser trace incomplete" in result.get("problems", [])
                for result in results
            ),
            "snorbyte_unreviewed_turns": sum(result["source"] == "snorbyte" and result["review_status"] != "reviewed" for result in results),
        },
        "gold_scoring": "unreviewed Snorbyte turns excluded from EOT and ASR gold scoring",
        "metrics": metrics,
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--turns", type=Path, help="derived Snorbyte turns JSON (default: beside manifest)")
    parser.add_argument("--server", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.manifest, args.evidence_dir, args.server, args.turns)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{report['status']}: {report['valid_cases']}/{report['expected_cases']} valid cases")
    return 0 if report["status"] in ("complete", "executed_complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
