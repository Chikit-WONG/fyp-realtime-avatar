"""Score reviewed Hindi legacy clips from browser benchmark evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

try:
    from hindi_dialogue_corpus import character_error_rate, lattice_word_error_rate, load_manifest
except ModuleNotFoundError:
    from engine.tests.hindi_dialogue_corpus import character_error_rate, lattice_word_error_rate, load_manifest


def score(manifest_path: Path, evidence_dir: Path) -> dict:
    manifest = load_manifest(manifest_path)
    results = []
    for case in manifest["cases"]:
        case_id = case["id"]
        path = evidence_dir / f"{case_id}.json"
        result = {"id": case_id, "status": "missing_evidence", "problems": []}
        if not path.is_file():
            result["problems"].append("browser evidence file missing")
            results.append(result)
            continue
        evidence = json.loads(path.read_text())
        result["status"] = "invalid_evidence"
        if evidence.get("case_id") != case_id:
            result["problems"].append("case_id mismatch")
        if evidence.get("status") != "recorded":
            result["problems"].append("browser case not recorded successfully")
        if evidence.get("browser_connected") is not True:
            result["problems"].append("browser not connected")
        mode = evidence.get("mode") or {}
        for key, expected in (("language", "hi"), ("transport", "native"),
                              ("session", "platform"), ("receiver", "browser"),
                              ("input", "natural_microphone")):
            if mode.get(key) != expected:
                result["problems"].append(f"mode.{key} mismatch")
        turns = [evidence["turn"]] if isinstance(evidence.get("turn"), dict) else evidence.get("turns") or []
        if len(turns) != 1:
            result["problems"].append("expected one injected turn")
        if result["problems"]:
            results.append(result)
            continue
        events = turns[0].get("events") or []
        finals = [str(event.get("text") or "").strip() for event in events
                  if event.get("type") == "asr_final"]
        transcript = " ".join(text for text in finals if text)
        completed = any(event.get("type") == "bot_done" for event in events)
        result.update({"status": "scored" if transcript else "no_asr",
                       "asr_final_count": len(finals), "single_asr_final": len(finals) == 1,
                       "turn_completed": completed, "transcript": transcript,
                       "expected": case["text"]})
        if transcript:
            result["cer"] = round(character_error_rate(case["text"], transcript), 4)
            if case.get("lattice"):
                result["oiwer"] = round(lattice_word_error_rate(case["lattice"], transcript), 4)
        results.append(result)

    total = len(results)
    eligible = [item for item in results if item["status"] in ("scored", "no_asr")]
    scored = [item for item in results if item["status"] == "scored"]
    single_completed = sum(item["single_asr_final"] and item["turn_completed"] for item in eligible)
    mean = lambda values: round(sum(values) / len(values), 4) if values else None
    return {
        "schema": "hindi-native-asr-score/v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "corpus_id": manifest["corpus_id"],
        "scope": "reviewed legacy Hindi cases only; Snorbyte unreviewed turns excluded",
        "coverage": {
            "expected_cases": total,
            "valid_browser_cases": len(eligible),
            "nonempty_asr_cases": len(scored),
            "single_asr_final_cases": sum(item["single_asr_final"] for item in eligible),
            "completed_turn_cases": sum(item["turn_completed"] for item in eligible),
            "single_completed_turn_cases": single_completed,
            "nonempty_asr_rate": round(len(scored) / total, 4),
            "single_asr_final_rate": round(sum(item["single_asr_final"] for item in eligible) / total, 4),
            "completed_turn_rate": round(sum(item["turn_completed"] for item in eligible) / total, 4),
            "single_completed_turn_rate": round(single_completed / total, 4),
        },
        "scores": {
            "cer_mean": mean([item["cer"] for item in scored]),
            "oiwer_mean": mean([item["oiwer"] for item in scored if "oiwer" in item]),
            "cer_scored_cases": len(scored),
            "oiwer_scored_cases": sum("oiwer" in item for item in scored),
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="hindi-dialogue/manifest.json")
    parser.add_argument("evidence_dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = score(args.manifest, args.evidence_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"ASR {report['coverage']['nonempty_asr_cases']}/{report['coverage']['expected_cases']}; "
          f"CER {report['scores']['cer_mean']}; OIWER {report['scores']['oiwer_mean']}")
    return 0 if report["coverage"]["valid_browser_cases"] == report["coverage"]["expected_cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
