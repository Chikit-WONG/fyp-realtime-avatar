"""Per-gesture pass rate over repeated runs.

    python3 -m engine.tests.action_lab.passrate --sweep DIR

These prompts are fragile in a categorical way: a meaning-preserving rewrite made
the hand stop coming up at all (see the README), and a single run cannot tell a
gesture that always works from one that works two times out of three.  Repeating
every gesture and reporting "3/3 ok" is what makes a claim about the shipped set
worth something.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True)
    args = parser.parse_args(argv)
    sweep = Path(args.sweep)
    summary = sweep / "summary.json"
    if not summary.exists():
        raise SystemExit(f"{summary} not found; run the batch first")
    verdicts = json.loads(summary.read_text(encoding="utf-8"))
    grouped: dict[str, list[str]] = {}
    for entry in verdicts:
        action = entry.get("action") or ""
        grouped.setdefault(action, []).append(entry.get("verdict", "?"))
    width = max((len(name) for name in grouped), default=8)
    print(f"{'action':{width}s} {'pass':>5s}  runs")
    failures = 0
    for action in sorted(grouped):
        runs = grouped[action]
        passed = sum(1 for verdict in runs if verdict == "ok")
        if passed < len(runs):
            failures += 1
        print(f"{action:{width}s} {passed:3d}/{len(runs):<3d} {runs}")
    print()
    print(f"{len(grouped) - failures}/{len(grouped)} gestures pass every run")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
