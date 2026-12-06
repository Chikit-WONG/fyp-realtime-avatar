"""Print one gesture's 0.34.0 arm against its 0.35.0 arm.

    python3 -m engine.tests.action_lab.beforeafter --sweep DIR [--control DIR]

Both arms run in the same batch, with speech, through the same worker, so the
only differences are the ones the change set made: the hold budget, the wrapper
text, and the fallback pose.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from engine.tests.action_lab import channels as ch
from engine.tests.action_lab.report import behaviour_line
from engine.tests.action_lab.run import anchor_times

UP_CHANNELS = ("hand_up", "hand_face", "hand_chest")


def appearance_half_decay(package: Path) -> float | None:
    """Seconds until the picture is halfway back to its pre-gesture look."""
    signals = ch.load_signals(package / "signals.json")
    ups = [
        item["t"] for item in signals if any(item.get(name) for name in UP_CHANNELS)
    ]
    if not ups:
        return None
    end = ups[-1]
    changes = [
        (item["t"], item.get("body_change"))
        for item in signals
        if item.get("body_change") is not None and item["t"] >= end
    ]
    if not changes:
        return None
    peak = max(value for _, value in changes)
    for t, value in changes:
        if value <= peak * 0.5:
            return round(t - end, 2)
    return None


def hold_seconds(package: Path) -> float | None:
    signals = ch.load_signals(package / "signals.json")
    moments = sorted(
        {item["t"] for item in signals if any(item.get(name) for name in UP_CHANNELS)}
    )
    if not moments:
        return None
    best = (0.0, None, None)
    start = previous = None
    for t in moments:
        if start is None or (previous is not None and t - previous > 0.25):
            start = t
        previous = t
        if previous - start > best[0]:
            best = (previous - start, start, previous)
    return round(best[0], 2) if best[2] is not None else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--control", required=True)
    args = parser.parse_args(argv)
    sweep = Path(args.sweep)
    control_dir = Path(args.control)
    control_cmd, control_end = anchor_times(control_dir)
    control = ch.control_thresholds(
        control_dir, cmd_sec=control_cmd, window_end_sec=control_end
    )
    rows: dict[str, dict[str, Any]] = {}
    for package in sorted(sweep.iterdir()):
        if not (package / "signals.json").exists():
            continue
        meta = json.loads((package / "meta.json").read_text(encoding="utf-8"))
        action = (meta.get("arm") or {}).get("action") or ""
        if action not in rows:
            rows[action] = {}
        what = "0.35.0" if package.name.endswith("speakarms") else "0.34.0"
        cmd, end = anchor_times(package)
        verdict = ch.analyse_arm(
            package, action=action, cmd_sec=cmd, window_end_sec=end, control=control
        )
        spread = None
        shot = verdict.get("shot_scale") or {}
        if shot.get("min") is not None and shot.get("max") is not None:
            spread = round(shot["max"] - shot["min"], 2)
        rows[action][what] = {
            "verdict": verdict["verdict"],
            "hold": hold_seconds(package),
            "eyes": verdict["eyes_shut_sec"],
            "zoom": spread,
            "half": appearance_half_decay(package),
            "score": verdict["score"],
            "detail": behaviour_line(package),
        }
    header = (
        f"{'gesture':12s} {'arm':9s} {'verdict':10s} {'hold':>6s} {'eyes':>6s} "
        f"{'zoom':>6s} {'halfdecay':>10s} {'score':>7s}"
    )
    print(header)
    print("-" * len(header))
    for action in sorted(rows):
        for what in ("0.34.0", "0.35.0"):
            entry = rows[action].get(what)
            if not entry:
                continue
            print(
                f"{action:12s} {what:9s} {entry['verdict']:10s} "
                f"{_fmt(entry['hold']):>6s} {entry['eyes']:5.2f}s "
                f"{_fmt(entry['zoom']):>6s} {_fmt(entry['half']):>10s} "
                f"{entry['score']:7.3f}"
            )
    (sweep / "beforeafter.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


def _fmt(value: Any) -> str:
    return "n/a" if value is None else f"{value:.2f}"


if __name__ == "__main__":
    raise SystemExit(main())
