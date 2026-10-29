"""Search candidate descriptions for one action and rank them on measured axes.

    python3 -m engine.tests.action_lab.search --spec spec.json

The spec is small JSON:

    {
      "gesture": "coverlaugh",
      "repeats": 3,
      "candidates": {"name": "one-sentence description", ...}
    }

Every candidate is wrapped exactly the way the engine wraps a gesture
(``_SHOT + text + _KEEP``) and driven through the same worker with the same
prelude, avatar and speech, so the only difference between arms is the sentence.
Each candidate is run ``repeats`` times, because a single run cannot tell a
description that always performs the action from one that does it two times in
three - the lesson that has cost the most in this lab.

Ranking is deliberately not a single number.  A candidate is only *eligible* if
every repeat performed the action (failures are silent: the avatar keeps talking
and simply does not move, which is worse than a mediocre-looking gesture).  Among
eligible candidates the axes are reported, not averaged:

* ``sharp_hold`` - mean |Laplacian| inside the hand crop over the last 40% of the
  hand-up frames (the pose, not the sweep): how legible the hand is.
* ``hold`` and ``half`` - how long the action lasts and how long the picture
  takes to come back, both in the media clock.
* ``eyes`` - seconds of sustained eyelid closure (a blink is ~0.15 s).

Nothing here ships in the image; the spec, the packages and the report all live
under the lab data root.
"""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
import logging
import statistics
from pathlib import Path
from typing import Any

import engine  # noqa: F401  - puts the Roadmap submodule on sys.path
from engine.tests.action_lab import channels as ch
from engine.tests.action_lab.arms import ARM_INDEX, REST, Arm, gesture_prompt
from engine.tests.action_lab.beforeafter import appearance_half_decay, hold_seconds
from engine.tests.action_lab.run import (
    LANDMARK_PYTHON,
    anchor_times,
    landmark_pass,
    run_arm,
)
from engine.tests.action_lab.sharpness import hand_sharpness
from engine.tests.motion_eval.replay import upload_avatar, wait_for_worker

log = logging.getLogger("action_lab.search")
DEFAULT_AVATAR = Path(__file__).resolve().parents[2] / "assets" / "avatar.jpeg"
LAB_ROOT = Path("/data/dh-engine-lab/action-lab")


def candidates_from_spec(spec: dict) -> dict[str, Arm]:
    gesture = str(spec["gesture"])
    template = ARM_INDEX[gesture][f"{gesture}_shipped"]
    arms: dict[str, Arm] = {}
    for name, text in spec["candidates"].items():
        arms[name] = replace(
            template,
            name=name,
            text=gesture_prompt(str(text)),
            control=False,
            phases=(),
            burst=None,
            skip=0,
        )
    return arms


async def run_spec(spec: dict, *, url: str, out_dir: Path) -> dict[str, Any]:
    gesture = str(spec["gesture"])
    repeats = max(1, int(spec.get("repeats", 3)))
    arms = candidates_from_spec(spec)
    await wait_for_worker(url, timeout=420.0)
    avatar = await upload_avatar(url, Path(spec.get("avatar") or DEFAULT_AVATAR))
    results: dict[str, dict[str, Any]] = {}
    for name, arm in arms.items():
        runs: list[dict[str, Any]] = []
        for repeat in range(repeats):
            label = name if repeat == 0 else f"{name}_r{repeat + 1}"
            package = await run_arm(
                arm=arm, url=url, avatar_id=avatar, out_dir=out_dir, label=label
            )
            cmd_sec, window_end = anchor_times(package)
            if (package / "signals.json").exists() or landmark_pass_is_available():
                landmark_pass(package, cmd_sec=cmd_sec, window_end_sec=window_end)
            verdict = ch.analyse_arm(
                package, action=gesture, cmd_sec=cmd_sec, window_end_sec=window_end
            )
            extra = channel_peaks(package, cmd_sec, window_end, spec.get("channels") or [])
            shot = verdict.get("shot_scale") or {}
            zoom = (
                round(shot["max"] - shot["min"], 2)
                if shot.get("min") is not None and shot.get("max") is not None
                else None
            )
            sharp = hand_sharpness(package, phase="hold")
            runs.append(
                {
                    "label": label,
                    "verdict": verdict["verdict"],
                    "reached": bool(verdict.get("missing") == []),
                    "hold": hold_seconds(package),
                    "half": appearance_half_decay(package),
                    "eyes": verdict["eyes_shut_sec"],
                    "sharp_hold": round(sharp["median"], 2) if sharp else None,
                    "channels": extra,
                    "zoom": zoom,
                    "change": round(
                        verdict["channels"]["body_change"]["peak"], 2
                    ),
                }
            )
        results[name] = summarise(name, runs)
    return {"gesture": gesture, "repeats": repeats, "candidates": results}


def channel_peaks(
    package: Path, cmd_sec: float, window_end: float, names: list[str]
) -> dict[str, float]:
    """Peak of each requested channel inside the action window.

    The first search decided on the wrong candidate because the report only
    carried the hand axes: a phrase that dropped the *laugh* looked like a strict
    improvement on paper.  A gesture's identity can live in a channel the hand
    metrics do not see, so the spec can name channels to report.
    """
    if not names:
        return {}
    signals = ch.load_signals(package / "signals.json")
    out: dict[str, float] = {}
    for name in names:
        values = [
            item[name]
            for item in signals
            if item.get(name) is not None and cmd_sec <= item["t"] <= window_end + 3.0
        ]
        out[name] = round(max(values), 3) if values else 0.0
    return out


def landmark_pass_is_available() -> bool:
    return LANDMARK_PYTHON.exists()


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def summarise(name: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    passed = [run for run in runs if run["verdict"] == "ok"]
    return {
        "name": name,
        "runs": runs,
        "pass": f"{len(passed)}/{len(runs)}",
        # A description that sometimes does nothing is worse than a mediocre
        # pose, so only a full pass is eligible to be recommended.
        "eligible": len(passed) == len(runs),
        "hold": _median([run["hold"] for run in runs if run["hold"] is not None]),
        "half": _median([run["half"] for run in runs if run["half"] is not None]),
        "eyes": _median([run["eyes"] for run in runs]),
        "sharp_hold": _median(
            [run["sharp_hold"] for run in runs if run["sharp_hold"] is not None]
        ),
        # Shot drift and how much the picture changed: for a gesture whose point
        # is the clothing or the shoulder rather than the hand, these are the axes
        # that decide, and the first two searches had to be re-analysed offline
        # to get them.
        "zoom": _median([run["zoom"] for run in runs if run["zoom"] is not None]),
        "change": _median([run["change"] for run in runs if run["change"] is not None]),
        "channels": {
            name: _median(
                [run["channels"][name] for run in runs if name in run.get("channels", {})]
            )
            for name in (runs[0].get("channels") or {})
        },
    }


def render(report: dict[str, Any]) -> str:
    channels = sorted(
        {
            name
            for entry in report["candidates"].values()
            for name in (entry.get("channels") or {})
        }
    )
    lines = [f"search: {report['gesture']} ({report['repeats']} repeats per candidate)", ""]
    extra_head = "".join(f" {name[:8]:>9s}" for name in channels)
    header = (f"{'candidate':22s} {'pass':>5s} {'hold':>6s} {'half':>6s} {'eyes':>6s} "
              f"{'sharp(hold)':>11s} {'zoom':>5s} {'change':>7s}{extra_head}")
    lines += [header, "-" * len(header)]
    ranked = sorted(
        report["candidates"].values(),
        key=lambda item: (not item["eligible"], -(item["sharp_hold"] or 0)),
    )
    for entry in ranked:
        lines.append(
            f"{entry['name']:22s} {entry['pass']:>5s} "
            f"{entry['hold'] if entry['hold'] is not None else 'n/a':>6} "
            f"{entry['half'] if entry['half'] is not None else 'n/a':>6} "
            f"{entry['eyes']:>6.2f} "
            f"{entry['sharp_hold'] if entry['sharp_hold'] is not None else 'n/a':>11} "
            f"{entry['zoom'] if entry['zoom'] is not None else 'n/a':>5} "
            f"{entry['change'] if entry['change'] is not None else 'n/a':>7}"
            + "".join(
                f" {(entry.get('channels') or {}).get(name, float('nan')):9.3f}"
                for name in channels
            )
        )
    winners = [entry for entry in ranked if entry["eligible"]]
    lines.append("")
    if not winners:
        lines.append("no candidate passed every repeat - keep the shipped wording")
    else:
        lines.append(
            "eligible: " + ", ".join(entry["name"] for entry in winners)
            + "  (highest sharp_hold first; the axes are reported, not averaged)"
        )
    return "\n".join(lines)


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:5012")
    parser.add_argument("--out", default=str(LAB_ROOT / "search"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out_dir = Path(args.out) / str(spec["gesture"])
    report = await run_spec(spec, url=args.url, out_dir=out_dir)
    print(render(report))
    (out_dir / "search-report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
