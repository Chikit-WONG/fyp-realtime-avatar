"""Re-derive every verdict from the packages on disk, without the GPU.

    python3 -m engine.tests.action_lab.report --sweep /data/.../sweep1

Recording is the expensive part; judging is not.  Every arm keeps its frames and
its per-frame signals, so a threshold change or a new channel can be re-scored
over a whole sweep in seconds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any

from engine.tests.action_lab import channels as ch
from engine.tests.action_lab.run import anchor_times


# The hand model is the primary witness, the wrist is the fallback for poses it
# cannot see (a palm over the mouth).  Mixing them inflates the duration: the
# pose model occasionally finds a wrist long after the arm is down.
HAND_CHANNELS = ("hand_up", "hand_face", "hand_chest")
WRIST_CHANNELS = ("wrist_high", "wrist_at_head")


def behaviour_line(package_dir: Path) -> str:
    """The numbers that answer "how long was it up, and did the shot come back"."""
    signals = ch.load_signals(package_dir / "signals.json")
    meta = json.loads((package_dir / "meta.json").read_text(encoding="utf-8"))
    cmd_sec, window_end_sec = anchor_times(package_dir)
    window_sec = (window_end_sec - cmd_sec) if window_end_sec else 0.0

    def span(channels: tuple[str, ...]) -> list[float]:
        return [
            item["t"] for item in signals if any(item.get(name) for name in channels)
        ]

    # Longest run of "a hand is up" around the gesture, not first-to-last: the
    # hand model throws the occasional false positive on the hair, and one of
    # those in the prelude used to stretch the duration by seconds.
    moments = sorted(set(span(HAND_CHANNELS) or span(WRIST_CHANNELS)))
    region = [t for t in moments if cmd_sec - 1.0 <= t <= window_end_sec + 8.0]
    best = (0.0, None, None)
    run_start = None
    previous = None
    for t in region:
        if run_start is None or (previous is not None and t - previous > 0.25):
            run_start = t
        previous = t
        length = previous - run_start
        if length > best[0]:
            best = (length, run_start, previous)
    up_span = round(best[0], 2) if best[2] is not None else None
    up_end = best[2]
    linger = round(up_end - window_end_sec, 2) if up_end and window_end_sec else None
    # How long the hand takes to leave once it stops being up.  A hand still
    # visible (anywhere in frame, per either model) for a few tenths of a second
    # after the last "up" frame reads as a hand coming down; vanishing within a
    # couple of frames reads as a pop, which is the "it does not come back
    # naturally" complaint.
    descent = None
    if up_end is not None:
        visible = [
            item["t"]
            for item in signals
            if item["t"] > up_end
            and (item.get("hand_visible") or item.get("wrist_visible"))
        ]
        descent = round((visible[0] - up_end) if visible else 0.0, 2)

    # The operator's complaint after the gpu2 test was that the hand *vanishes*
    # too fast on the way out, so the column that matters is not the gap above
    # but how long the hand keeps being visible after it stops being up: a pop
    # reads 0.0-0.1 s, a hand that really lowers stays visible for a few tenths.
    # Only the contiguous stretch that starts at ``up_end`` counts - the tail
    # also contains later hand detections (the avatar raises its hand again in
    # some runs), and those are not part of this gesture's release.
    down_sec = None
    if up_end is not None:
        stretch = [
            item["t"]
            for item in signals
            if item["t"] >= up_end - 0.3
            and (item.get("hand_visible") or item.get("wrist_visible"))
        ]
        end = up_end
        for moment in stretch:
            if moment - end > 0.25:
                break
            end = moment
        down_sec = round(end - up_end, 2)

    changes = [
        (item["t"], item["body_change"])
        for item in signals
        if item.get("body_change") is not None
    ]
    in_span = [value for t, value in changes if cmd_sec + 0.3 <= t < window_end_sec + 3.5]
    peak = max(in_span) if in_span else None
    settle_under = None
    tail_values = [value for t, value in changes if t >= window_end_sec + 5.5]
    if tail_values and peak is not None:
        band = max(2.0, statistics.median(tail_values) * 1.2)
        for index, (t, value) in enumerate(changes):
            if value < peak:
                continue
            window = [
                other for other in changes[index:] if other[0] <= t + 0.8
            ]
            if len(window) >= 3 and all(other[1] <= band for other in window):
                settle_under = round(t - window_end_sec, 2)
                break

    rolls = [item["head_roll"] for item in signals if item.get("head_roll") is not None]
    roll_residual = None
    if rolls and tail_values:
        base = [
            item["head_roll"]
            for item in signals
            if item.get("head_roll") is not None
            and cmd_sec - 3.0 <= item["t"] <= cmd_sec - 0.3
        ]
        tail = [
            item["head_roll"]
            for item in signals
            if item.get("head_roll") is not None and item["t"] >= window_end_sec + 5.5
        ]
        if base and tail:
            roll_residual = round(abs(statistics.median(tail) - statistics.median(base)), 2)

    ch.shot_scale_series(signals, cmd_sec=cmd_sec)
    scales = [
        (item["t"], item["shot_scale"])
        for item in signals
        if item.get("shot_scale") is not None
    ]
    span_scale = [value for t, value in scales if cmd_sec + 0.3 <= t < window_end_sec + 3.5]
    scale_range = (
        round(max(span_scale) - min(span_scale), 3) if span_scale else None
    )
    stages = (meta.get("arm") or {}).get("stages")
    return (
        f"{package_dir.name:28s} stages={stages} window={window_sec:4.1f}s "
        f"up={_num(up_span)} linger={_num(linger)} "
        f"return={_num(settle_under)} peak={_num(peak)} "
        f"zoom={_num(scale_range)} roll_resid={_num(roll_residual)} "
        f"descent={_num(descent)} down={_num(down_sec)}"
    )


def _num(value: Any) -> str:
    return "  n/a" if value is None else f"{value:5.2f}"


def load_arm(package_dir: Path, control: dict[str, dict[str, float]] | None) -> dict[str, Any]:
    meta = json.loads((package_dir / "meta.json").read_text(encoding="utf-8"))
    action = (meta.get("arm") or {}).get("action") or meta.get("gesture") or "none"
    control_flag = bool((meta.get("arm") or {}).get("control"))
    cmd_sec, window_end_sec = anchor_times(package_dir)
    verdict = ch.analyse_arm(
        package_dir,
        action=action,
        cmd_sec=cmd_sec,
        window_end_sec=window_end_sec,
        control=None if control_flag else control,
    )
    verdict["control"] = control_flag
    if control_flag:
        verdict["thresholds"] = ch.control_thresholds(
            package_dir, cmd_sec=cmd_sec, window_end_sec=window_end_sec
        )
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--only", default="")
    parser.add_argument(
        "--behaviour",
        action="store_true",
        help="also print how long the hand stayed up, the return and the zoom",
    )
    parser.add_argument(
        "--control",
        default="",
        help="package dir of a control arm recorded elsewhere (its thresholds are reused)",
    )
    args = parser.parse_args(argv)
    sweep = Path(args.sweep)
    packages = sorted(
        path
        for path in sweep.iterdir()
        if path.is_dir() and (path / "signals.json").exists()
    )
    if args.only:
        wanted = {item.strip() for item in args.only.split(",")}
        packages = [path for path in packages if path.name in wanted]
    control: dict[str, dict[str, float]] | None = None
    if args.control:
        control_dir = Path(args.control)
        _cmd, _end = anchor_times(control_dir)
        control = ch.control_thresholds(control_dir, cmd_sec=_cmd, window_end_sec=_end)
    verdicts: list[dict[str, Any]] = []
    # The control arm first: every threshold is read against it.
    ordered = sorted(packages, key=lambda path: "control" not in path.name)
    for package_dir in ordered:
        try:
            verdict = load_arm(package_dir, control)
        except (OSError, ValueError) as exc:
            print(f"{package_dir.name:32s} FAILED {exc}")
            continue
        if verdict["control"]:
            control = verdict.get("thresholds") or control
        verdicts.append(verdict)

    print(f"{'arm':32s} {'verdict':11s} expected channels (peak/tail)")
    for verdict in verdicts:
        print(ch.render_verdict(verdict))
        if verdict.get("unreturned"):
            detail = " ".join(
                f"{name}:{verdict['channels'][name]['peak']:.2f}->"
                f"{verdict['channels'][name]['tail']:.2f}"
                for name in verdict["unreturned"]
            )
            print(f"{'':32s} {'residual':11s} {detail}")
        if args.behaviour:
            arm_dir = verdict.get("arm_dir") or str(sweep / verdict["arm"])
            try:
                print(f"{'':6s}-> {behaviour_line(Path(arm_dir))}")
            except (OSError, ValueError) as exc:
                print(f"{'':6s}-> behaviour unavailable: {exc}")
    if control:
        print(f"\n{'control thresholds':32s} (peak / tail of the idle video)")
        for name, entry in control.items():
            print(
                f"  {name:14s} noise={entry['noise']:.4f} peak={entry['peak']:.4f} "
                f"tail={entry['tail']:.4f}"
            )
    (sweep / "summary.json").write_text(
        json.dumps(verdicts, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
