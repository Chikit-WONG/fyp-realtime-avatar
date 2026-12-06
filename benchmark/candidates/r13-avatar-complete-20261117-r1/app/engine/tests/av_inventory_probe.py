"""Replay GPU1 LiveAct stage timing against unique-frame playback inventory."""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path


FIXTURE = Path(__file__).with_name("fixtures") / "roadmap_stage_intervals_ms.json"


def simulate(
    intervals_ms: list[float], *, start_frames: int, capacity: int,
    fps: int = 20, frames_per_stage: int = 16,
) -> dict:
    """Use each AVF1 index once; empty inventory leaves a visible frame gap."""
    period = 1000 / fps
    arrivals = [0.0]
    for interval in intervals_ms:
        arrivals.append(arrivals[-1] + interval)
    queued = deque()
    next_due = None
    displayed = []
    seen = set()
    duplicate = 0
    underrun_ticks = 0
    dropped = 0
    for stage, at in enumerate(arrivals):
        if next_due is not None:
            while next_due < at:
                if queued:
                    index = queued.popleft()
                    duplicate += index in seen
                    seen.add(index)
                    displayed.append(next_due)
                else:
                    underrun_ticks += 1
                next_due += period
        queued.extend(range(stage * frames_per_stage,
                            (stage + 1) * frames_per_stage))
        while len(queued) > capacity:
            queued.popleft()
            dropped += 1
        if next_due is None and len(queued) >= start_frames:
            next_due = at
    gaps = [right - left for left, right in zip(displayed, displayed[1:])]
    return {
        "startup_ms": round(displayed[0]) if displayed else None,
        "displayed": len(displayed),
        "dropped_unique": dropped,
        "duplicate_displayed": duplicate,
        "underrun_ticks": underrun_ticks,
        "max_gap_ms": round(max(gaps, default=0)),
    }


def main() -> None:
    intervals = json.loads(FIXTURE.read_text())["intervals_ms"]
    for target, capacity in ((1, 36), (24, 36), (36, 60)):
        print(json.dumps({"start_frames": target, **simulate(
            intervals, start_frames=target, capacity=capacity,
        )}, sort_keys=True))
    print(json.dumps({"idle_fps": 15, **simulate(
        intervals, start_frames=24, capacity=36, fps=15,
    )}, sort_keys=True))


if __name__ == "__main__":
    main()
