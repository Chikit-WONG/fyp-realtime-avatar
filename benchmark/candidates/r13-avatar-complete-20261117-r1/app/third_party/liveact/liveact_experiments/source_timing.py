"""Optional stage timing records for the LiveAct push transport."""

import json
import os
import time


def trace(stage, *, run_id, stage_index, first_index, last_index, fps, **details):
    if os.environ.get("LIVEACT_SOURCE_TIMING") != "1":
        return
    before = time.monotonic_ns()
    wall = time.time_ns()
    after = time.monotonic_ns()
    event = {
        "stage": stage,
        "run": run_id,
        "stage_index": stage_index,
        "first_index": first_index,
        "last_index": last_index,
        "first_pts_ms": round(first_index * 1000 / fps),
        "last_pts_ms": round(last_index * 1000 / fps),
        "mono_ns": (before + after) // 2,
        "wall_ns": wall,
        "clock_error_ns": (after - before + 1) // 2,
        **details,
    }
    print("LIVEACT_SOURCE_TIMING " + json.dumps(event, separators=(",", ":")), flush=True)
