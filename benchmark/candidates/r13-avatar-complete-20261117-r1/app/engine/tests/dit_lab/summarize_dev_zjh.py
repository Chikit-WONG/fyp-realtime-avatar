"""Audit source contracts and compare complete delivery by actual KV phase."""
import argparse
import json
from pathlib import Path
import statistics

from engine.tests.dit_lab.analyze_gelu_sources import summarize


def stats(values):
    return dict(count=len(values), p50=statistics.median(values),
                mean=statistics.mean(values), max=max(values))


def inspect(root):
    packages = list(root.glob("**/frames.jsonl"))
    if len(packages) != 1:
        raise ValueError(f"expected one source package in {root}")
    package = packages[0].parent
    frames = [json.loads(s) for s in (package / "frames.jsonl").read_text().splitlines()]
    if not frames:
        raise ValueError("empty source recording")
    assert len({f["run"] for f in frames}) == 1, "multiple source runs"
    assert all(b["index"] == a["index"] + 1 for a, b in zip(frames, frames[1:])), "source gap or repeat"
    assert all(f["pts_ms"] == f["index"] * 50 for f in frames), "source PTS changed"
    gaps = [(b["t"] - a["t"]) * 1000 for a, b in zip(frames, frames[1:])]
    assert gaps and min(gaps) >= 0 and frames[-1]["t"] > frames[0]["t"], "invalid source arrival clock"
    events = [json.loads(s) for s in (package / "events.jsonl").read_text().splitlines()]
    chunks = {}
    for e in events:
        if e.get("kind") != "chunk" or e.get("index", -1) < 6:
            continue
        previous = chunks.setdefault(e["index"], e)
        assert previous["elapsed_ms"] == e["elapsed_ms"], "inconsistent delivery event"
    assert chunks, "no warm delivery events"
    runs = summarize(root.parent / (root.name + ".worker.log"))
    assert frames[0]["run"] in runs, "worker/source run mismatch"
    rows = runs[frames[0]["run"]]["stages"]
    groups = {}
    for row in rows:
        if row["stage"] < 6 or row["latents"] != 4:
            continue
        key = f"write{row['write']}_compress{int(row['compress'])}"
        groups.setdefault(key, []).append(row)
    return dict(
        frames=len(frames), first_index=frames[0]["index"], last_index=frames[-1]["index"],
        contiguous_unique_source=True, pts_valid=True,
        source_delivery_fps=(len(frames) - 1) / (frames[-1]["t"] - frames[0]["t"]),
        source_max_gap_ms=max(gaps),
        delivery_ms=stats([c["elapsed_ms"] for c in chunks.values()]),
        groups={k: {field: stats([r[field] for r in values])
                    for field in ("elapsed", "wait", "step1", "vae")}
                | {"elapsed_minus_wait": stats([r["elapsed"] - r["wait"] for r in values])}
                for k, values in groups.items()},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    results = {root.name: inspect(root) for root in a.runs}
    a.output.write_text(json.dumps(results, indent=2) + "\n")
    for name, report in results.items():
        print(name, json.dumps({k: v for k, v in report.items() if k != "groups"}))
