"""Summarize stage timings by actual KV phase, not just a mixed median."""
import argparse
import json
from pathlib import Path
import re
import statistics


def summarize(path):
    runs, current = {}, None
    for line in path.read_text().splitlines():
        match = re.search(r"\[Generate\]\[(v-[^]]+)\]", line)
        if match:
            current = match[1]
        if "[StageTiming]" not in line:
            continue
        row = {k: int(v) for k, v in re.findall(
            r"(stage|latents|elapsed|wait|encode|step1|vae)=(\d+)", line)}
        if current is None:
            raise ValueError("stage without a run ID")
        rows = runs.setdefault(current, [])
        if row["stage"] != len(rows):
            raise ValueError(f"incomplete stage log for {current}: {row['stage']} after {len(rows)}")
        start = sum(r["latents"] for r in rows)
        previous = start - (rows[-1]["latents"] if rows else 0)
        cycles = max(0, (start - 14) // 8 + 1)
        row["write"] = start - 8 * cycles
        row["compress"] = cycles > max(0, (previous - 14) // 8 + 1)
        rows.append(row)
    result = {}
    for run, rows in runs.items():
        groups = {}
        for r in rows:
            if r["stage"] < 6 or r["latents"] != 4:
                continue
            key = f"T{r['latents']}_write{r['write']}_compress{int(r['compress'])}"
            groups.setdefault(key, []).append(r)
        result[run] = {"stages": rows, "groups": {
            k: {"count": len(v), **{field: statistics.median(r[field] for r in v)
                 for field in ("step1", "elapsed", "vae", "wait")}}
            for k, v in groups.items()}}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", required=True, help="name=worker.log")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = {name: summarize(Path(path)) for name, path in (s.split("=", 1) for s in args.arm)}
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for name, runs in results.items():
        for run, r in runs.items():
            print(json.dumps({"arm": name, "run": run, "groups": r["groups"]}))


if __name__ == "__main__":
    main()
