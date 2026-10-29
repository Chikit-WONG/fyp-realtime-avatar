"""Match browser source markers to unique AVF1 records and successful sends."""
import argparse
from collections import Counter
import json
from pathlib import Path
import zlib


def check(directory):
    probe = json.loads((directory / "agora-probe.json").read_text())
    events = [json.loads(line.partition("avtrace ")[2])
              for line in (directory / "engine.log").read_text().splitlines()
              if "avtrace " in line]
    codes = {}
    for event in events:
        if event["stage"] == "source":
            run = event["run"]
            codes.setdefault(zlib.crc32(run.encode()) & 65535, set()).add(run)
    assert all(len(runs) == 1 for runs in codes.values()), "ambiguous source run marker"
    sources = {(event["run"], event["index"]): event["pts_ms"]
               for event in events if event["stage"] == "source"}
    sends = Counter((event["run"], event["index"]) for event in events
                    if event["stage"] == "agora_send" and event["send_code"] == 0)
    frames = probe["frames"]
    assert frames and all(frame["valid"] for frame in frames), "missing browser source marker"
    seen = set()
    for frame in frames:
        runs = codes.get(frame["run"], set())
        assert len(runs) == 1, "browser frame has no source run"
        key = (next(iter(runs)), frame["index"])
        assert key not in seen, "browser repeated a source record"
        assert sources.get(key) == frame["index"] * 50, "source index/PTS mismatch"
        assert sends[key] == 1, "source record was not sent exactly once"
        seen.add(key)
    result = {"browser_frames": len(frames), "unique_source_records": len(seen),
              "matched_source_and_send": True, "source_pts_step_ms": 50}
    (directory / "index-contract.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(check(parser.parse_args().directory)))
