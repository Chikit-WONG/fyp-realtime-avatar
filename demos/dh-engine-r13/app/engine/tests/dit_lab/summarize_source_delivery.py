"""Summarize source delivery independently of CPU enqueue-side DiT timing."""
import argparse
import json
import statistics
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('packages', nargs='+', type=Path)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
results = {}
for root in a.packages:
    events = [json.loads(s) for s in (root/'events.jsonl').read_text().splitlines()]
    chunks = [e for e in events if e.get('kind') == 'chunk' and e.get('index', -1) >= 6]
    frames = [json.loads(s) for s in (root/'frames.jsonl').read_text().splitlines()]
    keys = [(f['run'], f['index']) for f in frames]
    assert len(keys) == len(set(keys)), 'repeated source frame'
    assert all(f['pts_ms'] == f['index'] * 50 for f in frames), 'source PTS mismatch'
    assert chunks, 'missing steady chunks'
    elapsed = [c['elapsed_ms'] for c in chunks]
    result = dict(frames=len(frames), unique_source=True, source_pts_valid=True,
                  chunks=len(chunks), chunk_ms_p50=statistics.median(elapsed),
                  chunk_ms_mean=statistics.mean(elapsed), chunk_ms_max=max(elapsed))
    results[str(root)] = result
    print(root.parent.name, json.dumps(result), flush=True)
a.output.write_text(json.dumps(results, indent=2)+'\n')
