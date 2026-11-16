"""Check existing mounted FP4 QKV sharing against three real-size projections."""
import argparse
import json
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--source-root', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
sys.path.insert(0, str(a.source_root))
import torch
from fp4_gemm import FP4Linear, FP4GemmOptions, FP4QKV

torch.manual_seed(42)
torch.set_num_threads(4)
projs = [FP4Linear(torch.nn.Linear(5120, 5120, bias=True, device='cuda', dtype=torch.bfloat16), options=FP4GemmOptions()) for _ in range(3)]
shared = FP4QKV(*projs)
reference = torch.compile(lambda x: tuple(m(x) for m in projs), fullgraph=True, dynamic=False)
candidate = torch.compile(shared, fullgraph=True, dynamic=False)

def measure(fn, x):
    samples = []
    for _ in range(12):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        fn(x)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return sorted(samples)[len(samples)//2]

rows = []
with torch.inference_mode():
    for tokens in (1170, 2340, 4680):
        x = torch.randn(1, tokens, 5120, device='cuda', dtype=torch.bfloat16)
        expected, actual = reference(x), candidate(x)
        mismatch = [int((u.view(torch.uint8) != v.view(torch.uint8)).count_nonzero()) for u, v in zip(expected, actual)]
        assert not any(mismatch), mismatch
        for _ in range(4):
            reference(x); candidate(x)
        rows.append(dict(tokens=tokens, mismatch=mismatch, baseline_ms=measure(reference, x), shared_ms=measure(candidate, x)))
        print(json.dumps(rows[-1]), flush=True)
a.output.write_text(json.dumps(rows, indent=2))
