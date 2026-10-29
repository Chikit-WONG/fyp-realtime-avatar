"""Check the activation itself, before quantization can hide rounding errors."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.ops.load_library(str(args.library))
    x = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    x = x[torch.isfinite(x) & (x.abs() <= 64)].cuda()
    baseline = torch.compile(lambda y: F.gelu(y, approximate="tanh"), fullgraph=True, dynamic=False)
    expected = baseline(x)
    actual = torch.ops.liveact_trial.gelu_values(x)
    different = expected.view(torch.int16) != actual.view(torch.int16)
    selected = torch.nonzero(different).flatten()[:40]
    result = {"inputs": x.numel(), "mismatch": int(different.sum()),
              "max_abs": float((actual - expected).abs().max()),
              "examples": [{"input": float(x[i]), "baseline": float(expected[i]), "candidate": float(actual[i])}
                           for i in selected]}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
