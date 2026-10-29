"""Verify the native trial op through compiled FP4Linear, including fallback shapes."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.source_root))
    os.environ["LIVEACT_NVFP4_M256"] = "0"
    os.environ["LIVEACT_NVFP4_M256_LIB"] = str(args.library)
    import fp4_gemm as fg
    from lightx2v_kernel.gemm import cutlass_scaled_nvfp4_mm as baseline
    trial = importlib.import_module("liveact_experiments.nvfp4_m256")
    torch._dynamo.config.cache_size_limit = 128
    torch._dynamo.config.recompile_limit = 128
    torch.set_num_threads(4)
    torch.manual_seed(42)
    layer = fg.FP4Linear.from_linear(
        torch.nn.Linear(5120, 5120, device="cuda", dtype=torch.bfloat16),
        options=fg.FP4GemmOptions())
    layer.materialize_fp4_weight(torch.device("cuda:0"))
    compiled = torch.compile(layer, dynamic=False)
    results = []
    with torch.inference_mode():
        for rows in (257, 512, 1170, 2340, 4680):
            x = torch.randn(1, rows, 5120, device="cuda", dtype=torch.bfloat16)
            fg._CUTLASS_SCALED_NVFP4_MM = baseline
            expected = compiled(x).clone()
            fg._CUTLASS_SCALED_NVFP4_MM = trial.cutlass_scaled_nvfp4_mm
            actual = compiled(x)
            row = {"M": rows, "selected": trial.selected(rows, 5120, 5120),
                   "mismatch": int(torch.count_nonzero(actual != expected)),
                   "max_abs": float((actual - expected).abs().max())}
            results.append(row)
            print(json.dumps(row), flush=True)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
