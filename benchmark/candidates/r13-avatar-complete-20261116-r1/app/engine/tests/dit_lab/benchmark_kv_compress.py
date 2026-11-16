"""Screen direct NHD depthwise ConvKV without channel-first materialization."""
import argparse
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

from benchmark_gelu_quant import graph_for, timings


@triton.jit
def compress_kernel(X, W, Y, N: tl.constexpr, C: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < N * C
    row, channel = i // C, i % C
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in range(5):
        x = tl.load(X + (row * 5 + j) * C + channel, valid, 0).to(tl.float32)
        w = tl.load(W + channel * 5 + j, valid, 0).to(tl.float32)
        acc = tl.fma(x, w, acc)
    tl.store(Y + i, acc, valid)


def direct(x, weight, block):
    output = torch.empty((1, x.shape[1] // 5, 40, 128), device=x.device, dtype=x.dtype)
    compress_kernel[(triton.cdiv(output.numel(), block),)](
        x, weight, output, output.shape[1], 5120, block, num_warps=4)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    conv = torch.nn.Conv1d(5120, 5120, 5, stride=5, groups=5120, bias=False).cuda().bfloat16().eval()

    def reference(x):
        n = x.shape[1]
        y = conv(x.view(1, n, 5120).transpose(1, 2))
        return y.view(1, 40, 128, n // 5).permute(0, 3, 1, 2)

    ref = torch.compile(reference, dynamic=False, fullgraph=True)
    rows = []
    with torch.inference_mode():
        for mode in ("random", "mean", "outlier"):
            if mode == "mean": conv.weight.fill_(0.2)
            x = torch.randn(1, 5850, 40, 128, device="cuda", dtype=torch.bfloat16)
            if mode == "outlier": x[:, ::3].mul_(128)
            expected = ref(x)
            functions = [ref] + [lambda value, block=block: direct(value, conv.weight, block) for block in (128, 256, 512)]
            graphs, outputs = zip(*(graph_for(fn, x) for fn in functions))
            measured = timings(graphs, repeats=20)
            for name, fn, times in zip(("cudnn", "nhd128", "nhd256", "nhd512"), functions, measured):
                actual = fn(x)
                row = {"mode": mode, "backend": name, **times,
                       "mismatch": int((actual != expected).sum()), "max_abs": float((actual - expected).abs().max())}
                rows.append(row)
                print(json.dumps(row), flush=True)
            del graphs, outputs, x, expected
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
