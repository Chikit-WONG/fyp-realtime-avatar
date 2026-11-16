"""Compare compiled dynamic GELU/NVFP4 paths on LiveAct's actual FFN shapes.

Run standalone inside the existing worker environment with the gateway stopped.
No model weights, installed packages, or worker source are modified.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

import torch
import torch.nn.functional as F


def graph_for(fn, x):
    for _ in range(5):
        fn(x)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = fn(x)
    return graph, outputs


def timings(graphs, rounds=9, repeats=40):
    values = [[] for _ in graphs]
    for r in range(rounds):
        order = range(len(graphs)) if r % 2 == 0 else reversed(range(len(graphs)))
        for i in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                graphs[i].replay()
            end.record()
            end.synchronize()
            values[i].append(start.elapsed_time(end) * 1000 / repeats)
    return [{"median_us": statistics.median(v), "samples_us": v} for v in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--rows", type=int, nargs="+", default=[1170, 2340, 4680])
    parser.add_argument("--ffn", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch._dynamo.config.recompile_limit = 128
    torch.ops.load_library(str(args.library))
    sys.path.insert(0, str(args.source_root))
    from lightx2v_kernel.gemm import scaled_nvfp4_quant

    def baseline(x):
        y = F.gelu(x, approximate="tanh")
        scale = (2688.0 / y.abs().max().clamp(min=1e-5)).to(torch.float32)
        q, s = scaled_nvfp4_quant(y, scale)
        return q, s, scale

    def candidate(x):
        y = F.gelu(x, approximate="tanh")
        scale = (2688.0 / y.abs().max().clamp(min=1e-5)).to(torch.float32)
        m, n = x.shape
        q = torch.empty((m, n // 2), device=x.device, dtype=torch.uint8)
        s = torch.zeros((((m + 127) // 128) * 128, (n // 16 + 3) // 4),
                        device=x.device, dtype=torch.int32)
        torch.ops.liveact_trial.gelu_nvfp4(q, x, s, scale)
        return q, s.view(torch.float8_e4m3fn), scale

    base, trial = torch.compile(baseline, fullgraph=True, dynamic=False), torch.compile(candidate, fullgraph=True, dynamic=False)
    results = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(),
               "device": args.device, "rows": [], "quality": []}
    with torch.inference_mode():
        for rows in args.rows:
            x = torch.randn(rows, 13824, device="cuda", dtype=torch.bfloat16) * 3
            expected, actual = base(x), trial(x)
            quality = {"M": rows, "K": 13824,
                       "packed_mismatch": int((expected[0] != actual[0]).sum()),
                       "scale_mismatch": int((expected[1].view(torch.uint8) != actual[1].view(torch.uint8)).sum()),
                       "global_scale_equal": bool(torch.equal(expected[2], actual[2]))}
            print(json.dumps({"quality": quality}), flush=True)
            results["quality"].append(quality)
            g0, o0 = graph_for(base, x)
            g1, o1 = graph_for(trial, x)
            measured = timings([g0, g1])
            row = {"M": rows, "K": 13824, "baseline": measured[0], "candidate": measured[1],
                   "speedup": measured[0]["median_us"] / measured[1]["median_us"]}
            results["rows"].append(row)
            print(json.dumps(row), flush=True)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                for name, fn in (("baseline", base), ("candidate", trial)):
                    with torch.profiler.record_function(name):
                        fn(x)
                        torch.cuda.synchronize()
            prof.export_chrome_trace(str(args.output / f"trace-{rows}.json"))
            results.setdefault("kernels", {})[str(rows)] = dict(Counter(
                e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA))
            del g0, g1, o0, o1, x, expected, actual
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        for mode in ("zero", "negative", "tiny", "std1", "std8"):
            x = torch.randn(1170, 13824, device="cuda", dtype=torch.bfloat16)
            if mode == "zero": x.zero_()
            elif mode == "negative": x = -x.abs()
            elif mode == "tiny": x.mul_(1e-6)
            elif mode == "std8": x.mul_(8)
            a, b = base(x), trial(x)
            quality = {"mode": mode, "M": 1170,
                       "packed_mismatch": int((a[0] != b[0]).sum()),
                       "scale_mismatch": int((a[1].view(torch.uint8) != b[1].view(torch.uint8)).sum()),
                       "global_scale_equal": bool(torch.equal(a[2], b[2]))}
            results["quality"].append(quality)
            print(json.dumps({"quality": quality}), flush=True)
        # Include every finite BF16 value in [-64,64], shuffled into local
        # scale groups, rather than relying only on Gaussian activations.
        bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
        bits = bits[torch.isfinite(bits) & (bits.abs() <= 64)]
        bits = bits[torch.randperm(bits.numel())]
        for limit in (1, 4, 64):
            x = bits.clamp(-limit, limit).repeat((257 * 13824 + bits.numel() - 1) // bits.numel())
            x = x[:257 * 13824].reshape(257, 13824).to("cuda")
            a, b = base(x), trial(x)
            quality = {"mode": "bf16_values", "limit": limit, "M": 257,
                       "packed_mismatch": int((a[0] != b[0]).sum()),
                       "scale_mismatch": int((a[1].view(torch.uint8) != b[1].view(torch.uint8)).sum()),
                       "global_scale_equal": bool(torch.equal(a[2], b[2]))}
            results["quality"].append(quality)
            print(json.dumps({"quality": quality}), flush=True)
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        if args.ffn:
            import fp4_gemm as fg
            from liveact_experiments.gelu_nvfp4 import GeluFP4Projection
            up = fg.FP4Linear.from_linear(torch.nn.Linear(5120, 13824, device="cuda", dtype=torch.bfloat16),
                                         options=fg.FP4GemmOptions())
            down = fg.FP4Linear.from_linear(torch.nn.Linear(13824, 5120, device="cuda", dtype=torch.bfloat16),
                                           options=fg.FP4GemmOptions())
            for layer in (up, down):
                layer.materialize_fp4_weight(torch.device("cuda", args.device))

            def ffn_base(x):
                return down(F.gelu(up(x), approximate="tanh"))

            fused_down = GeluFP4Projection(down)

            def ffn_trial(x):
                return fused_down(up(x))

            f0, f1 = torch.compile(ffn_base, fullgraph=True, dynamic=False), torch.compile(ffn_trial, fullgraph=True, dynamic=False)
            results["ffn"] = []
            for rows in args.rows:
                x = torch.randn(1, rows, 5120, device="cuda", dtype=torch.bfloat16)
                a, b = f0(x), f1(x)
                quality = {"output_mismatch": int((a != b).sum()), "max_abs": float((a - b).abs().max())}
                g0, o0 = graph_for(f0, x)
                g1, o1 = graph_for(f1, x)
                measured = timings([g0, g1])
                row = {"M": rows, **quality, "baseline": measured[0], "candidate": measured[1],
                       "speedup": measured[0]["median_us"] / measured[1]["median_us"]}
                print(json.dumps({"ffn": row}), flush=True)
                results["ffn"].append(row)
                del g0, g1, o0, o1, a, b, x
                (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        results["quality_passed"] = all(
            r["packed_mismatch"] == 0 and r["scale_mismatch"] == 0 and r["global_scale_equal"]
            for r in results["quality"])
        results["ffn_quality_passed"] = all(r["output_mismatch"] == 0 for r in results.get("ffn", []))
        (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
        if not (results["quality_passed"] and results["ffn_quality_passed"]):
            raise AssertionError("trial differs from the compiled baseline; see results.json")


if __name__ == "__main__":
    main()
