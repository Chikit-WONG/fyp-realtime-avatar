"""Test the actual compiled audio-attention module, including FP4 global scales."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

from audio_select_trial import patch_source
from benchmark_gelu_quant import graph_for, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.cuda.set_device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch._dynamo.config.recompile_limit = 128
    sys.path.insert(0, str(args.source_root))
    import model_liveact.attention as baseline
    import audio_select_trial as helper
    sys.modules["liveact_experiments.audio_select"] = helper
    from fp4_gemm import enable_fp4_gemm, FP4GemmOptions

    trial_path = args.output / "attention_trial.py"
    trial_path.write_text(patch_source(Path(baseline.__file__).read_text()))
    os.environ["LIVEACT_AUDIO_SELECT_KV"] = "1"
    spec = importlib.util.spec_from_file_location("model_liveact.audio_select_trial", trial_path)
    trial = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trial
    spec.loader.exec_module(trial)
    a = baseline.SingleStreamAttention(5120, 768, 40, True, False, nn.LayerNorm).eval().cuda().bfloat16()
    b = trial.SingleStreamAttention(5120, 768, 40, True, False, nn.LayerNorm).eval().cuda().bfloat16()
    b.load_state_dict(a.state_dict())
    for model in (a, b):
        enable_fp4_gemm(model, options=FP4GemmOptions())
    a, b = torch.compile(a, dynamic=False), torch.compile(b, dynamic=False)
    results = {"gpu": torch.cuda.get_device_name(), "device": args.device, "torch": torch.__version__, "rows": []}
    cases = [(1, 0, 6, None), (2, 1, 6, None), (4, 3, 14, None),
             (4, 7, 15, None), (4, 11, 15, None), (2, 13, 15, None),
             (1, 7, 15, None), (4, 7, 15, (0, 1)), (4, 11, 15, None)]
    with torch.inference_mode():
        for index, (nt, start, contexts, offsets) in enumerate(cases):
            x = torch.randn(1, nt * 1170, 5120, device="cuda", dtype=torch.bfloat16)
            audio = torch.randn(1, contexts, 32, 768, device="cuda", dtype=torch.bfloat16)
            if index == len(cases) - 1:
                # An excluded frame still determines the quantizer's global scale.
                audio[:, 0].mul_(100)
            kwargs = dict(shape=(nt, 45, 26), start_f=start, USE_SAGEATTN=True, audio_context_offsets=offsets)
            fa = lambda value: a(value, audio, **kwargs)
            fb = lambda value: b(value, audio, **kwargs)
            expected, actual = fa(x), fb(x)
            row = {"nt": nt, "start": start, "contexts": contexts, "offsets": offsets,
                   "excluded_outlier": index == len(cases) - 1,
                   "mismatch": int((expected != actual).sum()),
                   "max_abs": float((expected - actual).abs().max())}
            g0, o0 = graph_for(fa, x)
            g1, o1 = graph_for(fb, x)
            measured = timings([g0, g1], repeats=20)
            row.update(baseline=measured[0], candidate=measured[1],
                       speedup=measured[0]["median_us"] / measured[1]["median_us"])
            results["rows"].append(row)
            print(json.dumps(row), flush=True)
            (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            del g0, g1, o0, o1, x, audio, expected, actual
    results["passed"] = all(r["mismatch"] == 0 for r in results["rows"])
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    if not results["passed"]:
        raise AssertionError("selected audio projection changes compiled attention outputs")


if __name__ == "__main__":
    main()
