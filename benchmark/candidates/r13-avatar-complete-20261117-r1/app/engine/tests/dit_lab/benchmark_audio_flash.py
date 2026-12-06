"""Check integrated audio BF16 attention against the original BF16 branch."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

from audio_flash_trial import patch_source
from benchmark_gelu_quant import graph_for, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    torch._dynamo.config.recompile_limit = 128
    sys.path.insert(0, str(args.source_root))
    import model_liveact.attention as original
    from fp4_gemm import enable_fp4_gemm, FP4GemmOptions
    target = args.output / "attention_trial.py"
    target.write_text(patch_source(Path(original.__file__).read_text()))
    os.environ["LIVEACT_AUDIO_FLASH_BF16"] = "1"
    spec = importlib.util.spec_from_file_location("model_liveact.audio_flash_trial", target)
    trial = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = trial
    spec.loader.exec_module(trial)
    a = original.SingleStreamAttention(5120, 768, 40, True, False, nn.LayerNorm).eval().cuda().bfloat16()
    b = trial.SingleStreamAttention(5120, 768, 40, True, False, nn.LayerNorm).eval().cuda().bfloat16()
    b.load_state_dict(a.state_dict())
    for model in (a, b):
        enable_fp4_gemm(model, options=FP4GemmOptions())
    a, b = torch.compile(a, dynamic=False), torch.compile(b, dynamic=False)
    rows = []
    with torch.inference_mode():
        for nt, start, contexts, offsets in [(1, 0, 6, None), (2, 1, 6, None),
                                            (4, 7, 15, None), (4, 11, 15, None),
                                            (2, 13, 15, None), (4, 7, 15, (0, 1))]:
            x = torch.randn(1, nt * 1170, 5120, device="cuda", dtype=torch.bfloat16)
            audio = torch.randn(1, contexts, 32, 768, device="cuda", dtype=torch.bfloat16)
            kwargs = dict(shape=(nt, 45, 26), start_f=start, audio_context_offsets=offsets)
            fa = lambda value: a(value, audio, USE_SAGEATTN=True, **kwargs)
            fb = lambda value: b(value, audio, USE_SAGEATTN=True, **kwargs)
            expected, actual = fa(x), fb(x)
            reference = a(x, audio, USE_SAGEATTN=False, **kwargs) if offsets is None else expected
            row = {"nt": nt, "start": start, "contexts": contexts, "offsets": offsets,
                   "finite": bool(actual.isfinite().all()),
                   "mismatch_vs_bf16_reference": int((actual != reference).sum()),
                   "max_abs_vs_bf16_reference": float((actual - reference).abs().max()),
                   "relative_l2_vs_sage": float((actual - expected).float().norm() / expected.float().norm())}
            g0, o0 = graph_for(fa, x)
            g1, o1 = graph_for(fb, x)
            measured = timings([g0, g1], repeats=20)
            row.update(baseline=measured[0], candidate=measured[1], speedup=measured[0]["median_us"] / measured[1]["median_us"])
            rows.append(row)
            print(json.dumps(row), flush=True)
            (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            del g0, g1, o0, o1, expected, actual, reference, x, audio
    if not all(r["finite"] and r["mismatch_vs_bf16_reference"] == 0 for r in rows):
        raise AssertionError("audio flash path differs from its BF16 reference or fallback")


if __name__ == "__main__":
    main()
