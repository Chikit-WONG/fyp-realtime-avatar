"""Screen short-context audio attention kernels with the real HND view strides."""
import argparse
import json
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from benchmark_gelu_quant import graph_for, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    from sageattention import sageattn, sageattn_qk_int8_pv_fp16_cuda
    torch.manual_seed(42)
    torch.set_num_threads(4)
    rows = []
    with torch.inference_mode():
        cases = [(nt, 1170, 32, "HND") for nt in (1, 2, 4)]
        cases += [(1, nq, nk, "NHD") for nq in (1170, 2340, 4680) for nk in (257, 512)]
        for nt, nq, nk, layout in cases:
            q = torch.randn(nt, nq, 40, 128, device="cuda", dtype=torch.bfloat16).permute(0, 2, 1, 3)
            kv = torch.randn(nt, nk, 2, 40, 128, device="cuda", dtype=torch.bfloat16)
            k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)

            def materialize(out):
                return out.transpose(1, 2).reshape(nt, nq, 5120)

            def sage(_):
                if layout == "NHD":
                    return sageattn(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                                    tensor_layout="NHD").reshape(nt, nq, 5120)
                return materialize(sageattn(q, k, v, tensor_layout="HND"))

            def flash(_):
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    return materialize(torch.nn.functional.scaled_dot_product_attention(q, k, v))

            def sage_fp16(_):
                return materialize(sageattn_qk_int8_pv_fp16_cuda(q, k, v, tensor_layout="HND",
                                                               pv_accum_dtype="fp32", qk_quant_gran="per_warp"))

            functions = [sage, flash, sage_fp16]
            graphs, outputs = zip(*(graph_for(fn, q) for fn in functions))
            measured = timings(graphs, repeats=40)
            expected = flash(q)
            baseline = sage(q)
            for name, fn, times in zip(("sage_fp8", "flash_bf16", "sage_fp16"), functions, measured):
                out = fn(q)
                finite = bool(out.isfinite().all())
                row = {"nt": nt, "q": nq, "kv": nk, "layout": layout, "backend": name, **times,
                       "finite": finite,
                       "relative_l2_to_flash": float((out - expected).float().norm() / expected.float().norm()) if finite else None,
                       "relative_l2_to_sage": float((out - baseline).float().norm() / baseline.float().norm()) if finite else None}
                rows.append(row)
                print(json.dumps(row), flush=True)
            del graphs, outputs, q, kv, k, v, expected, baseline
    (args.output / "results.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
