"""Standalone GPU screening with streaming REF2 attention shapes (random inputs)."""
import argparse
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel


def measure(fn):
    for _ in range(4):
        out = fn()
    samples = []
    for _ in range(4):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):
            out = fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 10)
    return out, statistics.median(samples), samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sage3-root", type=Path)
    args = parser.parse_args()
    from sageattention import sageattn, sageattn_qk_int8_pv_fp8_cuda

    if args.sage3_root:
        sys.path.insert(0, str(args.sage3_root))
        from sageattn3 import sageattn3_blackwell

    torch.set_num_threads(4)
    torch.manual_seed(42)
    torch.cuda.set_device(0)
    results = []
    for nq, nk in ((2340, 11700), (4680, 14040), (4680, 18720)):
        q = torch.randn(1, nq, 40, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, nk, 40, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn_like(k)
        original_k = k.clone()

        def hnd(copy):
            inputs = [x.transpose(1, 2) for x in (q, k, v)]
            if copy:
                inputs = [x.contiguous() for x in inputs]
            return sageattn(*inputs, tensor_layout="HND", is_causal=False).transpose(1, 2).contiguous()

        def flash():
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                out = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            return out.transpose(1, 2).contiguous()

        functions = {
            "sage_NHD": lambda: sageattn(q, k, v, tensor_layout="NHD", is_causal=False),
            "sage_HND_view": lambda: hnd(False),
            "sage_HND_copy": lambda: hnd(True),
            "sage_accum_fp32": lambda: sageattn_qk_int8_pv_fp8_cuda(
                q, k, v, tensor_layout="NHD", is_causal=False,
                pv_accum_dtype="fp32+fp32", qk_quant_gran="per_warp"),
            "torch_flash_bf16": flash,
        }
        if args.sage3_root:
            def sage3(block):
                # SA3 modifies K in place: protect caller inputs and the REF2 bank.
                return sageattn3_blackwell(
                    q.transpose(1, 2), k.transpose(1, 2).clone(), v.transpose(1, 2),
                    is_causal=False, per_block_mean=block).transpose(1, 2).contiguous()
            functions.update(sage3_block=lambda: sage3(True), sage3_global=lambda: sage3(False))

        baseline = None
        for name, fn in functions.items():
            # Fail immediately on kernel errors; later timings would be unreliable.
            out, milliseconds, samples = measure(fn)
            torch.testing.assert_close(k, original_k, rtol=0, atol=0)
            if baseline is None:
                baseline = out.clone()
            delta = (out - baseline).float()
            row = {
                "nq": nq, "nk": nk, "backend": name, "median_ms": milliseconds,
                "samples_ms": samples, "max_abs": float(delta.abs().max()),
                "relative_l2": float(delta.norm() / baseline.float().norm()),
            }
            results.append(row)
            print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps({
        "torch": torch.__version__, "device": torch.cuda.get_device_name(0),
        "input": "seed=42 random BF16; not a real video quality test",
        "error_reference": "sage_NHD", "results": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
