"""Two-rank, no-weight FP8 import/forward gate before speech or model startup."""
import argparse
import json
import os
from pathlib import Path
import time

from renderer_bootstrap import (MANUAL_ROOT, context, configure_preflight_cache,
                                prepare_rank, require)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    args = parser.parse_args()
    job, rank = context(os.environ)
    require(args.report_dir == MANUAL_ROOT / 'results' / job / 'fp8-preflight',
            'Unexpected job-scoped preflight directory')
    configure_preflight_cache(args.report_dir)
    fp8_module = prepare_rank(stage='fp8-preflight', cache_report_dir=args.report_dir)
    import torch
    torch.cuda.set_device(rank)
    require(torch.cuda.device_count() == 2 and torch.cuda.get_device_capability(rank) == (9, 0),
            'Tiny FP8 gate must run on the assigned H100 renderer rank')
    device = torch.device('cuda', rank)
    torch.manual_seed(20261023 + rank)  # This separate short-lived process loads no model weights.
    # Match normal model construction: FP8Linear tracks the source weight's
    # version counter, which inference-created parameters do not possess.
    # Only forward/evaluation belongs inside inference_mode.
    x = torch.randn(128, 256, device=device, dtype=torch.bfloat16)
    layer = torch.nn.Linear(256, 128).to(device=device, dtype=torch.bfloat16).eval()
    fixture_weight_version = layer.weight._version
    require(type(fixture_weight_version) is int, 'FP8 fixture must have a normal weight version counter')
    wrapped = fp8_module.FP8Linear(layer, options=fp8_module.FP8GemmOptions(fp16_weight_storage='keep'))
    with torch.inference_mode():
        reference = layer(x)
        actual = wrapped(x)
        torch.cuda.synchronize(rank)
        require(wrapped._fp8_weight is not None and wrapped._fp8_weight_scale is not None,
                'FP8 forward silently fell back without materialized FP8 weights')
        require(actual.shape == reference.shape and actual.dtype == torch.bfloat16
                and bool(torch.isfinite(actual).all().item()), 'Invalid FP8 forward output')
        relative_l2 = float((torch.linalg.vector_norm(actual.float() - reference.float())
                             / torch.linalg.vector_norm(reference.float()).clamp_min(1e-8)).item())
        # Same <=0.10 tiny-linear criterion as the pinned repository's Hopper
        # preflight. This is NOT a claim about full-model/video equivalence.
        require(relative_l2 <= 0.10, 'FP8 tiny-linear relative error exceeded upstream preflight threshold')
        result = dict(job_id=job, rank=rank, passed=True, weights_loaded=False,
                      real_fp8_forward=True, relative_l2=relative_l2, relative_l2_limit=0.10,
                      input_shape=list(x.shape), output_shape=list(actual.shape),
                      output_dtype=str(actual.dtype), weight_dtype=str(wrapped._fp8_weight.dtype),
                      fp8_operator=type(wrapped._fp8_linear_op).__name__,
                      fixture_weight_version=fixture_weight_version,
                      fixture_parameters_created_outside_inference_mode=True,
                      finished_epoch=time.time(), scope='tiny FP8 gate; not video quality validation')
    with (args.report_dir / f'fp8-forward-rank{rank}.json').open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
