#!/usr/bin/env python3
"""Bounded CUDA tensor checks; does not load model weights or start a service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from liveact_experiments.flex_plan import compact_kv_memory, noise_segments, resolve_chunk_plan
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this explicit tensor test")
    torch.cuda.set_device(0)
    # This is a tiny tensor check, not an alternate way to launch the model.
    # Bound this process's allocator even if a test accidentally grows a tensor.
    torch.cuda.set_per_process_memory_fraction(0.01, 0)
    torch.cuda.reset_peak_memory_stats()
    device, tokens = torch.device("cuda:0"), 8
    results = []
    for schedule in ((1, 5, 2), (1, 2), (1, 2, 4)):
        plan = resolve_chunk_plan(schedule)
        capacity = plan.cache_capacity_latents
        k = torch.full((1, capacity * tokens, 2, 8), float("nan"), device=device)
        v = torch.full_like(k, float("nan"))
        compressions = 0
        def compress(value):
            return value.reshape(1, 5, tokens, 2, 8).mean(dim=1)
        for stage in plan.stages(100):
            if stage.compress_before:
                old_k, old_v = k.clone(), v.clone()
                valid = stage.cache_valid_before_latents * tokens
                compact_kv_memory(k, v, tokens, valid, compress, compress)
                for current, old in ((k, old_k), (v, old_v)):
                    assert torch.equal(current[:, :2*tokens], old[:, :2*tokens])
                    assert torch.allclose(current[:, 2*tokens:3*tokens], compress(old[:, 2*tokens:7*tokens]))
                    assert torch.allclose(current[:, 3*tokens:4*tokens], compress(old[:, 7*tokens:12*tokens]))
                    retained = valid - 12*tokens
                    assert torch.equal(current[:, 4*tokens:4*tokens+retained], old[:, 12*tokens:valid])
                compressions += 1
            write = stage.cache_write_tokens(tokens)
            values = torch.arange(stage.generated_latents.start, stage.generated_latents.end,
                                  device=device, dtype=torch.float32).repeat_interleave(tokens)
            k[:, write.start:write.end] = values[None, :, None, None]
            v[:, write.start:write.end] = values[None, :, None, None] + 1000
            assert torch.isfinite(k[:, :write.end]).all()
            assert torch.isfinite(v[:, :write.end]).all()
        assert compressions >= 20
        results.append({"schedule": list(schedule), "stages": 100, "compressions": compressions})
        del k, v

    def noise(start, count):
        pieces = []
        for seed, size, lo, hi in noise_segments(start, count, 42):
            generator = torch.Generator(device=device).manual_seed(seed)
            pieces.append(torch.randn((16, size, 2, 2), generator=generator, device=device)[:, lo:hi])
        return torch.cat(pieces, dim=1)
    expected = noise(0, 200)
    for schedule in ((1, 2), (1, 2, 4)):
        plan = resolve_chunk_plan(schedule)
        actual = torch.cat([noise(s.generated_latents.start, s.latent_count) for s in plan.stages(110)], dim=1)
        assert torch.equal(actual[:, :200], expected)
    torch.cuda.synchronize()
    report = {
        "status": "passed", "scope": "CUDA tensor compaction and noise only; no model forward",
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
        "allocator_cap_fraction": 0.01, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "plans": results, "gpu_generation_validated": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
