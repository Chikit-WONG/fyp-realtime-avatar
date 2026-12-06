"""Compile finite flexible-cache phases before publishing a real run."""
from dataclasses import replace
import torch
from liveact_experiments.chunk_plan import HalfOpenRange


def runtime_shapes(plan):
    # These are compilation inputs, not emitted video or persistent history.
    stages = list(plan.stages(plan.compression_start_stage_index + 2))
    template = stages[-1]
    for compressed in (False, True):
        for write in (range(6, 14) if not compressed else (6, 7)):
            for count in (1, 2, 4):
                if write + count > plan.cache_capacity_latents:
                    continue
                stages.append(replace(
                    template, role='steady', latent_count=count,
                    cache_write_latents=HalfOpenRange(write, write + count),
                    cache_valid_latents=HalfOpenRange(0, write + count),
                    compress_before=compressed,
                    cache_valid_before_latents=write + 8 if compressed else write,
                ))
    return stages


def prime(worker, plan, variant, static, audio, timesteps, active_range):
    if plan.cache_capacity_latents != 15 or plan.steady_latents != 4:
        raise ValueError('full-phase warmup supports the 1,2,4 flexible plan only')
    producer = worker.stream_step0
    if producer is None:
        raise ValueError('full-phase warmup requires the streaming step-0 producer')
    spatial = (worker.height // worker.vae_stride[1], worker.width // worker.vae_stride[2])
    generator = torch.Generator(device=worker.device).manual_seed(42)
    stages = runtime_shapes(plan)
    for index, stage in enumerate(stages):
        latent = torch.randn(16, stage.latent_count, *spatial,
                             device=worker.device, dtype=torch.bfloat16, generator=generator)
        producer.submit(-1000 - index, stage, latent, static['context'], active_range_fp8=active_range)
        producer.take(-1000 - index, worker.device, timeout=180)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            worker._configure_cache_stage(1, stage, worker.frame_len, active_range_fp8=active_range)
            write = stage.cache_write_tokens(worker.frame_len)
            worker.wan_i2v_model(
                [latent], t=timesteps[1], kv_cache=worker.kv_cache[1], skip_audio=False,
                context=static['context'], clip_fea=static['clip_context'],
                ref_target_masks=static['ref_target_masks'], audio=audio,
                y=static['y'][:, :, stage.cache_write_latents.start:stage.cache_write_latents.end],
                start_idx=write.start, end_idx=write.end, update_cache=stage.compress_before,
                roi_mode='full', temporal_start=stage.cache_write_latents.start,
            )
        print(f'[DiTWarmup] phase={stage.cache_write_latents.start} T={stage.latent_count} '
              f'compress={stage.compress_before} role={stage.role}', flush=True)
    # No warmup history or predictions may enter real generation.
    producer.start_run(
        plan.cache_capacity_latents, static['y'], static['clip_context'],
        static['ref_target_masks'], variant.timesteps,
        reference_bank=(worker._speed_anchor.banks[variant.timesteps[0]]
                        if hasattr(worker, '_speed_anchor') else None),
    )
    torch.cuda.synchronize(worker.device)
    print(f'[DiTWarmup] completed {len(stages)} shapes on both devices', flush=True)
