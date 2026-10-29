"""Explicit worker optimization selection and validation, without CUDA imports."""
from __future__ import annotations

import re
import math

PROFILE = 'sm120-stream-step0'
# Wide cross-KV retains the narrow weights for step0 copying; opt in separately
# because the measured configuration costs roughly 1.5--1.7 GiB per device.
PROFILE_DEFAULTS = {
    'LIVEACT_STREAM_STEP0': '1',
    'LIVEACT_STREAM_STEP0_GRAPH': '0',
    'LIVEACT_EXTRA_REFERENCE_LATENTS': '2',
    'LIVEACT_DIT_WARM_ALL_PHASES': '1',
    'LIVEACT_PROMPT_CACHE': '1',
    'LIVEACT_STREAM_AUDIO_INCREMENTAL': '1',
    'LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC': '0.8',
    'LIVEACT_STREAM_SILENCE_CACHE': '1',
    'LIVEACT_NVFP4_M256': '1',
    'LIVEACT_FUSED_KV_INPUTS': '1',
    'LIVEACT_FAST_ROPE': '1',
    'LIVEACT_CONVKV_NHD': '1',
    'LIVEACT_SAGE_V_FUSED': '1',
    'LIVEACT_FP4_ATTN_EPILOGUE': '1',
}
SM120_FLAGS = ('LIVEACT_NVFP4_M256', 'LIVEACT_SAGE_V_FUSED',
               'LIVEACT_FP4_ATTN_EPILOGUE', 'LIVEACT_FP4_CROSS_KV_WIDE')
FP4_FLAGS = ('LIVEACT_NVFP4_M256', 'LIVEACT_FP4_ATTN_EPILOGUE',
            'LIVEACT_FP4_CROSS_KV_WIDE')


def enabled(env, key):
    return str(env.get(key, '0')).strip().lower() in ('1', 'true', 'yes', 'on')


def configure(args, env):
    """CLI beats environment; a profile only fills absent environment keys."""
    profile = getattr(args, 'optimization_profile', 'manual')
    if profile not in ('manual', PROFILE):
        raise ValueError('unknown optimization profile: ' + profile)
    if profile == PROFILE:
        if getattr(args, 'chunk_schedule', None) is None:
            args.chunk_schedule = (1, 2, 4)
        for key, value in PROFILE_DEFAULTS.items():
            env.setdefault(key, value)
    device = getattr(args, 'stream_step0_device', None)
    if device is not None:
        env['LIVEACT_STREAM_STEP0'] = '1'
        env['LIVEACT_STREAM_STEP0_DEVICE'] = device
    for attribute, key in [('dit_warm_all_phases', 'LIVEACT_DIT_WARM_ALL_PHASES'),
                           ('extra_reference_latents', 'LIVEACT_EXTRA_REFERENCE_LATENTS')]:
        value = getattr(args, attribute, None)
        if value is not None:
            env[key] = str(int(value))
    # Existing implementations historically read literal "1". Normalize these
    # switches once so validation and execution cannot disagree about "true".
    for key in set(PROFILE_DEFAULTS) | set(SM120_FLAGS):
        if key not in env or key in {'LIVEACT_EXTRA_REFERENCE_LATENTS', 'LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC'}:
            continue
        value = str(env[key]).strip().lower()
        if value not in ('0', '1', 'true', 'false', 'yes', 'no', 'on', 'off'):
            raise ValueError(key + ' must be a boolean')
        env[key] = '1' if enabled(env, key) else '0'
    ahead = float(env.get('LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC', '0'))
    if not math.isfinite(ahead) or ahead < 0:
        raise ValueError('LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC must be finite and non-negative')
    if profile == PROFILE and not enabled(env, 'LIVEACT_STREAM_STEP0'):
        raise ValueError(PROFILE + ' requires LIVEACT_STREAM_STEP0=1')


def cuda_index(value, name):
    match = re.fullmatch(r'cuda:(\d+)', str(value))
    if match is None:
        raise ValueError(name + ' must identify an explicit CUDA device')
    return int(match[1])


def validate_worker(args, env, world_size, primary_device, capabilities):
    """Reject incompatible explicit requests before loading weights/libraries.

    capabilities is {visible CUDA index: (major, minor)} supplied by the caller;
    this module remains usable in CPU-only configuration checks.
    """
    stream = enabled(env, 'LIVEACT_STREAM_STEP0')
    refs = str(env.get('LIVEACT_EXTRA_REFERENCE_LATENTS', '0') or '0')
    if refs not in ('0', '2'):
        raise ValueError('LIVEACT_EXTRA_REFERENCE_LATENTS supports only 0 or 2')
    compiled = not getattr(args, 'no_compile', False)
    precision = getattr(args, 'gemm_precision', 'fp8')
    devices = {primary_device}
    hopper_fp8 = enabled(env, 'LIVEACT_HOPPER_FP8_STEP0')
    if hopper_fp8 and (not stream or precision != 'fp8'
                       or getattr(args, 'optimization_profile', 'manual') != 'manual'
                       or any(enabled(env, key) for key in SM120_FLAGS)):
        raise ValueError('Hopper FP8 step0 requires explicit manual FP8 streaming without SM120 kernels')
    if stream:
        allocator = ','.join(env.get(key, '') for key in
                             ('PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'))
        if re.search(r'(?:^|,)\s*expandable_segments\s*:\s*(?:true|1)\s*(?:,|$)', allocator, re.I):
            raise ValueError('stream step0 requires the classic allocator; expandable_segments is not validated for dual threads')
        if (world_size != 1 or (precision != 'fp4' and not hopper_fp8)
                or not getattr(args, 'fp8_kv_cache', False) or not compiled
                or getattr(args, 'block_offload', False)):
            raise ValueError('stream step0 requires compiled single-rank FP4 / FP8 KV without block offload')
        if getattr(args, 'pipeline_step0_device', ''):
            raise ValueError('offline step0 and streaming step0 cannot be combined')
        auxiliary = cuda_index(env.get('LIVEACT_STREAM_STEP0_DEVICE', 'cuda:1'),
                               'LIVEACT_STREAM_STEP0_DEVICE')
        if auxiliary == primary_device or auxiliary not in capabilities:
            raise ValueError('stream step0 requires a distinct visible CUDA device')
        devices.add(auxiliary)
        vae = getattr(args, 'pipeline_vae_device', '')
        if (vae and cuda_index(vae, 'pipeline_vae_device') == auxiliary
                and not enabled(env, 'LIVEACT_ALLOW_SHARED_VAE')):
            raise ValueError('shared step0 / VAE device requires LIVEACT_ALLOW_SHARED_VAE=1')
    if hopper_fp8 and any(capabilities.get(index) != (9, 0) for index in devices):
        raise ValueError('Hopper FP8 step0 requires SM90 on both DiT devices')
    if refs == '2':
        if (world_size != 1 or not compiled or getattr(args, 'cuda_graph_dit', False)
                or enabled(env, 'LIVEACT_STREAM_STEP0_GRAPH')
                or getattr(args, 'pipeline_step0_device', '')):
            raise ValueError('REF2 requires compiled single-rank inference without CUDA Graph or offline step0')
    if enabled(env, 'LIVEACT_DIT_WARM_ALL_PHASES'):
        if not stream or not compiled:
            raise ValueError('full-phase warmup requires compiled streaming step0')
        schedule = getattr(args, 'chunk_schedule', None)
        if schedule is not None and tuple(schedule) != (1, 2, 4):
            raise ValueError('full-phase warmup is validated only with chunk schedule 1,2,4')
    if any(enabled(env, key) for key in FP4_FLAGS) and precision != 'fp4':
        raise ValueError('requested FP4 optimization requires --gemm_precision fp4')
    if any(enabled(env, key) for key in SM120_FLAGS):
        if any(capabilities.get(index) != (12, 0) for index in devices):
            raise ValueError('requested SM120 optimization requires SM120 on every DiT device')
    if enabled(env, 'LIVEACT_FUSED_KV_INPUTS'):
        if (not compiled or not getattr(args, 'fp8_kv_cache', False) or refs != '2'
                or not enabled(env, 'LIVEACT_FAST_ROPE')):
            raise ValueError('fused KV inputs require compiled FP8 KV with FAST_ROPE and REF2=2')
    if enabled(env, 'LIVEACT_STREAM_SILENCE_CACHE') and not enabled(env, 'LIVEACT_STREAM_AUDIO_INCREMENTAL'):
        raise ValueError('silence feature cache requires incremental stream audio encoding')
    if world_size != 1 and any(enabled(env, key) for key in (
            *SM120_FLAGS, 'LIVEACT_CONVKV_NHD', 'LIVEACT_FUSED_KV_INPUTS',
            'LIVEACT_DIT_WARM_ALL_PHASES')):
        raise ValueError('these optimization switches target single-rank Wan, not sequence parallelism')


def validate_run(variant, plan, env):
    if enabled(env, 'LIVEACT_STREAM_STEP0') or env.get('LIVEACT_EXTRA_REFERENCE_LATENTS', '0') == '2':
        if (variant.code != 'V' or variant.denoise_steps != 2
                or variant.roi_mode != 'full' or variant.background_lock):
            raise ValueError('stream step0 / REF2 require two-step full-frame variant V without background lock')
    if enabled(env, 'LIVEACT_STREAM_STEP0') and not getattr(plan, 'is_flexible', False):
        raise ValueError('stream step0 requires a flexible chunk plan')
    if enabled(env, 'LIVEACT_DIT_WARM_ALL_PHASES'):
        if plan.cache_capacity_latents != 15 or plan.steady_latents != 4:
            raise ValueError('full-phase warmup requires the 1,2,4 flexible plan')
