from types import SimpleNamespace as NS
import pytest

from liveact_experiments.optimization_policy import (
    PROFILE, configure, validate_worker, validate_run,
)


def args(**kw):
    values = dict(optimization_profile='manual', chunk_schedule=(1, 2, 4),
                  stream_step0_device=None, dit_warm_all_phases=None,
                  extra_reference_latents=None, no_compile=False,
                  gemm_precision='fp4', fp8_kv_cache=True, block_offload=False,
                  pipeline_step0_device='', pipeline_vae_device='', cuda_graph_dit=False)
    return NS(**(values | kw))


def check(options=None, env=None, world=1, caps=None):
    options = options or args()
    env = {} if env is None else dict(env)
    configure(options, env)
    validate_worker(options, env, world, 0, {0: (12, 0), 1: (12, 0)} if caps is None else caps)
    return env


def test_default_does_not_enable_or_allocate_a_second_dit():
    assert check(args(gemm_precision='fp8', fp8_kv_cache=False), caps={0: (8, 0)}) == {}


def test_profile_is_explicit_and_wide_kv_stays_separate():
    options = args(optimization_profile=PROFILE, chunk_schedule=None)
    env = check(options)
    assert env['LIVEACT_STREAM_STEP0'] == env['LIVEACT_FAST_ROPE'] == '1'
    assert env['LIVEACT_EXTRA_REFERENCE_LATENTS'] == '2'
    assert options.chunk_schedule == (1, 2, 4)
    assert 'LIVEACT_FP4_CROSS_KV_WIDE' not in env
    assert 'LIVEACT_ALLOW_SHARED_VAE' not in env


def test_explicit_environment_can_disable_independent_profile_features():
    env = check(args(optimization_profile=PROFILE), {'LIVEACT_SAGE_V_FUSED': '0'})
    assert env['LIVEACT_SAGE_V_FUSED'] == '0'


def test_cli_device_selects_streaming_and_overrides_environment():
    env = check(args(stream_step0_device='cuda:1'), {'LIVEACT_STREAM_STEP0': '0'})
    assert env['LIVEACT_STREAM_STEP0'] == '1'
    assert env['LIVEACT_STREAM_STEP0_DEVICE'] == 'cuda:1'


@pytest.mark.parametrize('device', ['cpu', 'cuda', 'cuda:0', 'cuda:2'])
def test_auxiliary_device_must_be_distinct_and_visible(device):
    with pytest.raises(ValueError, match='CUDA device'):
        check(args(stream_step0_device=device))


@pytest.mark.parametrize('changes', [dict(no_compile=True), dict(gemm_precision='fp8'),
                                    dict(fp8_kv_cache=False), dict(block_offload=True),
                                    dict(pipeline_step0_device='cuda:1')])
def test_streaming_rejects_incompatible_execution_modes(changes):
    with pytest.raises(ValueError):
        check(args(**changes), {'LIVEACT_STREAM_STEP0': '1'})


def test_shared_vae_is_not_silently_enabled():
    with pytest.raises(ValueError, match='ALLOW_SHARED_VAE'):
        check(args(pipeline_vae_device='cuda:1'), {'LIVEACT_STREAM_STEP0': '1'})
    check(args(pipeline_vae_device='cuda:1'),
          {'LIVEACT_STREAM_STEP0': '1', 'LIVEACT_ALLOW_SHARED_VAE': '1'})


@pytest.mark.parametrize('key', ['LIVEACT_NVFP4_M256', 'LIVEACT_SAGE_V_FUSED',
                               'LIVEACT_FP4_ATTN_EPILOGUE', 'LIVEACT_FP4_CROSS_KV_WIDE'])
def test_sm120_libraries_check_both_dit_devices(key):
    with pytest.raises(ValueError, match='SM120'):
        check(env={key: '1', 'LIVEACT_STREAM_STEP0': '1'}, caps={0: (12, 0), 1: (8, 0)})


@pytest.mark.parametrize('changes,env', [
    ({}, {'LIVEACT_EXTRA_REFERENCE_LATENTS': '1'}),
    ({'cuda_graph_dit': True}, {'LIVEACT_EXTRA_REFERENCE_LATENTS': '2'}),
    ({}, {'LIVEACT_EXTRA_REFERENCE_LATENTS': '2', 'LIVEACT_STREAM_STEP0_GRAPH': '1'}),
    ({}, {'LIVEACT_FUSED_KV_INPUTS': '1'}),
    ({}, {'LIVEACT_STREAM_SILENCE_CACHE': '1'}),
    ({}, {'LIVEACT_DIT_WARM_ALL_PHASES': '1'}),
    ({'chunk_schedule': (1, 2)}, {'LIVEACT_STREAM_STEP0': '1', 'LIVEACT_DIT_WARM_ALL_PHASES': '1'}),
])
def test_independent_switch_dependencies(changes, env):
    with pytest.raises(ValueError):
        check(args(**changes), env)


def test_full_phase_warmup_does_not_require_reference_banks():
    check(env={'LIVEACT_STREAM_STEP0': '1', 'LIVEACT_DIT_WARM_ALL_PHASES': '1'})


def test_sequence_parallel_is_a_different_execution_mode():
    with pytest.raises(ValueError, match='single-rank'):
        check(env={'LIVEACT_STREAM_STEP0': '1'}, world=2)
    check(args(gemm_precision='fp8'), world=2)


def test_environment_boolean_validation_matches_literal_runtime_switches():
    env = check(env={'LIVEACT_CONVKV_NHD': 'true'})
    assert env['LIVEACT_CONVKV_NHD'] == '1'
    with pytest.raises(ValueError, match='boolean'):
        check(env={'LIVEACT_CONVKV_NHD': 'perhaps'})


def test_run_checks_before_model_work():
    variant = NS(code='V', denoise_steps=2, roi_mode='full', background_lock=False)
    plan = NS(is_flexible=True, cache_capacity_latents=15, steady_latents=4)
    env = {'LIVEACT_STREAM_STEP0': '1', 'LIVEACT_EXTRA_REFERENCE_LATENTS': '2',
           'LIVEACT_DIT_WARM_ALL_PHASES': '1'}
    validate_run(variant, plan, env)
    for field, value in [('code', 'G'), ('denoise_steps', 4), ('roi_mode', 'kv'), ('background_lock', True)]:
        with pytest.raises(ValueError):
            validate_run(NS(**(vars(variant) | {field: value})), plan, env)
    with pytest.raises(ValueError):
        validate_run(variant, NS(is_flexible=False), env)
    with pytest.raises(ValueError):
        validate_run(variant, NS(is_flexible=True, cache_capacity_latents=15, steady_latents=2), env)


@pytest.mark.parametrize('key', ['PYTORCH_ALLOC_CONF', 'PYTORCH_CUDA_ALLOC_CONF'])
def test_dual_thread_allocator_contract_is_explicit(key):
    with pytest.raises(ValueError, match='classic allocator'):
        check(env={'LIVEACT_STREAM_STEP0': '1', key: 'max_split_size_mb:512,expandable_segments:True'})
    with pytest.raises(ValueError, match='classic allocator'):
        check(env={'LIVEACT_STREAM_STEP0': '1', key: ' expandable_segments : true  '})
    with pytest.raises(ValueError, match='classic allocator'):
        check(env={'LIVEACT_STREAM_STEP0': '1', 'PYTORCH_ALLOC_CONF': 'expandable_segments:False',
                   'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True'})
    check(env={'LIVEACT_STREAM_STEP0': '1', key: 'max_split_size_mb:512'})


@pytest.mark.parametrize('value', ['-0.1', 'nan', 'inf'])
def test_audio_encode_ahead_rejects_invalid_values(value):
    with pytest.raises(ValueError, match='finite and non-negative'):
        configure(args(), {'LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC': value})


def test_profile_audio_window_allows_explicit_unbounded_rollback():
    env = {'LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC': '0'}
    configure(args(optimization_profile=PROFILE), env)
    assert env['LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC'] == '0'
