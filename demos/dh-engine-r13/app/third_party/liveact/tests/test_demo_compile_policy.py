from pathlib import Path


SOURCE = (Path(__file__).parents[1] / "demo.py").read_text(encoding="utf-8")


def test_dynamo_limit_covers_temporal_and_roi_specializations():
    assert "DYNAMO_RECOMPILE_LIMIT = 1024" in SOURCE
    assert "DYNAMO_ACCUMULATED_RECOMPILE_LIMIT = 4096" in SOURCE
    configure_at = SOURCE.index("torch._dynamo.config.recompile_limit = max")
    compile_at = SOURCE.index("self.wan_i2v_model = torch.compile")
    assert configure_at < compile_at


def test_effective_dynamo_limits_are_recorded_in_run_metadata():
    assert "'dynamo_recompile_limit': int(torch._dynamo.config.recompile_limit)" in SOURCE
    assert "'dynamo_accumulated_recompile_limit': int(" in SOURCE


def test_dual_gpu_reference_skips_experimental_micro_shape_warmup():
    guarded_micro_warmup = (
        "if self.world_size == 1:\n"
        "                    self._reset_kv_cache()\n"
        "                    micro_plan = get_chunk_plan('micro')"
    )
    assert guarded_micro_warmup in SOURCE


def test_avatar_preparation_caches_the_complete_six_latent_noise_field():
    prepare_start = SOURCE.index("def _prepare_static_conditions")
    prepare_end = SOURCE.index("def _stage_background_tensors", prepare_start)
    prepare_source = SOURCE[prepare_start:prepare_end]
    assert prepare_source.count("self._build_initial_noise_field(") == 2
    assert "self._initial_noise(\n            plan.stage(0)" not in prepare_source

    helper_start = SOURCE.index("def _build_initial_noise_field")
    helper_end = SOURCE.index("def prepare_first_step", helper_start)
    helper_source = SOURCE[helper_start:helper_end]
    assert "16,\n            6," in helper_source


def test_stage_scope_transition_is_audited_and_never_retains_background_kv():
    assert "compact_full_frame_kv_prefix(" in SOURCE
    assert "'background_kv_retained_in_active_attention_after_transition'" in SOURCE
    assert "'inactive_full_cache_storage_retained_after_transition'" in SOURCE
    assert "'inactive_full_cache_used_after_transition'" in SOURCE
    assert "'cache_transition_background_kv_tokens_retained', 0" in SOURCE
    assert "'stage_scope_policy': variant.stage_scope_policy" in SOURCE
    assert "'stage_scope_execution': dict(" in SOURCE


def test_border_strip_v3_records_fallback_and_post_stage_claim_scope():
    assert "profile=variant.mask_profile" in SOURCE
    assert "lock_alpha=profiles_np['lock']" in SOURCE
    assert "mask_diagnostics=profile_diagnostics" in SOURCE
    assert "'post_stage0_token_reduction_ppm'" in SOURCE
    assert "'roi_selector_fallback_count'" in SOURCE
    assert "'roi_selection'" in SOURCE
    assert "'token_acceleration_claim_eligible'" in SOURCE
    assert "minimum_claim_reduction" in SOURCE
    assert "post_stage0_reduction >= minimum_claim_reduction" in SOURCE


def test_kv_metrics_distinguish_selected_payload_from_total_resident_pool():
    assert "def _kv_cache_storage_bytes(cache):" in SOURCE
    assert "'kv_bytes_selected_payload'" in SOURCE
    assert "'kv_scale_bytes_selected'" in SOURCE
    assert "'kv_bytes_resident_total'" in SOURCE
    assert "'resident_pool_includes_inactive_caches': True" in SOURCE
