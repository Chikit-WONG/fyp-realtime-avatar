import importlib.util
import json
import ast
from pathlib import Path

import numpy as np
import pytest

from liveact_experiments.audio_first_frame import (
    AUDIO_CONTEXT_BOUNDARY_POLICY,
    LEGACY_MUTED,
    T1_AUDIO_KV4,
    T1_CONTROL,
    T1_UNMUTED_SHORT_LOOKAHEAD,
    T1_UNMUTED_SINGLE,
    T4_FULL_SLICE1,
    UNMUTED_LOOKAHEAD4,
    UNMUTED_SHORT_LOOKAHEAD,
    UNMUTED_SINGLE,
    audio_context_index_plan,
    describe_first_query_audio_path,
    first_frame_decode_ranges,
    get_first_frame_audio_spec,
    get_first_frame_video_context_spec,
    get_video_context_chunk_plan,
    resolve_stage_audio_policy,
    select_first_and_full_decode_latents,
)
from liveact_experiments.audio_probe import (
    compare_embedding_arrays,
    compare_pcm_prefixes,
    generate_strong_contrast_pair,
    pcm_prefix_summary,
)


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "first_frame_audio_diagnostic.py"
MODEL_MEMORY_PATH = Path(__file__).resolve().parents[1] / "model_liveact" / "model_memory.py"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("first_frame_audio_diagnostic", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_legacy_audit_exposes_the_actual_first_query_mute():
    audit = describe_first_query_audio_path(LEGACY_MUTED)
    assert audit["video_query_latents"] == 1
    assert audit["video_future_latents_computed"] == 0
    assert audit["get_audio_emb_wav2vec_indices_for_frame0"] == [0, 0, 0, 1, 2]
    assert audit["projected_audio_latent_indices"] == [0]
    assert audit["legacy_start_f"] == 0
    assert audit["legacy_end_f_exclusive"] == 1
    assert audit["full_53_frame_window_projected_audio_latents"] == 14
    assert audit["first_query_kv_tokens"] == 32
    assert audit["audio_residual_zeroed_after_attention"] is True


def test_t4_first_query_path_records_noncausal_future_video_context():
    audit = describe_first_query_audio_path(
        LEGACY_MUTED,
        video_query_latents=4,
        video_self_attention_is_causal=False,
    )
    assert audit["video_query_latents"] == 4
    assert audit["video_future_latents_computed"] == 3
    assert audit["projected_audio_latent_indices"] == [0]
    assert audit["first_query_kv_tokens"] == 32
    assert audit["first_query_can_read_later_current_chunk_video_tokens"] is True
    assert audit["first_query_may_receive_indirect_future_audio_in_later_blocks"] is True


def test_lookahead4_gathers_audio_only_and_keeps_q_at_one_latent():
    audit = describe_first_query_audio_path(UNMUTED_LOOKAHEAD4)
    assert audit["projected_audio_latent_indices"] == [0, 1, 2, 3]
    assert audit["first_query_kv_tokens"] == 128
    assert audit["video_query_latents"] == 1
    assert audit["video_future_latents_computed"] == 0
    assert get_first_frame_audio_spec(UNMUTED_LOOKAHEAD4).adds_video_tokens is False


def test_short_lookahead_reports_unavailable_t0_history_and_boundary_repeat():
    audit = describe_first_query_audio_path(UNMUTED_SHORT_LOOKAHEAD)
    assert audit["requested_audio_context_offsets"] == [-1, 0, 1]
    assert audit["projected_audio_latent_indices"] == [0, 0, 1]
    assert audit["first_query_kv_tokens"] == 96
    assert audit["audio_context_boundary_policy"] == AUDIO_CONTEXT_BOUNDARY_POLICY
    assert audit["negative_history_unavailable_at_absolute_start"] is True
    assert audit["projected_audio_context_indices_have_repeats"] is True
    assert audit["video_query_latents"] == 1
    assert audit["video_future_latents_computed"] == 0


def test_context_plan_clamps_boundaries_without_creating_queries():
    assert audio_context_index_plan(
        encoder_latents=4,
        query_start=0,
        query_latents=1,
        offsets=(-1, 0, 1, 2),
    ) == ((0, 0, 1, 2),)
    assert audio_context_index_plan(
        encoder_latents=4,
        query_start=3,
        query_latents=1,
        offsets=(0, 1, 2, 3),
    ) == ((3, 3, 3, 3),)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        (LEGACY_MUTED, (False, None)),
        (UNMUTED_SINGLE, (True, None)),
        (UNMUTED_SHORT_LOOKAHEAD, (True, (-1, 0, 1))),
        (UNMUTED_LOOKAHEAD4, (True, (0, 1, 2, 3))),
    ],
)
def test_stage0_policy_is_explicit(mode, expected):
    assert resolve_stage_audio_policy(mode, start_f=0, query_latents=1) == expected


def test_experimental_policy_does_not_change_later_or_multi_latent_chunks():
    assert resolve_stage_audio_policy(
        UNMUTED_LOOKAHEAD4, start_f=1, query_latents=5
    ) == (False, None)
    assert resolve_stage_audio_policy(
        UNMUTED_LOOKAHEAD4, start_f=0, query_latents=6
    ) == (False, None)


def test_t4_full_compute_plan_preserves_six_latent_21_frame_bootstrap():
    spec = get_first_frame_video_context_spec(T4_FULL_SLICE1)
    plan = get_video_context_chunk_plan(T4_FULL_SLICE1)
    assert spec.dit_query_latents == 4
    assert spec.computes_future_video_latents_before_jpeg is True
    assert first_frame_decode_ranges(T4_FULL_SLICE1) == {
        "first_jpeg": (0, 1),
        "full_chunk": (0, 4),
    }
    assert plan.latent_counts(3) == (4, 2, 8)
    assert plan.frame_counts(3) == (13, 8, 32)
    assert plan.stage(1).output_frames.end == 21
    dit_output = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    first, full = select_first_and_full_decode_latents(dit_output, T4_FULL_SLICE1)
    assert first.shape == (2, 1, 3)
    assert full.shape == (2, 4, 3)
    assert np.shares_memory(first, dit_output)
    assert np.shares_memory(full, dit_output)


def test_t4_mechanism_records_actual_noncausal_current_chunk_visibility():
    spec = get_first_frame_video_context_spec(T4_FULL_SLICE1)
    assert spec.video_kv_source == (
        "four-current-video-latents-noncausal-within-current-chunk"
    )

    tree = ast.parse(MODEL_MEMORY_PATH.read_text(encoding="utf-8"))
    self_attention = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "WanSelfAttention"
    )
    forward = next(
        node for node in self_attention.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward"
    )
    calls = [node for node in ast.walk(forward) if isinstance(node, ast.Call)]
    sdpa_calls = [
        call for call in calls
        if isinstance(call.func, ast.Name) and call.func.id == "sdpa_attention"
    ]
    assert len(sdpa_calls) == 1
    # No `causal=True` override: sdpa_attention's default is False.
    assert all(keyword.arg != "causal" for keyword in sdpa_calls[0].keywords)
    sage_calls = [
        call for call in calls
        if isinstance(call.func, ast.Name) and call.func.id == "sageattn"
    ]
    assert len(sage_calls) == 1
    is_causal = next(
        keyword.value for keyword in sage_calls[0].keywords
        if keyword.arg == "is_causal"
    )
    assert isinstance(is_causal, ast.Constant) and is_causal.value is False


def test_t1_audio_kv4_never_claims_future_video_cache():
    control = get_first_frame_video_context_spec(T1_CONTROL)
    candidate = get_first_frame_video_context_spec(T1_AUDIO_KV4)
    assert control.dit_query_latents == candidate.dit_query_latents == 1
    assert candidate.computes_future_video_latents_before_jpeg is False
    assert candidate.video_kv_source == (
        "current-video-latent-plus-four-projected-audio-contexts"
    )
    assert candidate.audio_mode == UNMUTED_LOOKAHEAD4


def test_t1_unmuted_modes_isolate_residual_and_short_context_changes():
    control = get_first_frame_video_context_spec(T1_CONTROL)
    single = get_first_frame_video_context_spec(T1_UNMUTED_SINGLE)
    short = get_first_frame_video_context_spec(T1_UNMUTED_SHORT_LOOKAHEAD)
    assert control.dit_query_latents == single.dit_query_latents == short.dit_query_latents == 1
    assert single.audio_mode == UNMUTED_SINGLE
    assert short.audio_mode == UNMUTED_SHORT_LOOKAHEAD
    assert single.video_kv_source == (
        "current-video-latent-plus-one-projected-audio-context"
    )
    assert short.video_kv_source == (
        "current-video-latent-plus-boundary-replicated-short-audio-contexts"
    )
    assert get_video_context_chunk_plan(T1_UNMUTED_SINGLE).name == "micro"
    assert get_video_context_chunk_plan(T1_UNMUTED_SHORT_LOOKAHEAD).name == "micro"
    serialized = short.to_dict()
    assert serialized["audio_context_offsets"] == [-1, 0, 1]
    assert serialized["stage0_resolved_audio_context_indices"] == [0, 0, 1]
    assert serialized["audio_context_boundary_policy"] == AUDIO_CONTEXT_BOUNDARY_POLICY
    assert serialized["stage0_repeats_boundary_context"] is True


def test_generated_pair_is_different_from_t0_without_leading_silence(tmp_path):
    audio_a, audio_b = generate_strong_contrast_pair(tmp_path)
    comparison = compare_pcm_prefixes(audio_a, audio_b)
    assert comparison["strong_contrast_pass"] is True
    assert comparison["exactly_identical"] is False
    assert comparison["normalized_mae"] >= 0.25
    assert pcm_prefix_summary(audio_a)["leading_silence_ms"] <= 2.0
    assert pcm_prefix_summary(audio_b)["leading_silence_ms"] <= 2.0
    assert pcm_prefix_summary(audio_a)["first_sample"] != pcm_prefix_summary(audio_b)["first_sample"]


def test_embedding_comparison_reports_aligned_prefix_difference():
    left = np.zeros((10, 12, 8), dtype=np.float32)
    right = np.ones((12, 12, 8), dtype=np.float32)
    report = compare_embedding_arrays(left, right)
    assert report["aligned_shape"] == [10, 12, 8]
    assert report["exactly_identical"] is False
    assert report["changed_ratio"] == 1.0


def test_cli_writes_audit_and_protocol_without_torch_or_gpu(tmp_path):
    cli = _load_cli_module()
    audit_path = tmp_path / "audit.json"
    protocol_path = tmp_path / "protocol.json"
    t4_path = tmp_path / "t4.json"
    assert cli.main(["audit", "--output", str(audit_path)]) == 0
    assert cli.main(["protocol", "--output", str(protocol_path)]) == 0
    assert cli.main([
        "context-plan", "--mode", T4_FULL_SLICE1, "--output", str(t4_path)
    ]) == 0
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    t4 = json.loads(t4_path.read_text(encoding="utf-8"))
    assert audit["path"]["audio_residual_zeroed_after_attention"] is True
    assert audit["current_audio_embedding_fps_argument"]["value"] == 25
    assert len(protocol["arms"]) == 8
    assert len(protocol["four_latent_context_arms"]) == 10
    assert protocol["t4_full_slice1_contract"]["chunk_plan"] == [4, 2, 8]
    assert protocol["t1_kv4_contract"]["future_video_latents_computed"] == 0
    assert protocol["t1_unmuted_single_contract"]["projected_audio_kv_contexts"] == [0]
    assert protocol["t1_short_lookahead_contract"][
        "requested_projected_audio_offsets"
    ] == [-1, 0, 1]
    assert protocol["t1_short_lookahead_contract"][
        "resolved_stage0_projected_audio_contexts"
    ] == [0, 0, 1]
    assert protocol["t1_short_lookahead_contract"]["boundary_policy"] == (
        AUDIO_CONTEXT_BOUNDARY_POLICY
    )
    assert protocol["latency_protocol"]["separate_from_diagnostics"] is True
    assert t4["default_enabled"] is False
    assert t4["chunk_plan"]["initialization_latents"] == [4, 2]
    assert t4["decode_ranges"]["first_jpeg"] == [0, 1]


def test_diagnostic_sink_captures_small_stage0_tensors_on_cpu(tmp_path):
    torch = pytest.importorskip("torch")
    from liveact_experiments.audio_diagnostics import AudioDiagnosticSink, compare_tensors

    sink = AudioDiagnosticSink(tmp_path, metadata={"mode": UNMUTED_SINGLE})
    source = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
    sink.capture_tensor("stage0_noise_pred", source)
    sink.capture_summary("block_00_first_query_audio_attention_pre_mute", source)
    sink.record("first_query_audio_path", describe_first_query_audio_path(UNMUTED_SINGLE))
    manifest_path = sink.finalize()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["diagnostic_only_not_for_latency"] is True
    assert manifest["tensors"]["stage0_noise_pred"]["shape"] == [1, 1, 3, 4]
    assert manifest["summaries"]["block_00_first_query_audio_attention_pre_mute"]["l2"] > 0
    comparison = compare_tensors(source, source.clone())
    assert comparison["exactly_identical"] is True
    assert comparison["changed_ratio"] == 0.0


def test_cli_compares_stage0_causal_boundary_tensors(tmp_path):
    torch = pytest.importorskip("torch")
    from liveact_experiments.audio_diagnostics import AudioDiagnosticSink

    cli = _load_cli_module()
    run_a = tmp_path / "run-a"
    run_b = tmp_path / "run-b"
    for directory, offset in ((run_a, 0.0), (run_b, 1.0)):
        sink = AudioDiagnosticSink(directory)
        for name in (
            "first_query_audio_embedding",
            "stage0_noise_pred",
            "stage0_post_step_latent",
        ):
            sink.capture_tensor(name, torch.tensor([offset, 2.0]))
        sink.capture_summary(
            "block_00_first_query_audio_attention_pre_mute",
            torch.tensor([offset, 2.0]),
        )
        sink.finalize()
    report_path = tmp_path / "comparison.json"
    assert cli.main([
        "compare-runs", str(run_a), str(run_b), "--output", str(report_path)
    ]) == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    for name in (
        "first_query_audio_embedding",
        "stage0_noise_pred",
        "stage0_post_step_latent",
    ):
        assert report["tensor_comparisons"][name]["exactly_identical"] is False
        assert report["tensor_comparisons"][name]["changed_ratio"] == 0.5


def test_single_stream_attention_lookahead_changes_only_audio_kv_length_on_cpu():
    torch = pytest.importorskip("torch")
    pytest.importorskip("einops")
    from model_liveact.attention import SingleStreamAttention

    class IdentityNorm(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, value):
            return value

    torch.manual_seed(7)
    attention = SingleStreamAttention(
        dim=8,
        encoder_hidden_states_dim=4,
        num_heads=2,
        qkv_bias=True,
        qk_norm=False,
        norm_layer=IdentityNorm,
    ).eval()
    video_q = torch.randn(1, 6, 8)  # exactly one 2x3 video-latent query
    projected_audio = torch.randn(1, 4, 2, 4)  # four projected contexts, two tokens each
    legacy = attention(
        video_q,
        projected_audio,
        shape=(1, 2, 3),
        start_f=0,
    )
    lookahead = attention(
        video_q,
        projected_audio,
        shape=(1, 2, 3),
        start_f=0,
        audio_context_offsets=(0, 1, 2, 3),
    )
    assert legacy.shape == lookahead.shape == video_q.shape
    assert not torch.equal(legacy, lookahead)


def test_audio_policy_is_specializable_by_torch_compile_without_graph_break():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "compile"):
        pytest.skip("torch.compile unavailable")

    class PolicyModule(torch.nn.Module):
        def forward(self, value, mode=LEGACY_MUTED):
            unmute, _ = resolve_stage_audio_policy(
                mode, start_f=0, query_latents=1
            )
            return value + (1 if unmute else 0)

    compiled = torch.compile(PolicyModule(), backend="eager", fullgraph=True)
    value = torch.tensor(2.0)
    assert compiled(value, mode=LEGACY_MUTED).item() == 2.0
    assert compiled(value, mode=UNMUTED_LOOKAHEAD4).item() == 3.0
