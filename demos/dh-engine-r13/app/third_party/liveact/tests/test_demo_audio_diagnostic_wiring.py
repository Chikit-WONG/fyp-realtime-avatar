from pathlib import Path


ROOT = Path(__file__).parents[1]
DEMO = (ROOT / "demo.py").read_text(encoding="utf-8")
WEB_API = (ROOT / "liveact_experiments" / "web_api.py").read_text(encoding="utf-8")


def test_run_forwards_opt_in_first_frame_audio_mode_without_changing_variant_code():
    assert "first_frame_audio_mode = get_first_frame_audio_spec(" in DEMO
    assert "'scope': 'additional_specialized_mode'" in DEMO
    assert "'variant_code_unchanged': True" in DEMO
    assert "**step_first_frame_audio_kwargs" in DEMO


def test_diagnostic_capture_brackets_the_scheduler_at_the_last_online_step():
    # The scheduler and diagnostic captures live in the shared step helper.
    loop = DEMO[DEMO.index("    def _denoise_one_step("):
                DEMO.index("    def generate_experiment(")]
    generation = DEMO[DEMO.index("for step_index in range(online_start"):]
    assert "self._denoise_one_step(" in generation
    noise_capture = loop.index("'stage0_noise_pred'")
    scheduler = loop.index("latent = advance_denoise_step(")
    latent_capture = loop.index("'stage0_post_step_latent'")
    assert noise_capture < scheduler < latent_capture
    assert "step_index == variant.denoise_steps - 1" in loop[:noise_capture]
    assert "initial_noise" not in loop[noise_capture:latent_capture]


def test_diagnostics_are_no_compile_single_card_and_not_benchmark_eligible():
    assert "audio diagnostics require a single-card worker started with --no_compile" in WEB_API
    assert "diagnostic runs are invalid for browser TTFF aggregation" in WEB_API
    assert "'diagnostic_only_not_for_latency': audio_diagnostics" in DEMO
    assert "'latency_valid': not audio_diagnostics" in DEMO


def test_diagnostic_files_are_finalized_and_added_to_artifact_manifest():
    assert "AudioDiagnosticSink(" in DEMO
    assert "finalize_diagnostics()" in DEMO
    assert "'audio-diagnostics'" in DEMO
    assert "'audio_diagnostics_manifest'" in DEMO
    assert "manifest.add_path(" in DEMO


def test_worker_completion_preserves_browser_request_acceptance_timing():
    merge = DEMO[DEMO.index("browser_metrics_path ="):DEMO.index(
        "with open(metrics_path", DEMO.index("browser_metrics_path =")
    )]
    assert "sample.get('run_request_to_accepted_ms')" in merge
    assert "metrics.add_timing(\n                                'run_request_to_accepted'" in merge
