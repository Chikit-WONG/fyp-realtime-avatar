import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from liveact_experiments.audio_first_frame import (
    T1_AUDIO_KV4,
    T1_CONTROL,
    T1_UNMUTED_SHORT_LOOKAHEAD,
    T1_UNMUTED_SINGLE,
    T4_FULL_SLICE1,
)
from liveact_experiments.first_frame_probe import (
    TIMING_FIELDS,
    audio_sensitivity_curve,
    boundary_quality,
    frame_difference,
    latent_seed_sequence,
    summarize_timing_trials,
)


SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "run_first_frame_context_probe.py"
)
SCHEMA_PATH = SCRIPT_PATH.with_name("first_frame_context_probe.schema.json")


def _load_script():
    spec = importlib.util.spec_from_file_location("run_first_frame_context_probe", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frame_difference_supports_soft_person_weights():
    left = np.zeros((2, 2, 3), dtype=np.uint8)
    right = left.copy()
    right[0, 0] = 20
    mask = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    full = frame_difference(left, right)
    person = frame_difference(left, right, mask=mask)
    assert full["exactly_identical"] is False
    assert person["mae_0_255"] == 20.0
    assert person["changed_ratio_gt_1"] == 1.0
    assert person["mae_0_255"] > full["mae_0_255"]


def test_audio_curve_reports_first_and_continuous_sensitive_frames():
    video_a = np.zeros((6, 3, 3, 3), dtype=np.uint8)
    video_b = video_a.copy()
    video_b[1:] = 20
    curve = audio_sensitivity_curve(video_a, video_b, continuous_frames=3)
    assert curve["first_audio_sensitive_frame_zero_based"] == 1
    assert curve["first_audio_sensitive_frame_one_based"] == 2
    assert curve["continuous_audio_sensitive_onset_zero_based"] == 1
    assert curve["continuous_audio_sensitive_onset_one_based"] == 2
    assert curve["per_frame"][0]["exactly_identical"] is True


def test_boundary_quality_keeps_transition_and_excess_flicker_separate():
    video = np.zeros((8, 4, 4, 3), dtype=np.uint8)
    video[2:] = 30
    # Add smaller later transitions so the boundary has a measurable excess.
    for index in range(3, 8):
        video[index] = 30 + index
    report = boundary_quality(video, boundary_frame=2)
    assert report["before_frame_zero_based"] == 1
    assert report["boundary_frame_zero_based"] == 2
    assert report["transition"]["mae_0_255"] == 30.0
    assert report["adjacent_frame_ssim"]["status"] == "ok"
    assert report["boundary_excess_flicker"]["status"] == "ok"


def test_timing_summary_preserves_raw_samples_and_p50_p95():
    trials = []
    for value in (1.0, 2.0, 10.0):
        trial = {field: value for field in TIMING_FIELDS}
        trial["vae_full_chunk_ms"] = None
        trials.append(trial)
    summary = summarize_timing_trials(trials)
    assert summary["wan_stage0_ms"]["samples"] == [1.0, 2.0, 10.0]
    assert summary["wan_stage0_ms"]["p50"] == 2.0
    assert summary["wan_stage0_ms"]["p95"] == pytest.approx(9.2)
    assert summary["vae_full_chunk_ms"]["status"] == "N/A"


def test_absolute_latent_seed_schedule_matches_t1_and_t4_prefixes():
    t1_first = latent_seed_sequence(42, start_latent=0, latent_count=1)
    t4_first = latent_seed_sequence(42, start_latent=0, latent_count=4)
    assert t1_first == t4_first[:1]
    assert t4_first == (42, 104771, 209500, 314229)
    assert latent_seed_sequence(42, start_latent=4, latent_count=2) == (
        t4_first[-1] + 104729,
        t4_first[-1] + 2 * 104729,
    )


def test_machine_readable_schema_tracks_every_raw_timing_field():
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["properties"]["schema_version"]["const"] == 1
    assert tuple(schema["$defs"]["timings"]["required"]) == TIMING_FIELDS
    mode_names = set(
        schema["properties"]["protocol"]["properties"]["modes"]["items"]["enum"]
    )
    assert mode_names == {
        T1_CONTROL,
        T1_UNMUTED_SINGLE,
        T1_UNMUTED_SHORT_LOOKAHEAD,
        T1_AUDIO_KV4,
        T4_FULL_SLICE1,
    }
    spec_schema = schema["$defs"]["mode_result"]["properties"]["spec"]
    assert "stage0_resolved_audio_context_indices" in spec_schema["required"]
    assert spec_schema["properties"]["audio_context_boundary_policy"]["const"] == (
        "clamp-repeat-to-[0,last]"
    )


def test_event_availability_does_not_mistake_jpeg_for_continuous_frames():
    runner = _load_script()
    timing = {
        field: {
            "status": "measured",
            "unit": "ms",
            "samples": [10.0],
            "p50": float(index + 1) * 10.0,
            "p95": float(index + 1) * 11.0,
        }
        for index, field in enumerate(TIMING_FIELDS)
    }
    first_chunk = runner._event_ready_ms(
        0,
        first_chunk_frames=13,
        timing_summary=timing,
        isolated_first_jpeg_can_satisfy=False,
    )
    assert first_chunk["timing_field"] == "first_chunk_host_ready_ms"
    jpeg = runner._event_ready_ms(
        0,
        first_chunk_frames=13,
        timing_summary=timing,
        isolated_first_jpeg_can_satisfy=True,
    )
    assert jpeg["timing_field"] == "visual_first_frame_ready_ms"
    completion = runner._event_ready_ms(
        2,
        first_chunk_frames=1,
        timing_summary=timing,
    )
    assert completion["timing_field"] == "bootstrap_21_frames_ready_ms"


def test_gpu_cli_parser_defaults_to_all_five_isolated_modes(tmp_path):
    runner = _load_script()
    args = runner.build_parser().parse_args(
        [
            "--ckpt-dir", str(tmp_path / "ckpt"),
            "--wav2vec-dir", str(tmp_path / "wav2vec"),
            "--avatar", str(tmp_path / "avatar.png"),
            "--audio-a", str(tmp_path / "a.wav"),
            "--audio-b", str(tmp_path / "b.wav"),
            "--output", str(tmp_path / "report.json"),
        ]
    )
    assert tuple(args.modes) == (
        T1_CONTROL,
        T1_UNMUTED_SINGLE,
        T1_UNMUTED_SHORT_LOOKAHEAD,
        T4_FULL_SLICE1,
        T1_AUDIO_KV4,
    )
    assert args.size == "256*416"
    assert args.fp8_kv_cache is True


def test_gpu_cli_accepts_each_new_t1_ablation_as_an_independent_mode(tmp_path):
    runner = _load_script()
    args = runner.build_parser().parse_args(
        [
            "--ckpt-dir", str(tmp_path / "ckpt"),
            "--wav2vec-dir", str(tmp_path / "wav2vec"),
            "--avatar", str(tmp_path / "avatar.png"),
            "--audio-a", str(tmp_path / "a.wav"),
            "--audio-b", str(tmp_path / "b.wav"),
            "--output", str(tmp_path / "report.json"),
            "--modes", T1_UNMUTED_SINGLE, T1_UNMUTED_SHORT_LOOKAHEAD,
        ]
    )
    assert tuple(args.modes) == (
        T1_UNMUTED_SINGLE,
        T1_UNMUTED_SHORT_LOOKAHEAD,
    )


def test_gpu_cli_wires_same_t4_output_to_first_and_full_vae_views():
    source = SCRIPT_PATH.read_text(encoding="utf-8")
    assert "select_first_and_full_decode_latents" in source
    assert "first_video = engine.vae.decode(first_latent)" in source
    assert "first_chunk_video = engine.vae.decode(full_chunk_latent)" in source
    assert "mode == T4_FULL_SLICE1" in source
    assert "first_frame_audio_mode=spec.audio_mode" in source
    assert "audio_diagnostic_sink=(diagnostic_sink if stage_index == 0 else None)" in source

    model_source = (
        SCRIPT_PATH.parents[1] / "model_liveact" / "model_memory.py"
    ).read_text(encoding="utf-8")
    assert "first_query_audio_embedding = audio_embedding.index_select" in model_source
    assert "and int(N_t) == 1" not in model_source


def test_diagnostic_and_latency_protocols_cannot_be_mixed(tmp_path, monkeypatch):
    runner = _load_script()
    args = runner.build_parser().parse_args(
        [
            "--ckpt-dir", str(tmp_path),
            "--wav2vec-dir", str(tmp_path),
            "--avatar", str(tmp_path / "avatar.png"),
            "--audio-a", str(tmp_path / "a.wav"),
            "--audio-b", str(tmp_path / "b.wav"),
            "--output", str(tmp_path / "report.json"),
            "--diagnostic-hooks",
        ]
    )
    import builtins

    original_import = builtins.__import__

    def no_gpu_import(name, *args, **kwargs):
        if name == "torch":
            raise AssertionError("Protocol argument validation must not import torch")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_gpu_import)
    with pytest.raises(ValueError, match="requires --no-compile"):
        runner.run_probe(args)


def test_compiled_report_can_attach_only_validated_tensor_diagnostics(tmp_path):
    runner = _load_script()
    modes = [
        T1_CONTROL,
        T1_UNMUTED_SINGLE,
        T1_UNMUTED_SHORT_LOOKAHEAD,
        T4_FULL_SLICE1,
        T1_AUDIO_KV4,
    ]
    inputs = {
        "avatar": {"sha256": "a" * 64},
        "audio": {
            "audio_a": {"sha256": "b" * 64},
            "audio_b": {"sha256": "c" * 64},
        },
        "prompt": "fixed",
        "seed": 42,
        "resolution": [256, 416],
        "denoise_timesteps": [1000.0, 0.0],
    }
    source = {
        "schema_version": 1,
        "protocol": {
            "diagnostic_hooks": True,
            "compiled": False,
            "modes": modes,
        },
        "inputs": inputs,
        "environment": {
            "git_revision": "d" * 40,
            "git_dirty": False,
            "model_revisions": {"liveact": "fixed"},
        },
        "within_mode_audio_comparisons": {
            mode: {"diagnostic_tensor_comparison": {"status": "measured", "mode": mode}}
            for mode in modes
        },
    }
    source_path = tmp_path / "diagnostic.json"
    source_path.write_text(json.dumps(source), encoding="utf-8")
    compiled = {
        "protocol": {"modes": modes},
        "inputs": inputs,
        "environment": {
            "git_revision": "d" * 40,
            "git_dirty": False,
            "model_revisions": {"liveact": "fixed"},
        },
        "within_mode_audio_comparisons": {
            mode: {"diagnostic_tensor_comparison": {"status": "N/A"}}
            for mode in modes
        },
    }
    runner._attach_diagnostic_source(compiled, source_path)
    assert compiled["protocol"]["diagnostic_source"]["validated_same_inputs"] is True
    assert compiled["protocol"]["diagnostic_source"]["latency_samples_imported"] is False
    assert all(
        compiled["within_mode_audio_comparisons"][mode][
            "diagnostic_tensor_comparison"
        ]["status"]
        == "measured"
        for mode in modes
    )
