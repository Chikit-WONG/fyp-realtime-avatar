#!/usr/bin/env python3
"""Audit, stimulate, and compare LiveAct's first-latent audio path.

The diagnostic tensor hooks force device-to-host synchronization and must not
be enabled in TTFF measurements.  Use paired diagnostic runs for causality and
separate 2-warmup/20-measurement browser runs for latency.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from liveact_experiments.audio_diagnostics import compare_tensors
from liveact_experiments.audio_first_frame import (
    FIRST_FRAME_AUDIO_SPECS,
    FIRST_FRAME_VIDEO_CONTEXT_SPECS,
    T1_AUDIO_KV4,
    T1_UNMUTED_SHORT_LOOKAHEAD,
    T1_UNMUTED_SINGLE,
    T4_FULL_SLICE1,
    describe_first_query_audio_path,
    first_frame_decode_ranges,
    get_first_frame_video_context_spec,
    get_video_context_chunk_plan,
)
from liveact_experiments.audio_probe import (
    compare_embedding_arrays,
    compare_pcm_prefixes,
    generate_strong_contrast_pair,
    read_pcm_wav,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _resample_linear(samples: np.ndarray, source_rate: int, target_rate: int = 16_000) -> np.ndarray:
    if source_rate == target_rate:
        return np.asarray(samples, dtype=np.float32)
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    target_count = max(1, int(round(samples.size * target_rate / source_rate)))
    source_positions = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    target_positions = np.linspace(0.0, 1.0, target_count, endpoint=False)
    return np.interp(target_positions, source_positions, samples).astype(np.float32)


def extract_wav2vec_prefix(
    audio_path: Path,
    *,
    wav2vec_dir: Path,
    prefix_ms: float,
    fps: int,
    device: str,
) -> np.ndarray:
    """Extract the same hidden-state stack used by Demo, limited to a prefix."""

    import torch
    from transformers import Wav2Vec2FeatureExtractor

    from src.audio_analysis.wav2vec2 import Wav2Vec2Model
    from util_liveact import get_embedding

    samples, sample_rate = read_pcm_wav(audio_path)
    samples = _resample_linear(samples, sample_rate, 16_000)
    prefix_count = min(samples.size, int(round(16_000 * prefix_ms / 1000.0)))
    samples = samples[:prefix_count]
    if samples.size == 0:
        raise ValueError("audio prefix is empty")
    torch_device = torch.device(device)
    dtype = torch.bfloat16 if torch_device.type == "cuda" else torch.float32
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(
        str(wav2vec_dir), local_files_only=True
    )
    encoder = Wav2Vec2Model.from_pretrained(
        str(wav2vec_dir), local_files_only=True, torch_dtype=dtype
    ).to(torch_device, dtype=dtype).eval()
    embedding = get_embedding(
        torch.from_numpy(samples),
        extractor,
        encoder,
        sr=16_000,
        device=torch_device,
        fps=fps,
    )
    return embedding.detach().float().cpu().numpy()


def command_audit(args: argparse.Namespace) -> dict[str, Any]:
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "finding": (
            "The first query receives projected audio K/V, but the checkpoint-compatible "
            "block path zeroes its audio residual when start_f == 0."
        ),
        "path": describe_first_query_audio_path(args.mode),
        "video_context_modes": {
            name: spec.to_dict()
            for name, spec in FIRST_FRAME_VIDEO_CONTEXT_SPECS.items()
        },
        "source_locations": {
            "window_builder": "util_liveact.py:get_audio_emb",
            "audio_projection": "model_liveact/model_memory.py:WanModel.forward",
            "kv_slice": "model_liveact/attention.py:SingleStreamAttention.forward",
            "first_residual_mute": "model_liveact/model_memory.py:WanAttentionBlock.forward",
        },
        "current_audio_embedding_fps_argument": {
            "value": 25,
            "reason": (
                "Demo currently omits get_embedding(fps=...), so util_liveact's default "
                "25 is the exact production path even though rendered video is 20 FPS"
            ),
            "do_not_silently_change_during_causal_pair": True,
        },
    }
    if args.output:
        _write_json(args.output, payload)
    return payload


def command_generate(args: argparse.Namespace) -> dict[str, Any]:
    left, right = generate_strong_contrast_pair(
        args.output_dir,
        sample_rate=args.sample_rate,
        duration_seconds=args.duration,
    )
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "diagnostic_stimulus_only": True,
        "audio_a": left.as_posix(),
        "audio_b": right.as_posix(),
        "pcm_0_500ms": compare_pcm_prefixes(left, right, prefix_ms=500.0),
    }
    if not payload["pcm_0_500ms"]["strong_contrast_pass"]:
        raise RuntimeError("generated stimuli failed strong/no-leading-silence validation")
    if args.output:
        _write_json(args.output, payload)
    return payload


def command_context_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Materialize one isolated video-context arm without starting a worker."""

    spec = get_first_frame_video_context_spec(args.mode)
    plan = get_video_context_chunk_plan(args.mode)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "default_enabled": False,
        "formal_r_i_matrix_unchanged": True,
        "standalone_gpu_arm": True,
        "spec": spec.to_dict(),
        "chunk_plan": plan.to_dict(stage_count=args.stages),
        "decode_ranges": {
            key: list(value) for key, value in first_frame_decode_ranges(args.mode).items()
        },
        "model_kwargs": {"first_frame_audio_mode": spec.audio_mode},
        "required_runtime_assertions": [
            "same Wan output object supplies first_jpeg and full_chunk slices",
            "diagnostic captures are disabled in latency rounds",
            "no cross-resolution aggregation",
            "input avatar/audio/mask/prompt/seed/steps are hash-identical to t1-control",
        ],
    }
    if spec.name == T4_FULL_SLICE1:
        payload["required_runtime_assertions"].extend(
            [
                "Wan runs once at T=4 before first JPEG",
                "self-attention current-chunk visibility is reported as noncausal",
                "full T=4 Wan cost is included in visual TTFF",
            ]
        )
    if args.output:
        _write_json(args.output, payload)
    return payload


def command_compare_inputs(args: argparse.Namespace) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pcm_prefix": compare_pcm_prefixes(
            args.audio_a, args.audio_b, prefix_ms=args.prefix_ms
        ),
        "wav2vec_prefix": {
            "status": "not_requested",
            "reason": "pass --wav2vec-dir to compare model embeddings",
        },
    }
    if args.wav2vec_dir is not None:
        left = extract_wav2vec_prefix(
            args.audio_a,
            wav2vec_dir=args.wav2vec_dir,
            prefix_ms=args.prefix_ms,
            fps=args.fps,
            device=args.device,
        )
        right = extract_wav2vec_prefix(
            args.audio_b,
            wav2vec_dir=args.wav2vec_dir,
            prefix_ms=args.prefix_ms,
            fps=args.fps,
            device=args.device,
        )
        payload["wav2vec_prefix"] = {
            "status": "measured",
            "fps_argument": args.fps,
            "prefix_ms": args.prefix_ms,
            **compare_embedding_arrays(left, right),
        }
    _write_json(args.output, payload)
    return payload


def _load_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "diagnostic-manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _load_tensor(directory: Path, manifest: dict[str, Any], name: str) -> Any:
    import torch

    entry = manifest.get("tensors", {}).get(name)
    if not isinstance(entry, dict) or not entry.get("file"):
        raise ValueError(f"diagnostic tensor {name!r} is missing from {directory}")
    return torch.load(directory / entry["file"], map_location="cpu", weights_only=True)


def _attention_norm_table(manifest: dict[str, Any]) -> dict[str, Any]:
    return {
        name: {
            key: entry.get(key)
            for key in ("l2", "rms", "mean", "max_abs", "elements", "finite_elements")
        }
        for name, entry in sorted(manifest.get("summaries", {}).items())
        if "first_query_audio_attention" in name
    }


def command_compare_runs(args: argparse.Namespace) -> dict[str, Any]:
    left_manifest = _load_manifest(args.run_a)
    right_manifest = _load_manifest(args.run_b)
    tensor_names = (
        "first_query_audio_embedding",
        "stage0_noise_pred",
        "stage0_post_step_latent",
    )
    comparisons = {
        name: compare_tensors(
            _load_tensor(args.run_a, left_manifest, name),
            _load_tensor(args.run_b, right_manifest, name),
            atol=args.atol,
        )
        for name in tensor_names
    }
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "run_a": str(args.run_a),
        "run_b": str(args.run_b),
        "tensor_comparisons": comparisons,
        "attention_output_norms": {
            "run_a": _attention_norm_table(left_manifest),
            "run_b": _attention_norm_table(right_manifest),
        },
        "interpretation": {
            "embedding_diff_but_noise_identical": (
                "audio projection differs, but the denoiser output is insensitive; inspect "
                "the post-attention mute and residual path"
            ),
            "latent_diff_but_jpeg_identical": (
                "the denoiser is audio-sensitive before decode; inspect VAE temporal anchoring "
                "and JPEG quantization"
            ),
            "diagnostic_runs_not_latency_valid": True,
        },
    }
    _write_json(args.output, payload)
    return payload


def command_protocol(args: argparse.Namespace) -> dict[str, Any]:
    modes = list(FIRST_FRAME_AUDIO_SPECS)
    payload = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "objective": "isolate first-latent audio sensitivity without computing future video tokens",
        "fixed_inputs": {
            "avatar": "same content hash",
            "mask_revision": "same ready revision",
            "resolution": "run 256x416 first; repeat winner/control at 416x720",
            "variant": "E (micro 1+5, true one-step, skip_audio=False)",
            "seed": 42,
            "prompt": "identical",
            "model_and_code_revision": "identical within each paired comparison",
        },
        "audio_pair": {
            "requirement": "t=0 strongly different, no >2ms leading silence",
            "precheck": (
                "0-500ms PCM strong_contrast_pass and Wav2Vec non-identical using "
                "the current Demo get_embedding default fps=25"
            ),
        },
        "arms": [
            {
                "first_frame_audio_mode": mode,
                "audio": label,
                "diagnostic": True,
                "compiled": False,
            }
            for mode in modes
            for label in ("strong-A", "strong-B")
        ],
        "four_latent_context_arms": [
            {
                "video_context_mode": video_mode,
                "first_frame_audio_mode": spec.audio_mode,
                "audio": label,
                "dit_query_latents": spec.dit_query_latents,
                "full_chunk_decode_latents": spec.full_chunk_decode_latents,
                "video_kv_source": spec.video_kv_source,
            }
            for video_mode, spec in FIRST_FRAME_VIDEO_CONTEXT_SPECS.items()
            for label in ("strong-A", "strong-B")
        ],
        "t4_full_slice1_contract": {
            "mode": T4_FULL_SLICE1,
            "chunk_plan": [4, 2, 8],
            "emitted_frames": [13, 8, 32],
            "first_jpeg": "reuse the same T=4 DiT output and decode latent[:,0:1]",
            "full_chunk": "then decode the unchanged latent[:,0:4] once; do not rerun DiT",
            "required_timings": [
                "Wan T=4",
                "VAE latent[0:1] first JPEG",
                "VAE latent[0:4] full chunk",
                "click-to-Canvas visual TTFF",
                "full 13-frame chunk ready boundary",
                "13->8 frame initialization boundary flicker",
            ],
            "self_attention_mechanism": (
                "the implementation uses attn_mask=None/is_causal=False, so query 0 can "
                "read current-chunk video K/V tokens 1-3; later blocks can indirectly carry "
                "their audio residual back to token 0"
            ),
            "cost_claim": "requires full T=4 Wan Q/K/V/FFN and is not incremental T=1 inference",
        },
        "t1_kv4_contract": {
            "video_q_kv_ffn_latents": 1,
            "projected_audio_kv_contexts": [0, 1, 2, 3],
            "future_video_latents_computed": 0,
            "absolute_first_chunk_video_cache": "unavailable",
            "implementation_scope": (
                "expanded audio cross-attention K/V only; no fabricated future video "
                "history and no claim that audio K/V is self-attention video cache"
            ),
            "forbidden_claim": (
                "audio-dependent future video K/V cannot be prepared without computing "
                "those future video tokens; such a path is not an incremental speedup"
            ),
        },
        "t1_unmuted_single_contract": {
            "mode": T1_UNMUTED_SINGLE,
            "video_q_kv_ffn_latents": 1,
            "projected_audio_kv_contexts": [0],
            "first_frame_residual_unmuted": True,
            "isolation_claim": (
                "the only intended change from t1-control is retaining the "
                "first-latent residual from one projected audio context"
            ),
        },
        "t1_short_lookahead_contract": {
            "mode": T1_UNMUTED_SHORT_LOOKAHEAD,
            "video_q_kv_ffn_latents": 1,
            "requested_projected_audio_offsets": [-1, 0, 1],
            "resolved_stage0_projected_audio_contexts": [0, 0, 1],
            "boundary_policy": "clamp-repeat-to-[0,last]",
            "negative_history_available_at_t0": False,
            "future_video_latents_computed": 0,
            "comparison_scope": (
                f"report independently from {T1_UNMUTED_SINGLE} and "
                f"{T1_AUDIO_KV4}; duplicated context 0 is an explicit boundary "
                "condition, not fabricated history"
            ),
        },
        "causal_readouts": [
            "stage0 first_query_audio_embedding difference",
            "per-block audio-attention pre/post-mute norms",
            "stage0 noise_pred difference before scheduler update",
            "stage0 post-step latent difference before VAE decode",
            "first-frame JPEG/person-region difference",
            "first audio-sensitive decoded frame and first usable continuous A/V segment",
        ],
        "latency_protocol": {
            "separate_from_diagnostics": True,
            "reason": "tensor captures synchronize D2H and invalidate TTFF",
            "per_mode": (
                "2 warmups + 20 compiled server-pipeline measurements in the "
                "standalone GPU runner, with hooks disabled"
            ),
            "browser_followup": (
                "click-to-Canvas 2+20 is a separate UI run and must not be inferred "
                "from standalone visual_first_frame_ready_ms"
            ),
            "report": [
                "visual click-to-Canvas TTFF p50/p95",
                "server first-frame p50/p95",
                "first audio-sensitive frame time",
                "first continuous audio-conditioned segment ready time",
                "delta versus legacy-muted",
                "T=4 full-DiT versus T=1 Wan delta",
                "T=4 first-slice VAE and full-chunk VAE separately",
                "full initialization chunk boundary and steady-state FPS",
            ],
        },
        "quality_protocol": {
            "automatic": [
                "mouth/face ROI LPIPS and SSIM",
                "identity similarity",
                "boundary flicker across first 21 frames",
                "audio-pair decoded-frame sensitivity curve",
            ],
            "manual": ["first-frame lip plausibility", "lip-sync onset", "identity", "temporal jump"],
            "decision": (
                "A speed pass cannot override a quality failure; report "
                "t1-unmuted-single, t1-unmuted-short-lookahead, and t1-audio-kv4 "
                "separately to isolate residual unmuting from added audio context."
            ),
        },
    }
    _write_json(args.output, payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    audit = subparsers.add_parser("audit", help="describe the first-query Q/K/V and mute path")
    audit.add_argument("--mode", choices=tuple(FIRST_FRAME_AUDIO_SPECS), default="legacy-muted")
    audit.add_argument("--output", type=Path)
    audit.set_defaults(handler=command_audit)

    generate = subparsers.add_parser("generate-contrast", help="create no-leading-silence A/B WAVs")
    generate.add_argument("--output-dir", type=Path, required=True)
    generate.add_argument("--sample-rate", type=int, default=16_000)
    generate.add_argument("--duration", type=float, default=1.0)
    generate.add_argument("--output", type=Path)
    generate.set_defaults(handler=command_generate)

    context_plan = subparsers.add_parser(
        "context-plan",
        help="materialize a default-off T1/T4 standalone experiment arm",
    )
    context_plan.add_argument(
        "--mode", choices=tuple(FIRST_FRAME_VIDEO_CONTEXT_SPECS), required=True
    )
    context_plan.add_argument("--stages", type=int, default=3)
    context_plan.add_argument("--output", type=Path)
    context_plan.set_defaults(handler=command_context_plan)

    compare_inputs = subparsers.add_parser("compare-inputs", help="compare 0-500ms PCM/Wav2Vec")
    compare_inputs.add_argument("audio_a", type=Path)
    compare_inputs.add_argument("audio_b", type=Path)
    compare_inputs.add_argument("--prefix-ms", type=float, default=500.0)
    compare_inputs.add_argument("--wav2vec-dir", type=Path)
    compare_inputs.add_argument("--device", default="cuda:0")
    compare_inputs.add_argument(
        "--fps",
        type=int,
        default=25,
        help="embedding frame-rate argument; 25 exactly matches the current Demo default",
    )
    compare_inputs.add_argument("--output", type=Path, required=True)
    compare_inputs.set_defaults(handler=command_compare_inputs)

    compare_runs = subparsers.add_parser("compare-runs", help="compare paired tensor captures")
    compare_runs.add_argument("run_a", type=Path)
    compare_runs.add_argument("run_b", type=Path)
    compare_runs.add_argument("--atol", type=float, default=0.0)
    compare_runs.add_argument("--output", type=Path, required=True)
    compare_runs.set_defaults(handler=command_compare_runs)

    protocol = subparsers.add_parser("protocol", help="write the controlled GPU execution protocol")
    protocol.add_argument("--output", type=Path, required=True)
    protocol.set_defaults(handler=command_protocol)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = args.handler(args)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
