#!/usr/bin/env python3
"""Run isolated T=1 audio-policy and full-T=4 first-frame GPU probes.

This command is intentionally separate from the Flask R-I Demo.  It loads one
single-GPU engine, reuses immutable avatar conditions, and runs two strongly
different no-leading-silence audio inputs under identical seed/prompt/mask/
resolution/step settings.  The T=1 controls independently measure legacy
muting, residual-only unmuting, boundary-replicated short look-ahead, and
audio-KV4.  Diagnostic tensor hooks and compiled timing are separate modes
because hooks synchronize device-to-host copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from liveact_experiments.artifacts import ensure_artifact_capacity
from liveact_experiments.audio_diagnostics import AudioDiagnosticSink, compare_tensors
from liveact_experiments.audio_first_frame import (
    FIRST_FRAME_VIDEO_CONTEXT_SPECS,
    T1_CONTROL,
    T4_FULL_SLICE1,
    get_first_frame_video_context_spec,
    get_video_context_chunk_plan,
    select_first_and_full_decode_latents,
)
from liveact_experiments.audio_probe import compare_embedding_arrays, compare_pcm_prefixes
from liveact_experiments.first_frame_probe import (
    PROBE_SCHEMA_VERSION,
    audio_sensitivity_curve,
    boundary_quality,
    frame_difference,
    latent_seed_sequence,
    summarize_timing_trials,
)
from liveact_experiments.quality import full_frame_ssim


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _artifact(path: Path, root: Path, role: str, media_type: str) -> dict[str, Any]:
    return {
        "role": role,
        "path": path.relative_to(root).as_posix(),
        "media_type": media_type,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _save_jpeg(frame: np.ndarray, path: Path) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(frame, dtype=np.uint8)[..., :3]).save(
        path, format="JPEG", quality=92, optimize=False
    )


def _encode_mp4(
    frames: np.ndarray,
    *,
    audio_path: Path,
    output_path: Path,
    fps: int,
    ffmpeg: str,
) -> None:
    frames = np.asarray(frames, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("MP4 frames must have shape TxHxWx3")
    height, width = frames.shape[1:3]
    duration = frames.shape[0] / float(fps)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-i",
        str(audio_path),
        "-filter_complex",
        "[1:a:0]apad[aout]",
        "-map",
        "0:v:0",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-t",
        f"{duration:.6f}",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    completed = subprocess.run(
        command,
        input=frames.tobytes(order="C"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode:
        raise RuntimeError(
            f"ffmpeg failed ({completed.returncode}): "
            + completed.stderr.decode("utf-8", errors="replace")[-2000:]
        )


def _tensor_manifest_comparison(left_dir: Path, right_dir: Path) -> dict[str, Any]:
    import torch

    left_manifest_path = left_dir / "diagnostic-manifest.json"
    right_manifest_path = right_dir / "diagnostic-manifest.json"
    if not left_manifest_path.is_file() or not right_manifest_path.is_file():
        return {
            "status": "N/A",
            "reason": "rerun with --diagnostic-hooks --no-compile",
        }
    left_manifest = json.loads(left_manifest_path.read_text(encoding="utf-8"))
    right_manifest = json.loads(right_manifest_path.read_text(encoding="utf-8"))

    def load(directory: Path, manifest: Mapping[str, Any], name: str):
        entry = manifest["tensors"][name]
        return torch.load(directory / entry["file"], map_location="cpu", weights_only=True)

    names = (
        "first_query_audio_embedding",
        "stage0_noise_pred",
        "stage0_post_step_latent",
    )
    return {
        "status": "measured",
        "tensors": {
            name: compare_tensors(
                load(left_dir, left_manifest, name),
                load(right_dir, right_manifest, name),
            )
            for name in names
        },
        "attention_output_norms": {
            "audio_a": {
                key: value
                for key, value in left_manifest.get("summaries", {}).items()
                if "first_query_audio_attention" in key
            },
            "audio_b": {
                key: value
                for key, value in right_manifest.get("summaries", {}).items()
                if "first_query_audio_attention" in key
            },
        },
    }


def _event_ready_ms(
    required_frame_zero_based: int | None,
    *,
    first_chunk_frames: int,
    timing_summary: Mapping[str, Any],
    paired_timing_summary: Mapping[str, Any] | None = None,
    isolated_first_jpeg_can_satisfy: bool = False,
) -> dict[str, Any]:
    if required_frame_zero_based is None:
        return {"status": "N/A", "reason": "no sensitive frame detected"}
    if required_frame_zero_based == 0 and isolated_first_jpeg_can_satisfy:
        field = "visual_first_frame_ready_ms"
        scope = "isolated_first_jpeg"
    elif required_frame_zero_based < first_chunk_frames:
        field = "first_chunk_host_ready_ms"
        scope = "full_first_chunk"
    else:
        field = "bootstrap_21_frames_ready_ms"
        scope = "six-latent-bootstrap"
    summary = timing_summary[field]
    paired = (paired_timing_summary or timing_summary)[field]
    if summary["status"] != "measured" or paired["status"] != "measured":
        return {
            "status": "N/A",
            "scope": scope,
            "timing_field": field,
            "reason": "one or both paired arms lack the required timing",
        }
    return {
        "status": "measured",
        "scope": scope,
        "timing_field": field,
        "required_frame_zero_based": required_frame_zero_based,
        "p50_ms": max(float(summary["p50"]), float(paired["p50"])),
        "p95_ms": max(float(summary["p95"]), float(paired["p95"])),
        "paired_audio": {
            "audio_a": {"p50_ms": summary["p50"], "p95_ms": summary["p95"]},
            "audio_b": {"p50_ms": paired["p50"], "p95_ms": paired["p95"]},
        },
        "note": "event-bound availability, not per-frame HLS/network/paint time",
    }


def _make_engine(args: argparse.Namespace):
    import torch
    from argparse import Namespace

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the standalone context probe")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("standalone context probe requires WORLD_SIZE=1")
    # The model cache implementation addresses CUDA by process rank.  Keep the
    # standalone worker on logical cuda:0 (the experiment's fixed GPU 0, or a
    # single device selected externally with CUDA_VISIBLE_DEVICES) so stale
    # torchrun variables cannot split model/cache placement across devices.
    if args.gpu != 0:
        raise ValueError("standalone context probe requires logical --gpu 0")
    os.environ["RANK"] = "0"
    os.environ["LOCAL_RANK"] = "0"
    torch.cuda.set_device(args.gpu)
    from demo import DistributedVideoEngine

    engine_args = Namespace(
        ckpt_dir=str(args.ckpt_dir),
        wav2vec_dir=str(args.wav2vec_dir),
        t5_cpu=args.t5_cpu,
        seed=args.seed,
        size=args.size,
        video_save_path=str(args.assets_dir),
        fp8_kv_cache=args.fp8_kv_cache,
        block_offload=args.block_offload,
        no_compile=args.no_compile,
        artifact_root=str(args.assets_dir),
        gallery_root=str(args.assets_dir),
        mask_model_dir="",
        mask_device=f"cuda:{args.gpu}",
        pipeline_vae_device=None,
        vae_mode="default",
        use_light_tae=False,
        use_light_vae=False,
        use_flash_vae=False,
    )
    return DistributedVideoEngine(engine_args)


def _matched_initial_noise(
    engine: Any,
    stage: Any,
    seed: int,
    spatial_shape: tuple[int, int],
):
    """Generate one independently seeded tensor per absolute latent index.

    A single ``randn(C,T,H,W)`` stream does not make ``T=1`` equal to
    ``T=4[:,0:1]`` because the temporal dimension changes the contiguous RNG
    layout.  Per-latent seeding gives every mode identical noise for the same
    absolute latent index, which is required to isolate context effects.
    """

    import torch

    pieces = []
    seeds = latent_seed_sequence(
        int(seed),
        start_latent=int(stage.generated_latents.start),
        latent_count=int(stage.latent_count),
    )
    for latent_seed in seeds:
        generator = torch.Generator(device=f"cuda:{engine.device}")
        generator.manual_seed(latent_seed)
        pieces.append(
            torch.randn(
                16,
                1,
                spatial_shape[0],
                spatial_shape[1],
                dtype=torch.bfloat16,
                device=engine.device,
                generator=generator,
            )
        )
    return torch.concat(pieces, dim=1)


def _prepare_audio(engine: Any, audio_path: Path, fps: int) -> tuple[Any, dict[str, Any]]:
    import torch
    import torchaudio

    from demo import resample_audio
    from util_liveact import get_embedding

    started = time.perf_counter()
    original, sample_rate = torchaudio.load(str(audio_path))
    resampled, output_rate = resample_audio(original, sample_rate, fps)
    embedding = get_embedding(
        resampled[0],
        engine.wav2vec_feature_extractor,
        engine.audio_encoder,
        device=engine.device,
    )
    torch.cuda.synchronize(engine.device)
    return embedding, {
        "path": str(audio_path),
        "sha256": _sha256(audio_path),
        "source_sample_rate": int(sample_rate),
        "resampled_rate": int(output_rate),
        "source_duration_seconds": float(original.shape[1] / sample_rate),
        "embedding_shape": list(embedding.shape),
        "prepare_ms": (time.perf_counter() - started) * 1000,
        "get_embedding_fps_argument": 25,
        "note": "25 is util_liveact.get_embedding's current default",
    }


def _run_trial(
    engine: Any,
    *,
    static: Mapping[str, Any],
    audio_embedding: Any,
    audio_path: Path,
    mode: str,
    seed: int,
    fps: int,
    output_dir: Path | None,
    diagnostic_hooks: bool,
) -> dict[str, Any]:
    import torch

    from liveact_experiments.runtime import advance_denoise_step, y_latent_slice
    from util_liveact import get_audio_emb

    trial_started = time.perf_counter()
    spec = get_first_frame_video_context_spec(mode)
    plan = get_video_context_chunk_plan(mode)
    cache_started = time.perf_counter()
    engine._select_kv_cache(engine.frame_len)
    engine._reset_kv_cache()
    torch.cuda.synchronize(engine.device)
    timings: dict[str, float | None] = {
        "cache_select_and_reset_ms": (time.perf_counter() - cache_started) * 1000,
    }
    spatial_shape = (
        engine.height // engine.vae_stride[1],
        engine.width // engine.vae_stride[2],
    )
    diagnostic_sink = None
    if diagnostic_hooks:
        if output_dir is None:
            raise ValueError("diagnostic hooks require an output directory")
        diagnostic_sink = AudioDiagnosticSink(
            output_dir / "diagnostics",
            metadata={
                "mode": mode,
                "audio_sha256": _sha256(audio_path),
                "seed": seed,
                "resolution": [engine.width, engine.height],
            },
        )

    torch.cuda.reset_peak_memory_stats(engine.device)
    latents: list[Any] = []
    stage_wan_ms: list[float] = []
    stage_scheduler_ms: list[float] = []
    first_chunk_rgb = None
    first_jpeg_rgb = None
    first_jpeg_payload = None
    completion_rgb = None

    for stage_index in range(2):
        input_prepare_started = time.perf_counter()
        stage = plan.stage(stage_index)
        latent = _matched_initial_noise(engine, stage, seed, spatial_shape)
        engine._configure_cache_stage(0, stage, engine.frame_len, active_range_fp8=True)
        write = stage.cache_write_tokens(engine.frame_len)
        audio_embs = get_audio_emb(
            audio_embedding,
            0,
            static["frame_num_init"],
            engine.device,
        )
        torch.cuda.synchronize(engine.device)
        timings[
            "stage0_input_prepare_ms"
            if stage_index == 0
            else "completion_input_prepare_ms"
        ] = (time.perf_counter() - input_prepare_started) * 1000
        wan_started = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            noise_pred = engine.wan_i2v_model(
                [latent],
                t=torch.tensor(
                    [1000.0],
                    device=f"cuda:{engine.device}",
                    dtype=torch.float32,
                ),
                kv_cache=engine.kv_cache[0],
                skip_audio=False,
                context=static["context"],
                clip_fea=static["clip_context"],
                ref_target_masks=static["ref_target_masks"],
                audio=audio_embs,
                y=static["y"][:, :, y_latent_slice(stage)],
                start_idx=write.start,
                end_idx=write.end,
                update_cache=False,
                roi_mode="full",
                temporal_start=stage.cache_write_latents.start,
                first_frame_audio_mode=spec.audio_mode,
                audio_diagnostic_sink=(diagnostic_sink if stage_index == 0 else None),
            )[0]
        torch.cuda.synchronize(engine.device)
        stage_wan_ms.append((time.perf_counter() - wan_started) * 1000)

        if diagnostic_sink is not None and stage_index == 0:
            diagnostic_sink.capture_tensor(
                "stage0_noise_pred",
                noise_pred,
                metadata={"timestep": 1000.0, "step_index": 0},
            )
        scheduler_started = time.perf_counter()
        with torch.no_grad():
            latent = advance_denoise_step(latent, noise_pred, 1.0)
        torch.cuda.synchronize(engine.device)
        stage_scheduler_ms.append((time.perf_counter() - scheduler_started) * 1000)
        if diagnostic_sink is not None and stage_index == 0:
            diagnostic_sink.capture_tensor(
                "stage0_post_step_latent",
                latent,
                metadata={"next_timestep": 0.0, "step_index": 0},
            )
        latents.append(latent)

        if stage_index == 0:
            first_latent, full_chunk_latent = select_first_and_full_decode_latents(
                latent, mode
            )
            torch.cuda.synchronize(engine.device)
            vae_first_started = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                first_video = engine.vae.decode(first_latent)
            torch.cuda.synchronize(engine.device)
            timings["vae_first_latent_ms"] = (
                time.perf_counter() - vae_first_started
            ) * 1000
            first_latent_gpu_ready_ms = (
                time.perf_counter() - trial_started
            ) * 1000

            jpeg_started = time.perf_counter()
            first_jpeg_rgb = engine._tensor_to_rgb_u8(first_video[:, :, :1]).numpy()[0]
            from PIL import Image
            import io

            buffer = io.BytesIO()
            Image.fromarray(first_jpeg_rgb).save(
                buffer, format="JPEG", quality=92, optimize=False
            )
            first_jpeg_payload = buffer.getvalue()
            timings["jpeg_and_d2h_ms"] = (time.perf_counter() - jpeg_started) * 1000
            timings["visual_first_frame_ready_ms"] = (
                time.perf_counter() - trial_started
            ) * 1000

            if mode == T4_FULL_SLICE1:
                torch.cuda.synchronize(engine.device)
                full_vae_started = time.perf_counter()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    first_chunk_video = engine.vae.decode(full_chunk_latent)
                torch.cuda.synchronize(engine.device)
                timings["vae_full_chunk_ms"] = (
                    time.perf_counter() - full_vae_started
                ) * 1000
                timings["first_chunk_gpu_ready_ms"] = (
                    time.perf_counter() - trial_started
                ) * 1000
                first_chunk_rgb = engine._tensor_to_rgb_u8(first_chunk_video).numpy()
            else:
                timings["vae_full_chunk_ms"] = None
                timings["first_chunk_gpu_ready_ms"] = first_latent_gpu_ready_ms
                first_chunk_rgb = first_jpeg_rgb[None]
            timings["first_chunk_host_ready_ms"] = (
                time.perf_counter() - trial_started
            ) * 1000
        else:
            combined_latent = torch.concat(latents, dim=1)
            torch.cuda.synchronize(engine.device)
            completion_vae_started = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                completion_video = engine.vae.decode(combined_latent)
                completion_video = completion_video[:, :, stage.drop_decoded_frames:]
            torch.cuda.synchronize(engine.device)
            timings["vae_completion_ms"] = (
                time.perf_counter() - completion_vae_started
            ) * 1000
            completion_rgb = engine._tensor_to_rgb_u8(completion_video).numpy()
            timings["bootstrap_21_frames_ready_ms"] = (
                time.perf_counter() - trial_started
            ) * 1000

    timings.update(
        {
            "wan_stage0_ms": stage_wan_ms[0],
            "scheduler_stage0_ms": stage_scheduler_ms[0],
            "wan_completion_ms": stage_wan_ms[1],
            "scheduler_completion_ms": stage_scheduler_ms[1],
        }
    )
    bootstrap_rgb = np.concatenate([first_chunk_rgb, completion_rgb], axis=0)
    if bootstrap_rgb.shape[0] != 21:
        raise RuntimeError(
            f"{mode} emitted {bootstrap_rgb.shape[0]} bootstrap frames instead of 21"
        )
    if diagnostic_sink is not None:
        diagnostic_sink.finalize()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "first-frame.jpg").write_bytes(first_jpeg_payload)
        _save_jpeg(
            bootstrap_rgb[first_chunk_rgb.shape[0] - 1],
            output_dir / "boundary-before.jpg",
        )
        _save_jpeg(
            bootstrap_rgb[first_chunk_rgb.shape[0]],
            output_dir / "boundary-after.jpg",
        )

    return {
        "timings": timings,
        "wan_steps": [
            {"stage_index": 0, "latent_count": plan.stage(0).latent_count, "ms": stage_wan_ms[0]},
            {"stage_index": 1, "latent_count": plan.stage(1).latent_count, "ms": stage_wan_ms[1]},
        ],
        "frames": {
            "first_chunk": int(first_chunk_rgb.shape[0]),
            "completion": int(completion_rgb.shape[0]),
            "bootstrap": int(bootstrap_rgb.shape[0]),
            "boundary_frame_zero_based": int(first_chunk_rgb.shape[0]),
        },
        "peak_vram_bytes": int(torch.cuda.max_memory_allocated(engine.device)),
        "bootstrap_rgb": bootstrap_rgb,
        "first_jpeg_rgb": first_jpeg_rgb,
        "diagnostic_dir": (
            None if diagnostic_sink is None else str(output_dir / "diagnostics")
        ),
    }


def _run_arm(
    engine: Any,
    *,
    static: Mapping[str, Any],
    audio_embedding: Any,
    audio_path: Path,
    mode: str,
    audio_label: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    arm_dir = args.assets_dir / mode / audio_label
    warmup_trials = []
    for _ in range(args.warmups):
        trial = _run_trial(
            engine,
            static=static,
            audio_embedding=audio_embedding,
            audio_path=audio_path,
            mode=mode,
            seed=args.seed,
            fps=args.fps,
            output_dir=None,
            diagnostic_hooks=False,
        )
        warmup_trials.append(trial["timings"])

    measured = []
    representative = None
    for index in range(args.measurements):
        output_dir = arm_dir if index == 0 else None
        trial = _run_trial(
            engine,
            static=static,
            audio_embedding=audio_embedding,
            audio_path=audio_path,
            mode=mode,
            seed=args.seed,
            fps=args.fps,
            output_dir=output_dir,
            diagnostic_hooks=args.diagnostic_hooks and index == 0,
        )
        measured.append(trial["timings"])
        if representative is None:
            representative = trial

    video_path = arm_dir / "bootstrap-21f.mp4"
    _encode_mp4(
        representative["bootstrap_rgb"],
        audio_path=audio_path,
        output_path=video_path,
        fps=args.fps,
        ffmpeg=args.ffmpeg,
    )
    from liveact_experiments.media import validate_final_mp4_audio

    media = validate_final_mp4_audio(video_path)
    artifacts = [
        _artifact(arm_dir / "first-frame.jpg", args.assets_dir, "first_frame", "image/jpeg"),
        _artifact(arm_dir / "boundary-before.jpg", args.assets_dir, "boundary_before", "image/jpeg"),
        _artifact(arm_dir / "boundary-after.jpg", args.assets_dir, "boundary_after", "image/jpeg"),
        _artifact(video_path, args.assets_dir, "bootstrap_video", "video/mp4"),
    ]
    diagnostic_manifest = arm_dir / "diagnostics" / "diagnostic-manifest.json"
    if diagnostic_manifest.is_file():
        for diagnostic_path in sorted((arm_dir / "diagnostics").iterdir()):
            if diagnostic_path.is_file():
                artifacts.append(
                    _artifact(
                        diagnostic_path,
                        args.assets_dir,
                        (
                            "audio_diagnostic_manifest"
                            if diagnostic_path.name == "diagnostic-manifest.json"
                            else "audio_diagnostic_tensor"
                        ),
                        (
                            "application/json"
                            if diagnostic_path.suffix == ".json"
                            else "application/x-pytorch"
                        ),
                    )
                )
    timing_summary = summarize_timing_trials(measured)
    return {
        "mode": mode,
        "audio_label": audio_label,
        "audio_sha256": _sha256(audio_path),
        "warmup_count": args.warmups,
        "measurement_count": args.measurements,
        "warmup_timings": warmup_trials,
        "timings": timing_summary,
        "wan_steps_representative": representative["wan_steps"],
        "frames": representative["frames"],
        "peak_vram_bytes": representative["peak_vram_bytes"],
        "latency_valid": not args.diagnostic_hooks and not args.no_compile,
        "latency_scope": (
            "hot inference after avatar and Wav2Vec conditions are prepared: "
            "cache reset+noise+Wan+VAE+D2H+JPEG; excludes condition preparation, "
            "browser, and network"
        ),
        "warmup_interpretation": (
            "first arm warmups may include a new T/audio-mode compile; only measured "
            "samples are used for p50/p95"
        ),
        "final_mp4_audio": media,
        "artifacts": artifacts,
        "diagnostic_manifest": (
            diagnostic_manifest.relative_to(args.assets_dir).as_posix()
            if diagnostic_manifest.is_file()
            else None
        ),
        "_bootstrap_rgb": representative["bootstrap_rgb"],
        "_first_jpeg_rgb": representative["first_jpeg_rgb"],
    }


def _pair_analysis(
    mode: str,
    arm_a: Mapping[str, Any],
    arm_b: Mapping[str, Any],
    *,
    person_mask: np.ndarray,
    assets_dir: Path,
    fps: int,
) -> dict[str, Any]:
    video_a = arm_a["_bootstrap_rgb"]
    video_b = arm_b["_bootstrap_rgb"]
    isolated_jpeg_a = arm_a["_first_jpeg_rgb"]
    isolated_jpeg_b = arm_b["_first_jpeg_rgb"]
    full_curve = audio_sensitivity_curve(video_a, video_b)
    person_curve = audio_sensitivity_curve(video_a, video_b, mask=person_mask)
    isolated_full_difference = frame_difference(isolated_jpeg_a, isolated_jpeg_b)
    isolated_person_difference = frame_difference(
        isolated_jpeg_a, isolated_jpeg_b, mask=person_mask
    )
    thresholds = person_curve["thresholds"]
    isolated_person_sensitive = bool(
        isolated_person_difference["normalized_mae"]
        >= thresholds["normalized_mae"]
        and isolated_person_difference["changed_ratio_gt_1"]
        >= thresholds["changed_ratio_gt_1"]
    )
    first_chunk_frames = int(arm_a["frames"]["first_chunk"])
    if first_chunk_frames != int(arm_b["frames"]["first_chunk"]):
        raise ValueError("paired runs disagree on first-chunk length")
    timing_summary = arm_a["timings"]
    first_index = person_curve["first_audio_sensitive_frame_zero_based"]
    continuous_index = person_curve["continuous_audio_sensitive_onset_zero_based"]
    diagnostic_a = assets_dir / mode / "audio_a" / "diagnostics"
    diagnostic_b = assets_dir / mode / "audio_b" / "diagnostics"
    jpeg_a_path = assets_dir / mode / "audio_a" / "first-frame.jpg"
    jpeg_b_path = assets_dir / mode / "audio_b" / "first-frame.jpg"
    jpeg_a_bytes = jpeg_a_path.read_bytes()
    jpeg_b_bytes = jpeg_b_path.read_bytes()
    continuous_frames = int(thresholds["continuous_frames"])
    continuous_required_index = (
        None
        if continuous_index is None
        else continuous_index + continuous_frames - 1
    )
    published_first_index = 0 if isolated_person_sensitive else first_index
    return {
        "first_frame": {
            "definition": "isolated latent[0:1] VAE output used by JPEG/Canvas",
            "full_frame_difference": isolated_full_difference,
            "person_difference": isolated_person_difference,
            "cross_audio_ssim": full_frame_ssim(
                isolated_jpeg_a, isolated_jpeg_b, data_range=255.0
            ).to_dict(include_per_frame=False),
            "audio_sensitive_at_configured_threshold": isolated_person_sensitive,
            "encoded_jpeg": {
                "exactly_identical": jpeg_a_bytes == jpeg_b_bytes,
                "audio_a_sha256": _sha256(jpeg_a_path),
                "audio_b_sha256": _sha256(jpeg_b_path),
                "audio_a_bytes": len(jpeg_a_bytes),
                "audio_b_bytes": len(jpeg_b_bytes),
            },
        },
        "continuous_video_first_frame": {
            "definition": "frame 0 of the full first-chunk VAE decode",
            "full_frame_difference": frame_difference(video_a[0], video_b[0]),
            "person_difference": frame_difference(
                video_a[0], video_b[0], mask=person_mask
            ),
            "cross_audio_ssim": full_frame_ssim(
                video_a[0], video_b[0], data_range=255.0
            ).to_dict(include_per_frame=False),
        },
        "full_frame_audio_sensitivity": full_curve,
        "person_audio_sensitivity": person_curve,
        "first_audio_sensitive_visual_available": _event_ready_ms(
            published_first_index,
            first_chunk_frames=first_chunk_frames,
            timing_summary=timing_summary,
            paired_timing_summary=arm_b["timings"],
            isolated_first_jpeg_can_satisfy=isolated_person_sensitive,
        ),
        "continuous_audio_sensitive_segment_available": _event_ready_ms(
            continuous_required_index,
            first_chunk_frames=first_chunk_frames,
            timing_summary=timing_summary,
            paired_timing_summary=arm_b["timings"],
            isolated_first_jpeg_can_satisfy=False,
        ),
        "published_first_audio_sensitive_frame_zero_based": published_first_index,
        "published_first_audio_sensitive_frame_one_based": (
            None if published_first_index is None else published_first_index + 1
        ),
        "first_audio_sensitive_time_seconds": (
            None
            if published_first_index is None
            else published_first_index / float(fps)
        ),
        "continuous_audio_sensitive_onset_seconds": (
            None if continuous_index is None else continuous_index / float(fps)
        ),
        "diagnostic_tensor_comparison": _tensor_manifest_comparison(
            diagnostic_a, diagnostic_b
        ),
    }


def _cross_mode_quality(
    control: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> dict[str, Any]:
    reference = control["_bootstrap_rgb"]
    output = candidate["_bootstrap_rgb"]
    isolated_reference = control["_first_jpeg_rgb"]
    isolated_output = candidate["_first_jpeg_rgb"]
    ssim = full_frame_ssim(reference, output, data_range=255.0)
    per_frame_diff = [
        frame_difference(reference[index], output[index])
        for index in range(reference.shape[0])
    ]
    return {
        "full_frame_ssim": ssim.to_dict(include_per_frame=True),
        "first_frame_difference": frame_difference(
            isolated_reference, isolated_output
        ),
        "continuous_video_first_frame_difference": per_frame_diff[0],
        "mean_normalized_mae": float(
            np.mean([item["normalized_mae"] for item in per_frame_diff])
        ),
        "per_frame_difference": per_frame_diff,
    }


def _attach_diagnostic_source(output: dict[str, Any], source_path: Path) -> None:
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if source.get("schema_version") != PROBE_SCHEMA_VERSION:
        raise ValueError("diagnostic source has an incompatible schema")
    source_protocol = source.get("protocol", {})
    if not source_protocol.get("diagnostic_hooks") or source_protocol.get("compiled"):
        raise ValueError("diagnostic source must be a no-compile hook capture")

    current_inputs = output["inputs"]
    source_inputs = source.get("inputs", {})
    fingerprint_paths = (
        ("avatar", "sha256"),
        ("mask", "sha256"),
        ("mask", "source"),
        ("mask", "fallback"),
        ("audio", "audio_a", "sha256"),
        ("audio", "audio_b", "sha256"),
    )

    def nested(payload: Mapping[str, Any], path: Sequence[str]) -> Any:
        value: Any = payload
        for key in path:
            if not isinstance(value, Mapping):
                return None
            value = value.get(key)
        return value

    for path in fingerprint_paths:
        if nested(current_inputs, path) != nested(source_inputs, path):
            raise ValueError(
                "diagnostic source input fingerprint mismatch: " + ".".join(path)
            )
    for field in ("prompt", "seed", "resolution", "denoise_timesteps"):
        if current_inputs.get(field) != source_inputs.get(field):
            raise ValueError(f"diagnostic source {field} mismatch")
    if output["protocol"]["modes"] != source_protocol.get("modes"):
        raise ValueError("diagnostic source mode list mismatch")
    current_environment = output.get("environment", {})
    source_environment = source.get("environment", {})
    revision = current_environment.get("git_revision")
    if (
        not isinstance(revision, str)
        or len(revision) != 40
        or revision != source_environment.get("git_revision")
    ):
        raise ValueError("diagnostic source Git revision mismatch or unavailable")
    if current_environment.get("git_dirty") is not False or source_environment.get(
        "git_dirty"
    ) is not False:
        raise ValueError("diagnostic source and compiled run must use clean worktrees")
    if current_environment.get("model_revisions") != source_environment.get(
        "model_revisions"
    ):
        raise ValueError("diagnostic source model revisions mismatch")

    for mode in output["protocol"]["modes"]:
        diagnostic = (
            source.get("within_mode_audio_comparisons", {})
            .get(mode, {})
            .get("diagnostic_tensor_comparison")
        )
        if not isinstance(diagnostic, Mapping) or diagnostic.get("status") != "measured":
            raise ValueError(f"diagnostic source lacks measured tensors for {mode}")
        output["within_mode_audio_comparisons"][mode][
            "diagnostic_tensor_comparison"
        ] = dict(diagnostic)
    output["protocol"]["diagnostic_source"] = {
        "path": str(source_path),
        "sha256": _sha256(source_path),
        "validated_same_inputs": True,
        "latency_samples_imported": False,
    }


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    if args.diagnostic_hooks and not args.no_compile:
        raise ValueError("--diagnostic-hooks requires --no-compile")
    if args.diagnostic_hooks and (args.warmups != 0 or args.measurements != 1):
        raise ValueError(
            "diagnostic hooks require --warmups 0 --measurements 1; run latency separately"
        )
    if args.warmups < 0 or args.measurements <= 0:
        raise ValueError("warmups must be non-negative and measurements positive")
    if len(set(args.modes)) != len(args.modes):
        raise ValueError("--modes must not contain duplicates")

    # Invalid protocol combinations must fail before loading the optional GPU runtime.
    import torch

    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    artifact_budget_root = args.capacity_root or args.output.parent
    args.assets_dir = artifact_budget_root / f"{args.output.stem}-assets"
    if args.assets_dir.exists() and any(args.assets_dir.iterdir()):
        raise FileExistsError(f"asset directory already exists: {args.assets_dir}")
    ensure_artifact_capacity(
        artifact_budget_root,
        requested_bytes=1024**3,
    )
    args.assets_dir.mkdir(parents=True, exist_ok=True)

    pcm_precheck = compare_pcm_prefixes(args.audio_a, args.audio_b, prefix_ms=500.0)
    if not pcm_precheck["strong_contrast_pass"]:
        raise ValueError("audio pair failed the strong/no-leading-silence PCM precheck")

    engine = _make_engine(args)
    static_started = time.perf_counter()
    static = engine._prepare_static_conditions(
        {
            "img_path": str(args.avatar),
            "mask_path": None if args.mask is None else str(args.mask),
            "main_prompt": args.prompt,
        }
    )
    torch.cuda.synchronize(engine.device)
    static_prepare_ms = (time.perf_counter() - static_started) * 1000
    person_mask = static["alpha_rgb"].detach().float().cpu().numpy().squeeze()

    audio_embeddings = {}
    audio_metadata = {}
    for label, path in (("audio_a", args.audio_a), ("audio_b", args.audio_b)):
        audio_embeddings[label], audio_metadata[label] = _prepare_audio(
            engine, path, args.fps
        )
    wav2vec_prefix_frames = max(1, int(np.ceil(0.5 * 25)))
    wav2vec_prefix_comparison = compare_embedding_arrays(
        audio_embeddings["audio_a"][:wav2vec_prefix_frames].detach().float().cpu().numpy(),
        audio_embeddings["audio_b"][:wav2vec_prefix_frames].detach().float().cpu().numpy(),
    )

    arms: dict[str, dict[str, Any]] = {}
    for mode in args.modes:
        spec = get_first_frame_video_context_spec(mode)
        arms[mode] = {"spec": spec.to_dict()}
        for audio_label, audio_path in (
            ("audio_a", args.audio_a),
            ("audio_b", args.audio_b),
        ):
            arms[mode][audio_label] = _run_arm(
                engine,
                static=static,
                audio_embedding=audio_embeddings[audio_label],
                audio_path=audio_path,
                mode=mode,
                audio_label=audio_label,
                args=args,
            )

    within_mode = {
        mode: _pair_analysis(
            mode,
            values["audio_a"],
            values["audio_b"],
            person_mask=person_mask,
            assets_dir=args.assets_dir,
            fps=args.fps,
        )
        for mode, values in arms.items()
    }
    for mode, values in arms.items():
        boundary_index = int(values["audio_a"]["frames"]["boundary_frame_zero_based"])
        for audio_label in ("audio_a", "audio_b"):
            video = values[audio_label]["_bootstrap_rgb"]
            values[audio_label]["boundary_quality"] = {
                "full_frame": boundary_quality(video, boundary_frame=boundary_index),
                "person": boundary_quality(
                    video, boundary_frame=boundary_index, mask=person_mask
                ),
            }

    against_control: dict[str, Any] = {}
    if T1_CONTROL in arms:
        for mode, values in arms.items():
            if mode == T1_CONTROL:
                continue
            against_control[mode] = {
                label: _cross_mode_quality(
                    arms[T1_CONTROL][label], values[label]
                )
                for label in ("audio_a", "audio_b")
            }

    artifact_entries = []
    for values in arms.values():
        for label in ("audio_a", "audio_b"):
            artifact_entries.extend(values[label]["artifacts"])
            values[label].pop("_bootstrap_rgb", None)
            values[label].pop("_first_jpeg_rgb", None)

    output = {
        "schema_version": PROBE_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "name": "first-frame-context-probe",
            "standalone_not_formal_r_i": True,
            "world_size": 1,
            "diagnostic_hooks": args.diagnostic_hooks,
            "compiled": not args.no_compile,
            "warmups": args.warmups,
            "measurements": args.measurements,
            "fps": args.fps,
            "modes": list(args.modes),
            "visual_ttff_scope": "server pipeline only; browser/network/Canvas excluded",
            "condition_timing_scope": (
                "avatar and audio/Wav2Vec preparation are recorded separately and "
                "excluded from repeated hot inference latency"
            ),
            "browser_600ms_acceptance_metric": False,
            "t4_wan_cost_included": True,
            "noise_protocol": (
                "independent seed per absolute latent index: seed + index*104729; "
                "therefore T1 latent0 equals T4 latent[:,0:1] before denoising"
            ),
            "quality_scope": (
                "automatic full/person SSIM, difference, boundary, and temporal "
                "sensitivity only; lips/identity require blinded manual review"
            ),
        },
        "inputs": {
            "avatar": {"path": str(args.avatar), "sha256": _sha256(args.avatar)},
            "mask": (
                {
                    "path": str(args.mask),
                    "sha256": _sha256(args.mask),
                    "coverage": float(person_mask.mean()),
                    "source": "provided-soft-alpha",
                }
                if args.mask is not None
                else {
                    "path": None,
                    "fallback": "full-white",
                    "coverage": float(person_mask.mean()),
                    "source": "full-white-fallback",
                }
            ),
            "audio": audio_metadata,
            "pcm_0_500ms_precheck": pcm_precheck,
            "wav2vec_0_500ms_comparison": {
                "embedding_fps": 25,
                "prefix_embedding_frames": wav2vec_prefix_frames,
                **wav2vec_prefix_comparison,
            },
            "prompt": args.prompt,
            "seed": args.seed,
            "resolution": [engine.width, engine.height],
            "denoise_timesteps": [1000.0, 0.0],
        },
        "environment": {
            **engine.git_metadata,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(engine.device),
            "model_revisions": {
                "liveact": "1bcdef1d8941edf2a9a6e1d21f5657f0a69fcd37",
                "wav2vec": "3991242c806928916fff4a8c0e4f76acf661b743",
                "lightx2v": "231e2307f15b9eb60fe3f877f7eed945c8d8d717",
                "sageattention": "eb615cf6cf4d221338033340ee2de1c37fbdba4a",
            },
            "static_avatar_prepare_ms": static_prepare_ms,
            "engine_default_warmup_shape_ms": engine.compile_shape_ms,
        },
        "modes": arms,
        "within_mode_audio_comparisons": within_mode,
        "against_t1_control": against_control,
        "artifacts": {
            "root": str(args.assets_dir),
            "files": artifact_entries,
            "total_bytes": sum(item["bytes"] for item in artifact_entries),
        },
        "conclusions": {
            mode: {
                "first_audio_sensitive_frame_one_based": comparison[
                    "person_audio_sensitivity"
                ]["first_audio_sensitive_frame_one_based"],
                "published_first_audio_sensitive_frame_one_based": comparison[
                    "published_first_audio_sensitive_frame_one_based"
                ],
                "continuous_audio_sensitive_onset_one_based": comparison[
                    "person_audio_sensitivity"
                ]["continuous_audio_sensitive_onset_one_based"],
                "first_frame_exactly_identical_across_audio": comparison[
                    "first_frame"
                ]["person_difference"]["exactly_identical"],
                "latency_claim_valid": arms[mode]["audio_a"]["latency_valid"],
            }
            for mode, comparison in within_mode.items()
        },
    }
    if args.diagnostic_source is not None:
        _attach_diagnostic_source(output, args.diagnostic_source)
    _atomic_json(args.output, output)
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--wav2vec-dir", type=Path, required=True)
    parser.add_argument("--avatar", type=Path, required=True)
    parser.add_argument("--mask", type=Path)
    parser.add_argument("--audio-a", type=Path, required=True)
    parser.add_argument("--audio-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=tuple(FIRST_FRAME_VIDEO_CONTEXT_SPECS),
        default=tuple(FIRST_FRAME_VIDEO_CONTEXT_SPECS),
        help=(
            "independent context/audio ablations; short look-ahead resolves "
            "[-1,0,1] to [0,0,1] at absolute t=0"
        ),
    )
    parser.add_argument(
        "--size",
        choices=("256*416", "416*720"),
        default="256*416",
        help="width*height",
    )
    parser.add_argument("--fps", type=int, choices=(20,), default=20)
    parser.add_argument("--prompt", default="A person is speaking naturally.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--measurements", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--diagnostic-hooks", action="store_true")
    parser.add_argument(
        "--diagnostic-source",
        type=Path,
        help="validated no-compile probe JSON whose tensor diagnostics are attached",
    )
    parser.add_argument("--fp8-kv-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--block-offload", action="store_true")
    parser.add_argument("--t5-cpu", action="store_true")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--capacity-root", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("ckpt_dir", "wav2vec_dir"):
        path = getattr(args, name)
        if not path.is_dir():
            raise NotADirectoryError(path)
    for name in ("avatar", "audio_a", "audio_b"):
        path = getattr(args, name)
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.mask is not None and not args.mask.is_file():
        raise FileNotFoundError(args.mask)
    if args.diagnostic_source is not None and not args.diagnostic_source.is_file():
        raise FileNotFoundError(args.diagnostic_source)
    payload = run_probe(args)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "modes": list(payload["modes"]),
                "conclusions": payload["conclusions"],
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
