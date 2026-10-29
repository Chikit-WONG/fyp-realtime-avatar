#!/usr/bin/env python3
"""One bounded public LTX A2V sample with original driving audio and machine-readable metrics.

Without --run: stdlib-only input/shape checks; no torch import, network, or GPU call.
--run must be inside a Slurm allocation with a budget-approved scheduler time limit.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
import wave


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="New per-run directory; must not exist.")
    parser.add_argument("--gemma-revision", required=True, help="Verified 40-hex immutable HF revision.")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--num-frames", type=int, default=97)
    parser.add_argument("--fps", type=float, default=25.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audio-start-time", type=float, default=0)
    parser.add_argument("--streaming-prefetch-count", type=int, default=None)
    parser.add_argument("--prompt", default="A person speaks naturally to the camera, with subtle head movements and expressive eyes. Static camera and background.")
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    args.root = args.root.resolve()
    args.image = args.image or args.root / "data/eval/velvet01-speaker2-reference.png"
    args.audio = args.audio or args.root / "data/eval/velvet01-speaker2-audio.flac"
    if args.width <= 0 or args.height <= 0 or args.width % 64 or args.height % 64:
        parser.error("Two-stage dimensions must be positive multiples of 64.")
    if args.num_frames < 9 or (args.num_frames - 1) % 8 or args.fps <= 0 or not args.fps.is_integer() or args.steps <= 0:
        parser.error("Frames must be 8*k+1 (k>=1); fps and steps must be positive integers.")
    if args.audio_start_time < 0 or (args.streaming_prefetch_count is not None and args.streaming_prefetch_count < 1):
        parser.error("Invalid audio start or prefetch count.")
    if len(args.gemma_revision) != 40 or any(c not in "0123456789abcdef" for c in args.gemma_revision):
        parser.error("Gemma revision must be a verified lowercase 40-hex SHA.")
    if args.output_dir.exists():
        parser.error("Output directory already exists; use a new run name.")
    return args


def input_checks(args):
    model = args.root / "models/public/LTX-2.3"
    paths = {"checkpoint": model / "ltx-2.3-22b-dev.safetensors",
             "distilled_lora": model / "ltx-2.3-22b-distilled-lora-384.safetensors",
             "upsampler": model / "ltx-2.3-spatial-upscaler-x2-1.1.safetensors",
             "gemma": args.root / "models/public/gemma-3-12b-it-qat-q4_0-unquantized"}
    required = [args.image, args.audio, paths["checkpoint"], paths["distilled_lora"], paths["upsampler"]]
    required += [paths["gemma"] / name for name in ("config.json", "tokenizer.model", "tokenizer.json",
                 "tokenizer_config.json", "preprocessor_config.json", "model.safetensors.index.json")]
    required += [paths["gemma"] / f"model-{i:05d}-of-00005.safetensors" for i in range(1, 6)]
    missing = [str(p) for p in required if not p.is_file() or p.stat().st_size < (1024**2 if p.suffix == ".safetensors" else 1)]
    if missing:
        raise ValueError("Missing/placeholder inputs: " + ", ".join(missing))
    return paths


def write_pcm16(path, waveform, sample_rate):
    import numpy as np

    samples = waveform.detach().cpu().numpy()
    if samples.ndim == 3:
        samples = samples[0]
    if samples.ndim != 2:
        raise ValueError(f"Unexpected audio shape: {samples.shape}")
    pcm = (np.clip(samples, -1, 32767 / 32768) * 32768).round().astype("<i2")
    with wave.open(str(path), "wb") as output:
        output.setnchannels(pcm.shape[0])
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        output.writeframes(pcm.T.tobytes())


def prepare_mux_audio(audio):
    """Adapt only MP4 audio to the upstream stereo-only encoder; preserve the input."""
    from ltx_core.types import Audio

    waveform = audio.waveform
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if waveform.ndim != 2 or waveform.shape[0] not in (1, 2):
        raise ValueError(f"Expected mono/stereo channel-first audio, got {tuple(waveform.shape)}")
    channels = waveform.shape[0]
    if channels == 1:
        waveform = waveform.repeat(2, 1)
    return Audio(waveform=waveform, sampling_rate=audio.sampling_rate), {
        "input_channels": channels,
        "mp4_channels": 2,
        "operation": "mono_duplicated_to_identical_left_right" if channels == 1 else "stereo_unchanged",
        "samples_per_channel": waveform.shape[-1],
        "sampling_rate": audio.sampling_rate,
        "driving_wav_and_model_input_unchanged": True,
    }


def write_model_input_audio(source, target):
    """Create a stereo PCM16 compatibility copy without changing either channel's signal."""
    if target.exists():
        raise FileExistsError("Model input compatibility copy already exists")
    with wave.open(str(source), "rb") as stream:
        channels, width, rate, frames = (stream.getnchannels(), stream.getsampwidth(),
                                         stream.getframerate(), stream.getnframes())
        payload = stream.readframes(frames)
    if width != 2 or channels not in (1, 2) or len(payload) != frames * channels * width:
        raise ValueError("Expected complete mono/stereo PCM16 driving audio")
    stereo = b"".join(payload[i:i + 2] * 2 for i in range(0, len(payload), 2)) if channels == 1 else payload
    with wave.open(str(target), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(stereo)
    channel_hashes = [
        hashlib.sha256(b"".join(stereo[i + offset:i + offset + 2] for i in range(0, len(stereo), 4))).hexdigest()
        for offset in (0, 2)
    ]
    original_pcm_hash = hashlib.sha256(payload).hexdigest()
    if channels == 1 and channel_hashes != [original_pcm_hash, original_pcm_hash]:
        raise ValueError("Stereo compatibility copy changed the original mono signal")
    return {
        "path": str(target), "sha256": digest(target), "format": "PCM16", "sampling_rate": rate,
        "samples_per_channel": frames, "source_channels": channels, "model_channels": 2,
        "operation": "mono_duplicated_to_identical_left_right" if channels == 1 else "stereo_unchanged",
        "source_pcm_sha256": original_pcm_hash, "model_channel_pcm_sha256": channel_hashes,
        "original_driving_wav_unchanged": True,
    }


def run(args, paths):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("--run requires an allocated Slurm job; set its time limit before launch.")
    conda_prefix = args.root / "envs/public-ltx23-conda"
    if Path(sys.prefix).resolve() != conda_prefix.resolve() or not (conda_prefix / "conda-meta/history").is_file():
        raise RuntimeError("Use the validated public-ltx23-conda interpreter inside the approved SIF.")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(args.root / "cache/huggingface"))
    os.environ.setdefault("TORCH_HOME", str(args.root / "cache/torch"))
    source = args.root / "source/tavus-ltx-falconv2-study"
    sys.path[:0] = [str(source / f"packages/{name}/src") for name in ("ltx-core", "ltx-pipelines")]
    import av
    import torch
    from ltx_core.loader import LTXV_LORA_COMFY_RENAMING_MAP, LoraPathStrengthAndSDOps
    from ltx_core.model.video_vae import TilingConfig, get_video_chunks_number
    from ltx_pipelines.a2vid_two_stage import A2VidPipelineTwoStage
    from ltx_pipelines.utils.args import ImageConditioningInput
    from ltx_pipelines.utils.blocks import DiffusionStage
    from ltx_pipelines.utils.constants import DEFAULT_NEGATIVE_PROMPT, LTX_2_3_PARAMS
    from ltx_pipelines.utils.media_io import decode_audio_from_file, encode_video

    args.output_dir.mkdir(parents=True, exist_ok=False)
    duration = args.num_frames / args.fps
    report = {"status": "running", "slurm_job_id": os.environ["SLURM_JOB_ID"],
              "hostname": platform.node(), "python": sys.version, "torch": torch.__version__,
              "conda_prefix": str(conda_prefix),
              "parameters": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "model_paths": {k: str(v) for k, v in paths.items()},
              "ltx_revision": "3c6a4e66e5d0a684231950b9c74dd4ded7b6fadc",
              "gemma_revision": args.gemma_revision,
              "inputs": {"image_sha256": digest(args.image), "audio_sha256": digest(args.audio)},
              "target_duration_seconds": duration, "stages": [],
              "memory_strategy": "BF16; sequential uncached blocks; stage-2 CPU weight construction/LoRA merge then GPU transfer; tiled VAE; no compile/quantization",
              "limitation": "Offline quality baseline; not a realtime latency measurement; model loading included."}
    start = time.perf_counter()
    report_path = args.output_dir / "metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    try:
        # Crop on CPU before loading model weights. The exact exported clip drives LTX.
        decoded = decode_audio_from_file(str(args.audio), torch.device("cpu"), args.audio_start_time, duration)
        needed = round(duration * decoded.sampling_rate) if decoded is not None else 0
        if decoded is None or decoded.waveform.shape[-1] < needed:
            raise ValueError("Driving audio is shorter than the requested video; choose a shorter sample.")
        clip = args.output_dir / "driving_audio.wav"
        write_pcm16(clip, decoded.waveform[..., :needed], decoded.sampling_rate)
        report["driving_audio"] = {"path": str(clip), "sha256": digest(clip), "samples": needed,
                                   "sample_rate": decoded.sampling_rate, "format": "PCM16"}
        model_clip = args.output_dir / "model_input_audio.wav"
        report["model_input_audio"] = write_model_input_audio(clip, model_clip)
        del decoded
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expected exactly one visible allocated CUDA GPU.")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        report["gpu"] = torch.cuda.get_device_name(0)
        report["gpu_total_bytes"] = torch.cuda.get_device_properties(0).total_memory
        if "H100" not in report["gpu"] or report["gpu_total_bytes"] < 78 * 1024**3:
            raise RuntimeError("This first-sample plan requires one H100 80 GB GPU.")
        distilled_loras = [LoraPathStrengthAndSDOps(str(paths["distilled_lora"]), 1.0, LTXV_LORA_COMFY_RENAMING_MAP)]
        pipeline = A2VidPipelineTwoStage(
            checkpoint_path=str(paths["checkpoint"]),
            distilled_lora=distilled_loras,
            spatial_upsampler_path=str(paths["upsampler"]), gemma_root=str(paths["gemma"]), loras=(),
            quantization=None, torch_compile=False)

        class HostMergedStage(DiffusionStage):
            def _build_transformer(self, *, device=None, **kwargs):
                # apply_loras retains both base and fused full state dicts. Keep that
                # transient duplication in host RAM, then move the merged model once.
                # Per-weight LoRA matmul still follows the original fuse_loras path.
                model = super()._build_transformer(device=torch.device("cpu"), **kwargs)
                return model.to(device or self._device).eval()

        pipeline.stage_2 = HostMergedStage(
            checkpoint_path=str(paths["checkpoint"]), dtype=torch.bfloat16, device=pipeline.device,
            loras=tuple(distilled_loras), quantization=None, torch_compile=False)

        class TimedBlock:
            def __init__(self, name, block):
                self.name, self.block = name, block

            def __call__(self, *positional, **kwargs):
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = self.block(*positional, **kwargs)
                torch.cuda.synchronize()
                report["stages"].append({"name": self.name, "seconds": time.perf_counter() - started})
                report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
                return result

        # Video decoder returns an iterator: its actual decoding is measured with encode_video below.
        for name in ("prompt_encoder", "audio_conditioner", "image_conditioner", "stage_1", "upsampler", "stage_2"):
            setattr(pipeline, name, TimedBlock(name, getattr(pipeline, name)))
        tiling = TilingConfig.default()
        params = LTX_2_3_PARAMS
        with torch.inference_mode():
            video, audio = pipeline(
                prompt=args.prompt, negative_prompt=DEFAULT_NEGATIVE_PROMPT, seed=args.seed,
                width=args.width, height=args.height, num_frames=args.num_frames, frame_rate=args.fps,
                num_inference_steps=args.steps,
                video_guider_params=params.video_guider_params,
                images=[ImageConditioningInput(str(args.image), 0, 1.0)], audio_path=str(model_clip),
                audio_start_time=0, audio_max_duration=duration, tiling_config=tiling,
                streaming_prefetch_count=args.streaming_prefetch_count, max_batch_size=1)
            target_samples = round(duration * audio.sampling_rate)
            if audio.waveform.shape[-1] != target_samples:
                raise ValueError("Pipeline returned audio length inconsistent with the driving clip.")
            started = time.perf_counter()
            output = args.output_dir / "ltx_a2v.mp4"
            mux_audio, report["mp4_audio_handling"] = prepare_mux_audio(audio)
            encode_video(video, args.fps, mux_audio, str(output), get_video_chunks_number(args.num_frames, tiling))
            torch.cuda.synchronize()
            report["stages"].append({"name": "video_decode_and_mux", "seconds": time.perf_counter() - started})
        with av.open(str(output)) as container:
            stream = container.streams.video[0]
            observed_frames = sum(1 for _ in container.decode(video=0))
            report["output"] = {"path": str(output), "sha256": digest(output), "frames": observed_frames,
                                "width": stream.width, "height": stream.height,
                                "fps": float(stream.average_rate), "has_audio": bool(container.streams.audio)}
        if observed_frames != args.num_frames or not report["output"]["has_audio"]:
            raise ValueError("Output frame count/audio verification failed.")
        report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report["status"] = "completed"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        raise
    finally:
        if torch.cuda.is_initialized():
            report["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
            report["peak_cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report["elapsed_seconds"] = time.perf_counter() - start
        report["seconds_per_output_second"] = report["elapsed_seconds"] / duration
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps({"status": report["status"], "metrics": str(report_path),
                          "elapsed_seconds": report["elapsed_seconds"]}, indent=2))


def main():
    args = arguments()
    paths = input_checks(args)
    if args.run:
        run(args, paths)
    else:
        print(json.dumps({"status": "input_checks_only", "model_paths": {k: str(v) for k, v in paths.items()},
                          "duration_seconds": args.num_frames / args.fps,
                          "gpu_invoked": False, "model_integrity_verified": False}, indent=2))


if __name__ == "__main__":
    main()
