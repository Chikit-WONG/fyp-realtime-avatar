#!/usr/bin/env python3
"""Validate the paired PCM channel adaptation, actual VAE preprocessing and MP4 mux on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import wave


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    assert root == Path("/data/user/ckwong627/workdir/fyp-senior-study-20261015")
    prefix = root / "envs/public-ltx23-conda"
    assert Path(sys.prefix).resolve() == prefix and (prefix / "conda-meta/history").is_file()
    source = root / "source/tavus-ltx-falconv2-study"
    sys.path[:0] = [str(source / "packages" / name / "src") for name in ("ltx-core", "ltx-pipelines")]
    import av
    import numpy as np
    import torch
    from ltx_benchmark import prepare_mux_audio, write_model_input_audio
    from ltx_core.model.audio_vae import AudioEncoderConfigurator, AudioProcessor
    from ltx_core.types import Audio, AudioLatentShape
    from ltx_pipelines.utils.media_io import decode_audio_from_file, encode_video

    assert not torch.cuda.is_initialized()
    torch.set_num_threads(4)
    output = args.output_dir or root / "results/ltx-mux-cpu-20261016"
    assert output.resolve().is_relative_to(root / "results")
    output.mkdir(exist_ok=False)
    source_wav = root / "data/eval/liveact-v8-paired/render-first-3.88s.wav"
    assert digest(source_wav) == "18662277e5050fad44201903a0ba04739d4261b511d28a52583d6007b810ecef"
    started = time.monotonic()
    model_wav = output / "model_input_audio.wav"
    adaptation = write_model_input_audio(source_wav, model_wav)
    with wave.open(str(source_wav), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (1, 2, 48000, 186240)
        mono = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")
    with wave.open(str(model_wav), "rb") as stream:
        assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (2, 2, 48000, 186240)
        stereo = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").reshape(-1, 2)
    assert np.array_equal(stereo[:, 0], mono) and np.array_equal(stereo[:, 1], mono)
    original = decode_audio_from_file(str(source_wav), torch.device("cpu"), 0, 3.88)
    adapted = decode_audio_from_file(str(model_wav), torch.device("cpu"), 0, 3.88)
    assert tuple(original.waveform.shape) == (1, 1, 186240)
    assert tuple(adapted.waveform.shape) == (1, 2, 186240)
    assert torch.equal(adapted.waveform[:, :1], original.waveform)
    assert torch.equal(adapted.waveform[:, 1:], original.waveform)
    # The checkpoint header supplies the real Audio VAE config; no weight tensor is read.
    checkpoint = root / "models/public/LTX-2.3/ltx-2.3-22b-dev.safetensors"
    if not checkpoint.exists():
        checkpoint = checkpoint.with_name(checkpoint.name + ".part")
    with checkpoint.open("rb") as stream:
        header_bytes = struct.unpack("<Q", stream.read(8))[0]
        assert 0 < header_bytes < 16 * 1024 * 1024
        raw_header = stream.read(header_bytes)
    header = json.loads(raw_header)
    config = json.loads(header["__metadata__"]["config"])
    assert config["audio_vae"]["model"]["params"]["ddconfig"]["in_channels"] == 2
    assert header["audio_vae.encoder.conv_in.conv.weight"]["shape"] == [128, 2, 3, 3]
    with torch.device("meta"):
        encoder = AudioEncoderConfigurator.from_config(config)
    processor = AudioProcessor(encoder.sample_rate, encoder.mel_bins, encoder.mel_hop_length, encoder.n_fft)
    with torch.inference_mode():
        mel = processor.waveform_to_mel(adapted)
        assert mel.shape[1] == 2 and torch.equal(mel[:, :1], mel[:, 1:])
        latent = encoder(torch.empty(mel.shape, device="meta"))
    required = AudioLatentShape.from_duration(batch=1, duration=97 / 25, channels=8, mel_bins=16)
    assert tuple(latent.shape[:2]) == (1, 8) and latent.shape[2] >= required.frames and latent.shape[3] == 16
    assert required.frames == 97
    # Independently exercise the mono mux fallback and unchanged-stereo path.
    mono_audio = Audio(original.waveform.squeeze(0), original.sampling_rate)
    mono_mux, mono_handling = prepare_mux_audio(mono_audio)
    assert torch.equal(mono_mux.waveform[0], mono_audio.waveform[0])
    assert torch.equal(mono_mux.waveform[1], mono_audio.waveform[0])
    mux, mux_handling = prepare_mux_audio(Audio(adapted.waveform.squeeze(0), adapted.sampling_rate))
    assert torch.equal(mux.waveform, adapted.waveform.squeeze(0))
    def frames():
        for first in range(0, 97, 8):
            count = min(8, 97 - first)
            yield torch.full((count, 640, 384, 3), first % 256, dtype=torch.uint8)
    mp4 = output / "synthetic-97-frames.mp4"
    encode_video(frames(), 25, mux, str(mp4), 13)
    with av.open(str(mp4)) as container:
        stream = container.streams.video[0]
        video = {"frames": sum(1 for _ in container.decode(video=0)), "width": stream.width,
                 "height": stream.height, "fps": float(stream.average_rate),
                 "duration_seconds": float(stream.duration * stream.time_base)}
    with av.open(str(mp4)) as container:
        stream = container.streams.audio[0]
        decoded_frames = list(container.decode(audio=0))
        audio = {"channels": len(stream.layout.channels), "sample_rate": stream.sample_rate,
                 "duration_seconds": float(stream.duration * stream.time_base),
                 "decoded_samples": sum(frame.samples for frame in decoded_frames)}
        values = np.concatenate([frame.to_ndarray() for frame in decoded_frames], axis=-1)
        assert values.shape[0] == 2 and np.isfinite(values).all()
        audio["max_left_right_difference"] = float(np.abs(values[0] - values[1]).max())
    assert video == {"frames": 97, "width": 384, "height": 640, "fps": 25.0, "duration_seconds": 3.88}
    assert audio["channels"] == 2 and audio["sample_rate"] == 48000
    assert abs(audio["duration_seconds"] - 3.88) <= 1 / 48000
    assert 186240 <= audio["decoded_samples"] <= 186240 + 1024  # AAC decoder padding.
    # AAC may code two channels differently. Exact identity was checked on the
    # PCM model input above; report decoded differences instead of requiring a
    # lossy MP4 to preserve bit-identical channels.
    assert digest(source_wav) == "18662277e5050fad44201903a0ba04739d4261b511d28a52583d6007b810ecef"
    assert not torch.cuda.is_initialized()
    result = {"status": "passed", "gpu_used": False, "cuda_initialized": False, "model_weights_loaded": False,
              "prefix": str(prefix), "model_input_audio": adaptation, "original_mono_unchanged": True,
              "checkpoint_header_only": True, "header_sha256": hashlib.sha256(raw_header).hexdigest(),
              "vae_input_mel_shape": list(mel.shape), "vae_meta_latent_shape": list(latent.shape),
              "required_audio_latent_frames": required.frames, "mono_mux_fallback": mono_handling,
              "model_audio_mux": mux_handling, "video": video, "audio": audio, "mp4": str(mp4),
              "mp4_sha256": digest(mp4), "benchmark_sha256": digest(root / "tools/ltx_benchmark.py"),
              "elapsed_seconds": time.monotonic() - started,
              "limitation": "Synthetic video and CPU audio preprocessing/shape/mux checks only; no model inference or GPU validation."}
    target = root / "tools/ltx_mux_cpu_validation.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
