"""Deterministic strong-audio controls and prefix-difference measurements."""

from __future__ import annotations

import hashlib
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalize(signal: np.ndarray, peak: float = 0.88) -> np.ndarray:
    signal = np.asarray(signal, dtype=np.float64)
    maximum = float(np.max(np.abs(signal)))
    if maximum == 0:
        raise ValueError("cannot normalize silent audio")
    return np.asarray(signal * (peak / maximum), dtype=np.float32)


def _write_pcm16_mono(path: Path, signal: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(signal), -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def generate_strong_contrast_pair(
    output_dir: str | Path,
    *,
    sample_rate: int = 16_000,
    duration_seconds: float = 1.0,
) -> tuple[Path, Path]:
    """Generate two deterministic clips that differ from sample zero.

    Clip A is a voiced /a/-like harmonic signal.  Clip B starts with a
    deterministic broadband plosive burst over an /i/-like voiced signal.
    A non-zero onset envelope is intentional: neither arm has leading silence.
    These are diagnostic stimuli, not natural-speech quality references.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if duration_seconds < 0.5:
        raise ValueError("duration_seconds must be at least 0.5")
    sample_count = int(round(sample_rate * duration_seconds))
    t = np.arange(sample_count, dtype=np.float64) / sample_rate
    onset = 0.16 + 0.84 * (1.0 - np.exp(-130.0 * t))
    release = np.minimum(1.0, np.maximum(0.0, (duration_seconds - t) * 25.0))
    envelope = onset * release

    # Approximate formant-rich vowels with deliberately different phases and
    # spectral centers.  The first sample is non-zero in both arms.
    vowel_a = (
        0.65 * np.sin(2 * np.pi * 120 * t + 0.42)
        + 0.32 * np.sin(2 * np.pi * 730 * t + 1.17)
        + 0.20 * np.sin(2 * np.pi * 1090 * t + 0.73)
        + 0.12 * np.sin(2 * np.pi * 2440 * t + 0.21)
    ) * envelope
    vowel_i = (
        0.62 * np.sin(2 * np.pi * 185 * t + 2.08)
        + 0.28 * np.sin(2 * np.pi * 300 * t + 1.51)
        + 0.28 * np.sin(2 * np.pi * 2250 * t + 2.71)
        + 0.16 * np.sin(2 * np.pi * 3010 * t + 0.93)
    ) * envelope

    rng = np.random.default_rng(42)
    burst_samples = max(1, int(round(0.065 * sample_rate)))
    burst = np.zeros(sample_count, dtype=np.float64)
    burst_envelope = np.exp(-np.arange(burst_samples) / (0.018 * sample_rate))
    burst[:burst_samples] = rng.standard_normal(burst_samples) * burst_envelope
    plosive_i = vowel_i + 0.95 * burst

    output = Path(output_dir)
    audio_a = output / "strong-vowel-a-no-leading-silence.wav"
    audio_b = output / "strong-plosive-i-no-leading-silence.wav"
    _write_pcm16_mono(audio_a, _normalize(vowel_a), sample_rate)
    _write_pcm16_mono(audio_b, _normalize(plosive_i), sample_rate)
    return audio_a, audio_b


def read_pcm_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an integer PCM WAV into mono float32 samples."""

    path = Path(path)
    with wave.open(str(path), "rb") as handle:
        channels = handle.getnchannels()
        sample_width = handle.getsampwidth()
        sample_rate = handle.getframerate()
        frame_count = handle.getnframes()
        compression = handle.getcomptype()
        payload = handle.readframes(frame_count)
    if compression != "NONE":
        raise ValueError(f"compressed WAV is unsupported: {compression}")
    if sample_width == 1:
        samples = (np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        samples = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    elif sample_width == 3:
        raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3)
        values = (
            raw[:, 0].astype(np.int32)
            | (raw[:, 1].astype(np.int32) << 8)
            | (raw[:, 2].astype(np.int32) << 16)
        )
        values = np.where(values & 0x800000, values - 0x1000000, values)
        samples = values.astype(np.float32) / 8388608.0
    elif sample_width == 4:
        samples = np.frombuffer(payload, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported PCM sample width: {sample_width}")
    if channels <= 0 or samples.size % channels:
        raise ValueError("invalid WAV channel layout")
    samples = samples.reshape(-1, channels).mean(axis=1, dtype=np.float32)
    return samples, sample_rate


def pcm_prefix_summary(
    path: str | Path,
    *,
    prefix_ms: float = 500.0,
    active_threshold: float = 1e-3,
) -> dict[str, Any]:
    samples, sample_rate = read_pcm_wav(path)
    prefix_count = min(samples.size, int(round(sample_rate * prefix_ms / 1000.0)))
    if prefix_count <= 0:
        raise ValueError("audio has no samples in the requested prefix")
    prefix = samples[:prefix_count]
    active = np.flatnonzero(np.abs(prefix) >= active_threshold)
    leading_silence_samples = int(active[0]) if active.size else prefix_count
    return {
        "path": Path(path).as_posix(),
        "sha256": _sha256(Path(path)),
        "sample_rate": sample_rate,
        "duration_ms": samples.size * 1000.0 / sample_rate,
        "prefix_ms": prefix_count * 1000.0 / sample_rate,
        "prefix_samples": prefix_count,
        "prefix_rms": float(np.sqrt(np.mean(np.square(prefix, dtype=np.float64)))),
        "prefix_peak": float(np.max(np.abs(prefix))),
        "first_sample": float(prefix[0]),
        "leading_silence_ms": leading_silence_samples * 1000.0 / sample_rate,
        "has_leading_silence": leading_silence_samples * 1000.0 / sample_rate > 2.0,
    }


def compare_pcm_prefixes(
    left_path: str | Path,
    right_path: str | Path,
    *,
    prefix_ms: float = 500.0,
) -> dict[str, Any]:
    left, left_rate = read_pcm_wav(left_path)
    right, right_rate = read_pcm_wav(right_path)
    if left_rate != right_rate:
        raise ValueError("PCM comparison requires equal sample rates")
    prefix_count = min(
        left.size,
        right.size,
        int(round(left_rate * prefix_ms / 1000.0)),
    )
    if prefix_count <= 0:
        raise ValueError("audio pair has no common prefix samples")
    left_prefix = left[:prefix_count].astype(np.float64)
    right_prefix = right[:prefix_count].astype(np.float64)
    delta = np.abs(left_prefix - right_prefix)
    scale = max(
        float(np.mean((np.abs(left_prefix) + np.abs(right_prefix)) * 0.5)),
        1e-8,
    )
    denominator = float(np.linalg.norm(left_prefix) * np.linalg.norm(right_prefix))
    cosine = float(np.dot(left_prefix, right_prefix) / denominator) if denominator else 0.0
    return {
        "left": pcm_prefix_summary(left_path, prefix_ms=prefix_ms),
        "right": pcm_prefix_summary(right_path, prefix_ms=prefix_ms),
        "same_sample_rate": True,
        "compared_samples": prefix_count,
        "exactly_identical": bool(np.array_equal(left_prefix, right_prefix)),
        "mae": float(np.mean(delta)),
        "normalized_mae": float(np.mean(delta) / scale),
        "max_abs": float(np.max(delta)),
        "changed_ratio": float(np.mean(delta > (1.0 / 32768.0))),
        "cosine_similarity": cosine,
        "strong_contrast_pass": bool(
            not np.array_equal(left_prefix, right_prefix)
            and np.mean(delta) / scale >= 0.25
            and not pcm_prefix_summary(left_path, prefix_ms=prefix_ms)["has_leading_silence"]
            and not pcm_prefix_summary(right_path, prefix_ms=prefix_ms)["has_leading_silence"]
        ),
    }


def compare_embedding_arrays(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    """Compare aligned Wav2Vec embedding prefixes."""

    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    common_shape = tuple(min(a, b) for a, b in zip(left.shape, right.shape))
    if left.ndim != right.ndim or not common_shape or any(size <= 0 for size in common_shape):
        raise ValueError("embedding arrays must have compatible non-empty ranks")
    slices = tuple(slice(0, size) for size in common_shape)
    left = left[slices]
    right = right[slices]
    delta = np.abs(left - right)
    scale = max(float(np.mean((np.abs(left) + np.abs(right)) * 0.5)), 1e-8)
    left_flat = left.reshape(-1).astype(np.float64)
    right_flat = right.reshape(-1).astype(np.float64)
    denominator = float(np.linalg.norm(left_flat) * np.linalg.norm(right_flat))
    return {
        "aligned_shape": list(common_shape),
        "exactly_identical": bool(np.array_equal(left, right)),
        "mae": float(np.mean(delta)),
        "normalized_mae": float(np.mean(delta) / scale),
        "max_abs": float(np.max(delta)),
        "changed_ratio": float(np.mean(delta > 1e-6)),
        "cosine_similarity": (
            float(np.dot(left_flat, right_flat) / denominator) if denominator else 0.0
        ),
    }


__all__ = [
    "compare_embedding_arrays",
    "compare_pcm_prefixes",
    "generate_strong_contrast_pair",
    "pcm_prefix_summary",
    "read_pcm_wav",
]
