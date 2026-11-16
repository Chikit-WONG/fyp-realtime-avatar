"""Bounded per-segment gain with a causal, reply-local loudness reference."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
import math
import threading
import time

import numpy as np

log = logging.getLogger(__name__)
MAX_GAIN_DB = 1.5
FADE_MS = 80
MIN_VOICE_FRAMES = 5
observer: ContextVar[object] = ContextVar("dh_loudness_observer", default=None)
_vad = None
_vad_lock = threading.Lock()


def speech_mask(samples: np.ndarray, rate: int) -> np.ndarray:
    """Map independent Silero ONNX speech decisions onto 20 ms RMS frames."""
    from scipy.signal import resample_poly
    from silero_vad import load_silero_vad
    import torch

    global _vad
    frames = len(samples) // (rate // 50)
    divisor = math.gcd(rate, 16000)
    audio = resample_poly(samples.astype(np.float32) / 32768, 16000 // divisor, rate // divisor)
    with _vad_lock:
        if _vad is None:
            _vad = load_silero_vad(onnx=True)
        _vad.reset_states()
        probabilities = []
        for start in range(0, len(audio), 512):
            chunk = audio[start:start + 512]
            if len(chunk) < 512:
                chunk = np.pad(chunk, (0, 512 - len(chunk)))
            probabilities.append(float(_vad(torch.from_numpy(chunk), 16000).item()))
    if not probabilities:
        return np.zeros(frames, dtype=bool)
    # A frame's midpoint selects the corresponding 32 ms VAD window.
    indices = np.minimum(((np.arange(frames) + .5) * 320 / 512).astype(int), len(probabilities) - 1)
    return np.asarray(probabilities)[indices] >= .5


def speech_level(pcm: bytes, rate: int) -> tuple[float | None, int]:
    samples = np.frombuffer(pcm, dtype="<i2")
    frame = rate // 50
    count = len(samples) // frame
    if count < MIN_VOICE_FRAMES:
        return None, 0
    mask = speech_mask(samples, rate)
    values = samples[:count * frame].reshape(count, frame).astype(np.float64) / 32768
    rms = np.sqrt(np.mean(values * values, axis=1))
    voiced = rms[mask & (rms > 1e-8)]
    if len(voiced) < MIN_VOICE_FRAMES:
        return None, len(voiced)
    return float(np.median(20 * np.log10(voiced))), len(voiced)


def apply_gain(pcm: bytes, rate: int, gain_db: float, previous_db: float) -> tuple[bytes, float, bool]:
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    peak = float(np.max(np.abs(samples))) if len(samples) else 0
    ceiling = max(0.0, 20 * math.log10(32767 / peak)) if peak else MAX_GAIN_DB
    end = min(gain_db, ceiling) if gain_db > 0 else gain_db
    start = min(previous_db, ceiling) if previous_db > 0 else previous_db
    envelope = np.full(len(samples), end)
    fade = min(len(samples), round(rate * FADE_MS / 1000))
    if fade:
        weight = (1 - np.cos(np.linspace(0, math.pi, fade))) / 2
        envelope[:fade] = start + (end - start) * weight
    output = np.rint(samples * np.power(10, envelope / 20))
    output = np.clip(output, -32768, 32767).astype("<i2").tobytes()
    return output, end, start != previous_db or end != gain_db


@dataclass
class Turn:
    levels: list[float] = field(default_factory=list)
    segments: int = 0
    previous_db: float = 0.0


async def smooth(source, turn: Turn, rate: int):
    """Stream the first segment unchanged; buffer later segments for one fixed gain.

    Later segments need their complete speech-frame median. Their TTS generation
    is buffered, rather than adding 40 ms lookbehind to the already playing audio.
    No samples, pauses or duration are added or removed.
    """
    from .tts_emotion import _env_flag
    if not _env_flag("DH_TTS_LOUDNESS_SMOOTHING", "1"):
        async for chunk in source:
            yield chunk
        return
    first = turn.segments == 0
    chunks = []
    started = time.monotonic()
    async for chunk in source:
        chunks.append(chunk)
        if first:
            yield chunk
    raw = b"".join(chunks)
    if not raw:
        return
    turn.segments += 1
    try:
        level, voiced = await asyncio.to_thread(speech_level, raw, rate)
    except Exception as exc:
        # Unavailable VAD must not interrupt speech or approximate noise as voice.
        log.warning("tts loudness VAD unavailable; segment left unchanged: %s", exc)
        level, voiced = None, 0
    target = float(np.median(turn.levels)) if turn.levels else None
    gain = float(np.clip(target - level, -MAX_GAIN_DB, MAX_GAIN_DB)) if (
        not first and level is not None and target is not None) else 0.0
    output, limited = raw, False
    if not first and level is not None:
        output, gain, limited = apply_gain(raw, rate, gain, turn.previous_db)
    if level is not None:
        turn.levels.append(level)
    turn.previous_db = gain
    record = {"segment": turn.segments, "speech_dbfs": level, "speech_frames": voiced,
              "target_dbfs": target, "gain_db": gain, "peak_limited": limited,
              "buffer_ms": 0 if first else (time.monotonic() - started) * 1000}
    log.info("tts loudness: %s", record)
    callback = observer.get()
    if callback is not None:
        callback(raw, output, rate, record)
    if not first:
        offset = 0
        for chunk in chunks:
            yield output[offset:offset + len(chunk)]
            offset += len(chunk)
