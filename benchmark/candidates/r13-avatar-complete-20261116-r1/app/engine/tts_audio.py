"""Bounded leading-noise removal before PCM is cached or fed to LiveAct."""
from __future__ import annotations

import math
import numpy as np

from . import av_trace

PCM_FLOOR_PEAK = 32  # approximately -60 dBFS; not a speech/VAD threshold


def has_pcm_signal(pcm: bytes) -> bool:
    """Detect non-floor auxiliary PCM; this is not a speech recognizer."""
    if not pcm or len(pcm) % 2:
        return False
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.int32)
    return bool(np.max(np.abs(samples)) >= PCM_FLOOR_PEAK)


async def trim_leading(source, *, rate: int, max_ms: float, search_ms: float = 500):
    """Keep 80 ms before a voiced window, and leave the rest byte-exact.

    Inspect 500 ms by default (explicit experiments are bounded to 1500 ms).
    Quiet/empty answers without a detected onset are
    passed through unchanged. Only the caller's first synthesis is eligible;
    pauses inside the answer and between continuation fragments are preserved.
    """
    if not math.isfinite(max_ms) or max_ms <= 0:
        async for chunk in source:
            yield chunk
        return
    limit = int(rate * min(max_ms, 200.0) / 1000) * 2
    keep = int(rate * .08) * 2
    window = max(1, int(rate * .01)) * 2
    if not math.isfinite(search_ms) or search_ms < 500:
        search_ms = 500
    search_limit = int(rate * min(search_ms, 1500) / 1000) * 2
    pending = bytearray()
    checked = 0
    opened = False
    async for chunk in source:
        if opened:
            yield chunk
            continue
        pending.extend(chunk)
        stop = min(len(pending), search_limit)
        onset = None
        while checked + window <= stop:
            samples = np.frombuffer(pending[checked:checked + window], dtype='<i2')
            rms = float(np.sqrt(np.mean((samples.astype(np.float64) / 32768) ** 2)))
            if rms >= .005:
                onset = checked
                break
            checked += window
        if onset is not None or len(pending) >= search_limit:
            cut = min(limit, max(0, onset - keep)) if onset is not None else 0
            if cut:
                # The .005 onset threshold does not make every quieter sound
                # silence. Protect a detectable weak syllable preceding a
                # louder one; only a near-floor prefix may be removed.
                prefix = np.frombuffer(pending[:cut], dtype='<i2').astype(np.int32)
                if np.max(np.abs(prefix)) >= PCM_FLOOR_PEAK:
                    cut = 0
            av_trace.event("tts_trim", removed_ms=cut / 2 / rate * 1000,
                           onset_ms=None if onset is None else onset / 2 / rate * 1000)
            yield bytes(pending[cut:])
            pending.clear()
            opened = True
    if pending:
        yield bytes(pending)
