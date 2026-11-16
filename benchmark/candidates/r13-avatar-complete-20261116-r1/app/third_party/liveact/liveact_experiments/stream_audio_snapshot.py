"""Encode immutable PCM snapshots without blocking append/truncate on the GPU."""
from dataclasses import dataclass
import os
import time


@dataclass
class AudioSnapshot:
    embedding: object
    available_sec: float
    finished: bool
    ready_at: float


def try_stream_audio_features(api, run_id, cache, path, done_path, sample_rate,
                              required_sec, encode, *, claim_until=None):
    """Return a current snapshot, or None when input is short or was spliced.

    Only the generation thread owns cache. HTTP truncation publishes a rewind
    marker under the same lock even if append restores the old file length.
    Never consume a stage on features invalidated while the GPU was encoding.
    """
    with api._stream_audio_lock:
        finished = os.path.exists(done_path)
        available = os.path.getsize(path) / 2 / sample_rate
        if available < required_sec and not finished:
            return None
        rewind = api._stream_rewind_bytes.pop(run_id, None)
        if rewind is not None:
            cache.rewind_to_file(path, rewind)
        cache.rewind_to_file(path)
        available = cache._read_new(path)
        ready_at = time.perf_counter()
    # cache.pcm now owns a snapshot; no filesystem reads or GPU work under lock.
    embedding, available = cache.update(path, required_sec, encode, refresh=False)
    with api._stream_audio_lock:
        if run_id in api._stream_rewind_bytes:
            cache.stale_snapshots += 1
            return None
        if claim_until is not None:
            api._stream_consumed_until[run_id] = max(
                api._stream_consumed_until.get(run_id, 0.0), claim_until)
    return AudioSnapshot(embedding, available, finished, ready_at)
