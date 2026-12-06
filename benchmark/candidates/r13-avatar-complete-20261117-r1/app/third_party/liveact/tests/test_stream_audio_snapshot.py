"""Real cache + HTTP splice races, without loading the CUDA server."""
import concurrent.futures
import threading

import numpy as np
import pytest
import torch

from liveact_experiments.stream_audio_snapshot import try_stream_audio_features
from test_chunk_schedule_api import service, run_payload
from test_stream_audio_configuration import load_cache


def test_truncate_and_same_length_append_complete_during_encoding(service, monkeypatch):
    client, api, _, _ = service
    run = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    directory = api.runs.require(run).directory
    pcm = directory / 'stream_audio.pcm'
    pcm.write_bytes(np.ones(72000, dtype=np.int16).tobytes())
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', '1')
    cache = load_cache()(24000, 20)
    started, release = threading.Event(), threading.Event()

    def encode(waveform):
        started.set()
        assert release.wait(10), 'test failed to release encoder'
        return torch.from_numpy(waveform[::1200].copy())[:, None]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        calculation = executor.submit(try_stream_audio_features, api, run, cache, pcm,
                                      directory / 'stream_audio.done', 24000, 2.5,
                                      encode, claim_until=2.5)
        assert started.wait(5)
        def splice():
            response = client.post(f'/api/runs/{run}/audio/truncate',
                                   json={'keep_seconds': 1.0})
            assert response.status_code == 200
            response = client.post(f'/api/runs/{run}/audio',
                                   data=(-np.ones(48000, dtype=np.int16)).tobytes(),
                                   headers={'X-Audio-Sample-Rate': '24000'})
            assert response.status_code == 202
        try:
            # The real HTTP path must finish before GPU encoding is released.
            executor.submit(splice).result(timeout=3)
            assert pcm.stat().st_size == 144000
        finally:
            release.set()
        assert calculation.result(timeout=5) is None
    assert cache.stale_snapshots == 1
    assert run not in api._stream_consumed_until
    snapshot = try_stream_audio_features(api, run, cache, pcm,
                                         directory / 'stream_audio.done', 24000,
                                         2.5, encode, claim_until=2.5)
    assert snapshot is not None and snapshot.embedding[-1].item() < 0
    assert api._stream_consumed_until[run] == 2.5
    # A later splice must respect the stage that actually committed.
    response = client.post(f'/api/runs/{run}/audio/truncate',
                           json={'keep_seconds': 0.1, 'use_consumed_boundary': True})
    assert response.get_json()['keep_seconds'] == 2.5


def test_append_during_encode_keeps_snapshot_and_short_input_waits(service, monkeypatch):
    client, api, _, _ = service
    run = client.post('/api/runs', json=run_payload()).get_json()['run_id']
    directory = api.runs.require(run).directory
    pcm = directory / 'stream_audio.pcm'
    pcm.write_bytes(np.ones(24000, dtype=np.int16).tobytes())
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', '1')
    cache = load_cache()(24000, 20)
    calls = []
    def encode(waveform):
        calls.append(len(waveform))
        with pcm.open('ab') as f:
            f.write(np.ones(24000, dtype=np.int16).tobytes())
        return torch.zeros(len(waveform) // 1200, 2)
    assert try_stream_audio_features(api, run, cache, pcm, directory/'stream_audio.done',
                                     24000, 2, encode) is None
    assert not calls
    snapshot = try_stream_audio_features(api, run, cache, pcm, directory/'stream_audio.done',
                                         24000, 1, encode, claim_until=1)
    assert snapshot.available_sec == 1 and cache.pcm.size == 24000
    assert pcm.stat().st_size == 96000
    assert api._stream_consumed_until[run] == 1
