"""Exercise the real audio cache class without importing the CUDA server."""
import ast
import collections
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from liveact_experiments.optimization_policy import configure, PROFILE
from liveact_experiments.runtime import rewind_stream_features


def load_cache():
    source = Path(__file__).parents[1] / 'demo.py'
    node = next(n for n in ast.parse(source.read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == 'StreamAudioFeatureCache')
    namespace = dict(os=os, np=np, torch=torch, collections=collections,
                     rewind_stream_features=rewind_stream_features)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['StreamAudioFeatureCache']


@pytest.mark.parametrize('explicit,expected', [(None, True), ('0', False), ('1', True)])
def test_profile_applied_after_module_import_controls_real_cache(monkeypatch, explicit, expected):
    monkeypatch.delenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', raising=False)
    cls = load_cache()  # Production imports demo.py before configuring the worker.
    if explicit is not None:
        monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', explicit)
    # Configure a copied environment to avoid leaking the profile's other flags.
    environment = dict(os.environ)
    configure(SimpleNamespace(optimization_profile=PROFILE, chunk_schedule=None), environment)
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', environment['LIVEACT_STREAM_AUDIO_INCREMENTAL'])
    assert cls(24000, 20).incremental is expected


def test_manual_default_and_existing_stream_are_stable(monkeypatch):
    monkeypatch.delenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', raising=False)
    cls = load_cache()
    old = cls(24000, 20)
    assert old.incremental is False
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', '1')
    assert old.incremental is False  # Never switch encoding semantics mid-stream.
    assert cls(24000, 20).incremental is True
    assert cls(24001, 20).incremental is False


def test_enabled_stream_encodes_bounded_tail_instead_of_all_history(monkeypatch, tmp_path):
    monkeypatch.delenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', raising=False)
    cls = load_cache()
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', '1')
    cache = cls(24000, 20)
    path = tmp_path / 'audio.pcm'
    path.write_bytes(np.ones(240000, dtype=np.int16).tobytes())
    encoded = []
    def encode(waveform):
        encoded.append(waveform.size)
        return torch.zeros(waveform.size // 1200, 2)
    cache.update(path, 10, encode)
    with path.open('ab') as stream:
        stream.write(np.ones(24000, dtype=np.int16).tobytes())
    features, available = cache.update(path, 11, encode)
    assert available == 11 and features.shape[0] == 220
    assert encoded == [240000, 134400]  # 4s left context + .6s unsettled + 1s new.


def test_late_enabled_silence_cache_reuses_exact_features_without_aliasing(monkeypatch):
    monkeypatch.delenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', raising=False)
    cls = load_cache()
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', '1')
    monkeypatch.setenv('LIVEACT_STREAM_SILENCE_CACHE', '1')
    cache = cls(24000, 20)
    calls = []
    def encode(waveform):
        calls.append(waveform.copy())
        return torch.arange(6).reshape(3, 2).float()
    waveform = np.zeros(1200, dtype=np.float32)
    first = cache._encode(waveform, encode)
    first.fill_(-1)
    torch.testing.assert_close(cache._encode(waveform, encode), torch.arange(6).reshape(3, 2).float())
    assert len(calls) == 1 and cache.silence_hits == 1
    waveform[1] = .1
    cache._encode(waveform, encode)
    cache._encode(waveform, encode)
    assert len(calls) == 3  # Real speech is never reused as silence.


def test_burst_backlog_is_bounded_with_profile_ahead(monkeypatch, tmp_path):
    environment = {}
    configure(SimpleNamespace(optimization_profile=PROFILE, chunk_schedule=None), environment)
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_INCREMENTAL', environment['LIVEACT_STREAM_AUDIO_INCREMENTAL'])
    monkeypatch.setenv('LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC', environment['LIVEACT_STREAM_AUDIO_ENCODE_AHEAD_SEC'])
    cache = load_cache()(24000, 20)
    path = tmp_path / 'audio.pcm'
    path.write_bytes(np.ones(20 * 24000, dtype=np.int16).tobytes())
    windows = []
    def encode(waveform):
        windows.append(waveform.size / 24000)
        return torch.zeros(waveform.size // 1200, 2)
    cache.update(path, 20, encode)
    path.write_bytes(np.ones(60 * 24000, dtype=np.int16).tobytes())
    features, available = cache.update(path, 20.4, encode)
    assert available == 60 and features.shape[0] == 424
    assert windows[-1] == 5.8
    assert cache.stable_frames == 412  # The bounded right edge stays provisional.
    cache.update(path, 20.8, encode)
    assert windows[-1] == 5.0
