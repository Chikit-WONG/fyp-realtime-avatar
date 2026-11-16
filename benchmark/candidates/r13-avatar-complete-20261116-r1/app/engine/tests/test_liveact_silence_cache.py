"""Contracts for exact silent-audio feature reuse in the isolated trial worker."""
import ast
import collections
import os
from pathlib import Path

import numpy as np
import pytest

SOURCE = os.environ.get("DH_LIVEACT_TRIAL_SOURCE")
pytestmark = pytest.mark.skipif(not SOURCE, reason="requires patched isolated LiveAct source")


def cache_class(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("LIVEACT_STREAM_AUDIO_INCREMENTAL", "1")
    monkeypatch.setenv("LIVEACT_STREAM_SILENCE_CACHE", "1")
    node = next(n for n in ast.parse((Path(SOURCE) / "demo.py").read_text()).body
                if isinstance(n, ast.ClassDef) and n.name == "StreamAudioFeatureCache")
    namespace = dict(np=np, torch=torch, os=os, collections=collections)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "trial-audio-cache", "exec"), namespace)
    return namespace["StreamAudioFeatureCache"], torch


def test_silent_features_match_fresh_encoding_and_never_alias_consumers(monkeypatch):
    cls, torch = cache_class(monkeypatch)
    cache = cls(24000, 20)
    calls = []

    def encode(waveform):
        calls.append(len(waveform))
        return torch.arange(12, dtype=torch.float32).reshape(3, 4)

    waveform = np.zeros(1200, dtype=np.float32)
    expected = encode(waveform)
    first = cache._encode(waveform, encode)
    first.fill_(-1)
    second = cache._encode(waveform, encode)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    second.fill_(-2)
    torch.testing.assert_close(cache._encode(waveform, encode), expected, rtol=0, atol=0)
    assert len(calls) == 2


def test_nonzero_audio_and_disabled_mode_always_use_encoder(monkeypatch):
    cls, torch = cache_class(monkeypatch)
    cache = cls(24000, 20)
    calls = []

    def encode(waveform):
        calls.append(waveform.copy())
        return torch.tensor([float(waveform.sum())])

    waveform = np.zeros(1200, dtype=np.float32)
    cache._encode(waveform, encode)
    waveform[600] = .01
    assert cache._encode(waveform, encode).item() > 0
    cache._encode(waveform, encode)
    monkeypatch.setenv("LIVEACT_STREAM_SILENCE_CACHE", "0")
    waveform[:] = 0
    cache._encode(waveform, encode)
    cache._encode(waveform, encode)
    assert len(calls) == 5


def test_silent_cache_distinguishes_shapes_and_has_bounded_storage(monkeypatch):
    cls, torch = cache_class(monkeypatch)
    cache = cls(24000, 20)
    calls = []

    def encode(waveform):
        calls.append(len(waveform))
        return torch.tensor([len(waveform)])

    for size in range(1200, 1210):
        assert cache._encode(np.zeros(size, dtype=np.float32), encode).item() == size
    assert len(cache.silence_features) == 8
    cache._encode(np.zeros(1209, dtype=np.float32), encode)
    assert len(calls) == 10
    cache._encode(np.zeros(1200, dtype=np.float32), encode)
    assert len(calls) == 11
