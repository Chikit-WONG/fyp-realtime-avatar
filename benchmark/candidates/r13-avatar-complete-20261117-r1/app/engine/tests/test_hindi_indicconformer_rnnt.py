"""Hindi RNNT selection must leave the primary ASR path intact."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from engine import hindi_indicconformer_rnnt


def test_whisper_remains_default(monkeypatch):
    monkeypatch.delenv("DH_HI_ASR_BACKEND", raising=False)
    original_load = lambda *args: "whisper"
    original_transcribe = lambda *args, **kwargs: "original"
    module = SimpleNamespace(load_model=original_load, _transcribe_sync=original_transcribe)

    assert hindi_indicconformer_rnnt.install(module) is False
    assert module.load_model is original_load
    assert module._transcribe_sync is original_transcribe


def test_rnnt_replaces_only_hindi_model_and_transcription(monkeypatch):
    monkeypatch.setenv("DH_HI_ASR_BACKEND", "indicconformer_rnnt")
    monkeypatch.setenv("ASR_IMPL", "firered")
    monkeypatch.setenv("ASR_WHISPER_MODEL", "/whisper")
    monkeypatch.setenv("ASR_DEVICE", "cuda:0")
    monkeypatch.setattr(hindi_indicconformer_rnnt, "_load_rnnt", lambda device: ("rnnt", device))
    monkeypatch.setattr(hindi_indicconformer_rnnt, "_transcribe_rnnt", lambda wav, device: "नमस्ते")
    module = SimpleNamespace(
        load_model=lambda model, device, dtype="float16": ("whisper", model, device, dtype),
        _transcribe_sync=lambda wav, language, **kwargs: ("original", language, kwargs),
    )

    assert hindi_indicconformer_rnnt.install(module) is True
    assert module.load_model("/whisper", "cuda:0") == ("rnnt", "cuda:0")
    assert module.load_model("/other", "cuda:0") == ("whisper", "/other", "cuda:0", "float16")
    assert module._transcribe_sync([], "hi") == "नमस्ते"
    assert module._transcribe_sync([], "zh", prompt="test") == (
        "original", "zh", {"keep_short": False, "prompt": "test"},
    )


def test_unknown_backend_fails_startup(monkeypatch):
    monkeypatch.setenv("DH_HI_ASR_BACKEND", "unknown")
    module = SimpleNamespace(load_model=lambda *args: None, _transcribe_sync=lambda *args: "")

    with pytest.raises(ValueError, match="Unknown Hindi ASR backend"):
        hindi_indicconformer_rnnt.install(module)


def test_rnnt_requires_the_hindi_whisper_path(monkeypatch):
    monkeypatch.setenv("DH_HI_ASR_BACKEND", "indicconformer_rnnt")
    monkeypatch.setenv("ASR_IMPL", "firered")
    monkeypatch.delenv("ASR_WHISPER_MODEL", raising=False)
    module = SimpleNamespace(load_model=lambda *args: None, _transcribe_sync=lambda *args: "")

    with pytest.raises(ValueError, match="ASR_WHISPER_MODEL is required"):
        hindi_indicconformer_rnnt.install(module)
