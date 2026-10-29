"""A voice cloned for one backend mode is re-cloned when the mode changes."""
import asyncio
import json

from engine import app as gateway  # imports the gateway, which applies the shims
from engine import platform_assets, platform_info


class _Tts:
    def __init__(self):
        self.calls = []
        self.next_id = 0

    async def clone(self, raw, **kwargs):
        self.calls.append(kwargs)
        self.next_id += 1
        return {"id": kwargs.get("spk_id") or f"spk_new{self.next_id}",
                "prompt_text": kwargs.get("prompt_text", "")}


def _install(monkeypatch, tmp_path, tts):
    monkeypatch.setattr(platform_assets, "root", lambda: tmp_path)
    monkeypatch.setattr(platform_info, "validate_language", lambda lang: lang)

    class _Existing:
        COMPONENTS = object()

        def _tts_for(self, lang):
            return tts

    monkeypatch.setattr(gateway, "existing", _Existing(), raising=False)


def _manifest(tmp_path, **extra):
    data = {"voice_id": "voice_demo", "spk_id": "spk_old", "duration": 2.0,
            "prompt_text": "你好呀", "lang": "zh", "status": "ready",
            "source_fingerprint": "abc"}
    data.update(extra)
    (tmp_path / "voice_demo.json").write_text(json.dumps(data))
    (tmp_path / "voice_demo.wav").write_bytes(b"RIFFdemo")


def test_turning_emotion_on_reclones_without_the_transcript(tmp_path, monkeypatch):
    tts = _Tts()
    _install(monkeypatch, tmp_path, tts)
    monkeypatch.setattr(platform_assets.tts_emotion, "reference_only", lambda tts_: True)
    _manifest(tmp_path)

    result = asyncio.run(platform_assets.reconcile_voice_backends())

    assert result["updated"] == 1
    assert tts.calls[0]["prompt_text"] == ""
    saved = json.loads((tmp_path / "voice_demo.json").read_text())
    assert saved["spk_id"].startswith("spk_new")
    assert saved["backend_mode"] == "reference"
    # The transcript stays with the asset so the mode can be flipped back.
    assert saved["prompt_text"] == "你好呀"
    assert "emotion_speakers" not in saved

    # Idempotent: a second pass has nothing to do.
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 0
    assert len(tts.calls) == 1


def test_turning_emotion_off_restores_the_transcript(tmp_path, monkeypatch):
    tts = _Tts()
    _install(monkeypatch, tmp_path, tts)
    monkeypatch.setattr(platform_assets.tts_emotion, "reference_only", lambda tts_: False)
    _manifest(tmp_path, backend_mode="reference",
              emotion_speakers={"happy": "spk_stale"},
              emotion_voice_model="old-model")

    result = asyncio.run(platform_assets.reconcile_voice_backends())

    assert result["updated"] == 1
    assert tts.calls[0]["prompt_text"] == "你好呀"
    saved = json.loads((tmp_path / "voice_demo.json").read_text())
    assert saved["backend_mode"] == "continuation"
    assert "emotion_speakers" not in saved
    assert "emotion_voice_model" not in saved


def test_omni_reconcile_loads_only_validated_reviewed_variants(tmp_path, monkeypatch):
    tts = _Tts()
    tts.dh_model = "VoxCPM2"
    tts.dh_tts_engine = "vllm-omni"
    _install(monkeypatch, tmp_path, tts)
    _manifest(tmp_path, backend_mode="reference", emotion_speakers={"happy": "reviewed"},
              emotion_voice_source=platform_assets.tts_emotion.EMOTION_VOICE_SOURCE)
    monkeypatch.setattr(platform_assets, "validated_mapping",
                        lambda *args, **kwargs: ({"happy": "reviewed"}, {}))
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 0
    assert not tts.calls
    assert asyncio.run(platform_assets.ensure_emotion_speakers(tts, "spk_old", b"RIFF")) == {}
    assert platform_assets.tts_emotion.variants_for("spk_old") == {"happy": "reviewed"}


def test_new_omni_reference_voice_needs_only_one_clone(tmp_path, monkeypatch):
    tts = _Tts()
    tts.dh_model = "VoxCPM2"
    tts.dh_tts_engine = "vllm-omni"
    _install(monkeypatch, tmp_path, tts)
    _manifest(tmp_path)
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 1
    assert len(tts.calls) == 1
    assert tts.calls[0]["prompt_text"] == ""
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 0


def test_omni_builtin_continuation_voice_reuses_one_reference_alias_without_variants(tmp_path, monkeypatch):
    import wave
    tts = _Tts()
    tts.dh_model = "VoxCPM2"
    tts.dh_tts_engine = "vllm-omni"
    _install(monkeypatch, tmp_path, tts)
    reference = tmp_path / "builtin.wav"
    with wave.open(str(reference), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(b"\0\0" * 16000)
    monkeypatch.setenv("DH_BUILTIN_VOICE_REFS", f"zh:builtin:{reference}")
    state = platform_assets.tts_emotion._state(tts)
    state.transcript["builtin"] = True
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 1
    assert tts.calls == [{"filename": "prompt.wav", "prompt_text": "", "name": "builtin"}]
    assert state.target_spk("builtin", "happy") == "spk_new1"
    assert not state.has_transcript("builtin")
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 0
    # A fresh client on restart reuses the persisted alias, without cloning.
    state.reference_speakers.clear()
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 0
    assert state.target_spk("builtin", "gentle") == "spk_new1"
    assert len(tts.calls) == 1
    # An overlong built-in must never reach the backend.
    state.reference_speakers.clear()
    state.transcript["builtin"] = True
    with wave.open(str(reference), "wb") as target:
        target.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        target.writeframes(b"\0\0" * 80000)
    assert asyncio.run(platform_assets.reconcile_voice_backends())["updated"] == 0
    assert len(tts.calls) == 1
