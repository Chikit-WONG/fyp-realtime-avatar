import asyncio
import io
import json
from types import SimpleNamespace
import wave

import pytest

from engine import app as gateway, platform_assets as assets
from engine.emotion_voice_quality import sha256_file


def _wav(seconds, value):
    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        audio.writeframes(value.to_bytes(2, "little", signed=True) * (16000 * seconds))
    return output.getvalue()


@pytest.mark.parametrize("fail", [False, True])
def test_single_emotion_update_preserves_other_speakers_and_files(tmp_path, monkeypatch, fail):
    monkeypatch.setattr(assets, "root", lambda: tmp_path)
    monkeypatch.setattr(assets, "authorize", lambda _: None)
    monkeypatch.setattr(assets, "idle", lambda: None)
    monkeypatch.setattr(gateway, "_lease", asyncio.Lock())
    calls = []

    async def clone(raw, **kwargs):
        calls.append(kwargs["name"])
        if fail:
            raise RuntimeError("clone failed")
        return {"id": "spk_new_happy"}

    monkeypatch.setattr(gateway, "existing", SimpleNamespace(_tts_for=lambda _: SimpleNamespace(clone=clone)))
    monkeypatch.setattr(assets.tts_emotion, "register_reviewed_variants", lambda *args: True)
    sample = tmp_path / "voice_test.wav"
    sample.write_bytes(_wav(5, 100))
    evidence = {}
    speakers = {}
    for emotion in ("happy", "sad", "angry", "surprise"):
        file = tmp_path / f"voice_test.{emotion}.wav"
        file.write_bytes(_wav(5, 200))
        evidence[emotion] = {"file": file.name, "sha256": sha256_file(file), "duration_seconds": 5}
        speakers[emotion] = f"spk_old_{emotion}"
    manifest = {"spk_id": "spk_base", "lang": "zh", "emotion_speakers": speakers,
                "emotion_voice_references": evidence, "emotion_voice_source": "MiniMax speech-2.8-hd + original",
                "emotion_voice_provider_model": "speech-2.8-hd", "emotion_voice_base_sha256": sha256_file(sample)}
    path = tmp_path / "voice_test.json"
    path.write_text(json.dumps(manifest))
    before = path.read_bytes()
    payload = {"source": "User uploaded emotion reference", "provider_model": "uploaded", "merge": True,
               "emotions": {"happy": {"status": "ready", "audio_wav_hex": _wav(6, 300).hex()}}}
    result = asyncio.run(assets.generate_voice_emotions("voice_test", payload, ""))
    assert calls == ["voice_test/happy"]
    if fail:
        assert result["status"] == "not_committed"
        assert path.read_bytes() == before
        assert (tmp_path / evidence["happy"]["file"]).is_file()
    else:
        saved = json.loads(path.read_text())
        assert result["status"] == "ready"
        assert saved["emotion_speakers"]["happy"] == "spk_new_happy"
        assert not (tmp_path / evidence["happy"]["file"]).exists()
        for emotion in ("sad", "angry", "surprise"):
            assert saved["emotion_speakers"][emotion] == speakers[emotion]
            assert saved["emotion_voice_references"][emotion] == evidence[emotion]
            assert (tmp_path / evidence[emotion]["file"]).is_file()
