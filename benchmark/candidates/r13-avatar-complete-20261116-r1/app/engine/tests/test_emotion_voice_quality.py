import hashlib
from pathlib import Path

from engine import emotion_voice_quality as quality


def _write(path: Path, raw: bytes) -> str:
    path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def test_dynamic_minimax_source_must_match_recorded_provider_model():
    assert quality.supported_source(
        "MiniMax speech-2.8-turbo + original", "speech-2.8-turbo"
    )
    assert not quality.supported_source(
        "MiniMax speech-2.8-turbo + original", "speech-2.8-hd"
    )


def test_validated_mapping_requires_matching_audio_hashes(tmp_path):
    base = tmp_path / "voice_demo.wav"
    candidate = tmp_path / "voice_demo.emotion.surprise.wav"
    base_hash = _write(base, b"base")
    candidate_hash = _write(candidate, b"surprise")
    manifest = {
        "emotion_speakers": {"surprise": "spk_surprise", "sad": "spk_sad"},
        "emotion_voice_source": "MiniMax speech-2.8-hd + original",
        "emotion_voice_provider_model": "speech-2.8-hd",
        "emotion_voice_base_sha256": base_hash,
        "emotion_voice_references": {
            "surprise": {"file": candidate.name, "sha256": candidate_hash},
            "sad": {"file": "missing.wav", "sha256": "x"},
        },
    }
    accepted, rejected = quality.validated_mapping(
        manifest, base, tmp_path, tmp_path / "unused.onnx"
    )
    assert accepted == {"surprise": "spk_surprise"}
    assert rejected == {"sad": "emotion reference unavailable"}

    candidate.write_bytes(b"changed")
    accepted, rejected = quality.validated_mapping(
        manifest, base, tmp_path, tmp_path / "unused.onnx"
    )
    assert accepted == {}
    assert rejected["surprise"] == "emotion reference changed"
