"""Validate the provenance and file integrity of emotion voice references."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

log = logging.getLogger("engine.emotion_voice_quality")
SOURCE = "Fun-CosyVoice3-0.5B"
SOURCES = frozenset({SOURCE, "MiniMax speech-2.8-hd", "MiniMax speech-2.8-hd + original", "User uploaded emotion reference"})


def supported_source(source: object, provider_model: object = None) -> bool:
    if source in SOURCES:
        return True
    return (
        isinstance(source, str)
        and isinstance(provider_model, str)
        and source == f"MiniMax {provider_model} + original"
        and bool(provider_model)
        and all(char.isalnum() or char in "-_." for char in provider_model)
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validated_mapping(
    manifest: dict,
    base_audio: Path,
    assets_root: Path,
    model_path: Path | None = None,
    minimum_threshold: float = 0.65,
) -> tuple[dict[str, str], dict[str, str]]:
    """Validate immutable files and provenance without a speaker model."""
    speakers = manifest.get("emotion_speakers") or {}
    evidence = manifest.get("emotion_voice_references") or {}
    rejected: dict[str, str] = {}
    if not isinstance(speakers, dict) or not speakers:
        return {}, rejected
    if not supported_source(
        manifest.get("emotion_voice_source"), manifest.get("emotion_voice_provider_model")
    ):
        return {}, {emotion: "unreviewed source" for emotion in speakers}
    try:
        if manifest.get("emotion_voice_base_sha256") != sha256_file(base_audio):
            return {}, {emotion: "base reference changed" for emotion in speakers}
    except OSError as exc:
        return {}, {emotion: f"base reference unavailable: {exc}" for emotion in speakers}
    accepted = {}
    for emotion, speaker in speakers.items():
        item = evidence.get(emotion) if isinstance(evidence, dict) else None
        if not isinstance(item, dict):
            rejected[emotion] = "missing reference metadata"
            continue
        name = item.get("file")
        path = assets_root / name if isinstance(name, str) else None
        if path is None or path.parent != assets_root or not path.is_file():
            rejected[emotion] = "emotion reference unavailable"
            continue
        else:
            try:
                current_hash = sha256_file(path)
            except OSError as exc:
                rejected[emotion] = f"emotion reference unavailable: {exc}"
                continue
            if item.get("sha256") != current_hash:
                rejected[emotion] = "emotion reference changed"
                continue
        if not isinstance(speaker, str) or not speaker:
            rejected[emotion] = "invalid speaker id"
        else:
            accepted[emotion] = speaker
    return accepted, rejected
