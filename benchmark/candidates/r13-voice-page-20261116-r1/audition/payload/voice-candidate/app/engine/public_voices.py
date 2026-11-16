"""A curated, read-only voice menu. Private asset management stays authenticated.

Only explicitly published, registered voices with a pinned audition are listed.
GET requests never synthesize speech or load a model. Reference recordings and
backend speaker identifiers are not served by these routes.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import wave

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

router = APIRouter()
DEFAULT = "voice_native_default"
MAX_AUDIO_BYTES = 4 * 1024 * 1024
MAX_CATALOG_BYTES = 64 * 1024
ID = re.compile(r"voice_[A-Za-z0-9_]{1,80}\Z")
SHA = re.compile(r"[a-f0-9]{64}\Z")


def root():
    return Path(os.getenv("DH_PUBLIC_VOICES_DIR", "/state/public-voices"))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def fail():
    raise HTTPException(503, "声音库暂时不可用，请稍后重试。")


def _json(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=unique)


def _bounded(path, limit):
    with path.open("rb") as handle:
        raw = handle.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("oversize")
    return raw


def _wav(raw):
    with wave.open(io.BytesIO(raw), "rb") as audio:
        if (audio.getnchannels() != 1 or audio.getsampwidth() != 2 or
                audio.getframerate() not in (16000, 24000, 48000) or
                audio.getcomptype() != "NONE" or
                not .5 <= audio.getnframes() / audio.getframerate() <= 20):
            raise ValueError("unsupported audition")
        if len(audio.readframes(audio.getnframes())) != audio.getnframes() * 2:
            raise ValueError("truncated audition")


def _audio(entry):
    # Fixed filename derived from a validated ID; no caller-supplied paths.
    directory = root().resolve()
    path = directory / (entry["id"] + ".wav")
    if path.is_symlink() or path.resolve().parent != directory:
        raise ValueError("audition outside catalog")
    raw = _bounded(path, MAX_AUDIO_BYTES)
    if digest(raw) != entry["preview_sha256"]:
        raise ValueError("audition changed")
    _wav(raw)
    return raw


def _asset(entry, language):
    from . import platform_assets
    identifier = entry["id"]
    if identifier == DEFAULT:
        speaker = platform_assets.resolve_voice(identifier, language)
        binding = digest(speaker.encode("utf-8"))
    else:
        path = platform_assets.asset_path(identifier, "voice", ".json")
        raw = _bounded(path, MAX_CATALOG_BYTES)
        metadata = _json(raw)
        if (not isinstance(metadata, dict) or metadata.get("status") != "ready" or
                metadata.get("voice_id") != identifier or
                metadata.get("lang", "zh") != language or
                not isinstance(metadata.get("spk_id"), str) or
                not re.fullmatch(r"[A-Za-z0-9_]{1,100}", metadata["spk_id"])):
            raise ValueError("asset not ready")
        speaker = platform_assets.resolve_voice(identifier, language)
        if speaker != metadata["spk_id"] or digest(_bounded(path, MAX_CATALOG_BYTES)) != digest(raw):
            raise ValueError("asset changed during selection")
        binding = digest(raw)
    if entry.get("asset_sha256") != binding:
        raise ValueError("voice binding changed")
    return speaker


def catalog(language="zh"):
    if language not in ("zh", "hi"):
        raise HTTPException(400, "不支持的语言。")
    from . import platform_assets
    speaker = platform_assets.resolve_voice(DEFAULT, language)
    baseline = dict(id=DEFAULT, name="当前声音", description="现有对话使用的声音",
                    lang=language, asset_sha256=digest(speaker.encode("utf-8")),
                    preview_sha256=None, preview_text=None)
    rows = {DEFAULT: (baseline, speaker)}
    path = root() / "catalog.json"
    if path.exists():
        try:
            data = _json(_bounded(path, MAX_CATALOG_BYTES))
            if not isinstance(data, dict) or data.get("schema") != 1 or not isinstance(data.get("voices"), list) or len(data["voices"]) > 12:
                raise ValueError("invalid catalog")
            seen = set()
            for entry in data["voices"]:
                if not isinstance(entry, dict):
                    raise ValueError("invalid entry")
                identifier = entry["id"]
                if not isinstance(identifier, str) or not ID.fullmatch(identifier) or identifier in seen:
                    raise ValueError("invalid or duplicate voice")
                seen.add(identifier)
                if entry.get("lang") not in ("zh", "hi"):
                    raise ValueError("invalid language")
                if entry["lang"] != language:
                    continue
                for field, limit in (("name", 40), ("description", 160), ("preview_text", 250)):
                    if not isinstance(entry.get(field), str) or not 1 <= len(entry[field].strip()) <= limit:
                        raise ValueError("invalid public metadata")
                for field in ("preview_sha256", "asset_sha256", "tts_configuration_sha256"):
                    if not isinstance(entry.get(field), str) or not SHA.fullmatch(entry[field]):
                        raise ValueError("missing provenance")
                if entry.get("audition_reviewed") is not True or entry.get("reference_use_authorized") is not True:
                    raise ValueError("unreviewed voice")
                if entry["tts_configuration_sha256"] != os.getenv("DH_PUBLIC_VOICE_TTS_CONFIGURATION_SHA256"):
                    raise ValueError("TTS configuration changed")
                bound_speaker = _asset(entry, language)
                _audio(entry)
                rows[identifier] = (entry, bound_speaker)
        except (OSError, ValueError, KeyError, TypeError, wave.Error, EOFError, HTTPException):
            fail()
    choices = []
    for entry, bound_speaker in rows.values():
        revision = digest(json.dumps(entry, ensure_ascii=False, sort_keys=True).encode("utf-8"))
        public = {key: entry[key] for key in ("id", "name", "description", "lang", "preview_text")}
        public.update(revision=revision, preview_url=(f"/api/voices/{entry['id']}/preview?lang={language}&revision={revision}"
                                                     if entry.get("preview_sha256") else None))
        choices.append((public, bound_speaker, entry))
    return choices


def select(voice_id, language="zh", revision=None):
    if not isinstance(voice_id, str) or not ID.fullmatch(voice_id):
        raise HTTPException(400, "无效的声音选择。")
    for public, speaker, _entry in catalog(language):
        if public["id"] == voice_id:
            if (voice_id != DEFAULT and revision is None) or (revision is not None and revision != public["revision"]):
                raise HTTPException(409, "这个声音已更新，请重新选择并试听。")
            return dict(voice_id=voice_id, language=language, speaker=speaker, revision=public["revision"])
    raise HTTPException(404, "这个声音已不可用，请重新选择。")


def select_query(query):
    for key in ("voice_id", "voice_revision", "lang"):
        if len(query.getlist(key)) > 1:
            raise HTTPException(400, "声音选择参数重复。")
    return select(query.get("voice_id", DEFAULT), query.get("lang", "zh"), query.get("voice_revision"))


@router.get("/api/voices")
def list_voices(lang: str = "zh"):
    return dict(default_voice_id=DEFAULT, voices=[row[0] for row in catalog(lang)])


@router.get("/api/voices/{voice_id}/selection")
def check_selection(voice_id: str, lang: str = "zh", revision: str | None = None):
    choice = select(voice_id, lang, revision)
    return {key: choice[key] for key in ("voice_id", "language", "revision")}


@router.get("/api/voices/{voice_id}/preview")
def preview(voice_id: str, lang: str = "zh", revision: str | None = None):
    choice = select(voice_id, lang, revision)
    for public, _speaker, entry in catalog(lang):
        if public["id"] == choice["voice_id"]:
            if not public["preview_url"]:
                raise HTTPException(404, "试听尚未准备好。")
            if public["revision"] != choice["revision"]:
                raise HTTPException(409, "声音已更新，请重试。")
            try:
                raw = _audio(entry)
            except (OSError, ValueError, wave.Error, EOFError):
                fail()
            return Response(raw, media_type="audio/wav", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
    raise HTTPException(404, "这个声音已不可用。")
