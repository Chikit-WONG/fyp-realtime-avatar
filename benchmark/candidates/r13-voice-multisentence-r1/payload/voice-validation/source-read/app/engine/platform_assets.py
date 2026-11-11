"""Authenticated immutable assets for platform-managed sessions."""
import io
import asyncio
import hashlib
import json
import logging
import os
import re
import wave
from pathlib import Path

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError

from . import tts_emotion
from .emotion_voice_quality import sha256_file, supported_source, validated_mapping

router = APIRouter()
MAX_UPLOAD = 10 * 1024 * 1024
# A spoken message, not an essay: the console synthesizes one typed message.
MAX_SPEECH_CHARS = 1000

log = logging.getLogger("engine.assets")


def root():
    return Path(os.getenv("DH_PLATFORM_ASSETS", "/state/platform-assets"))


def asset_path(identifier, prefix, suffix):
    if not re.fullmatch(prefix + r"_[A-Za-z0-9_]{1,80}", identifier):
        raise HTTPException(400, "invalid asset id")
    return root() / (identifier + suffix)


def authorize(authorization):
    from . import app as gateway
    if not gateway.authorized(authorization):
        raise HTTPException(401, "unauthorized")


def idle():
    from . import app as gateway
    if gateway._active_sid is not None:
        raise HTTPException(409, "engine is in use")


async def read_upload(upload):
    raw = await upload.read(MAX_UPLOAD + 1)
    if not raw or len(raw) > MAX_UPLOAD:
        raise HTTPException(400, "empty asset or exceeds 10 MiB")
    return raw


def immutable_write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != raw:
            raise HTTPException(409, "asset id already exists")
        return
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(raw)
    temporary.replace(path)


@router.post("/internal/images/{image_id}")
async def upload_image(image_id: str, image: UploadFile = File(...), authorization: str = Header("")):
    authorize(authorization)
    path = asset_path(image_id, "img", ".png")
    if image_id == "img_native_default":
        raise HTTPException(400, "reserved image id")
    raw = await read_upload(image)
    try:
        with Image.open(io.BytesIO(raw)) as decoded:
            if decoded.format not in {"JPEG", "PNG"} or decoded.width * decoded.height > 16_000_000:
                raise ValueError("unsupported image")
            decoded.load()
            output = io.BytesIO()
            decoded.convert("RGB").save(output, format="PNG")
    except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError):
        raise HTTPException(400, "expected PNG or JPEG up to 16 megapixels")
    from . import app as gateway
    async with gateway._lease:
        idle()
        fingerprint = hashlib.sha256(raw).hexdigest()
        manifest = asset_path(image_id, "img", ".json")
        result = {"image_id": image_id, "status": "stored", "source_fingerprint": fingerprint}
        if manifest.exists() and json.loads(manifest.read_text()) != result:
            raise HTTPException(409, "asset id already exists")
        immutable_write(path, output.getvalue())
        immutable_write(manifest, json.dumps(result).encode())
    return result


@router.post("/internal/voices/{voice_id}")
async def upload_voice(voice_id: str, audio: UploadFile = File(...), name: str = Form(""),
                       lang: str = Form("zh"), prompt_text: str = Form(""), authorization: str = Header("")):
    authorize(authorization)
    path = asset_path(voice_id, "voice", ".json")
    if voice_id in {"voice_native_default", "voice_native_hi"}:
        raise HTTPException(400, "reserved voice id")
    # Platform workers lazily replay their stored source file whenever a host
    # is prepared on an engine.  A voice may meanwhile have been deliberately
    # rebuilt on that engine (for example from a longer, higher-quality source),
    # and legacy platform records may still contain a pre-5-second sample.  The
    # stable voice id is the idempotency key: keep the ready engine copy instead
    # of rejecting the old replay or overwriting the reviewed references.
    if path.is_file():
        try:
            previous = json.loads(path.read_text())
        except (OSError, ValueError):
            previous = None
        if isinstance(previous, dict) and previous.get("status") == "ready":
            return previous
    raw = await read_upload(audio)
    fingerprint = hashlib.sha256(raw + json.dumps([name, lang, prompt_text], ensure_ascii=False).encode()).hexdigest()
    try:
        with wave.open(io.BytesIO(raw)) as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or wav.getframerate() != 16000:
                raise ValueError("expected mono 16kHz PCM16")
            duration = wav.getnframes() / wav.getframerate()
            if not 5.0 <= duration <= 30.0 or len(wav.readframes(wav.getnframes())) != wav.getnframes() * 2:
                raise ValueError("expected 5 to 30 seconds")
    except (wave.Error, EOFError, ValueError):
        raise HTTPException(400, "expected mono 16kHz PCM16 WAV, 5 to 30 seconds")
    if lang not in {"zh", "hi"} or len(name) > 200 or len(prompt_text) > 8192:
        raise HTTPException(400, "invalid voice metadata")
    from . import app as gateway
    async with gateway._lease:
        idle()
        sample = asset_path(voice_id, "voice", ".wav")
        request_path = asset_path(voice_id, "voice", ".request")
        immutable_write(request_path, fingerprint.encode())
        voice = await clone_voice(raw, voice_id, name, prompt_text, lang, duration)
        spk_id = voice.get("id") or voice.get("spk_id")
        if not isinstance(spk_id, str) or not spk_id:
            raise HTTPException(502, "clone returned no speaker id")
        result = {"voice_id": voice_id, "spk_id": spk_id, "duration": duration,
                  "prompt_text": voice.get("prompt_text", prompt_text), "lang": lang,
                  "status": "ready", "backend_mode": voice.get("backend_mode"),
                  "source_fingerprint": fingerprint}
        immutable_write(sample, raw)
        immutable_write(path, json.dumps(result).encode())
        return result


@router.post("/internal/voices/{voice_id}/preview")
async def preview_voice(voice_id: str, payload: dict, authorization: str = Header("")):
    authorize(authorization)
    path = asset_path(voice_id, "voice", ".json")
    text = payload.get("text", "")
    emotion = payload.get("emotion")
    if (not isinstance(text, str) or len(text) > 8192
            or emotion is not None and not isinstance(emotion, str)
            or set(payload) - {"text", "emotion"}):
        raise HTTPException(400, "invalid preview request")
    if emotion:
        data = json.loads(path.read_text())
        speaker = (data.get("emotion_speakers") or {}).get(emotion)
        if not isinstance(speaker, str) or not speaker:
            raise HTTPException(404, "emotion voice not found")
    from . import app as gateway
    async with gateway._lease:
        idle()
        from .platform_info import validate_language
        language = voice_language(voice_id)
        validate_language(language)
        if not emotion:
            speaker = resolve_voice(voice_id, language)
        return await gateway.existing.preview_voice(gateway.existing.VoicePreviewReq(spk_id=speaker, text=text), lang=language)


@router.post("/internal/voices/{voice_id}/emotions")
async def generate_voice_emotions(voice_id: str, payload: dict | None = None,
                                  authorization: str = Header("")):
    """Generate and register reviewed emotion speakers on explicit request."""
    authorize(authorization)
    manifest_path = asset_path(voice_id, "voice", ".json")
    sample = asset_path(voice_id, "voice", ".wav")
    if not manifest_path.is_file() or not sample.is_file():
        raise HTTPException(404, "voice not found")
    from . import app as gateway
    data = json.loads(manifest_path.read_text())
    original_manifest_hash = sha256_file(manifest_path)
    original_sample_hash = sha256_file(sample)
    generated = payload or {}
    merge = generated.get("merge", False)
    if not isinstance(merge, bool):
        raise HTTPException(400, "invalid emotion reference update mode")
    source_name = generated.get("source")
    provider_model = generated.get("provider_model")
    if not supported_source(source_name, provider_model):
        raise HTTPException(502, "emotion voice generator returned unsupported model metadata")

    allowed = {"happy", "sad", "angry", "surprise"}
    generated_emotions = generated.get("emotions") or {}
    if not isinstance(generated_emotions, dict) or not generated_emotions:
        raise HTTPException(400, "emotion references are required")
    if set(generated_emotions) - allowed:
        raise HTTPException(400, "unsupported emotion reference")
    expected = set(generated_emotions)
    candidates, public = {}, {}
    for emotion in expected:
        item = generated_emotions.get(emotion)
        if not isinstance(item, dict):
            public[emotion] = {"status": "failed", "failure_reason": "missing generated emotion"}
            continue
        try:
            audio = bytes.fromhex(item["audio_wav_hex"])
            with wave.open(io.BytesIO(audio)) as wav:
                duration = wav.getnframes() / wav.getframerate()
                if wav.getnchannels() != 1 or wav.getsampwidth() != 2 or not 0 < duration <= 25.0:
                    raise ValueError("invalid generated WAV")
        except (KeyError, TypeError, ValueError, wave.Error, EOFError, ZeroDivisionError):
            public[emotion] = {"status": "failed", "failure_reason": "invalid generated audio"}
            continue
        public[emotion] = {"status": item.get("status"),
                           "duration_seconds": duration,
                           "reference_text": item.get("reference_text"),
                           "failure_reason": item.get("failure_reason")}
        if item.get("status") != "ready":
            continue
        candidates[emotion] = (item, audio, duration)

    # A regeneration is one reviewed set. Never replace a healthy old set with
    # a partial result when MiniMax or one clone operation has failed.
    if set(candidates) != expected:
        return {"status": "not_committed", "model": provider_model, "emotions": public}

    async with gateway._lease:
        idle()
        if (not manifest_path.is_file() or not sample.is_file()
                or sha256_file(manifest_path) != original_manifest_hash
                or sha256_file(sample) != original_sample_hash):
            raise HTTPException(409, "voice changed while emotion references were generated")
        tts = gateway.existing._tts_for(data.get("lang") or "zh")
        if tts is None or not hasattr(tts, "clone"):
            raise HTTPException(503, "voice cloning unavailable")
        generation = hashlib.sha256(os.urandom(32)).hexdigest()[:12]
        speakers, evidence = {}, {}
        if merge:
            speakers, rejected = validated_mapping(data, sample, root())
            if rejected:
                raise HTTPException(409, "existing emotion references failed integrity validation")
            evidence = dict(data.get("emotion_voice_references") or {})
            for emotion in speakers:
                if emotion not in public:
                    item = evidence[emotion]
                    public[emotion] = {"status": "ready",
                                       "duration_seconds": item.get("duration_seconds"),
                                       "reference_text": item.get("reference_text")}
        for emotion in sorted(expected):
            item, audio, duration = candidates[emotion]
            asset_name = f"{voice_id}.emotion.{emotion}.{generation}.wav"
            try:
                voice = await tts.clone(audio, filename=asset_name,
                                        prompt_text=item.get("reference_text") or "",
                                        name=f"{voice_id}/{emotion}")
            except Exception as exc:  # noqa: BLE001 - keep the other candidates
                log.warning("emotion voice %s/%s clone failed: %s", voice_id, emotion, exc)
                public[emotion] = {**public[emotion], "status": "failed",
                                   "failure_reason": "speaker registration failed"}
                return {"status": "not_committed", "model": provider_model,
                        "emotions": public}
            speaker = voice.get("id") or voice.get("spk_id")
            if not isinstance(speaker, str) or not speaker:
                public[emotion] = {**public[emotion], "status": "failed",
                                   "failure_reason": "clone returned no speaker"}
                return {"status": "not_committed", "model": provider_model,
                        "emotions": public}
            speakers[emotion] = speaker
            evidence[emotion] = {
                "file": asset_name, "sha256": hashlib.sha256(audio).hexdigest(),
                "duration_seconds": duration,
                "reference_text": item.get("reference_text"),
                "provider_voice_id": item.get("provider_voice_id"),
                "composition": item.get("composition"),
                "provider_model": provider_model,
            }
        written = []
        try:
            for emotion, (_, audio, _) in candidates.items():
                target = root() / evidence[emotion]["file"]
                temporary = target.with_suffix(target.suffix + ".tmp")
                temporary.write_bytes(audio)
                temporary.replace(target)
                written.append(target)
            previous_references = data.get("emotion_voice_references") or {}
            reference_texts = dict(data.get("emotion_voice_texts") or {}) if merge else {}
            reference_texts.update(generated.get("reference_texts") or {})
            data.update({
                "emotion_speakers": speakers,
                "emotion_voice_source": source_name,
                "emotion_voice_texts": reference_texts,
                "emotion_voice_model": provider_model,
                "emotion_voice_provider_model": provider_model,
                "emotion_voice_base_sha256": original_sample_hash,
                "emotion_voice_references": evidence,
            })
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(data))
            temporary.replace(manifest_path)
        except Exception:
            for path in written:
                path.unlink(missing_ok=True)
            raise
        tts_emotion.register_reviewed_variants(data["spk_id"], speakers, source_name)
        retained_files = {item.get("file") for item in evidence.values() if isinstance(item, dict)}
        for old in previous_references.values():
            name = old.get("file") if isinstance(old, dict) else None
            old_path = root() / name if isinstance(name, str) else None
            if old_path is not None and old_path.parent == root() and name not in retained_files:
                old_path.unlink(missing_ok=True)
        return {"status": "ready" if allowed <= set(speakers) else "partial",
                "model": provider_model, "emotions": public}


@router.delete("/internal/voices/{voice_id}/emotions")
async def delete_voice_emotions(voice_id: str, authorization: str = Header("")):
    authorize(authorization)
    from . import app as gateway
    async with gateway._lease:
        idle()
        manifest_path = asset_path(voice_id, "voice", ".json")
        if not manifest_path.is_file():
            raise HTTPException(404, "voice not found")
        data = json.loads(manifest_path.read_text())
        for item in (data.get("emotion_voice_references") or {}).values():
            name = item.get("file") if isinstance(item, dict) else None
            path = root() / name if isinstance(name, str) else None
            if path is not None and path.parent == root():
                path.unlink(missing_ok=True)
        for key in tuple(data):
            if key == "emotion_speakers" or key.startswith("emotion_voice_"):
                data.pop(key, None)
        manifest_path.write_text(json.dumps(data))
        tts_emotion.register_variants(data.get("spk_id") or "", {})
        return {"status": "deleted"}


@router.delete("/internal/voices/{voice_id}/emotions/{emotion}")
async def delete_voice_emotion(voice_id: str, emotion: str,
                               authorization: str = Header("")):
    """Delete one generated reference; synthesis falls back to the base voice."""
    authorize(authorization)
    if emotion not in {"happy", "sad", "angry", "surprise"}:
        raise HTTPException(404, "emotion voice not found")
    from . import app as gateway
    async with gateway._lease:
        idle()
        manifest_path = asset_path(voice_id, "voice", ".json")
        if not manifest_path.is_file():
            raise HTTPException(404, "voice not found")
        data = json.loads(manifest_path.read_text())
        references = data.get("emotion_voice_references") or {}
        speakers = data.get("emotion_speakers") or {}
        item = references.pop(emotion, None)
        speaker = speakers.pop(emotion, None)
        if item is None and speaker is None:
            raise HTTPException(404, "emotion voice not found")
        name = item.get("file") if isinstance(item, dict) else None
        path = root() / name if isinstance(name, str) else None
        if path is not None and path.parent == root():
            path.unlink(missing_ok=True)
        if references:
            data["emotion_voice_references"] = references
            data["emotion_speakers"] = speakers
        else:
            for key in tuple(data):
                if key == "emotion_speakers" or key.startswith("emotion_voice_"):
                    data.pop(key, None)
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(data))
        temporary.replace(manifest_path)
        # Missing variants deliberately resolve to the original/base speaker.
        tts_emotion.register_reviewed_variants(
            data.get("spk_id") or "", speakers,
            data.get("emotion_voice_source") or tts_emotion.EMOTION_VOICE_SOURCE,
        )
        return {"status": "deleted", "emotion": emotion,
                "fallback": "base", "remaining": sorted(references)}


@router.post("/internal/speech")
async def synthesize_speech(payload: dict, authorization: str = Header("")):
    """Render arbitrary text with the built-in voice of one language.

    Unlike the voice audition this takes neither the session lease nor a
    preempting synthesis: the console uses it to speak a typed message while a
    conversation is running, and preempting there would cut off the sentence
    the host is saying. The voice is the language's built-in speaker, i.e. the
    caller's side of the conversation, never the host's cloned voice.
    """
    authorize(authorization)
    text = payload.get("text", "")
    if not isinstance(text, str) or set(payload) - {"text", "lang"}:
        raise HTTPException(400, "invalid speech request")
    text = text.strip()
    if not text or len(text) > MAX_SPEECH_CHARS:
        raise HTTPException(400, f"text must be 1 to {MAX_SPEECH_CHARS} characters")
    from . import app as gateway
    import httpx
    from .platform_info import validate_language
    language = validate_language(payload.get("lang") or "zh")
    tts = gateway.existing._tts_for(language)
    if tts is None:
        raise HTTPException(503, "speech synthesis unavailable")
    speaker = hindi_speaker() if language == "hi" else chinese_speaker()
    try:
        chunks = [chunk async for chunk in tts.synth(text, preempt=False, spk_id=speaker)]
    except httpx.HTTPStatusError as exc:
        raise gateway.existing._tts_http_error(exc) from exc
    pcm = b"".join(chunks)
    if not pcm:
        raise HTTPException(502, "synthesis produced no audio")
    rate = int(getattr(tts, "sample_rate", gateway.existing.CONFIG.models.tts_sample_rate))
    return Response(gateway.existing._pcm16_wav(pcm, rate), media_type="audio/wav")


def hindi_speaker() -> str:
    """Speaker id of the deployed Hindi TTS backend.

    The built-in Hindi voice belongs to whichever backend the deployment runs:
    Chatterbox (HI_TTS_SPK_ID, the GPU2 profile) or the earlier Kokoro service.
    Hard-coding one of them made every Hindi synthesis 404 on the other.
    """
    return os.getenv("HI_TTS_SPK_ID", "spk_hindi_video_783e").strip() or "spk_hindi_video_783e"


def chinese_speaker() -> str:
    """Speaker id of the deployed Chinese TTS backend."""
    return os.getenv("TTS_SPK_ID", "demo_spk").strip() or "demo_spk"


def registered_speaker(spk_id):
    if spk_id in {chinese_speaker(), "hf_alpha", hindi_speaker()}:
        return True
    if not isinstance(spk_id, str) or not re.fullmatch(r"[A-Za-z0-9_]{1,100}", spk_id):
        return False
    return any(json.loads(path.read_text()).get("spk_id") == spk_id for path in root().glob("voice_*.json"))


def builtin_voice_refs() -> list[tuple[str, str, str]]:
    """``lang:speaker:reference.wav`` entries for the backends' own voices.

    The TTS server registers its built-in voices itself (`TTS_SPK_ID`,
    `VOXCPM_REF_TEXT`), so the engine has no asset copy and cannot clone them.
    Without the reference the built-in voice would be the only one without
    per-emotion speakers: a Hindi host that has no cloned voice would keep its
    first delivery until the backend's cache went cold on its own.
    """
    raw = (os.environ.get("DH_BUILTIN_VOICE_REFS") or "").strip()
    entries: list[tuple[str, str, str]] = []
    for item in raw.split(","):
        parts = item.strip().split(":", 2)
        if len(parts) == 3 and all(part.strip() for part in parts):
            entries.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
    return entries


async def reconcile_voice_backends() -> dict:
    """Re-register cloned voices when the TTS backend mode changed.

    A voice is cloned once, when the operator uploads it, and the clone records
    whether the backend also got the reference transcript. VoxCPM2 only treats a
    leading ``(style description)`` as control while the speaker's prompt cache
    is reference-only (engine/tts_emotion.py), so flipping ``DH_TTS_EMOTION``
    would otherwise leave every existing host on the old mode forever. This
    re-clones what no longer matches and backfills the per-emotion speakers;
    each manifest keeps its transcript and notes which mode the backend got.
    """
    from . import app as gateway
    from .platform_info import validate_language

    summary = {"checked": 0, "updated": 0, "skipped": 0}
    components = getattr(gateway.existing, "COMPONENTS", None)
    if components is None:
        return summary
    for path in sorted(root().glob("voice_*.json")):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        voice_id = data.get("voice_id")
        lang = data.get("lang") or "zh"
        if not isinstance(voice_id, str):
            continue
        try:
            validate_language(lang)
        except HTTPException:
            summary["skipped"] += 1
            continue
        tts = gateway.existing._tts_for(lang)
        if tts is None or not hasattr(tts, "clone"):
            summary["skipped"] += 1
            continue
        want = "reference" if tts_emotion.reference_only(tts) else "continuation"
        need_variants = tts_emotion.needs_emotion_speakers(tts)
        sample = asset_path(voice_id, "voice", ".wav")
        up_to_date = data.get("backend_mode") == want
        if tts_emotion.enabled() and tts_emotion._state(tts).is_voxcpm():
            mapping, rejected = validated_mapping(
                data, sample, root(),
            )
            tts_emotion.register_reviewed_variants(
                data.get("spk_id") or "", mapping,
                data.get("emotion_voice_source") or "",
            )
            for emotion, reason in rejected.items():
                log.warning(
                    "voice %s emotion %s rejected (%s); falling back to base speaker",
                    voice_id, emotion, reason,
                )
        if up_to_date and (not need_variants or data.get("emotion_speakers")):
            continue
        text = (data.get("prompt_text") or "").strip()
        if want == "continuation" and not text:
            # Nothing to continue from; the backend would clone it back the
            # same way it already is.
            data["backend_mode"] = want
            path.write_text(json.dumps(data))
            continue
        if not sample.is_file():
            summary["skipped"] += 1
            log.warning("voice %s has no reference wav; leaving it as it is", voice_id)
            continue
        summary["checked"] += 1
        raw = sample.read_bytes()
        if up_to_date:
            spk_id = data.get("spk_id")
        else:
            try:
                voice = await tts.clone(
                    raw,
                    filename="prompt.wav",
                    prompt_text="" if want == "reference" else text,
                    name=voice_id,
                )
            except Exception as exc:  # noqa: BLE001
                log.warning("voice %s re-registration failed: %s", voice_id, exc)
                summary["skipped"] += 1
                continue
            spk_id = voice.get("id") or voice.get("spk_id")
        if not isinstance(spk_id, str) or not spk_id:
            summary["skipped"] += 1
            continue
        variants = (
            await ensure_emotion_speakers(tts, spk_id, raw, voice_id)
            if need_variants else {}
        )
        previous = data.get("spk_id")
        data.update({"spk_id": spk_id, "backend_mode": want})
        if variants:
            data["emotion_speakers"] = variants
        elif previous != spk_id:
            for key in tuple(data):
                if key == "emotion_speakers" or key.startswith("emotion_voice_"):
                    data.pop(key, None)
        path.write_text(json.dumps(data))
        summary["updated"] += 1
        log.info(
            "voice %s -> %s (%s, was %s)%s",
            voice_id, want, spk_id, previous,
            "" if not variants else " +%d emotion speakers" % len(variants),
        )
    for lang, spk_id, path in builtin_voice_refs():
        tts = gateway.existing._tts_for(lang)
        if tts is None:
            continue
        state = tts_emotion._state(tts)
        omni_reference = tts_emotion.reference_only(tts) and state.independent_fragments()
        if omni_reference:
            if not state.has_transcript(spk_id):
                continue
        elif not tts_emotion.needs_emotion_speakers(tts) or tts_emotion.variants_for(spk_id):
            continue
        reference = Path(path)
        if not reference.is_file():
            log.warning("built-in voice %s: no reference at %s", spk_id, path)
            continue
        try:
            if omni_reference:
                # The facade may have registered the built-in with a transcript.
                # The facade ignores requested ids, so persist one reference-only
                # alias for the built-in; no per-emotion voices are needed.
                from .check_voice_ref import duration_sec, MAX_REFERENCE_SEC
                if duration_sec(reference) > MAX_REFERENCE_SEC:
                    raise ValueError("built-in voice reference exceeds four seconds")
                raw = reference.read_bytes()
                fingerprint = hashlib.sha256(raw).hexdigest()
                manifest = root() / f"builtin_reference_{lang}_{spk_id}.json"
                try:
                    saved = json.loads(manifest.read_text())
                except (OSError, ValueError):
                    saved = {}
                target = saved.get("spk_id")
                if (saved.get("reference_sha256") == fingerprint
                        and isinstance(target, str) and not state.has_transcript(target)):
                    state.reference_speakers[spk_id] = target
                    continue
                voice = await tts.clone(raw, filename="prompt.wav", prompt_text="", name=spk_id)
                target = voice.get("id") or voice.get("spk_id")
                if not isinstance(target, str) or not target:
                    raise ValueError("backend returned no built-in reference speaker")
                state.transcript[target] = False
                state.reference_speakers[spk_id] = target
                root().mkdir(parents=True, exist_ok=True)
                manifest.write_text(json.dumps({"base_spk_id": spk_id, "spk_id": target,
                                                "reference_sha256": fingerprint}))
                summary["updated"] += 1
                log.info("built-in voice %s switched to reference-only", spk_id)
                continue
            variants = await ensure_emotion_speakers(
                tts, spk_id, reference.read_bytes(), spk_id
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("built-in voice %s registration failed: %s", spk_id, exc)
            continue
        if variants:
            summary["updated"] += 1
            log.info("built-in voice %s +%d emotion speakers", spk_id, len(variants))
    if summary["updated"] or summary["skipped"]:
        log.info("voice backend reconcile: %s", summary)
    return summary


async def apply_image(image_id):
    from . import app as gateway
    path = gateway.POSTER if image_id == "img_native_default" else asset_path(image_id, "img", ".png")
    if not path.is_file():
        raise HTTPException(404, "image not found")
    if gateway.existing.COMPONENTS.avatar is not None:
        with path.open("rb") as source:
            await gateway.existing.upload_avatar_image(UploadFile(file=source, filename=path.name))
    return path


async def wait_image_ready(components, notify, *, timeout=None):
    """Wait for real warm video, which is emitted after native-shot warmup."""
    live = getattr(components, "avatar_live", None)
    if (live is not None and live._closed
            and getattr(components, "avatar", None) is not None):
        # Scene ownership closes rebased runs on disconnect. Preparation now
        # precedes Session._live_avatar(), which used to replace this owner.
        from server.avatar import make_parked_avatar
        live = make_parked_avatar(
            components.avatar,
            sr=int(getattr(getattr(components, "tts", None), "sample_rate", live.sr)),
            fps=20, lease=getattr(components, "liveact_lease", live.lease),
        )
        components.avatar_live = live
        base = getattr(components, "base", None)
        if base is not None:
            base.avatar_live = live
    if live is None:
        return
    timeout = float(os.getenv("DH_AVATAR_READY_TIMEOUT_SECONDS", "150")) if timeout is None else timeout
    async def wait():
        await live.ensure_started()
        if not live.alive or live._closed:
            raise RuntimeError("avatar run failed during preparation")
        if live._mark_warm_if_ready():
            return
        await notify({"type": "avatar_status", "state": "warming",
                      "run_id": live.run_id, "video_sec": live.video_frames / live.fps})
        while not live._mark_warm_if_ready():
            if not live.alive or live._closed:
                raise RuntimeError("avatar run failed during preparation")
            await asyncio.sleep(.1)
    try:
        await asyncio.wait_for(wait(), timeout)
    except (asyncio.TimeoutError, RuntimeError):
        async with live._lock:
            await live.finish(force_cancel=True)
        raise


def resolve_voice(voice_id, language="zh"):
    if voice_id in {"voice_native_default", "voice_native_hi"}:
        if voice_id == "voice_native_hi" and language != "hi":
            raise HTTPException(400, "voice language does not match session")
        return hindi_speaker() if language == "hi" else chinese_speaker()
    path = asset_path(voice_id, "voice", ".json")
    if not path.is_file():
        raise HTTPException(404, "voice not found")
    data = json.loads(path.read_text())
    if data.get("lang", "zh") != language:
        raise HTTPException(400, "voice language does not match session")
    return data["spk_id"]


def voice_language(voice_id):
    """Language of a voice asset.

    A cloned voice has to be auditioned on the TTS backend that cloned it — the
    speaker id only exists there — so the language cannot be guessed from the
    id: it is stored with the asset.
    """
    if voice_id == "voice_native_hi":
        return "hi"
    path = asset_path(voice_id, "voice", ".json")
    if path.is_file():
        return json.loads(path.read_text()).get("lang") or "zh"
    return "zh"


async def clone_voice(raw, voice_id, name, prompt_text, lang="zh", duration=None):
    from . import app as gateway
    import httpx
    from .platform_info import validate_language
    # Cloning into the fallback backend would store a speaker id the host's own
    # language can never use, so an unconfigured language is refused up front.
    validate_language(lang)
    components = gateway.existing.COMPONENTS
    tts = gateway.existing._tts_for(lang)
    if components is None or tts is None or not hasattr(tts, "clone"):
        raise HTTPException(503, "voice cloning unavailable")
    # The console already normalizes the selected 5–30 second region to mono
    # 16 kHz PCM16. Keep the complete reference: `_prepare_prompt` was designed
    # for the old four-second path and crops the material users selected.
    if duration is None:
        prepared = await asyncio.to_thread(gateway.existing._prepare_prompt, raw)
        if prepared is None:
            raise HTTPException(400, "expected clear speech")
        audio, speech_sec = prepared
    else:
        audio, speech_sec = raw, float(duration)
        if not 5.0 <= speech_sec <= 30.0:
            raise HTTPException(400, "expected 5 to 30 seconds of speech")
    text = prompt_text.strip()
    # Chatterbox (Hindi) conditions on the reference audio alone; CosyVoice needs
    # the transcript, which ASR recovers when the operator did not type it.
    if not text and gateway.existing._models_for(lang).tts_impl != "chatterbox":
        text = await asyncio.to_thread(gateway.existing._transcribe_prompt, audio)
        if not text:
            raise HTTPException(400, "reference transcript required")
    # VoxCPM2 reads a style description in parentheses as a control instruction
    # only while the speaker's prompt cache is reference-only: with a
    # continuation transcript registered the backend speaks the description out
    # loud instead (engine/tts_emotion.py). The transcript still goes into the
    # manifest; it just stops being handed to the backend.
    reference_only = tts_emotion.reference_only(tts)
    backend_text = "" if reference_only else text
    try:
        voice = await tts.clone(audio, filename="prompt.wav", prompt_text=backend_text, name=name, spk_id="spk_platform_" + hashlib.sha256(voice_id.encode()).hexdigest()[:40])
    except httpx.HTTPStatusError as exc:
        raise gateway.existing._tts_http_error(exc) from exc
    try:
        variants = await ensure_emotion_speakers(tts, voice.get("id") or "", audio, name)
    except Exception as exc:  # noqa: BLE001 - the voice itself is already cloned
        log.warning("emotion speakers for %s failed: %s", voice_id, exc)
        variants = {}
    return {
        **voice,
        "prompt_text": text,
        "speech_sec": speech_sec,
        "backend_mode": "reference" if reference_only else "continuation",
        "emotion_speakers": variants,
    }


async def ensure_emotion_speakers(tts, base_spk, raw, name="") -> dict:
    """Register one reference-only speaker per emotion for a cloned voice.

    The TTS backend keys its sticky continuation cache by speaker. With a single
    speaker every reply continues the previous reply's delivery — a sad reply
    two seconds after a happy one came back flat on gpu1 — and a style
    description cannot be re-applied on top of that cache without being spoken
    out loud. One speaker per emotion gives each emotion a cold cache of its
    own, so it can carry its own description, while sentences *inside* a reply
    still share one cache and stay in one voice.
    """
    if not isinstance(base_spk, str) or not base_spk or not raw:
        return {}
    if not tts_emotion.needs_emotion_speakers(tts):
        return {}
    # Keep a partial result and finish what is missing: one failed clone must
    # not leave the voice with five emotions forever.
    mapping: dict[str, str] = dict(tts_emotion.variants_for(base_spk))
    if set(mapping) == set(tts_emotion.STYLE_EMOTIONS):
        return mapping
    for emotion in tts_emotion.STYLE_EMOTIONS:
        if emotion in mapping:
            continue
        try:
            voice = await tts.clone(
                raw, filename="prompt.wav", prompt_text="",
                name=(name or base_spk) + "/" + emotion,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("emotion speaker %s/%s failed: %s", base_spk, emotion, exc)
            continue
        spk_id = voice.get("id") or voice.get("spk_id")
        if isinstance(spk_id, str) and spk_id:
            mapping[emotion] = spk_id
    if mapping:
        tts_emotion.register_variants(base_spk, mapping)
    return mapping
