"""VoxCPM2 synthesis safety and compatibility hooks.

The session already decides one emotion per reply (``[emo=happy act=smile]``
from the LLM, see ``server/llm/control.py``) and hands it to the TTS client as
``emotion=``/``instruct=``. CosyVoice and Chatterbox consume those fields; the
deployed VoxCPM2 server accepts them and ignores them, so every reply comes out
in the same neutral reading — the "robot" delivery.

The gateway intentionally does not translate reply emotion or delivery tags
into parenthesized descriptions in the text. Measurements showed that those
descriptions can change the cloned timbre enough for consecutive fragments to
sound like different speakers. VoxCPM therefore always receives the original
reply text and the selected base speaker. The empty/runaway synthesis guard,
registry probing, leading-noise trimming and compatibility hooks remain here.
"""
from __future__ import annotations

import inspect
import logging
import math
import os
import re
import time
from contextlib import aclosing
from contextvars import ContextVar
from functools import wraps

from .tts_audio import has_pcm_signal, trim_leading
from .tts_failure import SynthesisFailure

log = logging.getLogger("engine.tts_emotion")

# Short, stable descriptors: the same emotion must always produce the same
# words, otherwise consecutive replies drift. They deliberately describe
# delivery, not content.
# Chosen by measurement, not by taste: 60 fragments on the deployed voice
# showed which wordings the backend honours *and* which ones make it answer with
# empty or 3-4x too long audio (the old gentle wording did that in 2 of 3
# samples; "语气温柔，语速平稳自然" in 2 of 3). Longer, more theatrical
# descriptions measured no stronger and were less stable.
STYLE_ZH = {
    "happy": "非常开心，像在分享好消息，尾音上扬",
    "excited": "语气兴奋，语速稍快，不喊",
    "gentle": "轻声细语，语气柔和",
    "sad": "声音低沉，语速很慢，像在忍着难过",
    "angry": "语气克制地生气，不喊",
    "surprise": "语气透着一点惊讶",
}

# Devanagari, not English, for Hindi: measured on the deployed voice, an
# English description in front of Hindi text is read out loud (5.33s for a
# 1.48s sentence) while the Devanagari one is consumed as control (1.40s).
#
# The wordings are the ones that survived the same stability test as the Chinese
# set (a real Hindi reply sentence, four samples each, 7 s apart). Hindi is much
# less tolerant than Chinese here — happy/sad/excited/angry needed a different
# phrasing, and no surprise wording stayed stable (six tried: the model fell
# into a loop and answered a 3 s sentence with 6-13 s of repeating speech,
# which Whisper transcribed as "This is the day of the day..."). Surprise
# therefore stays un-styled: a plain sentence is better than a loop.
STYLE_HI = {
    "happy": "खुशी के साथ बोलती हुई",
    "excited": "उत्साह से",
    "gentle": "नरम स्वर में",
    "sad": "दुखी आवाज़ में",
    "angry": "नाराज़गी से",
}

# The emotions the backend can be steered to. One reference-only speaker per
# emotion is registered per voice (see `register_variants`): the server keys its
# sticky continuation cache by speaker, so a different emotion starts from a
# cold cache and can carry its own style description even when the previous
# reply was a second earlier.
STYLE_EMOTIONS = tuple(sorted(set(STYLE_ZH) | set(STYLE_HI)))

# Only these reviewed, pre-generated base voices may change the speaker used by
# VoxCPM. No entry causes a text instruction to be added. Mild neighbouring
# emotions deliberately share a conservative voice until they have their own
# reviewed reference.
EMOTION_VOICE_ALIASES = {
    "excited": "happy",
    "gentle": "calm",
}
EMOTION_VOICE_SOURCE = "Fun-CosyVoice3-0.5B"
EMOTION_VOICE_SOURCES = frozenset({
    EMOTION_VOICE_SOURCE, "MiniMax speech-2.8-hd", "MiniMax speech-2.8-hd + original", "User uploaded emotion reference",
})


def _reviewed_source(source: str) -> bool:
    return source in EMOTION_VOICE_SOURCES or (
        isinstance(source, str) and source.startswith("MiniMax speech-")
        and source.endswith(" + original")
    )

# The upstream example writes the description in the same language as the line
# ("(slightly faster, cheerful tone)This is a cloned voice…"), and the
# measurements agree that matching the text wins: on the Hindi voice the
# Devanagari wordings were stable 5 of 6, the English ones 1 of 5 and the
# Chinese ones 0 of 4; on the Chinese voice the English wording was read out
# loud (2.07 s -> 4.85 s for the same sentence). Kept as an A/B switch because
# the operator asked to compare them by ear.
STYLE_EN = {
    "happy": "speaking happily",
    "excited": "speaking excitedly",
    "gentle": "speaking gently",
    "sad": "speaking slowly and sadly",
    "angry": "speaking firmly and seriously",
    "surprise": "speaking with light surprise",
}

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_installed = False
_direct_speech: ContextVar[bool] = ContextVar("dh_direct_speech", default=False)
# Auxiliary listener sounds use the base voice without changing reply pins.
_listener_speech: ContextVar[bool] = ContextVar("dh_listener_speech", default=False)
# A validated segment cue, scoped to one synthesis task rather than a client.
delivery_style: ContextVar[str | None] = ContextVar("dh_delivery_style", default=None)
# base speaker -> {emotion: reference-only speaker}, filled by the asset store.
_variants: dict[str, dict[str, str]] = {}


def register_variants(base: str, mapping: dict[str, str]) -> None:
    """Remember the per-emotion speakers cloned for a voice."""
    if not base:
        return
    if not mapping:
        _variants.pop(base, None)
        return
    _variants[base] = dict(mapping)
    log.info("emotion speakers for %s: %s", base, ",".join(sorted(mapping)))


def variants_for(base: str) -> dict[str, str]:
    return _variants.get(base, {})


def register_reviewed_variants(base: str, mapping: dict[str, str], source: str) -> bool:
    """Load only offline-generated references, never legacy duplicate clones."""
    if not _reviewed_source(source) or not isinstance(mapping, dict):
        register_variants(base, {})
        return False
    clean = {emotion: speaker for emotion, speaker in mapping.items()
             if emotion in STYLE_EMOTIONS and isinstance(speaker, str) and speaker}
    if not clean:
        register_variants(base, {})
        return False
    register_variants(base, clean)
    return True


def _direct_reply(method):
    """A direct greeting is a new reply even though it preempts synthesis."""
    @wraps(method)
    async def wrapped(*args, **kwargs):
        token = _direct_speech.set(True)
        try:
            return await method(*args, **kwargs)
        finally:
            _direct_speech.reset(token)
    return wrapped


def direct_text(state: "_State", text: str, spk: str) -> str:
    """Return direct speech unchanged; VoxCPM text must not carry style cues."""
    return text


def _env_flag(name: str, default: str) -> bool:
    return (os.environ.get(name, default) or default).strip().lower() not in {
        "0", "false", "no", "off", "",
    }


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return default


def enabled() -> bool:
    return _env_flag("DH_TTS_EMOTION", "1")


def guard_enabled() -> bool:
    """Keep the badcase guard even when the emotion anchor is switched off.

    The backend answers with empty audio, or with several times the audio a
    sentence can hold, often enough to matter: 60 measured fragments included
    five (an empty body, and 4-21 s for an 11-character sentence).
    ``retry_badcase`` is off in the deployed server, so the engine is the only
    place that can notice.
    """
    return _env_flag("DH_TTS_GUARD", "1")


def empty_retries() -> int:
    return max(0, int(_env_float("DH_TTS_EMOTION_EMPTY_RETRIES", 1)))


def max_seconds(text: str) -> float:
    """Upper bound on how long one fragment's audio may run before we cut it."""
    # Set from 235 production fragments: p50 0.164, p90 0.239, p95 0.308
    # seconds per character, and the failures stood at 0.62 / 0.85 / 1.44.
    # 0.40 s/char plus a 1.5 s floor cuts exactly those four (1.7%) and leaves
    # every real fragment alone, including the long slow ones (10.67 s for 40
    # characters = 0.27 s/char).
    floor = max(0.0, _env_float("DH_TTS_EMOTION_MAX_SEC_FLOOR", 1.5))
    per_char = max(0.0, _env_float("DH_TTS_EMOTION_MAX_SEC_PER_CHAR", 0.40))
    return floor + per_char * len(text or "")


def hot_sec() -> float:
    """How long after a synthesis the server's sticky cache is still hot.

    The server's own window is ``VOXCPM_STICKY_SEC`` (6 s in the deployment);
    we stay slightly conservative and treat the cache as hot for a little
    longer, so a prefix is never sent on top of a merged prompt. The cost of
    the margin is that a reply starting inside it keeps its predecessor's
    delivery instead of restyling: in a real turn the user speaks for seconds
    between replies, so the cache is normally cold again by then.
    """
    return max(0.0, _env_float("DH_TTS_EMOTION_HOT_SEC", 7.0))


def _lang_of(text: str) -> str:
    return "hi" if _DEVANAGARI.search(text or "") else "zh"


def style_lang() -> str:
    """Which language the descriptions are written in.

    ``native`` (default) follows the line's own script — the measured winner.
    ``en`` switches every language to the upstream example's wording, for an
    operator A/B.
    """
    return (os.environ.get("DH_TTS_EMOTION_STYLE_LANG") or "native").strip().lower()


_HI_TAG_FIRST = (
    ("सबसे पहले उपयोगकर्ता से बात लिखो। कंट्रोल टैग से शुरू मत करो, वरना पहली आवाज़ देर से निकलेगी।\n", ""),
    ("बोला गया वाक्य खत्म होने के बाद अगली पंक्ति में सख़्ती से एक कंट्रोल टैग हो: [emo=EMOTION act=ACTION]",
     "पहली पंक्ति में सख़्ती से एक कंट्रोल टैग हो: [emo=EMOTION act=ACTION]"),
)


def hindi_tag_first() -> bool:
    """Ask the Hindi LLM for the control tag *before* the line, like Chinese.

    The Hindi rules deliberately put the tag after the first sentence so the
    first audio comes sooner. The session synthesizes that first sentence
    speculatively, before a late tag can be read, so it always went out with the
    default `calm`: measured on gpu1, five Hindi turns in a row logged
    `ctrl emo=calm` first and every reply kept the plain voice, while the same
    engine reached the Chinese anchors. Tag first costs a few tokens of
    first-audio latency and is what the Chinese profile already does.
    """
    return _env_flag("DH_TTS_EMOTION_HI_TAG_FIRST", "1")


def apply_hindi_tag_first() -> bool:
    """Rewrite the pinned Hindi control rules; False when upstream moved on."""
    if not enabled() or not hindi_tag_first():
        return False
    from server import config as roadmap_config

    rules = getattr(roadmap_config, "_RULES", None)
    original = (rules or {}).get("hi")
    if not isinstance(original, str):
        return False
    updated = original
    for old, new in _HI_TAG_FIRST:
        if old not in updated:
            log.info("hindi tag-first shim stood down (upstream text changed)")
            return False
        updated = updated.replace(old, new)
    rules["hi"] = updated
    log.info("hindi control tag asked for on the first line")
    return True


def reference_only(tts) -> bool:
    """True when this backend must be fed a voice *without* a transcript.

    VoxCPM2 only honours a style description while the speaker's prompt cache
    is reference-only; with a continuation transcript registered the backend
    reads the description out loud instead. CosyVoice and Chatterbox need the
    transcript, so only VoxCPM is asked to drop it.
    """
    if not enabled():
        return False
    state = getattr(tts, "_dh_emotion", None)
    if state is not None:
        return state.is_voxcpm()
    model = str(getattr(tts, "dh_model", "") or "").lower()
    if model.strip():
        return "voxcpm" in model
    base = str(getattr(tts, "base_url", "") or "").lower()
    return "voxcpm" in base or ":8105" in base


def needs_emotion_speakers(tts) -> bool:
    """References are generated offline; never clone the same raw audio here."""
    return False


def default_prefix(text: str) -> str:
    """Parenthesized VoxCPM text controls are intentionally disabled."""
    return ""


def natural_prefix(state: "_State", text: str) -> str:
    return ""


def style_prefix(emotion: str | None, text: str) -> str:
    """Parenthesized VoxCPM emotion controls are intentionally disabled."""
    return ""


class _State:
    """Per-client style bookkeeping."""

    def __init__(self, client) -> None:
        self.client = client
        self.last_synth: dict[str, float] = {}
        self.transcript: dict[str, bool] = {}
        self.reference_speakers: dict[str, str] = {}
        self.warned: set[str] = set()
        self.styled: set[str] = set()
        # voice speaker -> (emotion, speaker) of the delivery this reply is
        # already using, so its later sentences do not fall back to neutral.
        self.pinned: dict[str, tuple[str, str]] = {}
        # Last time we tried to read the backend's speaker list, so a failed
        # startup probe can be retried without one request per fragment.
        self.registry_at = 0.0

    def is_voxcpm(self) -> bool:
        # A known model name is authoritative; the port is only a fallback for
        # clients that have not probed yet.
        model = str(getattr(self.client, "dh_model", "") or "").strip().lower()
        if model:
            return "voxcpm" in model
        base = str(getattr(self.client, "base_url", "")).lower()
        return "voxcpm" in base or ":8105" in base

    def note_speakers(self, info: dict) -> None:
        for entry in (info or {}).get("speakers") or []:
            spk = entry.get("id") or entry.get("spk_id")
            if isinstance(spk, str) and spk:
                self.transcript[spk] = bool((entry.get("prompt_text") or "").strip())

    def has_transcript(self, spk: str) -> bool:
        """Unknown voices count as continuation voices: never prefix those."""
        target = self.reference_speakers.get(spk, spk) if self.independent_fragments() else spk
        return self.transcript.get(target, True)

    def cold(self, spk: str) -> bool:
        last = self.last_synth.get(spk)
        return last is None or (time.monotonic() - last) >= hot_sec()

    def independent_fragments(self) -> bool:
        """Only a positively identified Omni backend has no sticky prompt."""
        return getattr(self.client, "dh_tts_engine", "") == "vllm-omni"

    def target_spk(self, spk: str, emotion: str | None) -> str:
        """Select a reviewed emotional base voice without modifying the text."""
        base = self.reference_speakers.get(spk, spk) if self.independent_fragments() else spk
        if not enabled() or not self.is_voxcpm():
            return base
        emo = (emotion or "calm").strip().lower()
        emo = EMOTION_VOICE_ALIASES.get(emo, emo)
        if emo in {"", "calm", "neutral", "none"}:
            return base
        return _variants.get(spk, {}).get(emo) or _variants.get(base, {}).get(emo) or base

    def resolve(self, spk: str, emotion: str | None, *, start: bool) -> tuple[str, str]:
        """(emotion, speaker) for one synthesis of a reply.

        The session synthesizes a reply's first sentence speculatively — with
        the emotion of *that* speculative generation — and then synthesizes the
        remaining sentences with the reply's own tag. When the two disagree the
        later sentences dropped back to the neutral speaker: on gpu1 the answer
        to 「心情不大好」 opened with "(轻声细语，语气柔和)怎么啦…" and continued in the
        plain voice, which is what the operator heard as the second half losing
        its emotion. A sentence that does not start a synthesis (`preempt`) and
        carries no emotion of its own therefore keeps the reply's established
        delivery while the backend's continuation cache is still warm.
        """
        emo = (emotion or "").strip().lower()
        pin = self.pinned.get(spk)
        if not start and pin and emo in {"", "calm", "none", "neutral"} and not self.cold(pin[1]):
            emo = pin[0]
        return emo, self.target_spk(spk, emo)

    def would_style(self, spk: str, emotion: str | None, text: str, *, start: bool = False) -> bool:
        return False


def _state(client) -> _State:
    state = getattr(client, "_dh_emotion", None)
    if state is None:
        state = _State(client)
        client._dh_emotion = state
    return state


async def refresh_registry(client, state: "_State") -> None:
    """Read the backend's speaker list if the startup probe left it empty.

    ``has_transcript`` is deliberately conservative — an unknown speaker counts
    as one with a transcript, because a wrong guess would put a style
    description in front of a continuation prompt and have it read out loud.
    That safety net becomes a silent "emotion off for every voice" when the
    startup probe failed, so retry here (at most once a minute).
    """
    if state.transcript or not state.is_voxcpm():
        return
    now = time.monotonic()
    if now - state.registry_at < 60.0:
        return
    state.registry_at = now
    payload = await read_registry(client)
    if payload is not None:
        if payload.get("model"):
            client.dh_model = str(payload["model"])
        state.note_speakers(payload)
        log.info("tts voice registry refreshed: %d speakers", len(state.transcript))


async def read_registry(client) -> dict | None:
    """The backend's speaker list, from ``/speakers`` when it has one.

    ``/speakers`` is the surface both VoxCPM2 backends answer: the Python server
    (``scripts/voxcpm_server.py``) and the vLLM-Omni facade
    (``scripts/voxcpm_omni_proxy.py``) share one implementation. Only the Python
    server also repeats it inside ``/info``, so reading ``/info`` first would
    leave the registry empty on the facade — and ``has_transcript`` treats every
    unknown speaker as a continuation voice, which turns reply emotion off for
    the whole deployment instead of failing loudly. ``/info`` stays as the
    fallback for a backend that lists voices only there.
    """
    for path in ("/speakers", "/info"):
        try:
            response = await client.client.get(f"{client.base_url}{path}")
            if response.status_code != 200:
                continue
            payload = response.json()
        except Exception as exc:  # noqa: BLE001
            log.debug("tts %s read failed: %s", path, exc)
            continue
        if isinstance(payload, dict) and payload.get("speakers"):
            return payload
    return None


def decide(state: "_State", text: str, spk: str, emotion: str | None) -> str:
    """Return the original text without parenthesized delivery controls."""
    return text


def cache_suffix(state: "_State", spk: str, emotion: str | None, *, start: bool) -> str:
    """Cache-key suffix so a styled anchor never replays as a continuation.

    ``start`` has to match the flag ``synth`` will use for this request: the
    session passes the emotion explicitly on the speculative path (which is the
    one that does not set ``preempt``) and omits it for a reply's own sentence.
    Using one flag for both would key a fragment's audio differently from the
    delivery it was synthesized with.
    """
    _, target = state.resolve(spk, emotion, start=start)
    return f":plain:{target}"


def _bind(args, kwargs, sig):
    """Normalise a ``synth`` call into keyword form."""
    bound = sig.bind_partial(*args, **kwargs)
    bound.apply_defaults()
    call = bound.arguments
    call.pop("self", None)
    call.pop("cls", None)
    return call


def _client_signature(cls) -> inspect.Signature:
    """``synth``'s signature without the receiver.

    The caller reaches ``synth`` through a bound instance, so ``args`` never
    carries ``self``; binding against the raw signature would map the text onto
    ``self`` and re-calling by keyword would raise "multiple values for
    argument 'self'".
    """
    sig = inspect.signature(cls.synth)
    params = list(sig.parameters.values())
    if params and params[0].name in {"self", "cls"}:
        sig = sig.replace(parameters=params[1:])
    return sig


async def stream_guarded(make, *, rate: int, budget: float | None, retries: int, label: str,
                         reject_floor: bool = False):
    """Bound PCM before forwarding; retry only empty/unaccepted synthesis."""
    if rate <= 0 or (budget is not None and (not math.isfinite(budget) or budget < 0)):
        raise ValueError("invalid TTS rate or duration budget")
    limit = None if budget is None else int(math.floor(budget * rate + 1e-9)) * 2
    for attempt in range(retries + 1):
        produced = 0
        emitted = 0
        pending = bytearray()
        carry = b""
        accepted = not reject_floor
        async with aclosing(make()) as source:
            async for chunk in source:
                data = carry + chunk
                size = len(data) - len(data) % 2
                data, carry = data[:size], data[size:]
                if not data:
                    continue
                remaining = len(data) if limit is None else max(0, limit - produced)
                allowed = data[:remaining]
                overflow = len(data) > remaining
                produced += len(data)
                if not accepted:
                    pending.extend(allowed)
                    if has_pcm_signal(pending):
                        accepted = True
                        emitted += len(pending)
                        yield bytes(pending)
                        pending.clear()
                    elif overflow or produced / 2.0 / rate >= min(5., budget if budget is not None else 5.):
                        break  # Close this failed synthesis before retrying it.
                    else:
                        continue
                elif allowed:
                    emitted += len(allowed)
                    yield allowed
                if overflow:
                    log.warning("synthesis exceeded %.3fs for %r; partial PCM failed",
                                budget, label[:24])
                    raise SynthesisFailure("duration_exceeded", emitted_bytes=emitted,
                                           rate=rate, budget=budget)
            if carry:
                raise SynthesisFailure("invalid_pcm", emitted_bytes=emitted,
                                       rate=rate, budget=budget)
        if reject_floor and not accepted:
            from . import av_trace
            av_trace.event('tts_pcm_rejected', attempt=attempt + 1, bytes=produced)
            if attempt >= retries:
                raise SynthesisFailure("no_usable_pcm", emitted_bytes=0, rate=rate, budget=budget)
            log.warning('synthesis produced no usable PCM; retrying %r', label[:24])
            continue
        if produced:
            return
        if attempt >= retries:
            raise SynthesisFailure("empty_pcm", emitted_bytes=0, rate=rate, budget=budget)
        log.warning("empty synthesis for %r; retrying once", label[:24])


def install(enabled_override: bool | None = None) -> bool:
    """Patch the TTS client and the fragment-cache key. True when installed."""
    global _installed
    on = enabled() if enabled_override is None else bool(enabled_override)
    guard = guard_enabled()
    if not on and not guard:
        log.info("tts emotion off; the backend keeps ignoring emotion")
        return False
    if not on:
        log.info("tts emotion off; keeping the empty/runaway synthesis guard")
    from server.tts.cosyvoice_client import CosyVoiceClient
    from server.session import Session

    if _installed:
        return True
    _installed = True

    sig = _client_signature(CosyVoiceClient)
    original_synth = CosyVoiceClient.synth
    original_probe = CosyVoiceClient.probe
    original_clone = CosyVoiceClient.clone

    @wraps(original_probe)
    async def probe(self, *args, **kwargs):
        result = await original_probe(self, *args, **kwargs)
        state = _state(self)
        # The upstream probe logs the payload but keeps nothing; re-read it so
        # the registry of continuation voices (prompt_text) is known.
        try:
            info = await self.client.get(f"{self.base_url}/info")
            if info.status_code == 200:
                payload = info.json()
                self.dh_model = str(payload.get("model") or "")
                self.dh_tts_engine = str(payload.get("engine") or "")
        except Exception as exc:  # noqa: BLE001
            log.debug("voxcpm info re-read failed: %s", exc)
        payload = await read_registry(self)
        if payload is not None:
            state.note_speakers(payload)
        return result

    @wraps(original_clone)
    async def clone(self, *args, **kwargs):
        result = await original_clone(self, *args, **kwargs)
        try:
            _state(self).transcript[str(result.get("id"))] = bool(
                (result.get("prompt_text") or "").strip()
            )
        except Exception:  # noqa: BLE001
            pass
        return result

    @wraps(original_synth)
    async def synth(self, *args, **kwargs):
        state = _state(self)
        try:
            call = _bind(args, kwargs, sig)
        except TypeError:
            async for chunk in original_synth(self, *args, **kwargs):
                yield chunk
            return
        if _listener_speech.get():
            rate = int(getattr(self, "sample_rate", 24000) or 24000)
            trim_ms = _env_float("DH_TTS_TRIM_LEADING_MS", 0.0) if state.is_voxcpm() else 0.0
            async for chunk in trim_leading(original_synth(self, **call), rate=rate, max_ms=trim_ms):
                yield chunk
            return
        await refresh_registry(self, state)
        text = call.get("text") or ""
        from .tts_phrasing import synthesis_text
        spoken_text = synthesis_text(text)
        spk = call.get("spk_id") or getattr(self, "default_spk", "") or ""
        emotion = call.get("emotion")
        # `preempt` is how the session asks for a reply's own sentence; the
        # speculative generation that usually produces a reply's first sentence
        # does not set it.
        direct = _direct_speech.get()
        start = direct or not bool(call.get("preempt"))
        emo, target = state.resolve(spk, "calm" if direct else emotion, start=start)
        call["text"] = (direct_text(state, spoken_text, target) if direct
                        else decide(state, spoken_text, spk, emo))
        # The text stays unchanged. A reviewed emotion reference may select a
        # different base speaker for the whole reply.
        if target != spk:
            call["spk_id"] = target
        # Remember the delivery before the request goes out: over-marking only
        # costs a neutral sentence, under-marking would speak the description,
        # and the next sentence of this reply must keep the same speaker.
        state.last_synth[target] = time.monotonic()
        state.pinned[spk] = (emo, target)
        rate = int(getattr(self, "sample_rate", 24000) or 24000)
        budget = max_seconds(text) if guard_enabled() else None
        retries = empty_retries() if guard_enabled() else 0
        try:
            stream = stream_guarded(
                lambda: original_synth(self, **call),
                rate=rate, budget=budget, retries=retries, label=text,
                reject_floor=guard_enabled() and state.is_voxcpm(),
            )
            trim_ms = _env_float("DH_TTS_TRIM_LEADING_MS", 0.0) if start and state.is_voxcpm() else 0.0
            async for chunk in trim_leading(stream, rate=rate, max_ms=trim_ms):
                yield chunk
        finally:
            state.last_synth[target] = time.monotonic()

    original_style_emo = Session._style_emo

    @wraps(original_style_emo)
    def _style_emo(self, emo=None):
        key = original_style_emo(self, emo)
        tts = getattr(self.comps, "tts", None)
        state = getattr(tts, "_dh_emotion", None)
        if state is None:
            return key
        spk = getattr(self, "spk_id", "") or ""
        which = emo or getattr(self, "_tts_emo", "calm")
        # A styled anchor and a continuation of it are different audio for the
        # same text; caching them under one key would replay a neutral first
        # fragment for an emotional reply. The session only passes the emotion
        # on the speculative path, which is the one `synth` treats as a start.
        return key + cache_suffix(state, spk, which, start=emo is not None)

    CosyVoiceClient.probe = probe
    CosyVoiceClient.clone = clone
    CosyVoiceClient.synth = synth
    Session._style_emo = _style_emo
    Session._run_avatar_test = _direct_reply(Session._run_avatar_test)
    log.info(
        "VoxCPM parenthesized emotion controls disabled; synthesis guard=%s",
        guard,
    )
    return True
