"""Keep Chinese VoxCPM first fragments at natural punctuation boundaries.

Speculative and committed synthesis share Session._zh_tts_first_cut. Length
cuts on that path can split a word ("差|不多") into independent Omni requests.
Leading blank lines must not hide subsequent punctuation either.
"""
from __future__ import annotations

from functools import wraps
from contextvars import ContextVar
from dataclasses import dataclass, field
import logging
import re
import unicodedata

from server import session as upstream
from .tts_failure import SynthesisFailure

log = logging.getLogger(__name__)


@dataclass
class TurnText:
    text: str = ""
    done: bool = False
    failures: list[dict] = field(default_factory=list)
    owner: object = None
    blocked_replays: dict[str, int] = field(default_factory=dict)

    def status(self) -> str:
        if any(row["pcm_emitted"] for row in self.failures):
            return "partial_failure"
        return "failed_before_audio" if self.failures else "ok"


_turn: ContextVar[TurnText | None] = ContextVar("dh_tts_turn_text", default=None)


def single_character(text: str) -> str | None:
    core = "".join(c for c in upstream.strip_control(text or "")
                   if not c.isspace() and not unicodedata.category(c).startswith("P"))
    return core if len(core) == 1 and "\u4e00" <= core <= "\u9fff" else None


def synthesis_text(text: str) -> str:
    """Strip punctuation only after the entire one-character turn has ended."""
    state = _turn.get()
    if (state is not None and state.done
            and upstream.strip_control(text).strip() == upstream.strip_control(state.text).strip()):
        return single_character(state.text) or text
    return text


def merge_short_parts(parts):
    """A delivery cue boundary must not recreate a one-character TTS request."""
    merged = []
    for text, cue in parts:
        if merged and single_character(merged[-1][0]):
            previous, first_cue = merged.pop()
            merged.append((previous + text, first_cue))
        else:
            merged.append((text, cue))
    return merged


def _sentence_match(pattern, text, pos=0, endpos=None):
    stop = len(text) if endpos is None else endpos
    for match in pattern.finditer(text, pos, stop):
        if single_character(text[:match.end()]):
            continue
        return match
    return None


class _SentenceEnd:
    """Scope the upstream producer's later-sentence cuts to its reply task."""
    def __init__(self, pattern):
        self.pattern = pattern

    def search(self, text, pos=0, endpos=None):
        if _turn.get() is not None:
            return _sentence_match(self.pattern, text, pos, endpos)
        return self.pattern.search(text, pos, len(text) if endpos is None else endpos)

    def __getattr__(self, name):
        return getattr(self.pattern, name)


def _applies(session):
    return (session.lang == "zh"
            and getattr(getattr(session.cfg, "models", None), "tts_impl", "") == "voxcpm")


async def first_cut(session, buf: str, cache: dict[str, float]) -> int:
    spoken = buf.lstrip()
    if not spoken:
        return 0
    leading = len(buf) - len(spoken)
    pattern = upstream._SENT_END
    if isinstance(pattern, _SentenceEnd):
        pattern = pattern.pattern
    hard = _sentence_match(pattern, spoken)
    if hard:
        return leading + hard.end()
    # Do not let a comma after a withheld single-character sentence bypass
    # that hold. The real next sentence or stream completion flushes it.
    if pattern.search(spoken):
        return 0
    from .tts_delivery import _plan
    if _plan.get() is not None:
        # Omni has no acoustic continuation between requests. Delivery plans
        # use whole sentences, including the speculative first fragment.
        return 0
    for boundary in re.finditer(r"[，,]", spoken):
        core = upstream.strip_control(spoken[:boundary.start()]).strip()
        if (len(upstream._ZH_COMPACT.sub("", core)) < upstream._ZH_FIRST_COMMA_MIN
                or upstream.looks_incomplete(core)):
            continue
        if core not in cache:
            score = upstream._heuristic_score(core)
            eot = session.comps.text_eot
            if eot is not None:
                try:
                    scored = await eot.predict(core)
                    if scored is not None:
                        score = float(scored)
                except Exception as exc:
                    log.debug("[%s] tts first-cut eot failed: %s", session.sid, exc)
            cache[core] = score
        threshold = float(getattr(session.cfg.turn, "eot_threshold", 0.55) or 0.55)
        if cache[core] >= threshold:
            log.info("[%s] tts first-cut natural comma %r eot=%.2f",
                     session.sid, core, cache[core])
            return leading + boundary.end()
    # Without punctuation, wait for more LLM text. The reply producer already
    # flushes its remaining text on completion, including unpunctuated replies.
    return 0


def install() -> None:
    original = upstream.Session._zh_tts_first_cut
    if getattr(original, "_dh_natural_phrases", False):
        return

    @wraps(original)
    async def natural_first_cut(self, buf, cache, trace=None):
        if self.lang == "zh":
            return await first_cut(self, buf, cache)
        if trace is not None:
            return await original(self, buf, cache, trace)
        return await original(self, buf, cache)

    natural_first_cut._dh_natural_phrases = True
    upstream.Session._zh_tts_first_cut = natural_first_cut
    _install_turn_policy()


def _install_turn_policy():
    cls = upstream.Session
    if getattr(cls._run_reply, "_dh_short_tts_turn", False):
        return
    if not isinstance(upstream._SENT_END, _SentenceEnd):
        upstream._SENT_END = _SentenceEnd(upstream._SENT_END)
    original_stream = cls._spoken_stream
    original_launch = cls._launch_spec
    original_reply = cls._run_reply
    original_tts = cls._tts
    original_send = cls.send_json
    original_metrics = cls._metrics_payload
    original_pcm = upstream.SpecRun.iter_first_pcm

    @wraps(original_pcm)
    async def first_pcm(spec):
        emitted = 0
        try:
            async for chunk in original_pcm(spec):
                emitted += len(chunk)
                yield chunk
        except Exception as exc:
            state = _turn.get()
            if (emitted and state is not None
                    and getattr(state.owner, "_pending_frag", None) is spec):
                # The upstream pending-fragment fallback differs from a
                # speculative hit: it retries even after partial PCM. Fence
                # that one fallback before it can synthesize the same text.
                state.blocked_replays[spec.first_sent] = emitted
                rate = spec.pcm_sr
                state.failures.append(dict(reason=getattr(exc, "reason", "synthesis_error"),
                                           pcm_emitted=True, emitted_bytes=emitted,
                                           emitted_ms=emitted * 500 / rate,
                                           budget_sec=getattr(exc, "budget", None), text=spec.first_sent))
            raise

    @wraps(original_stream)
    async def spoken(self, source, ctrl):
        state = _turn.get()
        async for delta in original_stream(self, source, ctrl):
            if state is not None:
                state.text += delta
            yield delta
        if state is not None:
            state.done = True

    @wraps(original_launch)
    async def launch(self, *args, **kwargs):
        state = TurnText() if _applies(self) else None
        token = _turn.set(state)
        try:
            await original_launch(self, *args, **kwargs)
            spec = self._spec
            if spec is not None:
                spec._dh_tts_turn_text = state
                starter = spec.tts_starter

                async def start_with_turn():
                    inner = _turn.set(state)
                    try:
                        return await starter()
                    finally:
                        _turn.reset(inner)

                spec.tts_starter = start_with_turn
        finally:
            _turn.reset(token)

    @wraps(original_tts)
    async def synth(self, text, *args, **kwargs):
        state = _turn.get()
        emitted = 0
        try:
            if state is not None and text in state.blocked_replays:
                raise SynthesisFailure("partial_replay_blocked",
                                       emitted_bytes=state.blocked_replays[text],
                                       rate=self.comps.tts.sample_rate)
            async for chunk in original_tts(self, text, *args, **kwargs):
                emitted += len(chunk)
                yield chunk
        except Exception as exc:
            if state is not None:
                detail = exc.details() if hasattr(exc, "details") else dict(
                    reason="synthesis_error", pcm_emitted=emitted > 0,
                    emitted_bytes=emitted,
                    emitted_ms=emitted * 500 / self.comps.tts.sample_rate,
                    budget_sec=None)
                # Use the visible request's emission as well as the guard's
                # count; delivery may have completed earlier parts already.
                detail["pcm_emitted"] = detail["pcm_emitted"] or emitted > 0
                state.failures.append(dict(detail, text=text))
            raise
        else:
            if state is not None:
                # A pre-audio speculative failure can be recovered by the
                # existing formal fallback. Partial output is never cleared.
                state.failures[:] = [row for row in state.failures
                                     if row["pcm_emitted"] or row["text"] != text]

    @wraps(original_reply)
    async def reply(self, user_text, spec):
        state = getattr(spec, "_dh_tts_turn_text", None) if spec is not None else None
        if state is None and _applies(self):
            state = TurnText()
        if state is not None:
            state.owner = self
        token = _turn.set(state)
        try:
            await original_reply(self, user_text, spec)
            if state is not None and state.failures:
                await self.send_json(dict(type="tts_result", status=state.status(), complete=False,
                                          failures=[{k: v for k, v in row.items() if k != "text"}
                                                    for row in state.failures]))
        finally:
            _turn.reset(token)

    @wraps(original_send)
    async def send(self, obj):
        state = _turn.get()
        if state is not None and obj.get("type") == "bot_done":
            obj = dict(obj, tts_status=state.status(), tts_complete=not state.failures)
        return await original_send(self, obj)

    @wraps(original_metrics)
    def metrics(self):
        result = original_metrics(self)
        state = _turn.get()
        if state is not None:
            result = dict(result, tts_status=state.status(), tts_complete=not state.failures)
        return result

    reply._dh_short_tts_turn = True
    cls._spoken_stream = spoken
    cls._launch_spec = launch
    cls._run_reply = reply
    cls._tts = synth
    cls.send_json = send
    cls._metrics_payload = metrics
    upstream.SpecRun.iter_first_pcm = first_pcm
