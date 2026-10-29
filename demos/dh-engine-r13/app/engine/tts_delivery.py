"""Sentence-level delivery for Chinese reference-only VoxCPM Omni voices.

LLM markers are consumed before subtitles/history. A generation owns its plan
through a ContextVar, shared by its producer, consumer and speculative tasks.
The TTS receives one leading cue per request, never inline model instructions.
"""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
import logging
import re

from . import action_control, tts_emotion, tts_loudness

log = logging.getLogger(__name__)
MAX_STYLE_CHANGES = 8
STYLES = {**tts_emotion.STYLE_ZH,
          "natural": "平静自然地说话",
          "warm": "语气亲切，带一点笑意",
          "playful": "语气轻快，带一点调侃",
          "curious": "语气带着一点好奇",
          "puzzled": "语气有点疑惑，自然地追问",
          "concerned": "语气关切，认真自然",
          "encouraging": "语气温和，带着鼓励",
          "serious": "语气认真，语速稍慢"}
RULES = """语音输出补充规则：
第一行仍为[emo=情绪 act=动作]，后面写自然、可以直接说出口的台词，长短按内容决定。
大多数日常回复只写台词，平静自然地聊天；普通问句、玩笑、自嘲和礼貌接话不需要额外标注。
只有台词本身明确表达强烈情绪时，才在完整语义片段前用简短中文括号表达，例如惊喜时说“(惊喜地说)真的成功了！”。先自然地回应内容，再按需要表达语气。
括号只描述声音的语气，不写动作、旁白或解释。没有新括号的后续片段沿用本回合前面的语气；强烈语气结束、需要回到日常语气时写“(恢复自然语气)”。新回合重新从日常语气开始。不要频繁切换。
"""

_plan: ContextVar[Plan | None] = ContextVar("dh_delivery_plan", default=None)


def enabled(session) -> bool:
    tts = getattr(session.comps, "tts", None)
    return (tts_emotion.enabled()
            and tts_emotion._env_flag("DH_TTS_SEGMENT_DELIVERY", "1")
            and session.lang == "zh" and tts is not None
            and tts_emotion._state(tts).is_voxcpm()
            and tts_emotion._state(tts).independent_fragments()
            and not tts_emotion._state(tts).has_transcript(session.spk_id))


@dataclass
class Plan:
    text: str = ""
    spans: list[tuple[int, int, str | None]] = field(default_factory=list)
    cursor: int = 0
    loudness: tts_loudness.Turn = field(default_factory=tts_loudness.Turn)
    cues: dict[str, str] = field(default_factory=lambda: dict(STYLES))

    def append(self, text: str, style: str | None) -> None:
        start = len(self.text)
        self.text += text
        if self.spans and self.spans[-1][2] == style:
            lo, _, cue = self.spans[-1]
            self.spans[-1] = (lo, len(self.text), cue)
        else:
            self.spans.append((start, len(self.text), style))

    def parts(self, text: str) -> list[tuple[str, str | None]]:
        start = self.text.find(text, self.cursor)
        if start < 0:
            return [(text, None)]
        end = start + len(text)
        self.cursor = end
        return [(self.text[max(lo, start):min(hi, end)], cue)
                for lo, hi, cue in self.spans if hi > start and lo < end]


class MarkerStream:
    """Strip markers even when tokens split their delimiters or attributes."""
    prefix = "<delivery"

    def __init__(self, cues=None):
        self.cues = cues if cues is not None else STYLES
        self.buffer = ""
        self.style = None
        self.spoken = ""
        self.changes = 0

    def feed(self, delta: str, *, final=False):
        self.buffer += delta
        out = []
        while self.buffer:
            pos = self.buffer.find("<")
            if pos < 0:
                out.append((self.buffer, self.style))
                self.spoken += self.buffer
                self.buffer = ""
                break
            if pos:
                head, self.buffer = self.buffer[:pos], self.buffer[pos:]
                out.append((head, self.style))
                self.spoken += head
            if self.prefix.startswith(self.buffer):
                if final:
                    self.buffer = ""
                break
            if self.buffer.startswith(self.prefix):
                end = self.buffer.find(">")
                if end < 0:
                    if len(self.buffer) <= 120 and not final:
                        break
                    # Never read a truncated/malformed delivery instruction.
                    self.buffer = ""
                    break
                marker, self.buffer = self.buffer[:end + 1], self.buffer[end + 1:]
                match = re.fullmatch(r"<delivery\s*=\s*([a-z][a-z0-9]*)\s*>", marker)
                style = match.group(1) if match else None
                boundary = not self.spoken.strip() or self.spoken.rstrip()[-1] in "，,。！？.!?।；;"
                if style in self.cues and boundary and style == self.style:
                    continue
                if style in self.cues and boundary and self.changes < MAX_STYLE_CHANGES:
                    self.style = style
                    self.changes += 1
                else:
                    log.debug("ignored delivery marker %r", marker)
                continue
            out.append(("<", self.style))
            self.spoken += "<"
            self.buffer = self.buffer[1:]
        return out


class ParenthesisStream:
    """Translate known cues before upstream strips parenthetical directions."""

    def __init__(self):
        self.buffer = ""
        self.cues = dict(STYLES)
        self.styles = {cue: key for key, cue in STYLES.items()}
        self.styles.update({key: key for key in STYLES})
        self.styles["恢复自然语气"] = "natural"

    def feed(self, delta: str, *, final=False) -> str:
        self.buffer += delta
        output = []
        while self.buffer:
            starts = [p for p in (self.buffer.find("("), self.buffer.find("（")) if p >= 0]
            if not starts:
                output.append(self.buffer)
                self.buffer = ""
                break
            start = min(starts)
            output.append(self.buffer[:start])
            self.buffer = self.buffer[start:]
            close = ")" if self.buffer[0] == "(" else "）"
            end = self.buffer.find(close)
            if end < 0:
                if len(self.buffer) <= 80 and not final:
                    break
                # Drop truncated stage directions instead of reading them.
                self.buffer = ""
                break
            raw, self.buffer = self.buffer[:end + 1], self.buffer[end + 1:]
            description = raw[1:-1].strip()
            style = self.styles.get(description)
            if style is None and 0 < len(description) <= 40 and re.search(
                    r"语气|声音|声线|地说|地问|地回答|地安慰|轻声|低声|柔声|轻柔|温和|温柔|平静|自然|开心|高兴|悲伤|难过|惊讶|疑惑|鼓励|关切|认真|调侃", description):
                style = f"cue{len(self.cues)}"
                self.cues[style] = description
            output.append(f"<delivery={style}>" if style else raw)
        return "".join(output)


def install() -> None:
    from server.session import FragmentCache, Session, _SKIP_TTS
    if getattr(Session._spoken_stream, "_dh_segment_delivery", False):
        return
    original_messages = Session._reply_messages
    original_stream = Session._spoken_stream
    original_tts = Session._tts
    original_cache_get = FragmentCache.get
    original_cache_put = FragmentCache.put
    original_launch = Session._launch_spec
    original_reply = Session._run_reply

    @wraps(original_messages)
    def messages(self, user_text):
        result = original_messages(self, user_text)
        if not enabled(self):
            return result
        result = [dict(item) for item in result]
        if result and result[0].get("role") == "system":
            result[0]["content"] += "\n\n" + RULES
        else:
            result.insert(0, {"role": "system", "content": RULES})
        return result

    @wraps(original_stream)
    async def spoken(self, source, ctrl):
        plan = _plan.get()
        if plan is None:
            async for delta in original_stream(self, source, ctrl):
                yield delta
            return
        parentheses = ParenthesisStream()
        plan.cues = parentheses.cues
        markers = MarkerStream(plan.cues)
        # Parse action metadata before interpreting voice parentheses. Otherwise
        # parentheses in a quoted motion description can become a TTS cue.
        token = action_control.body_filter.set(parentheses.feed)
        try:
            async for delta in original_stream(self, source, ctrl):
                for clean, style in markers.feed(delta):
                    plan.append(clean, style)
                    ctrl.spoken = plan.text
                    yield clean
        finally:
            action_control.body_filter.reset(token)
        for clean, style in markers.feed(parentheses.feed("", final=True)):
            plan.append(clean, style)
            ctrl.spoken = plan.text
            yield clean
        for clean, style in markers.feed("", final=True):
            plan.append(clean, style)
            yield clean
        ctrl.spoken = plan.text

    @wraps(original_tts)
    async def synth(self, text, *args, **kwargs):
        plan = _plan.get()
        parts = plan.parts(text) if plan is not None else [(text, None)]
        from .tts_phrasing import merge_short_parts
        parts = merge_short_parts(parts)
        request_start = plan.cursor - len(text) if plan is not None else None
        if plan is not None and (request_start < 0 or plan.text[request_start:plan.cursor] != text):
            request_start = None
        spec = getattr(self, "_spec", None)
        speculative = (spec is not None and plan is not None
                       and getattr(spec, "_dh_delivery_plan", None) is plan
                       and getattr(spec, "tts_task", None) is asyncio.current_task())
        completed = ""
        for part, style in parts:
            if not part.strip() or _SKIP_TTS.match(part.strip()):
                completed += part
                continue
            cue = plan.cues.get(style) if plan is not None else STYLES.get(style)
            if style == "natural":
                # The reset marker follows the configured default, including empty.
                prefix = tts_emotion.natural_prefix(tts_emotion._state(self.comps.tts), part)
                cue = prefix[1:-1]
            if plan is not None and cue is None:
                # Each new reply starts with the same neutral spoken delivery.
                prefix = tts_emotion.natural_prefix(tts_emotion._state(self.comps.tts), part)
                cue = prefix[1:-1]  # empty still overrides the reply-wide emotion
            if plan is not None and cue and len(re.findall(r"[\u4e00-\u9fff]", part)) < 6:
                # Measured: excited + "太棒了！" = 7.52s; plain = 1.12s,
                # natural = 2.24s. Short lines cannot safely carry strong cues.
                if cue in {STYLES[key] for key in ("happy", "excited", "angry", "sad", "surprise")}:
                    prefix = tts_emotion.natural_prefix(tts_emotion._state(self.comps.tts), part)
                    cue = prefix[1:-1]  # empty explicitly requests plain speech
            token = tts_emotion.delivery_style.set(cue)
            emitted = False
            try:
                source = original_tts(self, part, *args, **kwargs)
                if plan is not None:
                    source = tts_loudness.smooth(source, plan.loudness, self.comps.tts.sample_rate)
                async for chunk in source:
                    emitted = True
                    yield chunk
                if plan is not None and not emitted:
                    raise RuntimeError("TTS segment produced no audio")
                completed += part
            except BaseException:
                if plan is not None and request_start is not None and not emitted:
                    # Retry from the failed part, including repeated identical
                    # words whose earlier occurrences had different cues.
                    plan.cursor = request_start + len(completed)
                if speculative and completed and not emitted:
                    # A first sentence may contain several independent requests.
                    # If a later request failed before emitting PCM, commit must
                    # deduplicate only the completed prefix, not the whole sentence.
                    spec.first_sent = completed.strip()
                raise
            finally:
                tts_emotion.delivery_style.reset(token)

    @wraps(original_cache_get)
    def cache_get(self, *args, **kwargs):
        # The upstream cache has no sentence-cue identity. Even inside one
        # reply, identical words may carry different cues. Speculative PCM
        # handoff is separate from this cache and remains available.
        if _plan.get() is not None:
            return None
        return original_cache_get(self, *args, **kwargs)

    @wraps(original_cache_put)
    def cache_put(self, *args, **kwargs):
        if _plan.get() is None:
            return original_cache_put(self, *args, **kwargs)

    @wraps(original_launch)
    async def launch(self, *args, **kwargs):
        plan = Plan() if enabled(self) else None
        token = _plan.set(plan)
        try:
            await original_launch(self, *args, **kwargs)
            if self._spec is not None:
                self._spec._dh_delivery_plan = plan
                starter = self._spec.tts_starter

                async def start_with_plan():
                    # Late arming creates the task after _launch_spec returned;
                    # coroutine objects do not capture their creation context.
                    starter_token = _plan.set(plan)
                    try:
                        await starter()
                    finally:
                        _plan.reset(starter_token)

                self._spec.tts_starter = start_with_plan
        finally:
            _plan.reset(token)

    @wraps(original_reply)
    async def reply(self, user_text, spec):
        plan = getattr(spec, "_dh_delivery_plan", None) if spec is not None else None
        if plan is None and enabled(self):
            plan = Plan()
        token = _plan.set(plan)
        try:
            # Upstream pending-fragment claiming checks text alone. A different
            # generation may have attached a different cue to the same words.
            if plan is not None:
                self._pending_frag = None
            await original_reply(self, user_text, spec)
        finally:
            _plan.reset(token)

    spoken._dh_segment_delivery = True
    Session._reply_messages = messages
    Session._spoken_stream = spoken
    Session._tts = synth
    FragmentCache.get = cache_get
    FragmentCache.put = cache_put
    Session._launch_spec = launch
    Session._run_reply = reply
