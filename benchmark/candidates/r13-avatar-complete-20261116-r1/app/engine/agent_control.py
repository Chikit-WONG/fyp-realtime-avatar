"""Restricted control plane for the external conversation director."""
from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
import secrets
import time
import uuid
from collections import deque
from datetime import datetime, timedelta
from functools import wraps
from zoneinfo import ZoneInfo

try:
    from starlette.websockets import WebSocketDisconnect
except ImportError:  # Unit tests for the protocol core do not need FastAPI.
    class WebSocketDisconnect(Exception):
        def __init__(self, code: int = 1000, reason: str | None = None):
            self.code = code
            self.reason = reason
            super().__init__(reason or str(code))

from . import agent_shot, asr_context, avatar_actions, avatar_scene, listen_style

log = logging.getLogger("engine.agent")

REPLAY_LIMIT = 100
DEDUP_LIMIT = 256
ALLOWED_INTENTS = {"playful_probe", "self_disclosure", "quiet_companion", "presence_check"}
ACTION_PROMPTS = {
    "listen_focus": "They hold a calm, attentive listening gaze with their eyes on the other person. The head stays level and still, with no head adjustment and no nod. Their lips remain naturally closed, teeth not visible, and their mouth is motionless.",
    "listen_nod": "They acknowledge what they hear with a brief attentive eye expression only. The head remains level and still, with no nod. Their lips remain naturally closed, teeth not visible, and their mouth is motionless.",
    "think_glance": "Their eyes shift slightly to one side in a brief thoughtful listening glance. The head stays level and still, with no tilt, no turn and no nod. Their lips remain naturally closed, teeth not visible, and their mouth is motionless.",
    "return_gaze": "They naturally bring their gaze back toward the conversation partner. The head stays level and still, with no nod or turn. Their lips remain naturally closed, teeth not visible, and their mouth is motionless.",
    "warm_smile": "A small warm smile appears naturally while the lips stay gently closed and the teeth remain hidden. The head stays level and still, with no tilt, nod or turn.",
}

# Topics for stages that must not continue the user's last message. They are
# about the host's own day, not about anything the user said.
FRESH_TOPICS = (
    "a small moment from your day at home",
    "a food or drink you recently had or want",
    "a song, show or book on your mind",
    "a simple plan for later today or this week",
    "a small mood or thought from your own morning",
)

_sessions: dict[str, "AgentSession"] = {}


def _now_ms() -> int:
    return time.time_ns() // 1_000_000


def authorized(authorization: str) -> bool:
    import os
    key = os.getenv("DH_AGENT_API_KEY", "")
    return bool(key) and secrets.compare_digest(
        authorization.encode(), ("Bearer " + key).encode())


def current(sid: str) -> "AgentSession | None":
    return _sessions.get(sid)


class AgentSession:
    def __init__(self, session):
        self.session = session
        self.sid = session.sid
        self.epoch = uuid.uuid4().hex
        self.sequence = 0
        self.replay: deque[dict] = deque(maxlen=REPLAY_LIMIT)
        self.sockets: set = set()
        self.send_lock = asyncio.Lock()
        self.closing = False
        self.closed = False
        self.ids: deque[str] = deque(maxlen=DEDUP_LIMIT)
        self.id_set: set[str] = set()
        self.proactive_task: asyncio.Task | None = None
        self.fresh_topic = False
        self.pending_prompt: str | None = None

    async def emit(self, event: dict, *, platform: bool = False) -> None:
        async with self.send_lock:
            if self.closed:
                return
            self.sequence += 1
            item = {**event, "session_id": self.sid, "epoch": self.epoch,
                    "turn_seq": self.session._turn_seq,
                    "event_seq": self.sequence, "at_ms": _now_ms()}
            self.replay.append(item)
            dead = []
            for socket in tuple(self.sockets):
                try:
                    await asyncio.wait_for(socket.send_json(item), timeout=0.5)
                except Exception:  # noqa: BLE001
                    dead.append(socket)
            for socket in dead:
                self.sockets.discard(socket)
            if platform:
                try:
                    await asyncio.wait_for(
                        self.session.send_json({"type": "agent.trace", **item}),
                        timeout=0.5,
                    )
                except Exception:  # noqa: BLE001 - director I/O must not block media
                    pass

    async def attach_socket(self, websocket, after: int) -> bool:
        """Send the handshake and replay before live events are broadcast."""
        async with self.send_lock:
            if self.closing or self.closed or current(self.sid) is not self:
                await websocket.close(code=1008, reason="session unavailable")
                return False
            async def handshake():
                await websocket.send_json({
                    "type": "agent.hello", "session_id": self.sid,
                    "epoch": self.epoch, "turn_seq": self.session._turn_seq,
                    "event_seq": self.sequence,
                "visual": agent_shot.visual_state(
                    getattr(self.session, "_avatar_live", None)),
                })
                for event in tuple(self.replay):
                    if event["event_seq"] > after:
                        await websocket.send_json(event)
            try:
                await asyncio.wait_for(handshake(), timeout=5)
            except Exception:  # noqa: BLE001 - stale or backpressured connection
                try:
                    await asyncio.wait_for(
                        websocket.close(code=1008, reason="agent handshake failed"),
                        timeout=0.5,
                    )
                except Exception:  # noqa: BLE001
                    pass
                return False
            if self.closing or self.closed or current(self.sid) is not self:
                await websocket.close(code=1008, reason="session unavailable")
                return False
            self.sockets.add(websocket)
            return True

    async def send(self, websocket, item: dict) -> None:
        """Send one direct response without racing live event delivery."""
        async with self.send_lock:
            if not self.closing and not self.closed:
                try:
                    await asyncio.wait_for(websocket.send_json(item), timeout=0.5)
                except Exception as exc:  # noqa: BLE001
                    self.sockets.discard(websocket)
                    raise WebSocketDisconnect(code=1006) from exc

    def remember(self, command_id: str) -> bool:
        if command_id in self.id_set:
            return False
        if len(self.ids) == self.ids.maxlen:
            self.id_set.discard(self.ids[0])
        self.ids.append(command_id)
        self.id_set.add(command_id)
        return True

    def floor_reason(self, turn_seq: int, *, speech: bool = False) -> str | None:
        s = self.session
        if turn_seq != s._turn_seq:
            return "stale_turn"
        if getattr(s, "_collecting", False):
            return "user_speaking"
        reply = getattr(s, "_reply_task", None)
        if reply is not None and not reply.done():
            return "reply_busy"
        if getattr(s, "_open_playback_id", 0):
            return "playback_busy"
        if self.proactive_task is not None and not self.proactive_task.done():
            return "proactive_busy"
        state = getattr(getattr(s, "turn", None), "state", None)
        state_name = str(getattr(state, "value", state) or "").lower()
        if state_name and state_name not in {"listening", "idle"}:
            return "floor_busy"
        if self._visual_busy(s, speech=speech):
            return "visual_busy"
        return None

    def _visual_busy(self, session=None, *, speech: bool = False) -> bool:
        """True while another LiveAct prompt owns the visual handoff."""
        s = session or self.session
        live = getattr(s, "_avatar_live", None)
        if live is None:
            return False
        target = getattr(live, "live", live)
        pause = getattr(target, "_dh_pause_task", None)
        listen = getattr(target, "_dh_listen_task", None)
        return bool(
            avatar_scene.busy(target)
            or avatar_scene.cue_busy(target)
            or (avatar_actions.active(target) or getattr(target, "_dh_release_hold", False)
                if speech else avatar_actions.busy(target))
            or getattr(target, "_dh_listen_cue_hold", False)
            or getattr(target, "_dh_reply_tail_turn", None) is not None
            or (listen is not None and not listen.done())
            or (pause is not None and not pause.done())
        )

    def proactive_reason(self, turn_seq: int) -> str | None:
        """Admit speech over an idle listening cue, but never over a reply."""
        # An action queued for the next speech opening is not an executing
        # gesture: begin_turn must be allowed to consume it. Otherwise silence
        # can deadlock forever with a pending action waiting for that speech.
        reason = self.floor_reason(turn_seq, speech=True)
        if reason != "visual_busy":
            return reason
        live = getattr(self.session, "_avatar_live", None)
        if live is None:
            return reason
        target = getattr(live, "live", live)
        listen = getattr(target, "_dh_listen_task", None)
        if not getattr(target, "_dh_listen_cue_hold", False) and (
            listen is None or listen.done()
        ):
            return reason
        # Listening blinks and host-like idle gestures are lower priority than
        # the host starting to speak. Cancel the cue and re-run admission; any
        # independent reply, relocation, motion or pause lock still rejects.
        listen_style.cancel(target)
        return self.floor_reason(turn_seq, speech=True)

    def visual_diagnostics(self) -> dict:
        """Describe ownership flags without exposing prompts or dialogue."""
        live = getattr(self.session, "_avatar_live", None)
        target = getattr(live, "live", live)
        def running(name):
            task = getattr(target, name, None)
            return task is not None and not task.done()
        return {
            "scene": avatar_scene.busy(target) if target is not None else False,
            "finite_plan": avatar_scene.cue_busy(target),
            "gesture": avatar_actions.active(target),
            "release": bool(getattr(target, "_dh_release_hold", False)),
            "pending_action": bool(getattr(target, "_pending_action", "")),
            "listen_hold": bool(getattr(target, "_dh_listen_cue_hold", False)),
            "reply_tail": getattr(target, "_dh_reply_tail_turn", None) is not None,
            "listen_task": running("_dh_listen_task"),
            "pause_task": running("_dh_pause_task"),
        }

    def action_reason(self, turn_seq: int) -> str | None:
        """Keep user speech on the ordinary listening pose."""
        s = self.session
        if turn_seq != s._turn_seq:
            return "stale_turn"
        reply = getattr(s, "_reply_task", None)
        if reply is not None and not reply.done():
            return "reply_busy"
        if getattr(s, "_open_playback_id", 0):
            return "playback_busy"
        if self.proactive_task is not None and not self.proactive_task.done():
            return "proactive_busy"
        if getattr(s, "_collecting", False):
            return "user_speaking"
        live = getattr(s, "_avatar_live", None)
        if live is not None and listen_style.user_listening(getattr(live, "live", live)):
            return "user_speaking"
        if self._visual_busy(s):
            return "visual_busy"
        live = getattr(s, "_avatar_live", None)
        target = getattr(live, "live", live)
        if (target is not None
                and listen_style._env_flag("DH_LISTEN_HOST_ACTIONS", "1")
                and time.monotonic() >= getattr(target, "_dh_host_action_next_at", float("inf"))
                and listen_style._idle(target)):
            return "visual_busy"  # Give the overdue idle hand action one slot.
        state = getattr(getattr(s, "turn", None), "state", None)
        state_name = str(getattr(state, "value", state) or "").lower()
        if (
            state_name
            and state_name not in {"listening", "idle", "user_speaking"}
            and not getattr(s, "_collecting", False)
        ):
            return "floor_busy"
        return None

    async def action(self, semantic: str) -> None:
        if self.action_reason(self.session._turn_seq) is not None:
            raise ValueError("visual action unavailable")
        description = ACTION_PROMPTS.get(semantic)
        if description is None:
            raise ValueError("unknown action")
        live = getattr(self.session, "_avatar_live", None)
        if not self.session._owns_live(live):
            raise ValueError("avatar unavailable")
        target = getattr(live, "live", live)
        rest = avatar_scene.compose(target, target.LISTEN_PROMPT)
        prompt = avatar_scene.compose(
            target,
            description + (
                " Keep the same face, clothing, camera framing and composition. "
                "The head remains level and still, with no nod, shake or turn; "
                "the lips stay naturally closed with teeth not visible, and the "
                "action completes in one short block."
            ),
        )
        target._prompt_reset_gen = int(getattr(target, "_prompt_reset_gen", 0)) + 1
        accepted = await asyncio.wait_for(
            avatar_scene.finite_prompt(
                target, prompt, stages=1, after=rest,
                phases=[(prompt, 1)], background=True,
            ),
            1.0,
        )
        if not accepted:
            raise ValueError("visual busy")
        target._dh_motion_gen = int(getattr(target, "_dh_motion_gen", 0)) + 1
        target._prompt = rest

    async def proactive(self, command: dict) -> None:
        intent = command["intent"]
        intimacy = command.get("intimacy", "warm")
        topic = command.get("topic", "")
        constraints = command.get("constraints", [])
        s = self.session
        is_gentle = intent == "playful_probe"
        is_presence = intent == "presence_check"
        recent = [
            str(message.get("content", ""))[:160]
            for message in getattr(s, "history", [])
            if message.get("role") == "assistant" and message.get("content")
        ][-3:]
        language = {"zh": "Chinese", "hi": "Hindi"}.get((getattr(s, "lang", "") or "zh").lower(), "the session language")
        style = (
            "Speak like a real person continuing a relaxed everyday chat, not like an assistant. "
            "Use one or two short spoken sentences with everyday wording. "
            "Do not start with a greeting such as 你好/哈喽/嗨. "
            "Do not repeat, paraphrase or re-ask anything from your recent lines. "
            "You may invent ordinary, low-stakes details of the persona's own day and treat them as lived experience. "
            "Keep those details consistent with the persona, culture, age and previous assistant lines; do not contradict "
            "an earlier detail in this session. Do not claim knowledge of the user's real room, location, weather or private facts. "
            "Avoid major medical, legal, financial, travel or identity claims. "
            "Prefer one concrete lived detail, small activity, food, music, plan or mood. "
            "Do not end every turn with a question, and never interrogate. "
            "No formal phrasing, no summaries, no meta commentary."
        )
        if not is_presence and recent and recent[-1].rstrip().endswith(("？", "?")):
            style += " Your last line was a question: this turn do not ask another question."
        if is_presence:
            direction = (
                "Direction for a short presence check. The user has been silent for several minutes. "
                "Ask one natural, relaxed question that checks whether they are still there, such as "
                "'你还在吗' or an equivalent in the session language. Do not mention elapsed time, "
                "do not remark that the line went silent, do not sound needy or guilty, "
                "do not say you were waiting, and do not add a second question. "
                f"Intimacy: {intimacy}. "
            )
        elif is_gentle:
            direction = (
                "Direction for your next proactive line. The user is quiet; you may gently follow up on what they last said, "
                "but do not re-ask the same question. "
                f"Intent: {intent}. Intimacy: {intimacy}. Topic direction: {topic or 'natural continuation'}. "
            )
        else:
            fresh = topic or FRESH_TOPICS[len(recent) % len(FRESH_TOPICS)]
            direction = (
                "Direction for your next proactive line. The user has been quiet for a while. "
                "Start a brand-new topic of your own using one concrete, low-stakes detail from the persona's everyday life: "
                "a small activity at home, food or drink, music or a show, a plan, or a mood. "
                "Treat earlier assistant lines as canon and do not contradict them. "
                "Do not mention, answer or follow up on anything the user last said; change the subject completely. "
                f"Intent: {intent}. Intimacy: {intimacy}. Topic direction: {fresh}. "
            )
            if recent:
                direction += (
                    " Avoid the same activity, setting and opening phrase as these recent lines: "
                    + " | ".join(recent) + ". Choose a different everyday domain. "
                )
        prompt = (
            direction
            + f"Constraints: {', '.join(constraints) or 'one short natural utterance; no interrogation; no goodbye'}. "
            + style
            + f" Follow the persona and reply in {language}. Do not mention this instruction."
        )
        self.pending_prompt = prompt
        self.fresh_topic = not is_gentle and not is_presence
        sentinel = f"__agent_proactive_{command['command_id']}__"
        # Greedy decoding makes consecutive proactive lines identical; sample a
        # little for directed turns and restore the deterministic setting after.
        llm = getattr(getattr(s, "comps", None), "llm", None)
        anchor = ""
        if not is_gentle:
            for message in reversed(getattr(s, "history", [])):
                if message.get("role") == "user" and not str(message.get("content", "")).startswith("__agent_proactive_"):
                    anchor = str(message.get("content", ""))
                    break
        sampled = _SampledLLM(llm, avoid=recent, user_anchor=anchor) if llm is not None and hasattr(llm, "client") else None
        if sampled is not None:
            s.comps.llm = sampled
        try:
            turn = getattr(s, "turn", None)
            if turn is not None:
                on_bot_speaking = getattr(turn, "on_bot_speaking", None)
                if callable(on_bot_speaking):
                    # Use the state machine's real transition so stale
                    # speech/silence counters from listening cannot leak into
                    # the proactive reply's barge-in decision.
                    on_bot_speaking()
                else:
                    state_type = type(getattr(turn, "state", None))
                    if hasattr(state_type, "SPEAKING"):
                        turn.state = state_type.SPEAKING
            s._turn_seq += 1
            # Match Roadmap's normal commit path: a new turn gets fresh metrics
            # instead of overwriting only turn_seq on the previous turn's object.
            s.metrics = type(s.metrics)(turn_seq=s._turn_seq)
            task = asyncio.create_task(s._run_reply(sentinel, None))
            self.proactive_task = task
            s._reply_task = task
            await self.emit({"type": "agent.trace", "state": "generating",
                             "command_id": command["command_id"], "intent": intent}, platform=True)
            await task
            await self.emit({"type": "agent.trace", "state": "completed",
                             "command_id": command["command_id"], "intent": intent}, platform=True)
        except asyncio.CancelledError:
            await self.emit({"type": "agent.trace", "state": "cancelled",
                             "command_id": command["command_id"], "reason": "floor_changed"}, platform=True)
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("proactive reply failed")
            await self.emit({"type": "agent.trace", "state": "failed",
                             "command_id": command["command_id"],
                             "reason": "generation_failed",
                             "error": type(exc).__name__}, platform=True)
        finally:
            self.pending_prompt = None
            self.proactive_task = None
            self.fresh_topic = False
            if sampled is not None:
                s.comps.llm = llm
            # The sentinel exists only to enter Roadmap's normal producer. It is
            # never retained as a fabricated user turn.
            s.history[:] = [m for m in s.history if m.get("content") != sentinel]


def resolve_timezone(name: str | None):
    """Resolve the host clock zone from the request parameter or DH_LOCAL_TIMEZONE.

    There is deliberately no built-in IANA default: when neither the platform
    nor the deployment sets a zone, the request carries no host clock instead of
    inventing a timezone.
    """
    for candidate in (name, os.getenv("DH_LOCAL_TIMEZONE", "").strip()):
        if not candidate:
            continue
        try:
            return ZoneInfo(candidate.strip())
        except Exception:  # noqa: BLE001
            log.warning("timezone %r is unavailable", candidate)
    return None


def optional_timezone(name: str | None):
    """Resolve a client-supplied zone; an unknown or absent zone means "no viewer clock"."""
    if not name:
        return None
    try:
        return ZoneInfo(name.strip())
    except Exception:  # noqa: BLE001
        log.warning("viewer timezone %r is unavailable; omitting the viewer clock", name)
        return None


def resolve_host_timezone(name: str | None, language: str | None):
    """Resolve the host zone, preserving the Chinese-host product default."""
    raw = (name or "").strip()
    if (language or "").lower() == "zh" and raw in {"", "Asia/Kolkata"}:
        try:
            return ZoneInfo("Asia/Shanghai")
        except Exception:  # noqa: BLE001
            log.warning("host timezone Asia/Shanghai is unavailable")
            return None
    return resolve_timezone(raw or None)


def _clock_text(zone, label: str, now=None) -> str:
    moment = now or datetime.now(zone)
    # A spoken clock should carry the real minute, not a 5-minute bucket.
    moment = moment.replace(second=0, microsecond=0)
    name = getattr(zone, "key", None)
    if not name:
        offset = moment.utcoffset() or timedelta(0)
        total = int(offset.total_seconds())
        sign = "+" if total >= 0 else "-"
        total = abs(total)
        name = f"UTC{sign}{total // 3600:02d}:{total % 3600 // 60:02d}"
    return f"{label}: {moment:%Y-%m-%d %H:%M %A} ({name}, {moment:%z})."


def _time_context(session=None) -> str:
    host_zone = getattr(session, "_dh_host_timezone", None) or resolve_timezone(None)
    client_zone = getattr(session, "_dh_client_timezone", None)
    if client_zone is not None and host_zone is not None:
        # Client clock first: when a viewer asks "what time is it", the answer
        # they expect is their own local clock, not the host's configured one.
        text = _clock_text(client_zone, "Viewer local time")
        text += " " + _clock_text(host_zone, "Host local time")
        text += (
            " If the viewer asks what time or date it is, answer with the viewer's local time "
            "and timezone first; mention the host clock only when they ask about you or your own day. "
            "Do not assume the two clocks are the same when the dates differ."
        )
        return text
    if client_zone is not None:
        return (
            _clock_text(client_zone, "Viewer local time")
            + " If the viewer asks what time or date it is, answer with this viewer's local time and timezone."
        )
    if host_zone is not None:
        return (
            _clock_text(host_zone, "Host local time")
            + " If the viewer asks what time or date it is, answer with this host local time and timezone."
        )
    return ""


def _normalize_line(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?~～…:：;；'\"“”‘’()（）]", "", text or "")


class _SampledLLM:
    """Sample directed turns and reject verbatim or near repeats.

    Normal replies keep Roadmap's deterministic decoding (speculative TTS
    depends on it). Directed turns sample instead, buffer the short reply and
    resample when it repeats one of the recent assistant lines.
    """

    def __init__(self, base, avoid=(), user_anchor="", retries=2):
        self.base = base
        self.client = getattr(base, "client", None)
        self.model = getattr(base, "model", "")
        self.max_tokens = getattr(base, "max_tokens", 256)
        self.avoid = [line for line in (_normalize_line(v) for v in avoid) if line]
        self.anchor = [
            segment for segment in re.split(r"[\s，。！？、,.!?~～…:：;；'\"“”‘’()（）]+", user_anchor or "")
            if len(segment.strip()) >= 3
        ]
        self.anchor_text = _normalize_line(user_anchor)
        self.retries = max(0, int(retries))

    def _repeats(self, text: str) -> bool:
        value = _normalize_line(text)
        if not value:
            return True
        for segment in self.anchor:
            # Fresh-topic stages must not echo the user's last message.
            if segment in text:
                return True
        if self.anchor_text:
            shared = difflib.SequenceMatcher(None, value, self.anchor_text).find_longest_match(
                0, len(value), 0, len(self.anchor_text))
            if shared.size >= 3:
                return True
        for old in self.avoid:
            if value == old:
                return True
            if len(value) >= 8 and len(old) >= 8:
                if difflib.SequenceMatcher(None, value, old).ratio() >= 0.75:
                    return True
                # A long shared phrase is a repeat even when the whole line is
                # padded with new wording.
                match = difflib.SequenceMatcher(None, value, old).find_longest_match(0, len(value), 0, len(old))
                if match.size >= 12:
                    return True
            if len(value) >= 8 and len(old) >= 8 and value[:8] == old[:8]:
                return True
        return False

    async def _complete(self, messages, attempt: int) -> str:
        request = [dict(message) for message in messages]
        if attempt:
            note = (
                "Your previous attempt repeated a line you already said or was too similar. "
                "Write a clearly different sentence: do not reuse its wording, and start a new thought."
            )
            if request and request[0].get("role") == "system":
                request[0] = {"role": "system", "content": request[0].get("content", "") + "\n\n" + note}
            else:
                request.insert(0, {"role": "system", "content": note})
        response = await self.client.chat.completions.create(
            model=self.model,
            messages=request,
            stream=False,
            max_tokens=self.max_tokens,
            temperature=0.9,
            top_p=0.9,
            presence_penalty=0.6,
            frequency_penalty=0.4,
            seed=secrets.randbelow(2**31),
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        return (response.choices[0].message.content or "").strip()

    async def stream(self, messages):
        if self.client is None:
            async for chunk in self.base.stream(messages):
                yield chunk
            return
        for attempt in range(self.retries + 1):
            text = await self._complete(messages, attempt)
            if text and (not self._repeats(text) or attempt == self.retries):
                for offset in range(0, len(text), 8):
                    yield text[offset:offset + 8]
                return
            log.info("directed reply repeated an earlier line; resampling (%d/%d)", attempt + 1, self.retries + 1)



def wrap_session(base):
    class DirectedSession(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._agent = AgentSession(self)
            _sessions[self.sid] = self._agent

        def _reply_messages(self, user_text):
            agent = self._agent
            if agent.pending_prompt and user_text.startswith("__agent_proactive_"):
                history = self.history
                if agent.fresh_topic:
                    # Long-silence stages keep the persona system prompt but do
                    # not expose prior assistant transcripts. The sampled LLM
                    # still checks recent lines for duplicates. This prevents
                    # smaller multilingual models from copying the previous
                    # proactive sentence when asked for a new topic.
                    history = history[:1]
                messages = [dict(message) for message in history
                            if message.get("content") != user_text]
                if messages and messages[0].get("role") == "system":
                    messages[0]["content"] += "\n\n" + _time_context(self) + "\n\n" + agent.pending_prompt
                else:
                    messages.insert(0, {"role": "system", "content": _time_context(self) + "\n\n" + agent.pending_prompt})
                return messages
            messages = super()._reply_messages(user_text)
            interpreted = asr_context.reply_text(user_text, getattr(self, "lang", "") or "")
            if interpreted != user_text and messages and messages[-1].get("role") == "user":
                messages = [dict(message) for message in messages]
                messages[-1]["content"] = interpreted
            context = _time_context(self)
            hint = asr_context.reply_hint(
                user_text, getattr(self, "lang", "") or "")
            parts = [part for part in (context, hint) if part]
            if parts and messages and messages[0].get("role") == "system":
                messages = [dict(message) for message in messages]
                messages[0]["content"] += "\n\n" + "\n".join(parts)
            return messages

        async def _dispatch(self, action):
            from server.turn.state_machine import Action

            if (action == Action.USER_SPEECH_START
                    and self._agent.pending_prompt is not None
                    and self._agent.proactive_task is not None
                    and not self._agent.proactive_task.done()):
                await self._cancel_reply("proactive user speech")
            return await super()._dispatch(action)

        async def send_json(self, obj):
            await super().send_json(obj)
            if obj.get("type") in {
                "state", "action", "asr_partial", "asr_final",
                "llm_done", "interrupt", "persona",
            }:
                # A slow or failed director must never delay ASR, playback, or
                # the platform control socket. bot_done is deferred to the
                # playback_done control below: Roadmap emits it when the server
                # has sent every PCM packet, not when the viewer hears the end.
                asyncio.create_task(self._agent.emit({"type": "agent.event", "event": obj}))

        async def on_control(self, message):
            handler = getattr(super(), "on_control", None)
            result = await handler(message) if handler is not None else None
            if message.get("type") in {"playback_done", "feedback_playback_done"}:
                # Start the silence clock only after the host's speech has
                # actually finished playing.
                source = (
                    "listener_feedback"
                    if message.get("type") == "feedback_playback_done" else "host_reply"
                )
                asyncio.create_task(self._agent.emit({
                    "type": "agent.event",
                    "event": {
                        "type": "bot_done", "session_id": self.sid,
                        "turn_seq": self._turn_seq, "source": source,
                    },
                }))
            return result

        async def close(self):
            self._agent.closing = True
            try:
                await super().close()
            finally:
                task = self._agent.proactive_task
                if task and not task.done():
                    task.cancel()
                if task:
                    await asyncio.gather(task, return_exceptions=True)
                self._agent.closed = True
                if _sessions.get(self.sid) is self._agent:
                    _sessions.pop(self.sid, None)
                async with self._agent.send_lock:
                    for socket in tuple(self._agent.sockets):
                        try:
                            await asyncio.wait_for(
                                socket.close(code=1000, reason="session ended"),
                                timeout=0.5,
                            )
                        except Exception:  # noqa: BLE001
                            pass
                    self._agent.sockets.clear()

    return DirectedSession


def validate_command(value: object, binding: AgentSession) -> dict:
    if not isinstance(value, dict) or value.get("type") not in {
        "agent.proactive_intent", "agent.action", "agent.shot_intent",
    }:
        raise ValueError("unsupported command")
    allowed = {"type", "command_id", "session_id", "epoch", "turn_seq", "expires_at_ms"}
    if value["type"] == "agent.proactive_intent":
        allowed |= {"intent", "topic", "intimacy", "constraints"}
        if value.get("intent") not in ALLOWED_INTENTS:
            raise ValueError("unknown intent")
        if value.get("intimacy", "warm") not in {"neutral", "warm", "playful", "affectionate"}:
            raise ValueError("unknown intimacy")
        if (not isinstance(value.get("constraints", []), list)
                or any(not isinstance(item, str) or len(item) > 160
                       for item in value.get("constraints", []))
                or len(value.get("constraints", [])) > 8):
            raise ValueError("invalid constraints")
        if not isinstance(value.get("topic", ""), str) or len(value.get("topic", "")) > 256:
            raise ValueError("invalid topic")
    elif value["type"] == "agent.action":
        allowed.add("action")
        if value.get("action") not in ACTION_PROMPTS:
            raise ValueError("unknown action")
    else:
        allowed |= {"preset", "reason"}
        agent_shot.validate(value)
    if set(value) - allowed:
        raise ValueError("unexpected fields")
    if value.get("session_id") != binding.sid or value.get("epoch") != binding.epoch:
        raise ValueError("session mismatch")
    if not isinstance(value.get("command_id"), str) or not 1 <= len(value["command_id"]) <= 128:
        raise ValueError("invalid command id")
    if not isinstance(value.get("turn_seq"), int) or not isinstance(value.get("expires_at_ms"), int):
        raise ValueError("invalid sequencing")
    now = _now_ms()
    if value["expires_at_ms"] < now or value["expires_at_ms"] > now + 30_000:
        raise ValueError("expired")
    return value


def validate_trace(value: object, binding: AgentSession) -> dict:
    """Validate an audit trace before forwarding it to the platform socket."""
    if not isinstance(value, dict) or value.get("type") != "agent.trace":
        raise ValueError("invalid trace")
    if value.get("session_id") != binding.sid or value.get("epoch") != binding.epoch:
        raise ValueError("session mismatch")
    trace = value.get("trace")
    if not isinstance(trace, dict) or len(trace) > 32:
        raise ValueError("invalid trace payload")
    encoded = json.dumps(trace, ensure_ascii=False, separators=(",", ":"))
    if len(encoded.encode("utf-8")) > 16 * 1024:
        raise ValueError("trace payload too large")
    return value


async def serve(websocket, sid: str, after: int = 0, *, starting: bool = False) -> None:
    binding = current(sid)
    if binding is None or binding.closing or binding.closed:
        await websocket.close(
            code=1013 if binding is None and starting else 1008,
            reason="session starting" if binding is None and starting else "session unavailable",
        )
        return
    await websocket.accept()
    if not await binding.attach_socket(websocket, after):
        return
    try:
        while True:
            try:
                value = json.loads(await websocket.receive_text())
                if binding.closing or binding.closed:
                    break
                if isinstance(value, dict) and value.get("type") == "agent.trace":
                    trace = validate_trace(value, binding)
                    await binding.session.send_json({
                        "type": "agent.trace", "session_id": binding.sid,
                        "epoch": binding.epoch, "turn_seq": binding.session._turn_seq,
                        "trace": trace["trace"],
                    })
                    continue
                command = validate_command(value, binding)
                if not binding.remember(command["command_id"]):
                    await binding.send(websocket, {
                        "type": "agent.command_result",
                        "command_id": command["command_id"],
                        "status": "duplicate",
                    })
                    continue
                if command["type"] == "agent.action":
                    reason = binding.action_reason(command["turn_seq"])
                elif command["type"] == "agent.proactive_intent":
                    reason = binding.proactive_reason(command["turn_seq"])
                else:
                    reason = binding.floor_reason(command["turn_seq"])
                if reason:
                    if reason == "visual_busy" and command["type"] == "agent.proactive_intent":
                        log.info("proactive blocked sid=%s visual=%s", binding.sid,
                                 json.dumps(binding.visual_diagnostics(), sort_keys=True))
                    await binding.emit({"type": "agent.trace", "state": "arbitrated",
                                        "command_id": command["command_id"], "result": "rejected",
                                        "reason": reason}, platform=True)
                    await binding.send(websocket, {
                        "type": "agent.command_result",
                        "command_id": command["command_id"],
                        "status": "rejected",
                        "reason": reason,
                    })
                    continue
                if command["type"] == "agent.action":
                    try:
                        await binding.action(command["action"])
                    except ValueError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        # A failed gesture must not tear down the director
                        # channel; report it like any other rejected command.
                        raise ValueError(f"avatar action failed: {exc}") from exc
                elif command["type"] == "agent.proactive_intent":
                    task = asyncio.create_task(binding.proactive(command))
                    binding.proactive_task = task
                    binding.session._reply_task = task
                    task.add_done_callback(_consume_proactive_exception)
                else:
                    live = getattr(binding.session, "_avatar_live", None)
                    if not binding.session._owns_live(live):
                        raise ValueError("avatar unavailable")

                    async def shot_status(payload):
                        await binding.emit(
                            {"type": "agent.event", "event": payload})

                    await agent_shot.command(
                        getattr(live, "live", live), command, shot_status)
                await binding.emit({"type": "agent.trace", "state": "arbitrated",
                                    "command_id": command["command_id"], "result": "accepted",
                                    "command_type": command["type"]}, platform=True)
                await binding.send(websocket, {
                    "type": "agent.command_result",
                    "command_id": command["command_id"],
                    "status": "accepted",
                })
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                await binding.send(websocket, {
                    "type": "agent.command_result",
                    "status": "rejected",
                    "reason": str(exc),
                })
    except WebSocketDisconnect:
        pass
    finally:
        binding.sockets.discard(websocket)


def _consume_proactive_exception(task: asyncio.Task) -> None:
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        log.error(
            "proactive task escaped its failure handler",
            exc_info=(type(exc), exc, exc.__traceback__),
        )
