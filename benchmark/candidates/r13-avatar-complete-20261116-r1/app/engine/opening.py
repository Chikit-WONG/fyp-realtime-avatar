"""Opening-session semantics layered on top of the Roadmap session.

The platform uses ``avatar_test`` as its direct-TTS greeting path. That path
predates the conversational turn state machine, so it has no reply task and
does not touch chat history. This adapter gives the opening one clear meaning:
it owns the floor while pending, yields to user speech, and contributes one
assistant history entry only after playback actually completes.
"""
from __future__ import annotations

import asyncio
import logging
import time

from server.turn.state_machine import Action

log = logging.getLogger("engine.opening")

_seen: dict[tuple[str, str], float] = {}
_SEEN_TTL_SEC = 24 * 60 * 60
_SEEN_MAX = 1024


def claim_greeting(session_id: str, command_id: str) -> bool:
    """Make greeting delivery idempotent for a platform session/command pair."""
    now = time.monotonic()
    for key, created in tuple(_seen.items()):
        if now - created <= _SEEN_TTL_SEC:
            break
        _seen.pop(key, None)
    key = (session_id, command_id)
    if key in _seen:
        return False
    if len(_seen) >= _SEEN_MAX:
        _seen.pop(next(iter(_seen)), None)
    _seen[key] = now
    return True


def release_pending_greeting(session, command_id):
    """Allow retry only when this command has not started or yielded to speech."""
    current = getattr(session, "_dh_greeting_command", None)
    if current == command_id and (
        getattr(session, "_dh_greeting_started", False)
        or getattr(session, "_dh_greeting_interrupted", False)
    ):
        return
    _seen.pop((session.sid, command_id), None)


async def _cancel_direct_speech(session) -> None:
    task = getattr(session, "_avatar_task", None)
    if task is None:
        return
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    if getattr(session, "_avatar_task", None) is task:
        session._avatar_task = None


def wrap_session(base):
    """Wrap a Roadmap Session with opening floor and history semantics."""

    class OpeningSession(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._dh_greeting_text = ""
            self._dh_greeting_interrupted = False
            self._dh_greeting_command = None
            self._dh_greeting_started = False

        async def send_json(self, message):
            # Direct TTS errors are reported by upstream rather than raised to
            # on_control. Do not make a never-started greeting unretryable.
            if self._dh_greeting_command is not None:
                if message.get("type") == "avatar_audio_start":
                    self._dh_greeting_started = True
                elif message.get("type") == "avatar_error":
                    release_pending_greeting(self, self._dh_greeting_command)
                    if not self._dh_greeting_started:
                        self._dh_greeting_text = ""
            return await super().send_json(message)

        async def close(self):
            try:
                return await super().close()
            finally:
                if self._dh_greeting_command is not None:
                    release_pending_greeting(self, self._dh_greeting_command)

        def _greeting_busy(self) -> bool:
            task = getattr(self, "_avatar_task", None)
            return bool(task is not None and not task.done())

        async def _dispatch(self, action):
            if action in {Action.INTERRUPT, Action.USER_SPEECH_START}:
                if self._greeting_busy() or self._dh_greeting_text:
                    self._dh_greeting_interrupted = True
                    log.info("[%s] opening yielded to user speech", self.sid)
                    await _cancel_direct_speech(self)
            return await super()._dispatch(action)

        async def on_control(self, message):
            kind = message.get("type")
            text = (message.get("text") or "").strip()
            if kind in {"avatar_stop", "reset", "set_persona", "set_voice", "text"}:
                self._dh_greeting_interrupted = True
            if kind == "avatar_test":
                self._dh_greeting_command = message.get("command_id")
                self._dh_greeting_started = False
                self._dh_greeting_interrupted = False
            result = await super().on_control(message)
            if kind == "avatar_test" and text and self._greeting_busy():
                self._dh_greeting_text = text
                self._dh_greeting_interrupted = False
            elif kind == "playback_done" and self._dh_greeting_text:
                if not self._dh_greeting_interrupted:
                    last = self.history[-1] if self.history else None
                    if not (
                        last
                        and last.get("role") == "assistant"
                        and last.get("content") == self._dh_greeting_text
                    ):
                        self.history.append({
                            "role": "assistant",
                            "content": self._dh_greeting_text,
                        })
                        log.info("[%s] opening added to conversation history", self.sid)
                self._dh_greeting_text = ""
                self._dh_greeting_interrupted = False
            return result

    return OpeningSession
