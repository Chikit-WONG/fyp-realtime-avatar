"""One scripted voice message is one turn.

The console can play a ready-made clip into the session's microphone path
(`conversation.audio` → `/internal/ws` → `Session.on_audio`), which is the only
route that works on both transports. The clip is real speech with its own pauses
and the reference turn detector commits a turn after ~80 ms of silence, so one
message used to arrive as several turns: the host answered every fragment and
interrupted itself between them — the reference demo behaves exactly the same
way.

This shim, applied on top of the pinned Roadmap checkout (see AGENTS.md: the
submodule is never modified), lets the caller mark the frames of such a message.
While a marked message is arriving:

* the turn detector is told the user is still speaking, so the message holds the
  floor and no fragment is committed. The caller's own padding — the console
  sends 0.4 s of silence in front of the clip and 0.24 s behind it — is left
  unmarked. An explicit end command commits the finite clip if ordinary
  endpointing has not done so.
* that one turn is transcribed with the anti-hallucination heuristic relaxed.
  `whisper_asr._clean` drops any text of six words or more whose words average
  2.2 visible characters or fewer, which is true of ordinary Hindi sentences —
  the shipped `hi_15` sample lands on 2.0 — so a long clip would otherwise be
  discarded outright and the host would never answer it at all. Live Hindi
  turns now recover varied long sentences from that same false positive; short
  fragments and repeated noise remain filtered.

The speaker-lock bypass only applies to marked input frames.
"""
from __future__ import annotations

import contextvars
import asyncio
import time
import unicodedata
from typing import Any

#: How long a marker keeps the floor after the last marked frame. The caller
#: paces its frames 80 ms apart, so this covers three missed frames while the
#: silence behind the clip is still endpointed promptly.
HOLD_SEC = 0.25

#: Speech probability handed to the turn detector while a message holds the floor.
SPEECH_PROB = 1.0

_TRUSTED: contextvars.ContextVar[bool] = contextvars.ContextVar("dh_scripted_asr", default=False)
_SCRIPTED_AUDIO_TASK: contextvars.ContextVar[asyncio.Task | None] = contextvars.ContextVar(
    "dh_scripted_audio_task", default=None
)
_installed = False


def install() -> None:
    """Patch the reference session once, idempotently."""
    global _installed
    if _installed:
        return
    _installed = True
    from server.session import Session

    Session._dh_scripted_until = 0.0
    Session._dh_scripted_turn = False
    Session._dh_trusted = False
    Session._dh_trusted_token = None

    original_commit = Session._commit

    async def commit(self):
        if not self._dh_scripted_turn:
            return await original_commit(self)
        # The transcription of a scripted turn runs in a task created here, so it
        # inherits this context; the trust is dropped again on the way out.
        set_trusted(self, True)
        try:
            return await original_commit(self)
        finally:
            set_trusted(self, False)

    Session._commit = commit
    _patch_asr_gates()
    _patch_speaker_lock()


async def feed(session: Any, pcm: bytes) -> None:
    """Feed one marked frame of a scripted message into the session."""
    install()
    _open_turn(session)
    session._dh_scripted_until = time.monotonic() + HOLD_SEC
    token = _SCRIPTED_AUDIO_TASK.set(asyncio.current_task())
    try:
        await session.on_audio(pcm)
    finally:
        _SCRIPTED_AUDIO_TASK.reset(token)


async def finish(session: Any) -> bool:
    """Commit a complete injected clip without waiting for more microphone frames."""
    from server.turn.state_machine import Action, State

    session._dh_scripted_until = 0.0
    turn = getattr(session, "turn", None)
    if (
        not getattr(session, "_dh_scripted_turn", False)
        or not getattr(session, "_collecting", False)
        or turn is None
        or not turn.user_speaking
        or turn.state not in (State.LISTENING, State.ARMED)
    ):
        return False
    turn.last_reason = "scripted message complete"
    turn._commit([])
    try:
        await session._dispatch(Action.COMMIT)
    finally:
        session._dh_scripted_turn = False
    return True


def _patch_speaker_lock() -> None:
    from server.turn.speaker_lock import FirstSpeakerLock

    original_decide = FirstSpeakerLock.decide

    def decide(self, frame, vad_prob, speech_th):
        # Only the marked input frame bypasses enrollment and comparison. A task
        # spawned while processing it inherits context but cannot bypass later.
        task = _SCRIPTED_AUDIO_TASK.get()
        if task is not None and task is asyncio.current_task():
            return True, None
        return original_decide(self, frame, vad_prob, speech_th)

    FirstSpeakerLock.decide = decide


def set_trusted(session: Any, trusted: bool) -> None:
    if trusted == session._dh_trusted:
        return
    session._dh_trusted = trusted
    if trusted:
        session._dh_trusted_token = _TRUSTED.set(True)
        return
    token, session._dh_trusted_token = session._dh_trusted_token, None
    if token is not None:
        _TRUSTED.reset(token)


def _open_turn(session: Any) -> None:
    """Hold the floor for the marked frames of this session's pipeline.

    The reference session builds a new `OpenTurn` for every turn, so the wrapper
    is re-applied whenever the session's current turn is not the one already
    wrapped: the second — and every later — message of a session has to hold the
    floor exactly like the first one.
    """
    turn = getattr(session, "turn", None)
    if turn is None or getattr(session, "_dh_scripted_held", None) is turn:
        return
    session._dh_scripted_held = turn
    original = turn.on_frame

    def on_frame(vad_prob):
        scripted = time.monotonic() < session._dh_scripted_until
        was_speaking = turn.user_speaking
        actions = original(SPEECH_PROB if scripted else vad_prob)
        if not was_speaking and turn.user_speaking:
            # A turn just started: only a scripted one gets the relaxed transcript.
            session._dh_scripted_turn = scripted
        return actions

    turn.on_frame = on_frame


def _patch_asr_gates() -> None:
    from server.asr import whisper_asr

    if getattr(whisper_asr, "_dh_scripted_patched", False):
        return
    whisper_asr._dh_scripted_patched = True
    original_clean = whisper_asr._clean
    original_transcribe = whisper_asr._transcribe_sync

    def clean(text: str) -> str:
        cleaned = original_clean(text)
        if cleaned:
            return cleaned
        # Everything the upstream heuristic rejects stays rejected, except a whole
        # sentence: that is the short-word rule misfiring on real Hindi.
        if _TRUSTED.get() and len(text.split()) >= 6:
            return text.strip()
        return recover_short_hindi(text)

    def transcribe(wav, language: str, *, keep_short: bool = False, prompt: str = "") -> str:
        return original_transcribe(
            wav, language, keep_short=keep_short or _TRUSTED.get(), prompt=prompt,
        )

    whisper_asr._clean = clean
    whisper_asr._transcribe_sync = transcribe


def recover_short_hindi(text: str) -> str:
    """Retain varied Hindi sentences rejected by the generic short-word filter."""
    words = text.split()
    if len(words) < 6:
        return ""
    if len(words) >= 8 and len(set(words)) <= max(2, len(words) // 4):
        return ""
    hindi = sum(any("\u0900" <= char <= "\u097f" for char in word) for word in words)
    if hindi * 5 < len(words) * 4:
        return ""
    visible = [sum(not unicodedata.category(char).startswith("M") for char in word) for word in words]
    return text.strip() if any(length >= 3 for length in visible) else ""
