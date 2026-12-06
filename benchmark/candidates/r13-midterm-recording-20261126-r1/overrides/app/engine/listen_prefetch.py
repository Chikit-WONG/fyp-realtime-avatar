"""Prepare listening video while the reply audio is still draining.

LiveAct generation and browser/Agora presentation use separate clocks.  The
reply is fully fed before the viewer has heard its tail, so waiting for
``playback_done`` before switching to ``LISTEN_PROMPT`` leaves the first visible
listening frames one or more generation stages behind.  This runtime adapter
switches the worker as soon as all real speech has entered the generation
pipeline, while keeping the session and director floor in SPEAKING until
playback has drained.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

log = logging.getLogger("engine.listen_prefetch")

_installed = False


def enabled() -> bool:
    raw = os.getenv("DH_LISTEN_PREFETCH", "1")
    return (raw or "1").strip().lower() not in {"0", "false", "no", "off", ""}


def _timeout() -> float:
    try:
        return max(0.5, float(os.getenv("DH_LISTEN_PREFETCH_TIMEOUT_SEC", "15")))
    except ValueError:
        return 15.0


def _transition_lead(live) -> float:
    """Start the listening prompt before the final speech context is decoded."""
    default = max(0.0, float(getattr(live, "RIGHT_CTX_SEC", 0.0) or 0.0))
    try:
        return max(0.0, float(os.getenv("DH_LISTEN_PREFETCH_LEAD_SEC", "") or default))
    except ValueError:
        return default


def _valid(live, turn) -> bool:
    return bool(
        getattr(live, "turn", None) is turn
        and getattr(turn, "ended", False)
        and not getattr(turn, "aborted", False)
        and getattr(live, "alive", False)
        and not getattr(live, "_closed", False)
    )


async def _cancel(live, *, clear_ready: bool = True) -> None:
    task = getattr(live, "_dh_listen_prefetch_task", None)
    live._dh_listen_prefetch_task = None
    live._dh_listen_prefetch_turn = None
    if clear_ready:
        live._dh_listen_prefetch_ready_for = None
    if task is not None and task is not asyncio.current_task() and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def _switch_after_tail(live, turn) -> None:
    """Switch once real speech can no longer enter an unmaterialized stage."""
    from . import avatar_scene

    lock = getattr(live, "_dh_listen_prefetch_lock", None)
    if lock is None:
        lock = live._dh_listen_prefetch_lock = asyncio.Lock()
    deadline = time.monotonic() + _timeout()
    frame_sec = 1.0 / max(1, int(getattr(live, "fps", 20) or 20))
    consumed_ahead = max(0.0, float(getattr(live, "CONSUMED_AHEAD_SEC", 0.0) or 0.0))
    transition_lead = _transition_lead(live)
    target = max(float(getattr(turn, "offset_sec", 0.0)),
                 float(getattr(turn, "real_end_sec", 0.0)))
    switched = False
    try:
        while _valid(live, turn) and time.monotonic() < deadline:
            generated = float(getattr(live, "video_frames", 0)) / max(
                1, int(getattr(live, "fps", 20) or 20))
            # CONSUMED_AHEAD_SEC is the audio already read by the stage in VAE
            # plus the stage in WAN. Once that frontier passes the real speech
            # end, every unmaterialized frame is listening audio even though the
            # final visible speech frame has not reached the frame stream yet.
            # Prompt changes affect work that has not entered the WAN/VAE
            # pipeline yet.  Switching only after the consumed frontier has
            # passed the PCM end leaves one right-context window of speaking
            # prompt after sound is gone.  Move the prompt one right-context
            # window earlier: real speech audio still drives its own mouth,
            # while the following silence is already generated as listening.
            if generated + consumed_ahead + frame_sec >= target - transition_lead:
                before = getattr(live, "_prompt", None)
                expected = avatar_scene.compose(live, live.LISTEN_PROMPT)
                if before != expected:
                    await live.reset_listen_prompt(delay=0.0, force=True)
                if getattr(live, "_prompt", None) == expected:
                    switched = True
                    await live._keep_idle_audio(force=True)
                    break
            await asyncio.sleep(0.04)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - playback completion remains the fallback
        log.warning(
            "[%s] listening prefetch failed: %s",
            getattr(live, "sid", "?"), exc,
        )
    if switched and _valid(live, turn):
        async with lock:
            if _valid(live, turn):
                live._dh_listen_prefetch_ready_for = turn
                log.info(
                    "[%s] listening prefetch switched before the speech tail finished "
                    "(speech_end=%.2fs generated=%.2fs consumed=%.2fs lead=%.2fs reset_requested=%s)",
                    getattr(live, "sid", "?"),
                    target,
                    float(getattr(live, "video_frames", 0)) / max(
                        1, int(getattr(live, "fps", 20) or 20)),
                    generated + consumed_ahead,
                    transition_lead,
                    before != expected,
                )
        return
    if _valid(live, turn):
        log.info(
            "[%s] listening prefetch deferred to playback_done "
            "(speech_end=%.2fs generated=%.2fs consumed=%.2fs)",
            getattr(live, "sid", "?"),
            target,
            float(getattr(live, "video_frames", 0)) / max(
                1, int(getattr(live, "fps", 20) or 20)),
            float(getattr(live, "video_frames", 0)) / max(
                1, int(getattr(live, "fps", 20) or 20)) + consumed_ahead,
        )


def _start(live, turn) -> None:
    current = getattr(live, "_dh_listen_prefetch_turn", None)
    task = getattr(live, "_dh_listen_prefetch_task", None)
    if current is turn and task is not None and not task.done():
        return
    live._dh_listen_prefetch_turn = turn
    live._dh_listen_prefetch_ready_for = None
    live._dh_listen_prefetch_task = asyncio.create_task(_switch_after_tail(live, turn))


def install() -> bool:
    global _installed
    if not enabled():
        log.info("listening prefetch off; listening starts after playback_done")
        return False
    if _installed:
        return True

    from server.avatar.live import AvatarLive
    from . import listen_style

    _installed = True
    original_begin = AvatarLive.begin_turn
    original_end = AvatarLive.end_turn
    original_start = AvatarLive._start_playback
    original_resume = AvatarLive.resume_idle
    original_interrupt = AvatarLive.interrupt
    original_detach = AvatarLive.detach_session
    original_close = AvatarLive.close
    original_idle = listen_style._idle

    async def begin_turn(self, *args, **kwargs):
        await _cancel(self)
        self._dh_playback_pending = None
        self._dh_playback_started_for = None
        return await original_begin(self, *args, **kwargs)

    async def end_turn(self, *args, **kwargs):
        turn = getattr(self, "turn", None)
        if turn is not None and getattr(self, "_dh_playback_started_for", None) is turn:
            self._dh_playback_pending = turn
        else:
            self._dh_playback_pending = None
        try:
            result = await original_end(self, *args, **kwargs)
        except BaseException:
            self._dh_playback_pending = None
            raise
        if turn is not None and _valid(self, turn):
            _start(self, turn)
        else:
            self._dh_playback_pending = None
        return result

    async def start_playback(self, turn):
        if getattr(self, "turn", None) is turn and not getattr(turn, "aborted", False):
            self._dh_playback_started_for = turn
        if _valid(self, turn):
            self._dh_playback_pending = turn
            _start(self, turn)
        elif getattr(self, "turn", None) is turn and not getattr(turn, "aborted", False):
            # Playback normally opens while TTS is still arriving. The idle
            # prefetch starts only after end_turn marks the real-speech tail.
            self._dh_playback_pending = turn
        return await original_start(self, turn)

    async def resume_idle(self, *args, **kwargs):
        await _cancel(self, clear_ready=False)
        self._dh_playback_pending = None
        self._dh_playback_started_for = None
        try:
            return await original_resume(self, *args, **kwargs)
        finally:
            self._dh_listen_prefetch_ready_for = None
            self._dh_listen_prefetch_turn = None

    async def interrupt(self, *args, **kwargs):
        await _cancel(self)
        self._dh_playback_pending = None
        self._dh_playback_started_for = None
        return await original_interrupt(self, *args, **kwargs)

    async def close(self, *args, **kwargs):
        await _cancel(self)
        self._dh_playback_pending = None
        self._dh_playback_started_for = None
        return await original_close(self, *args, **kwargs)

    async def detach_session(self, sid):
        if getattr(self, "sid", None) == sid:
            await _cancel(self)
            self._dh_playback_pending = None
            self._dh_playback_started_for = None
        return await original_detach(self, sid)

    def idle(live) -> bool:
        if getattr(live, "_dh_playback_pending", None) is not None:
            return False
        return original_idle(live)

    AvatarLive.begin_turn = begin_turn
    AvatarLive.end_turn = end_turn
    AvatarLive._start_playback = start_playback
    AvatarLive.resume_idle = resume_idle
    AvatarLive.interrupt = interrupt
    AvatarLive.detach_session = detach_session
    AvatarLive.close = close
    listen_style._idle = idle
    log.info("listening prefetch on: generate the listening tail before playback ends")
    return True
