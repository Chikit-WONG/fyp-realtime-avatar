"""Bound how many speculative LLM+TTS drafts one utterance pays for.

The Chinese endpoint arm runs the LLM and pre-synthesizes the first sentence as
soon as a pause looks final, which is what hides the LLM and TTS behind the turn
floor. It re-arms on every *changed* transcript, and the transcripts grow during
a pause: measured on gpu2 (2026-10-16, four DuplexConv clips in one session)
`zh draft llm+tts` launched **10-11 times for 4-5 commits**, i.e. ~2.3 LLM+TTS
runs per turn while only the last one is used.

Every one of those runs is a burst on GPU 1, and GPU 1's bursts are exactly what
makes the renderer slow down while the avatar is producing frames: the same
session's worker timings show `pipeline_vae_sr` at 98.2 ms inside those windows
against 48.3 ms outside (+103%), while the stage budget is 400 ms and the
pipeline has ~1 ms of slack. Cutting the redundant runs is therefore a
contention fix, not just tidiness.

What the gate does *not* change: the transcript, the commit, the reply path, the
draft text, whether TTS is arming. It only declines to start a draft that is
armed while the pause is still short (the one that gets superseded a moment
later) or less than the minimum interval after the previous draft. The draft
that matters — the one armed late in the pause, with the floor's remaining time
still covering the LLM plus the first sentence — passes as before.
"""
from __future__ import annotations

from functools import wraps
import logging
import os
import time

from .turn_endpoint import floor_ms

SHORT_PAUSE_MS = 400
MIN_INTERVAL_MS = 300

log = logging.getLogger("engine.draft_gate")
_installed = False


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(0, int(float(raw)))
    except ValueError:
        return default


def paused_ms(session) -> float:
    """Silence the endpoint has counted so far, or 0 when it is not collecting."""
    turn = getattr(session, "turn", None)
    if turn is None:
        return 0.0
    return float(getattr(turn, "silence_ms", 0) or 0.0)


def minimum_pause_ms(session) -> float:
    """How long the pause has to be before arming a draft is worth it.

    Long enough that the draft is not superseded a moment later, but never
    longer than the pause the commit itself waits for: a session whose floor has
    decayed to its minimum (a speaker of short complete sentences) commits after
    a few hundred ms, so a flat threshold would refuse *every* draft and quietly
    switch the speculation off. The gate therefore leaves the draft the same
    `SHORT_PAUSE_MS` of lead, and gives up gating entirely when the floor is too
    short to leave it.
    """
    turn = getattr(session, "turn", None)
    cfg = getattr(turn, "cfg", None)
    if cfg is None:
        return float(SHORT_PAUSE_MS)
    try:
        floor = float(floor_ms(cfg))
    except Exception:  # noqa: BLE001 - a turn without floor state is not gated
        return float(SHORT_PAUSE_MS)
    return max(0.0, min(float(SHORT_PAUSE_MS), floor - float(SHORT_PAUSE_MS)))


def allowed(session) -> bool:
    """May this draft start? Long pauses and the first draft of a pause do."""
    short_pause = _env_int("DH_DRAFT_MIN_PAUSE_MS", SHORT_PAUSE_MS)
    interval = _env_int("DH_DRAFT_MIN_INTERVAL_MS", MIN_INTERVAL_MS)
    if not short_pause and not interval:
        return True
    if short_pause:
        # `_env_int` wins when an operator pins the threshold; otherwise it
        # follows the session floor.
        minimum = float(short_pause) if os.environ.get("DH_DRAFT_MIN_PAUSE_MS", "").strip() \
            else minimum_pause_ms(session)
        if paused_ms(session) < minimum:
            return False
    if interval:
        now = time.monotonic()
        last = float(getattr(session, "_dh_draft_at", 0.0) or 0.0)
        if last and (now - last) * 1000.0 < interval:
            return False
        session._dh_draft_at = now
    return True


def install() -> None:
    """Patch the endpoint's draft arming once (`DH_DRAFT_MIN_PAUSE_MS=0` opts out)."""
    global _installed
    if _installed:
        return
    if not _env_int("DH_DRAFT_MIN_PAUSE_MS", SHORT_PAUSE_MS) and not _env_int(
            "DH_DRAFT_MIN_INTERVAL_MS", MIN_INTERVAL_MS):
        return
    from server.session import Session

    original = Session._arm_zh_draft

    @wraps(original)
    async def _arm_zh_draft(self, text, turn_metrics, speech_at):
        if not allowed(self):
            log.debug("[%s] draft gate: pause=%dms, keeping the burst for later",
                      getattr(self, "sid", "?"), round(paused_ms(self)))
            return None
        return await original(self, text, turn_metrics, speech_at)

    Session._arm_zh_draft = _arm_zh_draft
    _installed = True
    log.info("draft gate installed (min pause %dms, min interval %dms)",
             _env_int("DH_DRAFT_MIN_PAUSE_MS", SHORT_PAUSE_MS),
             _env_int("DH_DRAFT_MIN_INTERVAL_MS", MIN_INTERVAL_MS))
