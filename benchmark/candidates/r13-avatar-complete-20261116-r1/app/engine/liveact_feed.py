"""Keep a burst opening short without shrinking the steady speech gate.

`LIVEACT_TURN_CHUNK_BURST=1` switches the opening stage to 2 latents (0.4 s)
and, in the same call, makes `AvatarLive._speech_real_min_sec()` return that
stage. Two things follow: the session hands TTS audio to LiveAct in 0.4 s
pieces (`server/session.py::feed_live` computes `target_bytes` from this value)
and the tail-repeat pad may only cover 0.4 s of right context, because
`_speech_admit_sec()` is `stage + RIGHT_CTX_SEC`.

Measured on gpu1 (zh/01, microphone path, four turns per arm): that arm did
reach the first frame 0.28 s earlier, but the *whole reply* went from 3.4 s to
7.3 s with 700 ms gaps, while the short reply in the same session was
unchanged. The suspicion is the feeding/admit rhythm (0.4 s pieces against a
still-4-latent steady stage) rather than the shape switch itself.

`DH_LIVEACT_BURST_KEEP_REAL_MIN=1` decouples the two: the visible opening stage
stays short, but the real-audio requirement stays
``max(stage, LIVEACT_SPEECH_REAL_MIN_SEC)`` exactly as when no burst is armed.
It is off by default and changes nothing unless the burst is enabled.

`DH_LIVEACT_BURST_FIRST_STAGE_ONLY=1` attacks the same problem from the other
side. `_speech_first_stage_sec()` feeds both `_speech_admit_sec()` and the
visible stage, and with the burst armed it returns the short stage for the whole
turn: every steady stage is then admitted with 0.8 s of audio instead of the
1.2 s it needs, and the session keeps feeding 0.4 s pieces. Narrowing the short
stage to the turn's opening chunk (before any real PCM has been appended) keeps
the steady stage at `STEADY_CHUNK_SEC` while the opening still costs one DiT
step instead of two. Measured on gpu2 (2026-10-09, real 4 s recording, ABAB
n=16): `commit→first chunk` 789-1143 ms (median ~980) without it versus
556-787 ms (median ~690) with it, and the video frame interval stayed at
p50 50 ms with no gap over 200 ms.
"""
from __future__ import annotations

import logging
import os
from functools import wraps

log = logging.getLogger("engine.liveact_feed")

_keep_real_min_installed = False
_first_stage_installed = False
_pause_burst_installed = False
_short_schedule_installed = False


def _flag(name: str) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _install_short_schedule_gate() -> bool:
    """A continuous two-latent stage needs 400ms of real PCM, not 800ms."""
    global _short_schedule_installed
    if os.environ.get("LIVEACT_CHUNK_SCHEDULE", "").strip() != "1,2":
        return False
    if _short_schedule_installed:
        return True
    from server.avatar.live import AvatarLive
    original = AvatarLive._speech_real_min_sec

    @wraps(original)
    def real_min(self):
        if getattr(getattr(self, "client", None), "chunk_schedule", "") == "1,2" and not enabled():
            # Applies to both the opening and subsequent visible stages.
            # Keep the complete stage real; only right context may be padded.
            return self._speech_first_stage_sec()
        return original(self)

    AvatarLive._speech_real_min_sec = real_min
    _short_schedule_installed = True
    log.info("liveact continuous 1,2 uses a full-stage real PCM gate")
    return True


def enabled() -> bool:
    return _flag("DH_LIVEACT_BURST_KEEP_REAL_MIN")


def first_stage_only() -> bool:
    return _flag("DH_LIVEACT_BURST_FIRST_STAGE_ONLY")


def opening_real_min_sec(live) -> float:
    """Read the next opening's gate without inheriting the previous turn."""
    if (first_stage_only() and not enabled()
            and getattr(live, "_burst_enabled", lambda: False)()):
        return live._chunk_burst_pattern()[0] * 4 / live.fps
    return live._speech_real_min_sec()


def _install_keep_real_min() -> bool:
    """Patch `_speech_real_min_sec`; returns True when the shim is active."""
    global _keep_real_min_installed
    if not enabled():
        return False
    if _keep_real_min_installed:
        return True
    from server.avatar.live import AvatarLive

    original = AvatarLive._speech_real_min_sec

    @wraps(original)
    def _speech_real_min_sec(self) -> float:
        stage = self._speech_first_stage_sec()
        raw = os.environ.get("LIVEACT_SPEECH_REAL_MIN_SEC", "").strip()
        if not raw:
            return stage
        return max(stage, max(0.08, float(raw)))

    AvatarLive._speech_real_min_sec = _speech_real_min_sec
    _keep_real_min_installed = True
    log.info("liveact burst keeps the configured real-audio minimum")
    return True


def _install_first_stage_only() -> bool:
    """Narrow the burst stage to the opening chunk; True when active."""
    global _first_stage_installed
    if not first_stage_only():
        return False
    if _first_stage_installed:
        return True
    from server.avatar.live import AvatarLive

    original = AvatarLive._speech_first_stage_sec

    @wraps(original)
    def _speech_first_stage_sec(self) -> float:
        turn = getattr(self, "turn", None)
        if turn is not None and getattr(turn, "first_chunk_at", 0.0):
            # The opening chunk has been emitted, so the steady stage is back.
            # Keying on `real_end_sec` instead would break as soon as anything
            # pre-fed the turn (spec_open): the pad/admit window for the opening
            # chunk would fall back to 0.8 s and give back the burst saving.
            return float(getattr(self, "STEADY_CHUNK_SEC", 0.80) or 0.80)
        return original(self)

    AvatarLive._speech_first_stage_sec = _speech_first_stage_sec
    _first_stage_installed = True
    log.info("liveact burst applies to the opening chunk only")
    return True


def _install_pause_burst() -> bool:
    """Return listening chunks to steady size once a user pause is armed."""
    global _pause_burst_installed
    if not _flag("DH_LIVEACT_PAUSE_BURST"):
        return False
    if _pause_burst_installed:
        return True
    from server.session import Session
    from server.turn.state_machine import Action, State

    original = Session._dispatch

    @wraps(original)
    async def _dispatch(self, action):
        if (action == Action.REQUEST_EOT_CHECK and self.turn.state == State.ARMED
                and not getattr(self, "_dh_pause_burst", False)):
            live = getattr(self, "_avatar_live", None)
            if self._owns_live(live):
                try:
                    await live.set_user_speech_burst(False)
                    self._dh_pause_burst = True
                except Exception as exc:  # noqa: BLE001
                    log.warning("listen burst pause failed: %s", exc)
        elif action == Action.USER_SPEECH_RESUME and getattr(self, "_dh_pause_burst", False):
            self._dh_pause_burst = False
            result = await original(self, action)
            self._start_listen_burst()
            return result
        elif action in {Action.USER_SPEECH_START, Action.COMMIT, Action.INTERRUPT}:
            self._dh_pause_burst = False
        return await original(self, action)

    Session._dispatch = _dispatch
    _pause_burst_installed = True
    log.info("liveact listen burst stops when the user pause is armed")
    return True


def install() -> bool:
    """Install every enabled shim; returns True when at least one is active."""
    kept = _install_keep_real_min()
    narrowed = _install_first_stage_only()
    paused = _install_pause_burst()
    listen = _install_listen_chunk_size()
    short = _install_short_schedule_gate()
    if kept and narrowed:
        # `_speech_real_min_sec` raises the opening stage back to
        # LIVEACT_SPEECH_REAL_MIN_SEC (0.80), which is exactly the wait the
        # short opening is supposed to remove: that combination measures like
        # today's deployment. Docs: AGENTS.md, "开场块".
        log.warning(
            "liveact burst: DH_LIVEACT_BURST_KEEP_REAL_MIN and "
            "DH_LIVEACT_BURST_FIRST_STAGE_ONLY are both on; the opening chunk "
            "waits for LIVEACT_SPEECH_REAL_MIN_SEC again and the burst saves "
            "nothing. Turn DH_LIVEACT_BURST_KEEP_REAL_MIN off."
        )
    return kept or narrowed or paused or short or listen


def _install_listen_chunk_size() -> bool:
    """Optionally widen the "user is speaking" pre-arm chunks.

    ``AvatarLive.LISTEN_BURST`` defaults to (2, 2): 0.4 s of listening video per
    request.  A two-latent stage costs 410-490 ms for 400 ms of video, i.e. it
    drifts behind realtime, so a long utterance drains the picture buffer.  A
    four-latent stage runs at ~1.19x and keeps up, at the cost of a coarser
    in-flight chunk when speech starts.  Off unless ``DH_LIVEACT_LISTEN_CHUNKS``
    asks for it.
    """
    raw = os.environ.get("DH_LIVEACT_LISTEN_CHUNKS", "").strip()
    if not raw:
        return False
    try:
        size = int(raw)
    except ValueError:
        log.warning("DH_LIVEACT_LISTEN_CHUNKS=%r is not an integer", raw)
        return False
    if size <= 0 or size == 2:
        return False
    from server.avatar.live import AvatarLive

    AvatarLive.LISTEN_BURST = (size, size)
    AvatarLive.LISTEN_BURST_PERIOD_SEC = size * 0.20
    log.info("liveact listen chunks -> %s (period %.2fs)", (size, size),
             AvatarLive.LISTEN_BURST_PERIOD_SEC)
    return True
