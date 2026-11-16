"""Optionally shrink how much idle video LiveAct generates ahead of the picture.

`AvatarLive` keeps a rolling silence feed so the persistent run always has
something to generate: the target is ``video_sec + IDLE_AHEAD_SEC`` with a cap
of ``IDLE_MAX_AHEAD_SEC``, which for the deployed ``1,2,4`` schedule is the
class default 2.0 s / 2.4 s (`_apply_chunk_schedule` returns early when the
steady stage is 4 latents, so nothing overrides them).

When a reply starts, the engine truncates that queued idle again
(`truncated audio (idle-tail-exact)`), so up to ~2 s of idle generation is work
the GPU did and then threw away — while the same GPU is what makes the first
speech chunk late (measured on gpu1: chunk intervals p50 622 ms but 18% over
the 800 ms real-time budget, GPU0 at 90-99%, and the same reply spanning
3.4-6.9 s).

`DH_LIVEACT_IDLE_AHEAD_SEC` (seconds, 0 = off) clamps that window. This is an
*experiment*: it is the first thing to try when replies feel stretched, and it
is off unless the deployment asks for it, because too small a window can starve
the worker and stop the picture instead.
"""
from __future__ import annotations

import logging
import os
from functools import wraps

log = logging.getLogger("engine.idle_ahead")

_installed = False


def _cap() -> float:
    raw = os.environ.get("DH_LIVEACT_IDLE_AHEAD_SEC", "").strip()
    if not raw:
        return 0.0
    try:
        value = float(raw)
    except ValueError:
        return 0.0
    return value if value > 0 else 0.0


def _raise_enabled() -> bool:
    """``DH_LIVEACT_IDLE_AHEAD_RAISE=1`` lets the cap also raise the window.

    The default semantic is a clamp because the class default (2.0 s of idle
    video ahead, 2.4 s max) is what production ran with.  With the streamed
    step-0 pipeline the worker is faster than realtime, so feeding further
    ahead converts idle GPU slack into buffer instead of throwing generated
    idle away at every turn start.
    """
    return os.environ.get("DH_LIVEACT_IDLE_AHEAD_RAISE", "0") == "1"


def _window(current: float, value: float) -> float:
    return value if _raise_enabled() else min(current, value)


def install(cap: float | None = None) -> float:
    """Clamp the idle-ahead window; returns the clamp in seconds (0 = off)."""
    global _installed
    value = _cap() if cap is None else max(0.0, float(cap))
    if value <= 0:
        return 0.0
    from server.avatar.live import AvatarLive

    def apply(cls) -> None:
        stage = float(getattr(cls, "STEADY_CHUNK_SEC", 0.80) or 0.80)
        cls.IDLE_AHEAD_SEC = _window(float(getattr(cls, "IDLE_AHEAD_SEC", value)), value)
        cls.IDLE_MAX_AHEAD_SEC = cls.IDLE_AHEAD_SEC + stage

    if not _installed:
        _installed = True
        original = AvatarLive._apply_chunk_schedule

        @wraps(original)
        def _apply_chunk_schedule(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            # Cover the case where a non-4 steady stage sets the instance fields.
            want = _cap()
            if want > 0:
                stage = float(getattr(self, "STEADY_CHUNK_SEC", 0.80) or 0.80)
                self.IDLE_AHEAD_SEC = _window(float(getattr(self, "IDLE_AHEAD_SEC", want)), want)
                self.IDLE_MAX_AHEAD_SEC = self.IDLE_AHEAD_SEC + stage
            return result

        AvatarLive._apply_chunk_schedule = _apply_chunk_schedule
    apply(AvatarLive)
    log.info("liveact idle ahead clamped to %.2fs (max %.2fs)",
             AvatarLive.IDLE_AHEAD_SEC, AvatarLive.IDLE_MAX_AHEAD_SEC)
    return value
