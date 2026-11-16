"""Track completed media playback without changing the Roadmap checkout."""
from __future__ import annotations

import logging
import math

log = logging.getLogger("engine.playback_lifecycle")

_installed = False


def _mark_finished(session, before_open: int, turn) -> None:
    # _finish_playback closes the playback lease only after accepting a real
    # playback_done (or its bounded fallback). An early playback_done leaves the
    # lease open and must not mark the turn finished.
    if not before_open or getattr(session, "_open_playback_id", 0):
        return
    live = getattr(session, "_avatar_live", None)
    if live is None or getattr(live, "turn", None) is not turn:
        return
    turn._dh_playback_finished = True


def mark_feedback_finished(session) -> bool:
    """Accept the auxiliary finisher, never a queued/held feedback opening."""
    listener = getattr(session, '_listener', None)
    live = getattr(listener, 'live', None)
    turn = getattr(listener, 'last_media_turn', None)
    transport = getattr(session, 'ws', None)
    video = getattr(transport, 'video', None)
    audio = getattr(transport, 'audio', None)
    queued = getattr(audio, 'queued', None)
    owns = getattr(session, '_owns_live', None)
    if (not getattr(listener, 'media_active', False) or live is None or turn is None
            or not callable(owns) or not owns(live) or live.turn is not turn
            or not getattr(turn, 'ended', False) or getattr(turn, 'aborted', False)
            or not getattr(transport, '_feedback', False)
            or not getattr(transport, '_bot_done', False)
            or getattr(transport, '_held', None)
            or video is None or video.awaiting_epoch or video._display != 'listen'
            or type(queued) not in (int, float) or not math.isfinite(queued)
            or not 0 <= queued <= .04):
        return False
    task = getattr(turn, 'playback_task', None)
    if task is None or not task.done():
        return False
    # fed_sec can now contain seconds of ordinary listening prefill. Use the
    # same completion marker as a formal reply instead of cutting it again.
    turn._dh_playback_finished = True
    return True


def install() -> bool:
    """Treat accepted media completion as authoritative over prefetched audio."""
    global _installed
    if _installed:
        return True

    from server.avatar.live import AvatarLive
    from server.session import Session

    original_finish = Session._finish_playback
    original_unplayed = AvatarLive._turn_has_unplayed_speech

    async def finish_playback(self, *args, **kwargs):
        before_open = int(getattr(self, "_open_playback_id", 0))
        live = getattr(self, "_avatar_live", None)
        turn = getattr(live, "turn", None)
        result = await original_finish(self, *args, **kwargs)
        _mark_finished(self, before_open, turn)
        return result

    def turn_has_unplayed_speech(self) -> bool:
        # fed_sec includes continuously prefetched idle/listening audio after a
        # reply. Once playback_done has been accepted, that lead is not speech
        # that the browser can still hear.
        if getattr(self.turn, "_dh_playback_finished", False):
            return False
        return original_unplayed(self)

    Session._finish_playback = finish_playback
    AvatarLive._turn_has_unplayed_speech = turn_has_unplayed_speech
    _installed = True
    log.info("playback lifecycle guard installed")
    return True
