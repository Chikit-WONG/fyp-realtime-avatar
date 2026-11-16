"""Test-only gateway bootstrap: observe idle feed without changing admission."""
from functools import wraps
import sys
import time

sys.path.insert(0, '/app')
import engine.app  # Install production adapters before wrapping their boundaries.
from engine import av_trace
from engine.media import AvatarVideoTrack
from trace_frame_discard import install as install_discard_trace
from server.avatar.live import AvatarLive
from server.avatar.liveact_client import LiveActClient
import uvicorn


def state(live):
    pacer = getattr(live, '_dh_idle_pacer', None)
    video = getattr(pacer, 'video', None)
    return dict(run=live.run_id, sid=live.sid, fed_sec=live.fed_sec,
                generated_sec=live.video_frames / live.fps,
                ahead_sec=live.IDLE_AHEAD_SEC, max_ahead_sec=live.IDLE_MAX_AHEAD_SEC,
                speaking=live._speaking(), paused=live._idle_paused(),
                continuous=getattr(video, '_continuous_handoff', None),
                idle_budget_sec=video.idle_budget_sec() if video else None,
                feed_locked=live._feed_lock.locked(),
                pace_t0=live._pace_t0, pace_video0=live._pace_video0)


original_keep = AvatarLive._keep_idle_audio
original_append = AvatarLive._append_locked
original_truncate = LiveActClient.truncate_audio
original_video_begin = AvatarVideoTrack.begin_turn


@wraps(original_keep)
async def keep(live, *args, **kwargs):
    at = time.monotonic()
    av_trace.event('idle_feed_enter', **state(live))
    try:
        return await original_keep(live, *args, **kwargs)
    finally:
        av_trace.event('idle_feed_exit', elapsed_ms=(time.monotonic() - at) * 1000, **state(live))


@wraps(original_append)
async def append(live, pcm, *args, **kwargs):
    at = time.monotonic()
    av_trace.event('pcm_append_enter', samples=len(pcm) // 2, **state(live))
    try:
        return await original_append(live, pcm, *args, **kwargs)
    finally:
        av_trace.event('pcm_append_exit', elapsed_ms=(time.monotonic() - at) * 1000, **state(live))


AvatarLive._keep_idle_audio = keep
AvatarLive._append_locked = append


@wraps(original_truncate)
async def truncate(client, run_id, keep_seconds, *, use_consumed_boundary=False,
                   fallback_keep_seconds=None):
    result = await original_truncate(client, run_id, keep_seconds,
        use_consumed_boundary=use_consumed_boundary, fallback_keep_seconds=fallback_keep_seconds)
    # Preserve raw acknowledgement separately from file length. A short file
    # can make total_audio_seconds look like a consumed boundary even when
    # the backend actually used its conservative fallback.
    av_trace.event('truncate_boundary', run=run_id, requested_sec=keep_seconds,
                   use_consumed_boundary=use_consumed_boundary,
                   fallback_sec=fallback_keep_seconds,
                   acknowledged_keep_sec=result.get('keep_seconds'),
                   total_audio_sec=result.get('total_audio_seconds'))
    return result


LiveActClient.truncate_audio = truncate


@wraps(original_video_begin)
def video_begin(video, pts_offset):
    previous = video._display
    owner = getattr(video, '_dh_listen_owner', None)
    result = original_video_begin(video, pts_offset)
    av_trace.event('video_turn_boundary', run=video._source_run_id,
                   offset_ms=pts_offset * 1000, previous_mode=previous,
                   speech_floor_ms=(video._speech_frame_floor * 1000
                                    if video._speech_frame_floor is not None else None),
                   drawn_pts_ms=video._drawn_pts * 1000 if video._drawn_pts is not None else None,
                   prompt_is_listen=(owner is not None and owner._prompt == owner.LISTEN_PROMPT),
                   pending_action=bool(getattr(owner, '_pending_action', '')))
    return result


AvatarVideoTrack.begin_turn = video_begin
install_discard_trace(AvatarVideoTrack, av_trace.event)
if __name__ == '__main__':
    uvicorn.run(engine.app.app, host='127.0.0.1', port=18081, log_level='info')
