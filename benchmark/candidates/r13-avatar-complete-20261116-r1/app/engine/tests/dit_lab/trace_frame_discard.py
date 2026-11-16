"""Test-only attribution of unsent frame removal; never changes selection."""
from functools import wraps


def install(video_class, emit):
    for name in ('_discard_prespeech_transition', '_drop_speech_frames',
                 '_drop_spoken_frames', '_tick'):
        original = getattr(video_class, name)

        def wrap(method, reason):
            @wraps(method)
            def observed(video, *args, **kwargs):
                before = {(f[3], f[0]): f for f in video._frames}
                prior_mode = video._display
                prior_awaiting = video._awaiting_epoch
                prior_floor = video._speech_frame_floor
                prior_offset = video._pending_offset
                try:
                    return method(video, *args, **kwargs)
                finally:
                    remaining = {(f[3], f[0]) for f in video._frames}
                    # Nested cleanup calls own their attribution. Retiring a
                    # record already selected for display is not a discard.
                    reported = getattr(video, '_dh_trace_removed', set())
                    removed = set(before) - remaining - video._seen_frames - reported
                    for run, index in sorted(removed):
                        frame = before[run, index]
                        emit('frame_discard', reason=reason, run=run, index=index,
                             pts_ms=frame[1] * 1000, mode=video._display,
                             prior_mode=prior_mode, prior_awaiting_epoch=prior_awaiting,
                             awaiting_epoch=video._awaiting_epoch,
                             prior_offset_ms=prior_offset * 1000,
                             prior_speech_floor_ms=(prior_floor * 1000
                                                    if prior_floor is not None else None),
                             offset_ms=video._pending_offset * 1000,
                             speech_floor_ms=(video._speech_frame_floor * 1000
                                              if video._speech_frame_floor is not None else None))
                    # Keep only live outer snapshots' recent identities; index
                    # is monotonic within a run, so this cannot hide a new frame.
                    video._dh_trace_removed = (reported | removed)
                    if len(video._dh_trace_removed) > 4096:
                        video._dh_trace_removed = set(sorted(video._dh_trace_removed)[-2048:])
            return observed

        setattr(video_class, name, wrap(original, name))
