"""CPU draft: preserve finite prompt duration across supported video chunk sizes.

This wraps the original prompt machine; it does not change its validation,
command ownership, scene lock or anchor-ready conditions. A nominal action stage
is 16 video frames, a mouth-splice skip is 8. A phase may end only at an actual
chunk boundary, never before its budget; overshoot is measured, not hidden.
The worker must bind frame_count to the exact reserved/prefetched stage. This
helper alone is not a GPU-qualified integration.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class FrameBudget:
    key: tuple
    kind: str
    unit_frames: int
    requested_frames: int
    emitted_frames: int
    remaining_frames: int
    overshoot_frames: int


def _key(hold, kind):
    return (kind, hold.command_id, hold.phase_index, hold.current,
            hold.pending, hold.lock, hold.identity, hold.reference, hold.settling)


def preview_frame_budget(hold, frame_count, command=None, *, anchor_ready=None):
    """Return an independent snapshot for exactly one reserved chunk.

    Repeated preview does not consume the live clock. The immutable budget is
    copied by the existing rollback snapshot. No allocation or model code runs.
    """
    if type(frame_count) is not int or frame_count not in (1, 4, 8, 16):
        raise ValueError('frame budget requires an actual supported output chunk')
    selected, event = hold.preview(command, anchor_ready=anchor_ready)
    if event == 'skip':
        kind, unit, counter = 'skip', 8, 'skip_left'
    elif event in ('hold', 'apply', 'phase', 'settle') and selected.stages_left is not None:
        kind, unit, counter = 'phase', 16, 'stages_left'
    else:
        selected._fyp_frame_budget = None
        selected._fyp_frame_admission = frame_count
        return selected, event
    key = _key(selected, kind)
    old = getattr(hold, '_fyp_frame_budget', None)
    reuse = command is None and isinstance(old, FrameBudget) and old.key == key and old.remaining_frames > 0
    if reuse:
        if getattr(hold, counter) != (old.remaining_frames + unit - 1) // unit:
            raise ValueError('frame clock and prompt counter disagree')
        requested, emitted, before = old.requested_frames, old.emitted_frames, old.remaining_frames
    else:
        n = getattr(selected, counter)
        if type(n) is not int or n < 0:
            raise ValueError('invalid finite prompt counter')
        requested, emitted, before = (n + 1) * unit, 0, (n + 1) * unit
    after = max(0, before - frame_count)
    setattr(selected, counter, (after + unit - 1) // unit)
    selected._fyp_frame_budget = FrameBudget(key, kind, unit, requested,
        emitted + frame_count, after, max(0, frame_count - before))
    selected._fyp_frame_admission = frame_count
    return selected, event


def assert_reserved_frames(selected, actual_frames):
    """Fail before adoption if the prefetched context used another chunk size."""
    if type(actual_frames) is not int or getattr(selected, '_fyp_frame_admission', None) != actual_frames:
        raise ValueError('prompt frame reservation does not match prefetched stage')
