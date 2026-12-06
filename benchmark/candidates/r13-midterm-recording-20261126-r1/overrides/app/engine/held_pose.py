"""Renew finite pose leases only for one actual speech turn and generation.

TTS completion is not playback completion. A natural release waits for the
source picture cursor to reach that turn's final real-PCM source endpoint.
Worker leases remain finite, including when this observer disappears.
"""
from dataclasses import dataclass
import math
import time

LEASE_STAGES = 8
MAX_SOURCE_SECONDS = 60.0
MAX_WALL_SECONDS = 60.0


@dataclass(frozen=True)
class Owner:
    sid: str
    run: str
    generation: int
    turn: object
    turn_sequence: int
    first_index: int
    deadline: float


def number(value):
    try:
        return float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError, OverflowError):
        return math.nan


def owns_identity(live, owner):
    return (owner.sid == live.sid and owner.run == live.run_id and live.alive
            and not live._closed and getattr(live, '_rewind_generation', None) == owner.generation)


def owns_turn(live, owner):
    return (owns_identity(live, owner) and getattr(live, 'turn', None) is owner.turn
            and getattr(live, 'turn_seq', None) == owner.turn_sequence
            and not getattr(owner.turn, 'aborted', True))


def bind(live, now=None):
    turn = getattr(live, 'turn', None)
    generation = getattr(live, '_rewind_generation', None)
    sequence = getattr(live, 'turn_seq', None)
    if (turn is None or getattr(turn, 'ended', True) or getattr(turn, 'aborted', True)
            or type(generation) is not int or generation < 0
            or (generation == 0 and getattr(live, '_rewind_run_id', None) != live.run_id)
            or type(sequence) is not int or sequence < 1
            or not live.sid or not live.run_id or not live.alive or live._closed
            or type(live.video_frames) is not int or live.video_frames < 0):
        return None
    return Owner(live.sid, live.run_id, generation, turn, sequence,
                 int(live.video_frames), (time.monotonic() if now is None else now) + MAX_WALL_SECONDS)


def decide(live, owner, status, command_id, now=None):
    """Return a bounded action and reason; never inspect user text."""
    if not owns_identity(live, owner):
        return 'abandon', 'owner_or_generation_changed'
    observed = str(status.get('command_id') or '')
    if observed.isdecimal() and int(observed) > int(command_id):
        return 'abandon', 'newer_worker_command'
    if observed != command_id or status.get('state_run') != owner.run:
        return 'wait', 'unproven_worker_owner'
    if status.get('terminal'):
        return 'expired', 'finite_lease_finished'
    if status.get('phase') != 0:
        return 'wait', 'release_already_in_flight'
    if (getattr(live, 'turn', None) is not owner.turn
            or getattr(live, 'turn_seq', None) != owner.turn_sequence):
        return 'release', 'turn_replaced'
    if getattr(owner.turn, 'aborted', False):
        return 'release', 'turn_aborted'
    now = time.monotonic() if now is None else now
    fps = number(live.fps)
    if not math.isfinite(fps) or fps <= 0:
        return 'release', 'invalid_source_cadence'
    if type(live.video_frames) is not int or live.video_frames < owner.first_index:
        return 'release', 'invalid_source_cursor'
    if now >= owner.deadline:
        return 'release', 'wall_safety_limit'
    # The next lease must also fit inside the total source-time bound.
    used = max(0.0, (live.video_frames-owner.first_index)/fps)
    lease_seconds = LEASE_STAGES * number(live.STEADY_CHUNK_SEC)
    if not math.isfinite(lease_seconds) or lease_seconds <= 0:
        return 'release', 'invalid_lease_duration'
    if used + lease_seconds >= MAX_SOURCE_SECONDS:
        return 'release', 'source_safety_limit'
    turn = owner.turn
    if getattr(turn, 'ended', False):
        offset = number(getattr(turn, 'offset_sec', None))
        end = number(getattr(turn, 'real_end_sec', None))
        fed = number(getattr(turn, 'fed_sec', None))
        sr = number(getattr(live, 'sr', None))
        known = (all(math.isfinite(v) for v in (offset, end, fed, sr))
                 and offset >= 0 and fed > 0 and sr > 0
                 and end >= offset + fed - 1/sr - 1e-9)
        if known and live.video_frames/fps + 1e-9 >= end:
            return 'release', 'natural_source_end'
        # An absent endpoint never means that the pose may finish naturally.
    budget = status.get('frame_budget') or {}
    fields = [budget.get(k) for k in ('remaining','requested','unit','overshoot')]
    if (budget.get('kind') != 'phase' or not all(type(x) is int for x in fields)
            or fields[2] <= 0 or fields[3] != 0 or not 0 <= fields[0] <= fields[1]
            or not 0 < fields[1] <= 16*fields[2]):
        return 'wait', 'unproven_remaining_budget'
    if fields[0] <= 2*fields[2]:
        return 'renew', 'owned_turn_still_pending'
    return 'wait', 'lease_has_room'
