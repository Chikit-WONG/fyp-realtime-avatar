"""CPU-testable scheduling contract, independent of any server or GPU.

An immutable source-video cursor belongs to the session. Speech belongs to an
epoch. Interrupting speech never resets the video cursor. Late or stale work
cannot replace the displayed source frame. A missed speech deadline terminates
that speech epoch explicitly instead of silently dropping spoken words.
"""
from dataclasses import dataclass
from math import ceil, isfinite
from threading import RLock
from typing import Any


@dataclass(frozen=True)
class SourceClip:
    source_sha256: str
    frame_count: int
    fps: int = 25
    first: int = 0
    last_exclusive: int | None = None
    loop_approved: bool = False
    seam_review_id: str | None = None

    def __post_init__(self):
        end = self.frame_count if self.last_exclusive is None else self.last_exclusive
        if len(self.source_sha256) != 64 or any(c not in "0123456789abcdef" for c in self.source_sha256):
            raise ValueError("source SHA256 required")
        if self.fps <= 0 or not 0 <= self.first < end <= self.frame_count:
            raise ValueError("invalid clip interval")
        if self.loop_approved and not self.seam_review_id:
            raise ValueError("forward loop requires recorded seam review")
        object.__setattr__(self, "last_exclusive", end)

    def index(self, tick: int) -> int:
        if tick < 0:
            raise ValueError("negative display tick")
        length = self.last_exclusive - self.first
        return self.first + (tick % length if self.loop_approved else min(tick, length - 1))


@dataclass(frozen=True)
class Ticket:
    epoch: int
    tick: int
    source_index: int


@dataclass(frozen=True)
class Media:
    ticket: Ticket
    face_composite: Any
    pcm: bytes


@dataclass(frozen=True)
class Display:
    tick: int
    source_index: int
    epoch: int
    mode: str
    face_composite: Any = None
    pcm: bytes = b""
    fault: str | None = None


class ContinuitySession:
    def __init__(self, clip: SourceClip, *, max_ahead: int = 150, lead_seconds: float = 0.55):
        if max_ahead < 8 or not isfinite(lead_seconds) or lead_seconds < 0:
            raise ValueError("invalid bounded scheduling parameters")
        self.clip = clip
        self.max_ahead = max_ahead
        self.lead_frames = ceil(lead_seconds * clip.fps)
        if self.lead_frames >= max_ahead:
            raise ValueError("lead exceeds queue horizon")
        self.next_tick = 0
        self.epoch = 0
        self.active = False
        self._next_reserve = None
        self._reserved_count = 0
        self._pending: dict[int, Ticket] = {}
        self._ready: dict[int, Media] = {}
        self._lock = RLock()
        self.events = []

    def begin_speech(self) -> int:
        with self._lock:
            self.epoch += 1
            self.active = True
            self._pending.clear()
            self._ready.clear()
            self._next_reserve = self.next_tick + self.lead_frames
            self._reserved_count = 0
            return self.epoch

    def reserve(self, epoch: int, count: int) -> list[Ticket]:
        with self._lock:
            if epoch != self.epoch or not self.active:
                raise ValueError("inactive speech epoch")
            if count < 1 or count > self.max_ahead:
                raise ValueError("invalid batch count")
            if self._reserved_count + count > 60 * self.clip.fps:
                raise ValueError("60-second speech cap exceeded")
            start = self._next_reserve
            if start < self.next_tick or start + count > self.next_tick + self.max_ahead:
                raise BufferError("producer late or bounded horizon exhausted")
            tickets = [Ticket(epoch, tick, self.clip.index(tick)) for tick in range(start, start + count)]
            self._pending.update((t.tick, t) for t in tickets)
            self._next_reserve = start + count
            self._reserved_count += count
            return tickets

    def publish(self, media: Media) -> bool:
        with self._lock:
            t = media.ticket
            if t.epoch != self.epoch or not self.active or t.tick < self.next_tick:
                return False
            if self._pending.get(t.tick) != t or t.source_index != self.clip.index(t.tick):
                return False
            if t.tick in self._ready:
                return False
            if not isinstance(media.pcm, bytes):
                raise TypeError("PCM must be immutable bytes")
            self._ready[t.tick] = media
            return True

    def interrupt(self, expected_epoch: int) -> bool:
        with self._lock:
            if expected_epoch != self.epoch or not self.active:
                return False
            self._invalidate("interrupt")
            return True

    def _invalidate(self, reason: str):
        self.events.append({"kind": reason, "epoch": self.epoch, "tick": self.next_tick})
        self.epoch += 1
        self.active = False
        self._pending.clear()
        self._ready.clear()
        self._next_reserve = None

    def display_next(self) -> Display:
        """Called by one persistent 25 Hz media clock, including while listening."""
        with self._lock:
            tick, epoch = self.next_tick, self.epoch
            source_index = self.clip.index(tick)
            ticket = self._pending.pop(tick, None)
            media = self._ready.pop(tick, None)
            fault = None
            if ticket is not None and media is None:
                fault = "speech_deadline_missed"
                self._invalidate(fault)
            self.next_tick += 1
            if media is not None:
                return Display(tick, source_index, epoch, "speaking", media.face_composite, media.pcm)
            return Display(tick, source_index, epoch, "listening", fault=fault)

    def skip_late_ticks(self, count: int):
        """Transport stalls must be visible; never rebase old face/audio to a new pose."""
        if count < 0:
            raise ValueError("negative skipped ticks")
        with self._lock:
            if count and self.active:
                self._invalidate("media_clock_stall")
            self.next_tick += count

    def end_speech(self, expected_epoch: int) -> bool:
        with self._lock:
            if expected_epoch != self.epoch or not self.active:
                return False
            if self._pending:
                raise RuntimeError("cannot end speech before scheduled playback")
            self.active = False
            self._next_reserve = None
            return True


def rank_forward_seams(frames, candidate_intervals, *, max_jump=0.025, max_velocity_error=0.04):
    """Diagnostic candidate ranking; numerical pass never replaces visual approval.

    Frames must be uint8 source frames. No crossfade, interpolation, reverse
    playback or frame synthesis is performed. Caller records source SHA and a
    human review ID before enabling an actual loop.
    """
    import numpy as np
    data = np.asarray(frames)
    if data.dtype != np.uint8 or data.ndim != 4 or data.shape[-1] != 3:
        raise ValueError("expected uint8 [time,height,width,3]")
    scored = []
    for first, end in candidate_intervals:
        if not 0 <= first < end - 2 <= len(data) - 2:
            raise ValueError("need at least three frames within source")
        a, b = data[first].astype("float32"), data[end-1].astype("float32")
        seam = a - b
        before = b - data[end-2].astype("float32")
        after = data[first+1].astype("float32") - a
        jump = float(np.abs(seam).mean() / 255)
        velocity = float((np.abs(seam-before).mean() + np.abs(after-seam).mean()) / 510)
        scored.append({"first": first, "last_exclusive": end, "jump_mae_0_1": jump,
                       "velocity_error_0_1": velocity,
                       "numerical_pass": jump <= max_jump and velocity <= max_velocity_error,
                       "human_approved": False})
    return sorted(scored, key=lambda x: (not x["numerical_pass"], x["jump_mae_0_1"] + x["velocity_error_0_1"]))

