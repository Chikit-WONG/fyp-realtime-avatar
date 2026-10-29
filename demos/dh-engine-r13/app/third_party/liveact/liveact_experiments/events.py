"""Thread-safe event streams and run state for the experiment web service."""

from __future__ import annotations

import json
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


TERMINAL_EVENT_TYPES = frozenset({"completed", "failed", "cancelled"})


@dataclass(frozen=True)
class RunEvent:
    sequence: int
    event: str
    emitted_epoch_ms: float
    payload: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "event": self.event,
            "emitted_epoch_ms": self.emitted_epoch_ms,
            **self.payload,
        }

    def to_sse(self) -> str:
        body = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))
        return f"id: {self.sequence}\nevent: {self.event}\ndata: {body}\n\n"


class EventChannel:
    """Replayable SSE channel with bounded in-memory history."""

    def __init__(self, *, max_history: int = 512):
        self._condition = threading.Condition()
        self._events: deque[RunEvent] = deque(maxlen=max_history)
        self._next_sequence = 1
        self._closed = False

    def publish(self, event: str, **payload: Any) -> RunEvent:
        if not event or any(character.isspace() for character in event):
            raise ValueError("SSE event names must be non-empty and contain no whitespace")
        with self._condition:
            if self._closed:
                raise RuntimeError("event channel is closed")
            item = RunEvent(
                sequence=self._next_sequence,
                event=event,
                emitted_epoch_ms=time.time_ns() / 1_000_000,
                payload=dict(payload),
            )
            self._next_sequence += 1
            self._events.append(item)
            if event in TERMINAL_EVENT_TYPES:
                self._closed = True
            self._condition.notify_all()
            return item

    def snapshot(self, after_sequence: int = 0) -> tuple[RunEvent, ...]:
        with self._condition:
            return tuple(item for item in self._events if item.sequence > after_sequence)

    @property
    def closed(self) -> bool:
        with self._condition:
            return self._closed

    def listen(
        self,
        *,
        after_sequence: int = 0,
        heartbeat_seconds: float = 12.0,
    ) -> Iterator[str]:
        """Yield replayed and live events, plus SSE comments as keepalives."""

        cursor = max(0, int(after_sequence))
        while True:
            with self._condition:
                pending = tuple(item for item in self._events if item.sequence > cursor)
                closed = self._closed
                if not pending and not closed:
                    self._condition.wait(timeout=heartbeat_seconds)
                    pending = tuple(item for item in self._events if item.sequence > cursor)
                    closed = self._closed
            if pending:
                for item in pending:
                    cursor = item.sequence
                    yield item.to_sse()
                continue
            if closed:
                return
            yield ": keepalive\n\n"


FRAME_MAGIC = b"AVF1"
FRAME_HEADER = struct.Struct("!4sIIHHI")  # magic, index, pts_ms, width, height, jpeg_len
FRAME_END_INDEX = 0xFFFFFFFF


def pack_frame(index: int, pts_ms: int, width: int, height: int, jpeg: bytes) -> bytes:
    return FRAME_HEADER.pack(FRAME_MAGIC, index, pts_ms, width, height, len(jpeg)) + jpeg


def pack_frame_end() -> bytes:
    return FRAME_HEADER.pack(FRAME_MAGIC, FRAME_END_INDEX, 0, 0, 0, 0)


class FrameChannel:
    """Push transport for decoded frames, bypassing HLS packaging.

    Frames are already JPEG-encoded ``pack_frame`` records.  History is
    bounded so a late subscriber can still catch the first seconds, and the
    channel closes with an end record when the run reaches a terminal state.
    """

    def __init__(self, *, max_history: int = 600):
        self._condition = threading.Condition()
        self._frames: deque[tuple[int, bytes]] = deque(maxlen=max_history)
        self._count = 0
        self._closed = False

    def push(self, records: list[bytes]) -> None:
        if not records:
            return
        with self._condition:
            if self._closed:
                return
            for record in records:
                self._frames.append((self._count, record))
                self._count += 1
            self._condition.notify_all()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def count(self) -> int:
        with self._condition:
            return self._count

    def listen(self, *, after_index: int = 0, heartbeat_seconds: float = 5.0) -> Iterator[bytes]:
        """Yield frame records in order, then the end record once closed."""

        cursor = max(0, int(after_index))
        while True:
            with self._condition:
                pending = [(index, record) for index, record in self._frames if index >= cursor]
                closed = self._closed
                if not pending and not closed:
                    self._condition.wait(timeout=heartbeat_seconds)
                    pending = [(index, record) for index, record in self._frames if index >= cursor]
                    closed = self._closed
            if pending:
                cursor = pending[-1][0] + 1
                for _, record in pending:
                    yield record
                continue
            if closed:
                yield pack_frame_end()
                return


@dataclass
class RunRecord:
    run_id: str
    directory: Path
    variant: str
    resolution: tuple[int, int]
    status: str = "queued"
    error: str | None = None
    created_epoch_ms: float = field(default_factory=lambda: time.time_ns() / 1_000_000)
    channel: EventChannel = field(default_factory=EventChannel)
    frames: FrameChannel = field(default_factory=FrameChannel)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "variant": self.variant,
            "resolution": list(self.resolution),
            "status": self.status,
            "error": self.error,
            "created_epoch_ms": self.created_epoch_ms,
        }


class RunRegistry:
    """Keep active runs and a bounded recent history for stream replay.

    Removing a completed record only releases the registry's references. An
    already connected listener retains its channel until it finishes; files on
    disk remain available to the gallery/artifact layer.
    """

    def __init__(self, *, max_completed: int = 8):
        if type(max_completed) is not int or max_completed < 1:
            raise ValueError("max_completed must be a positive integer")
        self.max_completed = max_completed
        self._records: dict[str, RunRecord] = {}
        self._lock = threading.RLock()

    def _prune_completed(self) -> None:
        # Called under _lock. Never evict queued/running or still-open streams.
        completed = []
        for record in self._records.values():
            if record.status in TERMINAL_EVENT_TYPES and record.channel.closed:
                events = record.channel.snapshot()
                finished = events[-1].emitted_epoch_ms if events else record.created_epoch_ms
                completed.append((finished, record.created_epoch_ms, record.run_id))
        completed.sort()
        for _, _, run_id in completed[:-self.max_completed]:
            del self._records[run_id]

    def add(self, record: RunRecord) -> None:
        with self._lock:
            if record.run_id in self._records:
                raise KeyError(f"duplicate run id: {record.run_id}")
            self._records[record.run_id] = record
            self._prune_completed()

    def get(self, run_id: str) -> RunRecord | None:
        with self._lock:
            self._prune_completed()
            return self._records.get(run_id)

    def require(self, run_id: str) -> RunRecord:
        record = self.get(run_id)
        if record is None:
            raise KeyError(run_id)
        return record

    def list(self) -> tuple[RunRecord, ...]:
        with self._lock:
            self._prune_completed()
            return tuple(sorted(self._records.values(), key=lambda item: item.created_epoch_ms))
