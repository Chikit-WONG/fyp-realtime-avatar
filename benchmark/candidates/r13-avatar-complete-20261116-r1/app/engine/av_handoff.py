"""Opt-in experiment: keep idle generation alive until reply PCM exists."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from server.session import Session

from . import av_trace


@dataclass
class DeferredTurn:
    play_q: asyncio.Queue
    started: asyncio.Event = field(default_factory=asyncio.Event)
    ready: asyncio.Event = field(default_factory=asyncio.Event)
    actual: Any = None
    pcm: bytearray = field(default_factory=bytearray)


class DeferredAvatarLive:
    """Open the LiveAct turn at first PCM instead of the first LLM delta."""

    def __init__(self, live: Any, *, min_pcm_seconds: float = 0.0, before_open=None) -> None:
        self.live = live
        self.pending: DeferredTurn | None = None
        self._turn_lock = asyncio.Lock()
        self.min_pcm_bytes = int(max(0, min_pcm_seconds) * getattr(live, "sr", 24000) * 2)
        self.before_open = before_open

    def __getattr__(self, name: str) -> Any:
        return getattr(self.live, name)

    def _clear_pending(self) -> None:
        if self.pending is not None:
            self.pending.ready.set()
            self.pending.started.set()
            self.pending = None

    async def begin_turn(self, play_q: asyncio.Queue) -> DeferredTurn:
        async with self._turn_lock:
            if self.pending is not None:
                raise RuntimeError("a deferred LiveAct turn is already pending")
            self.pending = DeferredTurn(play_q)
            av_trace.event("handoff_wait_pcm", run=self.live.run_id)
            return self.pending

    async def feed(self, pcm: bytes) -> None:
        async with self._turn_lock:
            await self._feed_locked(pcm)

    async def _feed_locked(self, pcm: bytes, *, force: bool = False) -> bool:
        if self.pending is not None:
            pending = self.pending
            pending.pcm.extend(pcm)
            if not pending.pcm or (not force and len(pending.pcm) < self.min_pcm_bytes):
                return False
            pcm = bytes(pending.pcm)
            try:
                if self.before_open is not None:
                    await self.before_open(lambda: self.pending is pending)
                    if self.pending is not pending:
                        return False
                actual = await self.live.begin_turn(pending.play_q)
            except asyncio.CancelledError:
                self._clear_pending()
                raise
            except Exception:
                self._clear_pending()
                raise
            if self.pending is not pending:
                await self.live.interrupt()
                return False
            pending.actual = actual
            pending.started.set()
            pending.ready.set()
            self.pending = None
            av_trace.event("handoff_begin_turn", run=self.live.run_id,
                           pcm_bytes=len(pcm))
        await self.live.feed(pcm)
        return True

    async def wait_turn_sent(self, turn: DeferredTurn, timeout: float = 8.0) -> None:
        await asyncio.wait_for(turn.ready.wait(), timeout=timeout)
        if turn.actual is not None:
            await self.live.wait_turn_sent(turn.actual, timeout=timeout)

    async def end_turn(self) -> None:
        async with self._turn_lock:
            if self.pending is not None:
                # Flush short replies once; do not lose real PCM below the
                # opening threshold or open an entirely empty turn.
                if not self.pending.pcm:
                    self._clear_pending()
                    return
                if not await self._feed_locked(b"", force=True):
                    return
            await self.live.end_turn()

    async def interrupt(self) -> None:
        self._clear_pending()
        async with self._turn_lock:
            await self.live.interrupt()

    async def detach_session(self, sid: str) -> None:
        self._clear_pending()
        async with self._turn_lock:
            await self.live.detach_session(sid)

    async def close(self) -> None:
        self._clear_pending()
        async with self._turn_lock:
            await self.live.close()


class DeferredSession(Session):
    def _live_avatar(self):
        live = super()._live_avatar()
        if live is None or isinstance(live, DeferredAvatarLive):
            return live
        wrapped = DeferredAvatarLive(live)
        self._avatar_live = wrapped
        self.comps.avatar_live = wrapped
        if self.comps.base is not None:
            self.comps.base.avatar_live = wrapped
        return wrapped
