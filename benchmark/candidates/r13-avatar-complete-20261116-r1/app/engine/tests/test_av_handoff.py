"""Exercise the deferred handoff against a controllable LiveAct stand-in."""

import asyncio

import pytest

from engine.av_handoff import DeferredAvatarLive


class Live:
    run_id = "run-one"

    def __init__(self):
        self.events = []
        self.turn_open = False
        self.idle_frames = 0

    def idle_tick(self):
        if not self.turn_open:
            self.idle_frames += 1

    async def begin_turn(self, queue):
        self.turn_open = True
        self.events.append("begin")
        return object()

    async def feed(self, pcm):
        self.events.append(("feed", pcm))

    async def wait_turn_sent(self, turn, timeout=8.0):
        self.events.append("sent")

    async def end_turn(self):
        self.events.append("end")

    async def interrupt(self):
        self.events.append("interrupt")


@pytest.mark.asyncio
async def test_deferred_wait_turn_sent_honors_timeout_without_waiting_forever():
    live = Live()
    proxy = DeferredAvatarLive(live)
    turn = await proxy.begin_turn(asyncio.Queue())
    with pytest.raises(asyncio.TimeoutError):
        await proxy.wait_turn_sent(turn, timeout=.01)
    assert live.events == []
    await proxy.interrupt()


@pytest.mark.asyncio
async def test_deferred_handoff_keeps_unique_idle_supply_until_first_pcm():
    baseline = Live()
    candidate = Live()
    proxy = DeferredAvatarLive(candidate)
    await baseline.begin_turn(asyncio.Queue())
    turn = await proxy.begin_turn(asyncio.Queue())
    for _ in range(24):
        baseline.idle_tick()
        candidate.idle_tick()
    assert baseline.idle_frames == 0
    assert candidate.idle_frames == 24
    waiter = asyncio.create_task(proxy.wait_turn_sent(turn))
    assert not waiter.done()
    await proxy.feed(b"pcm")
    await waiter
    assert candidate.events == ["begin", ("feed", b"pcm"), "sent"]


@pytest.mark.asyncio
async def test_interrupt_clears_unstarted_turn_without_opening_liveact():
    live = Live()
    proxy = DeferredAvatarLive(live)
    turn = await proxy.begin_turn(asyncio.Queue())
    waiter = asyncio.create_task(proxy.wait_turn_sent(turn))
    await proxy.interrupt()
    await waiter
    assert proxy.pending is None
    assert live.events == ["interrupt"]


@pytest.mark.asyncio
async def test_interrupt_during_liveact_begin_never_feeds_cancelled_reply():
    class SlowLive(Live):
        def __init__(self):
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def begin_turn(self, queue):
            self.entered.set()
            await self.release.wait()
            return await super().begin_turn(queue)

    live = SlowLive()
    proxy = DeferredAvatarLive(live)
    turn = await proxy.begin_turn(asyncio.Queue())
    feeding = asyncio.create_task(proxy.feed(b"stale pcm"))
    await live.entered.wait()
    interrupting = asyncio.create_task(proxy.interrupt())
    await asyncio.sleep(0)
    live.release.set()
    await asyncio.gather(feeding, interrupting, proxy.wait_turn_sent(turn))
    assert ("feed", b"stale pcm") not in live.events
    assert proxy.pending is None


@pytest.mark.asyncio
async def test_deferred_opening_waits_for_real_prefix_and_flushes_short_reply():
    live = Live()
    proxy = DeferredAvatarLive(live, min_pcm_seconds=.8)
    await proxy.begin_turn(asyncio.Queue())
    await proxy.feed(b'\x01\x00' * 960)
    live.idle_tick()
    assert live.idle_frames == 1
    assert not live.events
    await proxy.end_turn()
    assert live.events == ['begin', ('feed', b'\x01\x00' * 960), 'end']


@pytest.mark.asyncio
async def test_buffered_deferred_pcm_is_discarded_on_interruption():
    live = Live()
    proxy = DeferredAvatarLive(live, min_pcm_seconds=.8)
    await proxy.begin_turn(asyncio.Queue())
    await proxy.feed(b'\x01\x00' * 960)
    await proxy.interrupt()
    assert live.events == ['interrupt']
    assert proxy.pending is None


@pytest.mark.asyncio
async def test_interrupt_during_short_reply_reserve_wait_does_not_end_old_turn():
    entered = asyncio.Event()

    async def before_open(valid):
        entered.set()
        while valid():
            await asyncio.sleep(0)

    live = Live()
    proxy = DeferredAvatarLive(live, min_pcm_seconds=.8, before_open=before_open)
    await proxy.begin_turn(asyncio.Queue())
    await proxy.feed(b'\x01\x00' * 960)
    finishing = asyncio.create_task(proxy.end_turn())
    await asyncio.wait_for(entered.wait(), timeout=1)
    await asyncio.wait_for(asyncio.gather(proxy.interrupt(), finishing), timeout=1)
    assert live.events == ['interrupt']
    assert proxy.pending is None
