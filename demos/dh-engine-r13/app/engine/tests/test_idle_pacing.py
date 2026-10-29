import asyncio
from types import SimpleNamespace

from engine.idle_pacing import IdlePacer


def test_normal_completion_uses_interrupt_splice_only_for_paced_sessions(monkeypatch):
    from engine import idle_pacing
    import server.avatar.live as upstream

    class Live:
        alive = True
        _closed = False
        _dh_idle_pacer = None
        def _set_io(self, *args): pass
        async def _keep_idle_audio(self, **kwargs): pass
        def _speaking(self): return False
        async def resume_idle(self): self.calls.append('legacy')
        async def interrupt(self): self.calls.append('consumed_splice')

    from server.session import Session
    monkeypatch.setattr(Session, '_finish_playback', Session._finish_playback)
    monkeypatch.setattr(upstream, 'AvatarLive', Live)
    monkeypatch.setattr(idle_pacing, '_installed', False)
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    idle_pacing.install()

    async def run():
        live = Live()
        live.calls = []
        await live.resume_idle()
        live._dh_idle_pacer = SimpleNamespace(video=SimpleNamespace(_continuous_handoff=True))
        await live.resume_idle()
        live._dh_idle_pacer.video._continuous_handoff = False
        await live.resume_idle()
        live._dh_idle_pacer.video._continuous_handoff = True
        live.turn = object()
        live._dh_listen_prefetch_ready_for = live.turn
        await live.resume_idle()
        assert live._dh_listen_prefetch_ready_for is None
        live._speaking = lambda: True
        await live.resume_idle()
        assert live.calls == ['legacy', 'consumed_splice', 'legacy', 'legacy']
    asyncio.run(run())


def test_ordinary_speech_bypasses_continuous_feed_admission(monkeypatch):
    from unittest.mock import AsyncMock
    from engine import idle_pacing
    import server.avatar.live as upstream
    from server.session import Session

    class Live:
        sr = 24000
        turn = object()
        def _set_io(self, *args): pass
        async def _keep_idle_audio(self, **kwargs): pass
        async def resume_idle(self): pass
        async def feed(self, pcm): self.received.append(pcm)

    monkeypatch.setattr(Session, '_finish_playback', Session._finish_playback)
    monkeypatch.setattr(upstream, 'AvatarLive', Live)
    monkeypatch.setattr(idle_pacing, '_installed', False)
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    idle_pacing.install()

    async def run():
        live = Live()
        live.received = []
        live._dh_idle_pacer = SimpleNamespace(
            video=SimpleNamespace(_continuous_handoff=False),
            admit_speech=AsyncMock(side_effect=AssertionError('ordinary PCM must not wait')))
        pcm = b'\x01\x00' * 9600
        await live.feed(pcm)
        assert live.received == [pcm]
        live._dh_idle_pacer.admit_speech.assert_not_awaited()
        live._dh_idle_pacer.video._continuous_handoff = True
        live._dh_idle_pacer.admit_speech = AsyncMock(return_value=True)
        await live.feed(pcm)
        live._dh_idle_pacer.admit_speech.assert_awaited_once_with(live, live.turn, .4)
        assert live.received == [pcm, pcm]
    asyncio.run(run())


def test_ordinary_idle_uses_presentation_budget_not_stale_wall_clock(monkeypatch):
    from unittest.mock import AsyncMock
    from engine import idle_pacing
    import server.avatar.live as upstream
    from server.session import Session

    class Live:
        def _set_io(self, *args): pass
        async def _keep_idle_audio(self, **kwargs): self.legacy_calls += 1
        async def resume_idle(self): pass

    monkeypatch.setattr(Session, '_finish_playback', Session._finish_playback)
    monkeypatch.setattr(upstream, 'AvatarLive', Live)
    monkeypatch.setattr(idle_pacing, '_installed', False)
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    idle_pacing.install()

    async def run():
        live = Live()
        live.legacy_calls = 0
        live._dh_idle_pacer = None
        await live._keep_idle_audio()
        assert live.legacy_calls == 1
        pacer = SimpleNamespace(video=SimpleNamespace(_continuous_handoff=False), feed=AsyncMock())
        live._dh_idle_pacer = pacer
        await live._keep_idle_audio(force=True)
        pacer.feed.assert_awaited_once_with(live, force=True)
        assert live.legacy_calls == 1
    asyncio.run(run())


def make_live(decoded=4.0, fed=4.0):
    live = SimpleNamespace(alive=True, run_id='r', video_frames=int(decoded * 20),
                           fps=20, fed_sec=fed, BOOTSTRAP_VIDEO_SEC=.45,
                           PREROLL_SEC=1.45, STEADY_CHUNK_SEC=.8, RIGHT_CTX_SEC=.4,
                           _feed_lock=asyncio.Lock(), _speaking=lambda: False,
                           _idle_paused=lambda: False, _next_required_audio=lambda v: v + 2)
    live.feeds = []
    async def feed(seconds):
        live.feeds.append(seconds)
        live.fed_sec += seconds
    live._feed_silence_locked = feed
    return live


def make_pacer(cursor=3.5):
    video = SimpleNamespace(_drawn=70, _drawn_run_id='r', _drawn_pts=cursor,
                            _display="listen", _awaiting_epoch=False, _lip_until=0, _idle_reserve=24, _idle_prefix_len=lambda: 24)
    pacer = IdlePacer(video)
    pacer.run_id = 'r'
    return pacer


def test_stationary_playback_cannot_grow_feed_even_with_repeated_ticks():
    async def run():
        live, pacer = make_live(), make_pacer()
        await pacer.feed(live)
        await pacer.feed(live)
        assert len(live.feeds) == 1
        # Decoded video is ahead of the cursor, so the feed reaches the
        # worker window (decoded + 2s), not only the lagging picture.
        assert abs(live.fed_sec - 6.0) < 1e-6
        live.video_frames = 96
        pacer.video._drawn_pts = 4.5
        await pacer.feed(live)
        assert len(live.feeds) == 2
    asyncio.run(run())


def test_detached_run_feeds_the_worker_window_not_a_stale_wall_clock():
    from engine.idle_pacing import feed_worker_window

    async def run():
        live = make_live(decoded=10, fed=10)
        live.IDLE_AHEAD_SEC = 2.0
        live.IDLE_MAX_AHEAD_SEC = 2.4
        live._warm = SimpleNamespace(is_set=lambda: True)
        await feed_worker_window(live)
        assert abs(live.fed_sec - 12.0) < 1e-6
        await feed_worker_window(live)
        assert len(live.feeds) == 1
    asyncio.run(run())


def test_buffer_above_watermark_does_not_feed_more_idle():
    async def run():
        live, pacer = make_live(fed=6), make_pacer(cursor=2)
        await pacer.feed(live)
        assert live.feeds == []
    asyncio.run(run())


def test_speech_never_gets_idle_padding_even_when_forced():
    async def run():
        live, pacer = make_live(), make_pacer()
        live._speaking = lambda: True
        await pacer.feed(live, force=True)
        assert live.feeds == []
    asyncio.run(run())


def test_warm_bootstrap_is_bounded_before_first_display():
    async def run():
        live, pacer = make_live(), make_pacer()
        pacer.video._drawn = None
        await pacer.feed(live)
        assert live.feeds == []
    asyncio.run(run())


def test_watermark_rises_fast_and_decays_slowly_and_resets_per_run(monkeypatch):
    pacer = make_pacer()
    monkeypatch.setattr('engine.idle_pacing.time.monotonic', lambda: 10)
    for _ in range(64):
        pacer.last_admission = 9.7
        pacer.observe(dict(type='avatar_chunk', frames=16, run_id='r', elapsed_ms=300))
    before = pacer.watermark
    for _ in range(4):
        pacer.last_admission = 8.8
        pacer.observe(dict(type='avatar_chunk', frames=16, run_id='r', elapsed_ms=1200))
    assert abs(pacer.watermark - 1.3) < 1e-6
    pacer.observe(dict(type='avatar_chunk', frames=16, run_id='r', elapsed_ms=float('nan')))
    assert abs(pacer.watermark - 1.3) < 1e-6
    for _ in range(64):
        pacer.last_admission = 9.7
        pacer.observe(dict(type='avatar_chunk', frames=16, run_id='r', elapsed_ms=300))
    assert before < pacer.watermark < 1.3
    pacer.observe(dict(type='avatar_chunk', frames=16, run_id='new', elapsed_ms=300))
    assert pacer.admitted_video_end == 0


def test_late_subscriber_bootstraps_its_own_queue_not_global_decoded_count():
    async def run():
        live, pacer = make_live(decoded=100, fed=100), make_pacer()
        pacer.video._drawn = None
        pacer.video._idle_prefix_len = lambda: 16
        await pacer.feed(live)
        assert live.feeds == [2]
    asyncio.run(run())


def test_retired_mouth_is_not_counted_as_idle_reserve():
    async def run():
        live, pacer = make_live(decoded=10.4, fed=10.7), make_pacer(cursor=9.6)
        pacer.watermark = .7
        pacer.video._lip_until = 10.65
        assert pacer.cursor(live) == 10.65
        await pacer.feed(live)
        assert live.feeds
    asyncio.run(run())


def test_recent_browser_feedback_is_used_and_stale_feedback_expires(monkeypatch):
    pacer, live = make_pacer(), make_live()
    monkeypatch.setattr('engine.idle_pacing.time.monotonic', lambda: 10)
    pacer.presented = ('r', 3, 9.5)
    assert pacer.cursor(live) == 3
    pacer.presented = ('r', 3, 8)
    assert pacer.cursor(live) == 3.5


def test_speech_and_other_stage_sizes_do_not_inflate_idle_watermark(monkeypatch):
    pacer = make_pacer()
    monkeypatch.setattr('engine.idle_pacing.time.monotonic', lambda: 10)
    for display, awaiting, frames in [('sync', False, 16), ('latest', True, 16), ('listen', False, 8)]:
        pacer.video._display, pacer.video._awaiting_epoch = display, awaiting
        pacer.last_admission = 8
        pacer.observe(dict(type='avatar_chunk', run_id='r', frames=frames))
    assert len(pacer.samples) == 0
    assert pacer.watermark == pacer.initial_watermark


def test_opening_admits_missing_reserve_past_fixed_cursor_limit(monkeypatch):
    monkeypatch.setenv("LIVEACT_CHUNK_SCHEDULE", "1,2")
    async def run():
        live, pacer = make_live(decoded=44, fed=45.5), make_pacer(cursor=43)
        pacer.video._retiring_pending = False
        pacer.video.idle_budget_sec = lambda: .65
        pacer.opening_wait = True
        pacer.opening_samples.append(.8)
        await pacer.feed(live)
        # Fixed 1.3 s lead would feed only to 46.3. Missing real idle must
        # unlock another worker stage beyond its required right context.
        assert abs(live.fed_sec - 46.65) < 1e-6
        await pacer.feed(live)
        assert len(live.feeds) == 1
    asyncio.run(run())


def test_opening_budget_covers_observed_generation_latency():
    pacer = make_pacer()
    pacer.watermark = .48
    pacer.stage_frames = 8
    pacer.initial_watermark = .6
    assert pacer.opening_budget_sec() == .6
    pacer.opening_samples.extend([.3, .4, .45])
    assert abs(pacer.opening_budget_sec() - .55) < 1e-6
    pacer.opening_samples.append(.85)
    assert abs(pacer.opening_budget_sec() - .95) < 1e-6


def test_ordinary_listening_reserves_the_same_budget_used_to_open(monkeypatch):
    monkeypatch.setenv("LIVEACT_CHUNK_SCHEDULE", "1,2")
    async def run():
        live, pacer = make_live(decoded=44, fed=44), make_pacer(cursor=43.4)
        pacer.opening_samples.append(.7)
        pacer.watermark = .5
        await pacer.feed(live)
        # Less than one stage is unplayed, so the worker still gets its 2s
        # window past the decoded frame.
        assert abs(live.fed_sec - 46.0) < 1e-6
        assert not pacer.opening_wait
    asyncio.run(run())


def test_unplayed_stage_does_not_admit_another_silence_window():
    async def run():
        live, pacer = make_live(decoded=44, fed=44), make_pacer(cursor=43)
        await pacer.feed(live)
        await pacer.feed(live)
        assert live.feeds == []
    asyncio.run(run())


def test_full_next_stage_window_is_preserved_without_adding_it_twice():
    async def run():
        live, pacer = make_live(), make_pacer(cursor=3.5)
        live._next_required_audio = lambda decoded: decoded + 3.0
        await pacer.feed(live)
        assert live.fed_sec == 7
        await pacer.feed(live)
        assert len(live.feeds) == 1
    asyncio.run(run())


def test_cancelled_mouth_does_not_train_opening_latency_on_later_idle(monkeypatch):
    pacer = make_pacer()
    now = [1.0]
    monkeypatch.setattr("engine.idle_pacing.time.monotonic", lambda: now[0])
    pacer.observe(dict(type="avatar_status", state="streaming_audio", pts_offset_ms=4000))
    now[0] = 1.1
    pacer.observe(dict(type="interrupt"))
    now[0] = 5
    pacer.observe(dict(type="avatar_chunk", run_id="r", video_sec=5, frames=16))
    assert not pacer.opening_samples
    now[0] = 6
    pacer.observe(dict(type="avatar_status", state="streaming_audio", pts_offset_ms=5000))
    now[0] = 6.3
    pacer.observe(dict(type="avatar_chunk", run_id="r", video_sec=5.8, frames=16))
    assert len(pacer.opening_samples) == 1
    assert abs(pacer.opening_samples[0] - .3) < 1e-6


def test_speech_admission_is_bounded_and_interrupt_can_take_feed_lock():
    async def run():
        live = make_live(decoded=5, fed=8)
        live.IDLE_AHEAD_SEC = 2
        turn = SimpleNamespace(offset_sec=4, ended=False, aborted=False)
        live.turn = turn
        pacer = make_pacer(cursor=5)
        pending = asyncio.create_task(pacer.admit_speech(live, turn, .4))
        await asyncio.sleep(.04)
        assert not pending.done()
        async with live._feed_lock:
            turn.aborted = True
        assert await asyncio.wait_for(pending, .2) is False
    asyncio.run(run())


def test_speech_admission_follows_presented_cursor_and_allows_opening():
    async def run():
        live = make_live(decoded=10, fed=10)
        live.IDLE_AHEAD_SEC = 2
        turn = SimpleNamespace(offset_sec=10, ended=False, aborted=False)
        live.turn = turn
        pacer = make_pacer(cursor=8)
        assert await pacer.admit_speech(live, turn, .4)
        live.fed_sec = 12.8
        pending = asyncio.create_task(pacer.admit_speech(live, turn, .4))
        await asyncio.sleep(.04)
        assert not pending.done()
        pacer.video._drawn_pts = 10.5
        assert await asyncio.wait_for(pending, .2)
        # Session replacement must not feed the new owner's run.
        live.fed_sec = 20
        pending = asyncio.create_task(pacer.admit_speech(live, turn, .4))
        await asyncio.sleep(.04)
        live.turn = SimpleNamespace()
        assert await asyncio.wait_for(pending, .2) is False
    asyncio.run(run())


def test_explicit_whole_reply_opening_does_not_deadlock_speech_admission():
    async def run():
        live = make_live(decoded=10, fed=30)
        live.IDLE_AHEAD_SEC = 2
        turn = SimpleNamespace(offset_sec=10, ended=False, aborted=False)
        live.turn = turn
        pacer = make_pacer(cursor=8)
        pacer.completion_gated_opening = True
        pacer.video._spoken_once = False
        assert await pacer.admit_speech(live, turn, .4)
        pacer.video._spoken_once = True
        pending = asyncio.create_task(pacer.admit_speech(live, turn, .4))
        await asyncio.sleep(.04)
        assert not pending.done()
        turn.aborted = True
        assert await asyncio.wait_for(pending, .2) is False
    asyncio.run(run())


def test_transmission_timer_waits_for_actual_playback_owner(monkeypatch):
    import server.session as sessions
    import server.avatar.live as upstream
    from engine import idle_pacing

    class Live:
        def _set_io(self, *args): pass
        async def _keep_idle_audio(self, **kw): pass
        async def resume_idle(self): pass

    class Session:
        async def _finish_playback(self, *, from_fallback=False):
            self.completed.append(from_fallback)

    monkeypatch.setattr(upstream, 'AvatarLive', Live)
    monkeypatch.setattr(sessions, 'Session', Session)
    monkeypatch.setattr(idle_pacing, '_installed', False)
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    idle_pacing.install()

    async def run():
        session = Session()
        session.completed = []
        pending = asyncio.Event()
        finisher = asyncio.create_task(pending.wait())
        session.ws = SimpleNamespace(idle_pacer=object(), _finisher=finisher,
                                     _held=[b'pending speech'], audio=SimpleNamespace(queued=0),
                                     video=SimpleNamespace(awaiting_epoch=True))
        # The short-reply timer fires while its mouth is still being admitted.
        await session._finish_playback(from_fallback=True)
        assert session.completed == []
        session.ws._held.clear()
        session.ws.video.awaiting_epoch = False
        session.ws.audio.queued = .4
        await session._finish_playback(from_fallback=True)
        assert session.completed == []  # Audible tail has not drained either.
        # Actual transport completion is authoritative even if a timer is pending.
        await session._finish_playback(from_fallback=False)
        assert session.completed == [False]
        session.ws.audio.queued = 0
        await session._finish_playback(from_fallback=True)
        assert session.completed == [False, True]
        # Legacy transports keep their original fallback policy.
        session.ws.idle_pacer = None
        session.ws._held = [b'legacy']
        await session._finish_playback(from_fallback=True)
        assert session.completed == [False, True, True]
        finisher.cancel()
        await asyncio.gather(finisher, return_exceptions=True)
    asyncio.run(run())
