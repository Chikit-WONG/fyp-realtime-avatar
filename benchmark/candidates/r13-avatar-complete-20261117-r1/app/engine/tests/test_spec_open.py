"""`engine/spec_open.py` opens the parked turn at speculative PCM.

The wrapper may only feed each byte once: on a speculative hit the reply feeds
exactly the cached chunks, so anything pre-fed must be dropped from `feed()`,
while bytes that do not match the cache must pass through untouched.
"""
import asyncio
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")  # engine.spec_open imports server.session

from engine import spec_open  # noqa: E402


class FakeLive:
    fps = 20

    def __init__(self):
        self.sid = "s1"
        self.alive = True
        self.turn = None
        self.fed = []
        self.interrupts = 0
        self.opened = 0
        self.played = []

    async def _start_playback(self, turn):
        self.played.append(turn)

    def _speech_real_min_sec(self) -> float:
        return 0.8

    async def begin_turn(self, play_q):
        self.opened += 1
        turn = SimpleNamespace(play_q=play_q, offset_sec=0.0, ended=False)
        self.turn = turn
        return turn

    async def feed(self, pcm) -> None:
        self.fed.append(bytes(pcm))

    async def interrupt(self) -> None:
        self.interrupts += 1
        if self.turn is not None:
            self.turn.ended = True

    async def close(self) -> None:
        self.closed = True

    async def end_turn(self) -> None:
        if self.turn is not None:
            self.turn.ended = True


def wrapper(prefed: bytes = b"", hit: bool = False, spec=None):
    live = FakeLive()
    session = SimpleNamespace(
        sid="s1",
        _closed=False,
        _spec=spec,
        metrics=SimpleNamespace(speculative_hit=hit, t_commit=0.0),
        comps=SimpleNamespace(tts=SimpleNamespace(sample_rate=24000)),
        cfg=SimpleNamespace(models=SimpleNamespace(tts_sample_rate=24000)),
    )
    box = spec_open.SpecOpenAvatarLive(live, session)
    box._prefed = prefed
    box._matched = 0
    return box, live


def test_prefix_takes_one_stage_of_cached_pcm():
    box, _live = wrapper()
    spec = SimpleNamespace(pcm_chunks=[b"a" * 1000, b"b" * 40000])
    prefix = box._prefix(spec)
    # Whole cached chunks, accumulated until the 0.8 s stage is covered -- the
    # same rule `feed_live`'s flusher uses, so the reply feeds identical bytes.
    assert prefix == b"a" * 1000 + b"b" * 40000


def test_extra_prefeed_uses_available_real_pcm_without_waiting(monkeypatch):
    monkeypatch.setenv("DH_SPEC_OPEN_PREFEED_MS", "1600")
    box, _ = wrapper()
    spec = SimpleNamespace(pcm_chunks=[b"a" * 40000, b"b" * 40000])
    assert box._prefix(spec) == b"a" * 40000 + b"b" * 36800
    spec.pcm_chunks = [b"a" * 40000]
    assert box._prefix(spec) == b"a" * 40000  # Never wait for 1.6 seconds.
    spec.pcm_chunks = [b"a" * 10000]
    assert box._prefix(spec) == b""  # A visible stage still must be real.


def test_short_opening_still_starts_at_exactly_400ms(monkeypatch):
    monkeypatch.setenv("DH_SPEC_OPEN_PREFEED_MS", "1600")
    box, live = wrapper()
    live._speech_real_min_sec = lambda: .4
    assert box._prefix(SimpleNamespace(pcm_chunks=[b"a" * 19200])) == b"a" * 19200
    assert box._prefix(SimpleNamespace(pcm_chunks=[b"a" * 19198])) == b""


def test_extra_prefeed_deduplicates_across_original_chunk_boundaries(monkeypatch):
    monkeypatch.setenv("DH_SPEC_OPEN_PREFEED_MS", "1600")
    box, live = wrapper()
    chunks = [b"a" * 40000, b"b" * 40000, b"c" * 4000]
    box._prefed = box._prefix(SimpleNamespace(pcm_chunks=chunks))

    async def run():
        for chunk in chunks:
            await box.feed(chunk)

    asyncio.run(run())
    assert box._prefed + b"".join(live.fed) == b"".join(chunks)
    assert b"".join(live.fed) == b"b" * 3200 + b"c" * 4000


def test_prefeed_includes_pcm_that_arrives_while_opening(monkeypatch):
    monkeypatch.setenv("DH_SPEC_OPEN_PREFEED_MS", "1600")
    spec = SimpleNamespace(abandoned=False, pcm_chunks=[b"a" * 40000])
    box, live = wrapper(spec=spec)
    original = live.begin_turn

    async def begin(queue):
        result = await original(queue)
        spec.pcm_chunks.append(b"b" * 40000)
        return result

    live.begin_turn = begin
    asyncio.run(box._maybe_open())
    assert live.fed == [b"a" * 40000 + b"b" * 36800]
    assert live.played == []  # Still speculative; no audio epoch before commit.


def test_prefeed_is_bounded_even_when_the_whole_reply_is_cached(monkeypatch):
    monkeypatch.setenv("DH_SPEC_OPEN_PREFEED_MS", "9999999")
    box, _ = wrapper()
    assert len(box._prefix(SimpleNamespace(pcm_chunks=[b"a" * 200000]))) == 96000


@pytest.mark.parametrize("value", ["bad", "-1", "0", "inf"])
def test_invalid_or_disabled_prefeed_preserves_original_prefix(monkeypatch, value):
    monkeypatch.setenv("DH_SPEC_OPEN_PREFEED_MS", value)
    box, _ = wrapper()
    assert box._prefix(SimpleNamespace(pcm_chunks=[b"a" * 40000, b"b" * 40000])) == b"a" * 40000


def test_mouth_speculation_accounts_for_low_text_timeout_and_idle_budget():
    from server.turn.state_machine import State
    box, _ = wrapper()
    box.session.turn = SimpleNamespace(
        state=State.ARMED, frame_ms=80, silence_ms=1000,
        cfg=SimpleNamespace(_dh_floor_ms=1200, armed_max_ms=1600),
        evidence=SimpleNamespace(text_eot=0.1), armed_since_ms=0,
        now_ms=lambda: 800,
    )
    box.session.ws = SimpleNamespace(video=SimpleNamespace(idle_budget_sec=lambda: 1.0))
    assert not box._pause_ready()  # Floor is near, but actual commit is not.
    box.session.turn.now_ms = lambda: 1100
    assert box._pause_ready()
    box.session.ws.video.idle_budget_sec = lambda: 0.35
    assert not box._pause_ready()  # No reserve for an opening stage.
    assert box._pause_ready(require_budget=False)  # Opening already spent it.
    box.session.turn.evidence.text_eot = 0.9
    assert not box._pause_ready()
    box.session.ws.video.idle_budget_sec = lambda: 0.8
    assert box._pause_ready()


def test_ordinary_paced_opening_covers_commit_wait_plus_generation(monkeypatch):
    from server.turn.state_machine import State
    monkeypatch.setattr(spec_open, 'effective_floor_ms', lambda turn: 1200)
    box, _ = wrapper()
    box.session.turn = SimpleNamespace(
        state=State.ARMED, frame_ms=80, silence_ms=600,
        evidence=None,
    )
    video = SimpleNamespace(_continuous_handoff=False, idle_budget_sec=lambda: 1.0)
    box.session.ws = SimpleNamespace(video=video,
        idle_pacer=SimpleNamespace(opening_budget_sec=lambda: .8))
    assert not box._pause_ready()
    video.idle_budget_sec = lambda: 1.51
    assert box._pause_ready()
    video.idle_budget_sec = lambda: 0
    assert box._pause_ready(require_budget=False)


def test_feed_drops_exactly_the_prefed_bytes():
    box, live = wrapper(b"abcdef")

    async def run():
        await box.feed(b"abc")
        assert live.fed == []
        await box.feed(b"defXYZ")
        await box.feed(b"tail")

    asyncio.run(run())
    assert live.fed == [b"XYZ", b"tail"]


def test_feed_keeps_bytes_that_do_not_match_the_cache():
    box, live = wrapper(b"abcdef")

    async def run():
        await box.feed(b"zzz")
        await box.feed(b"def")

    asyncio.run(run())
    assert live.fed == [b"zzz", b"def"]


def test_promote_reuses_the_early_turn_and_hands_over_the_client_pcm():
    box, live = wrapper(b"abcd", hit=True)

    async def run():
        early = await live.begin_turn(asyncio.Queue())
        box._early = (early, live.turn.play_q)
        session_q = asyncio.Queue()
        promoted = await box.begin_turn(session_q)
        assert promoted is early and live.opened == 1
        await session_q.put(b"pcm")
        await session_q.put(None)

    asyncio.run(run())
    assert live.turn.play_q.get_nowait() == b"pcm"


def test_promote_rolls_back_when_the_speculation_was_not_used():
    box, live = wrapper(b"abcd", hit=False)

    async def run():
        early = await live.begin_turn(asyncio.Queue())
        box._early = (early, live.turn.play_q)
        promoted = await box.begin_turn(asyncio.Queue())
        assert promoted is not early
        assert live.opened == 2

    asyncio.run(run())
    assert live.interrupts == 1


def test_abandoned_speculation_is_rolled_back():
    spec = SimpleNamespace(abandoned=True, pcm_chunks=[b"x" * 40000])
    box, live = wrapper(b"abcd", spec=spec)
    box._opened_spec = spec
    box._early = (SimpleNamespace(), asyncio.Queue())

    asyncio.run(box._maybe_rollback())
    assert live.interrupts == 1
    assert box._early is None


def test_committed_hit_is_not_rolled_back():
    spec = SimpleNamespace(abandoned=False, pcm_chunks=[b"x" * 40000])
    box, live = wrapper(b"abcd", hit=True, spec=None)
    box._opened_spec = spec  # the commit clears session._spec, the hit stays set
    box._early = (SimpleNamespace(), asyncio.Queue())

    asyncio.run(box._maybe_rollback())
    assert live.interrupts == 0
    assert box._early is not None


def test_open_feeds_the_prefix_and_keeps_the_turn_early():
    spec = SimpleNamespace(abandoned=False, tts_error=None, pcm_chunks=[b"a" * 40000])
    box, live = wrapper(spec=spec)

    asyncio.run(box._maybe_open())
    assert live.opened == 1
    assert live.fed == [b"a" * 40000]  # 0.8 s stage, fed before anyone promotes
    assert box._early is not None and box._prefed == b"a" * 40000
    # Nothing opens twice while the turn is still early.
    asyncio.run(box._maybe_open())
    assert live.opened == 1


def test_close_stops_the_watcher_and_the_pump():
    box, live = wrapper()

    async def run():
        box._watch = asyncio.create_task(asyncio.sleep(30))
        box._pump = asyncio.create_task(asyncio.sleep(30))
        await box.close()
        await asyncio.sleep(0)
        assert box._watch is None and box._pump is None

    asyncio.run(run())
    assert getattr(live, "closed", False) is True


def test_generated_speculative_mouth_waits_for_commit_before_playback():
    spec = SimpleNamespace(abandoned=False, pcm_chunks=[b"a" * 40000])
    box, live = wrapper(spec=spec)

    async def run():
        await box._maybe_open()
        early = live.turn
        await live._start_playback(early)
        assert live.played == []
        box.session.metrics.speculative_hit = True
        await box.begin_turn(asyncio.Queue())
        assert live.played == [early]

    asyncio.run(run())


def test_cancelled_speculative_mouth_never_starts_playback():
    spec = SimpleNamespace(abandoned=False, pcm_chunks=[b"a" * 40000])
    box, live = wrapper(spec=spec)

    async def run():
        await box._maybe_open()
        await live._start_playback(live.turn)
        spec.abandoned = True
        await box._maybe_rollback()
        assert live.played == []
        assert box._playback_pending is None

    asyncio.run(run())


def test_session_wrapper_does_not_leak_into_the_parked_components(monkeypatch):
    live = FakeLive()
    original_start = live._start_playback
    monkeypatch.setattr(spec_open.Session, "_live_avatar", lambda self: live)
    shared = SimpleNamespace(avatar_live=live)

    async def run():
        session = object.__new__(spec_open.SpecOpenSession)
        session.sid = "s1"
        session._closed = True
        session.comps = SimpleNamespace(avatar_live=live, base=shared)
        wrapped = session._live_avatar()
        assert session._avatar_live is wrapped
        assert session.comps.avatar_live is live
        assert shared.avatar_live is live
        await wrapped._shutdown()
        assert live._start_playback == original_start

    asyncio.run(run())


@pytest.mark.asyncio
async def test_failed_prefeed_cannot_be_promoted_or_deduplicated():
    spec = SimpleNamespace(abandoned=False, pcm_chunks=[b'a' * 40000])
    box, live = wrapper(spec=spec)
    original = live.feed

    async def fail(_pcm):
        raise OSError('write failed')

    live.feed = fail
    await box._maybe_open()
    assert box._early is None
    assert box._prefed == b''
    assert live.interrupts == 1
    live.feed = original
    box.session.metrics.speculative_hit = True
    await box.begin_turn(asyncio.Queue())
    await box.feed(b'a' * 40000)
    assert live.opened == 2
    assert live.fed == [b'a' * 40000]


@pytest.mark.asyncio
async def test_superseded_spec_during_open_is_not_fed():
    spec = SimpleNamespace(abandoned=False, pcm_chunks=[b'a' * 40000])
    box, live = wrapper(spec=spec)
    original = live.begin_turn

    async def replace(queue):
        turn = await original(queue)
        box.session._spec = SimpleNamespace(pcm_chunks=[b'b' * 40000])
        return turn

    live.begin_turn = replace
    await box._maybe_open()
    assert live.fed == []
    assert live.interrupts == 1
    assert box._early is None


@pytest.mark.asyncio
async def test_interrupt_stops_old_playback_forwarder():
    box, live = wrapper(hit=True)
    early = await live.begin_turn(asyncio.Queue())
    box._early = (early, early.play_q)
    await box.begin_turn(asyncio.Queue())
    pump = box._pump
    await box.interrupt()
    assert pump.done()
    assert box._pump is None


def test_mouth_speculation_waits_for_late_armed_pause_without_delaying_llm_tts():
    from server.turn.state_machine import State
    box, _ = wrapper()
    box.session.turn = SimpleNamespace(
        state=State.LISTENING, frame_ms=80, silence_ms=0,
        cfg=SimpleNamespace(_dh_floor_ms=1200),
    )
    assert not box._pause_ready()
    box.session.turn.state = State.ARMED
    box.session.turn.silence_ms = 320
    assert not box._pause_ready()
    box.session.turn.silence_ms = 600
    assert box._pause_ready()
    box.session.turn.silence_ms = 0  # Even one resumed speech frame resets it.
    assert not box._pause_ready()
    box.session.turn.cfg._dh_floor_ms = 300
    box.session.turn.silence_ms = 80
    assert not box._pause_ready()
    box.session.turn.silence_ms = 160
    assert box._pause_ready()


def test_mouth_speculation_uses_the_early_commit_floor(monkeypatch):
    from server.turn.state_machine import State
    from engine import turn_endpoint

    monkeypatch.setenv("DH_TURN_FLOOR_ZH_MS", "1200")
    monkeypatch.setattr(turn_endpoint, "EARLY_FLOOR_MS", 100)
    box, _ = wrapper()
    box.session.turn = SimpleNamespace(
        state=State.ARMED, frame_ms=80, silence_ms=500,
        cfg=SimpleNamespace(_dh_floor_ms=1200, _dh_endpoint_lang="zh", _dh_clause_floor_ms=0),
        evidence=SimpleNamespace(audio_eot=0.98, text_eot=0.99,
                                 text="你好请介绍一下你自己"),
        high_audio_checks=2, text_stable_since_ms=1000,
        now_ms=lambda: 1200,
    )
    assert box._pause_ready()
    box.session.turn.evidence.audio_eot = 0.01
    assert not box._pause_ready()


def _armed_turn(silence_ms: float, *, floor_ms: float = 1200, elapsed_ms: float = 0,
                audio_eot=0.98, text_eot=0.99, armed_max_ms: int = 1600):
    """An ARMED Chinese turn whose evidence has already settled."""
    from server.turn.state_machine import State
    return SimpleNamespace(
        state=State.ARMED, frame_ms=80, silence_ms=silence_ms, turn_speech_ms=2000,
        cfg=SimpleNamespace(_dh_floor_ms=floor_ms, armed_max_ms=armed_max_ms,
                            _dh_endpoint_lang="zh", _dh_clause_floor_ms=0.0,
                            vad_threshold=0.5),
        evidence=SimpleNamespace(audio_eot=audio_eot, text_eot=text_eot,
                                 text="我刚才给你刷了算吗"),
        high_audio_checks=2, text_stable_since_ms=1000.0, armed_since_ms=0.0,
        now_ms=lambda: 1200.0,
    )


def test_early_window_follows_the_measured_opening_cost():
    """The window is this host's measured opening cost, not a fixed 600 ms."""
    box, _ = wrapper()
    box.session.metrics = SimpleNamespace(speculative_hit=False, t_commit=0.0, liveact_ms=600)
    assert box._opening_window_ms() == 800  # 600 measured + 200 margin
    box.session.metrics.liveact_ms = 2000
    assert box._opening_window_ms() == 1000  # clamped: never wider than a second
    box.session.metrics.liveact_ms = 120  # a very fast worker: the pre-change
    assert box._opening_window_ms() == 600  # window is a floor, never narrower
    box.session.metrics.liveact_ms = None
    assert box._opening_window_ms() == 800  # fallback 600 + margin


def test_settled_evidence_opens_a_full_window_before_the_floor(monkeypatch):
    """Both scores agreeing is what buys the earlier stage, and nothing else."""
    monkeypatch.setattr(spec_open, "OPEN_WINDOW_MS", 800)
    box, _ = wrapper()
    box.session.turn = _armed_turn(silence_ms=399)
    # Strong stable EOT now lowers the ordinary long-speech floor to 450 ms.
    # A learned clause pause still protects 1200 ms, so it exercises the
    # 1200 - 800 boundary without assuming the old long-speech override.
    box.session.turn.cfg._dh_clause_floor_ms = 1200.0
    assert spec_open.effective_floor_ms(box.session.turn) == 1200.0
    assert not box._pause_ready()  # 1200 - 800 = 400 ms of pause is the gate
    box.session.turn.silence_ms = 400
    assert box._pause_ready()
    # One unfinished vote and the old conservative window is back: the commit
    # itself may be held to `armed_max`, so an early stage would be wasted.
    box.session.turn.evidence.text_eot = 0.2
    assert not box._pause_ready()
    box.session.turn.evidence.text_eot = 0.99
    box.session.turn.evidence.audio_eot = 0.4
    assert not box._pause_ready()
    box.session.turn.evidence.audio_eot = 0.98
    box.session.turn.high_audio_checks = 1
    assert not box._pause_ready()
    box.session.turn.high_audio_checks = 2
    box.session.turn.text_stable_since_ms = 1150.0  # stable for only 50 ms
    assert not box._pause_ready()


def test_strong_eot_opening_uses_the_effective_floor_and_two_frame_minimum(monkeypatch):
    from engine import turn_endpoint

    monkeypatch.setattr(spec_open, "OPEN_WINDOW_MS", 800)
    monkeypatch.setattr(turn_endpoint, "STRONG_EOT_FLOOR_MS", 450)
    monkeypatch.setattr(turn_endpoint, "FLOOR_MIN_MS", 300)
    monkeypatch.setattr(turn_endpoint, "EARLY_FLOOR_MS", 0)
    box, _ = wrapper()
    turn = box.session.turn = _armed_turn(silence_ms=159)
    assert spec_open.effective_floor_ms(turn) == 450.0
    assert not box._pause_ready()
    turn.silence_ms = 160  # Two 80 ms frames still gate the opening.
    assert box._pause_ready()
    turn.evidence.audio_eot = 0.4
    assert spec_open.effective_floor_ms(turn) == 1200.0
    assert not box._pause_ready()


def test_the_stage_counter_resets_on_a_new_utterance():
    """The decision log reports how many stages one utterance paid for."""
    box, _ = wrapper()
    first = _armed_turn(silence_ms=600)
    assert box._note_open(first) == 1
    assert box._note_open(first) == 2
    second = _armed_turn(silence_ms=600)
    assert box._note_open(second) == 1


def test_a_worker_without_headroom_refuses_the_speculative_stage(monkeypatch):
    """Agreement is not enough: the stage has to fit in the worker's budget.

    A speculative stage is generated by the worker that is already producing the
    picture on screen, so the gate asks whether one stage fits the budget with
    room to spare. Two sources answer it: the idle pacer's measured watermark
    (paced profile) and the session's own `liveact_ms` (always present — on gpu2
    it is 360-580 ms against a 400 ms stage budget, so the gate stays shut).
    """
    monkeypatch.setenv("LIVEACT_CHUNK_SCHEDULE", "1,2")  # the gpu2 deployment
    box, _ = wrapper()
    # No pin here: an explicit `DH_SPEC_OPEN_WINDOW_MS` is an operator decision
    # and bypasses this gate, so the gate is exercised through the measured
    # window (600 ms opening + 200 margin = 800).
    box.session.metrics = SimpleNamespace(speculative_hit=False, t_commit=0.0, liveact_ms=600)
    box.session.turn = _armed_turn(silence_ms=400)
    video = SimpleNamespace(fps=20, idle_budget_sec=lambda: 2.0)
    assert box._stage_budget_sec() == 0.4  # 8 frames of picture per stage
    assert box._opening_window_ms() == 800
    assert not box._capacity_ok()  # a 600 ms opening does not fit a 400 ms stage
    box.session.metrics.liveact_ms = None
    assert not box._capacity_ok()  # nothing measured yet: no upside on a guess
    box.session.metrics.liveact_ms = 520
    box.session.ws = SimpleNamespace(video=video, idle_pacer=None)
    assert not box._capacity_ok()
    box.session.metrics.liveact_ms = 250  # a worker with room to spare
    assert box._capacity_ok()
    # 16 frames of picture per stage is 0.8 s of budget; a worker at 0.75 s per
    # stage has no room for a second one, a worker at 0.4 s does. The pacer's
    # measurement wins when there is one.
    box.session.ws.idle_pacer = SimpleNamespace(stage_frames=16, watermark=0.75)
    assert not box._capacity_ok()
    box.session.ws.idle_pacer.watermark = 0.4
    assert box._capacity_ok()
    monkeypatch.setattr(spec_open, "OPEN_LOAD_HEADROOM_FRAC", 0.0)
    box.session.ws.idle_pacer.watermark = 0.79
    assert box._capacity_ok()
    box.session.ws.idle_pacer.watermark = 0.81
    assert not box._capacity_ok()


@pytest.mark.asyncio
async def test_paced_normal_reply_keeps_idle_until_real_pcm_is_ready(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    box, live = wrapper()
    live.run_id = 'run-one'
    turn = await box.begin_turn(asyncio.Queue())
    assert live.opened == 0
    await box.feed(b'\x01\x00' * 960)
    assert live.opened == 0
    await box.feed(b'\x02\x00' * (19200 - 960))
    assert live.opened == 1
    assert b''.join(live.fed) == b'\x01\x00' * 960 + b'\x02\x00' * (19200 - 960)
    assert turn.actual is live.turn
    await box.end_turn()


@pytest.mark.asyncio
async def test_paced_session_can_prepare_speculative_mouth_with_safe_idle(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    box, live = wrapper()
    box._pause_ready = lambda **kwargs: True
    box.session._spec = SimpleNamespace(pcm_chunks=[b'\x01\x00' * 24000])
    await box._maybe_open()
    assert live.opened == 1
    assert live.fed == box.session._spec.pcm_chunks
    assert box.session._spec.pcm_chunks  # TTS cache remains usable.


@pytest.mark.asyncio
async def test_ordinary_listening_preserves_speculative_opening_with_pacing_available(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    box, live = wrapper()
    box.session.ws = SimpleNamespace(video=SimpleNamespace(_continuous_handoff=False))
    box._pause_ready = lambda **kwargs: True
    box.session._spec = SimpleNamespace(pcm_chunks=[b'\x01\x00' * 24000])
    await box._maybe_open()
    assert live.opened == 1
    box.session.metrics.speculative_hit = True
    promoted = await box.begin_turn(asyncio.Queue())
    assert promoted is live.turn
    assert box._deferred.pending is None
    await box.feed(box.session._spec.pcm_chunks[0])
    assert len(live.fed) == 1
    await box._shutdown()


@pytest.mark.asyncio
async def test_ordinary_fallback_opens_without_extra_pcm_or_idle_budget_wait(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    box, live = wrapper()
    box.session.ws = SimpleNamespace(video=SimpleNamespace(_continuous_handoff=False))
    turn = await box.begin_turn(asyncio.Queue())
    assert live.opened == 1
    assert turn is live.turn
    assert box._deferred.pending is None


@pytest.mark.asyncio
async def test_watcher_cannot_reopen_fast_finished_committed_input_before_playback():
    box, live = wrapper()
    box.session.metrics.t_commit = 1
    box.session.metrics.speculative_hit = True
    box.session._spec = SimpleNamespace(pcm_chunks=[b'\x01\x00' * 24000])
    box._pause_ready = lambda **kwargs: True
    committed = live.turn = SimpleNamespace(ended=True)
    await box._maybe_open()
    assert live.turn is committed
    assert live.opened == 0
    assert live.interrupts == 0


@pytest.mark.asyncio
async def test_interrupted_reply_speculates_only_after_boundary_and_idle_are_ready(monkeypatch):
    from server.turn.state_machine import State
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    monkeypatch.setattr(spec_open, 'effective_floor_ms', lambda turn: 1200)
    box, live = wrapper()
    video = SimpleNamespace(_continuous_handoff=True, _retiring_pending=True,
                            idle_budget_sec=lambda: 1.0)
    box.session.ws = SimpleNamespace(video=video,
        idle_pacer=SimpleNamespace(opening_budget_sec=lambda: .6))
    box.session.turn = SimpleNamespace(state=State.ARMED, silence_ms=1000,
        frame_ms=80, evidence=SimpleNamespace(text_eot=.95))
    box.session._spec = SimpleNamespace(pcm_chunks=[b'\x01\x00' * 24000])
    await box._maybe_open()
    assert live.opened == 0
    video._retiring_pending = False
    video.idle_budget_sec = lambda: .4
    await box._maybe_open()
    assert live.opened == 0
    video.idle_budget_sec = lambda: .95
    await box._maybe_open()
    assert live.opened == 1
    assert not box.session.metrics.t_commit
    assert live.played == []
    await box._shutdown()


@pytest.mark.asyncio
async def test_idle_budget_can_recover_after_two_seconds_without_losing_reply(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    box, _ = wrapper()
    elapsed = [0.0]
    monkeypatch.setattr(spec_open.time, 'monotonic', lambda: elapsed[0])
    async def advance(_): elapsed[0] += .6
    monkeypatch.setattr(spec_open.asyncio, 'sleep', advance)
    video = SimpleNamespace(_retiring_pending=False,
                            idle_budget_sec=lambda: .5 if elapsed[0] < 2.4 else 1.0)
    pacer = SimpleNamespace(opening_wait=False, opening_budget_sec=lambda: .9)
    box.session.ws = SimpleNamespace(video=video, idle_pacer=pacer)
    await box._wait_idle_budget(lambda: True)
    assert elapsed[0] >= 2.4
    assert not pacer.opening_wait


@pytest.mark.asyncio
async def test_unrecoverable_boundary_closes_session_instead_of_silent_reply_failure(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1')
    box, _ = wrapper()
    elapsed, closed = [0.0], []
    monkeypatch.setattr(spec_open.time, 'monotonic', lambda: elapsed[0])
    async def advance(_): elapsed[0] += 1
    async def close(**kwargs): closed.append(kwargs)
    monkeypatch.setattr(spec_open.asyncio, 'sleep', advance)
    pacer = SimpleNamespace(opening_wait=False, opening_budget_sec=lambda: .9)
    box.session.ws = SimpleNamespace(
        video=SimpleNamespace(_retiring_pending=True, idle_budget_sec=lambda: 1.0),
        idle_pacer=pacer, websocket=SimpleNamespace(close=close))
    with pytest.raises(TimeoutError):
        await box._wait_idle_budget(lambda: True)
    assert closed == [dict(code=1011, reason='continuous handoff reserve unavailable')]
    assert not pacer.opening_wait


@pytest.mark.asyncio
async def test_live_idle_with_measured_opening_cover_does_not_wait_for_fixed_900ms(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    box, _ = wrapper()
    video = SimpleNamespace(_retiring_pending=False, idle_budget_sec=lambda: .65)
    pacer = SimpleNamespace(opening_wait=False, opening_budget_sec=lambda: .55)
    box.session.ws = SimpleNamespace(video=video, idle_pacer=pacer)
    async def unexpected_sleep(_): raise AssertionError("healthy idle must open immediately")
    monkeypatch.setattr(spec_open.asyncio, "sleep", unexpected_sleep)
    await box._wait_idle_budget(lambda: True)
    assert not pacer.opening_wait


@pytest.mark.asyncio
async def test_improving_usable_reserve_can_recover_after_five_seconds(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    box, live = wrapper()
    elapsed = [0.0]
    live.video_frames = 1
    monkeypatch.setattr(spec_open.time, "monotonic", lambda: elapsed[0])
    async def advance(_):
        elapsed[0] += 1
        live.video_frames += 8
    async def unexpected_close(**kwargs): raise AssertionError("generator is progressing")
    monkeypatch.setattr(spec_open.asyncio, "sleep", advance)
    box.session.ws = SimpleNamespace(
        video=SimpleNamespace(_retiring_pending=False, idle_budget_sec=lambda: min(1, .1 + .1 * elapsed[0])),
        idle_pacer=SimpleNamespace(opening_wait=False, opening_budget_sec=lambda: .9),
        websocket=SimpleNamespace(close=unexpected_close))
    await box._wait_idle_budget(lambda: True)
    assert elapsed[0] == 8


@pytest.mark.asyncio
@pytest.mark.parametrize("improves", [False, True])
async def test_unusable_generated_frames_cannot_extend_handoff_forever(monkeypatch, improves):
    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    box, live = wrapper()
    elapsed, closed = [0.0], []
    live.video_frames = 0
    monkeypatch.setattr(spec_open.time, "monotonic", lambda: elapsed[0])
    async def advance(_):
        elapsed[0] += 1
        live.video_frames += 8
    async def close(**kwargs): closed.append(kwargs)
    monkeypatch.setattr(spec_open.asyncio, "sleep", advance)
    box.session.ws = SimpleNamespace(
        video=SimpleNamespace(_retiring_pending=False, idle_budget_sec=lambda: .01 * elapsed[0] if improves else .1),
        idle_pacer=SimpleNamespace(opening_wait=False, opening_budget_sec=lambda: .9),
        websocket=SimpleNamespace(close=close))
    with pytest.raises(TimeoutError): await box._wait_idle_budget(lambda: True)
    assert elapsed[0] <= (11 if improves else 6)
    assert len(closed) == 1
