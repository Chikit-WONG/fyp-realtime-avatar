import asyncio
import json
from types import SimpleNamespace as NS

import pytest

from engine.listening_feedback import (
    MAX_VOICE_FEEDBACK_PER_TURN,
    VOICE_FEEDBACK_MIN_GAP_SEC,
    Decision,
    Listener,
    parse_decision,
    stable_prefix,
    wrap_session,
)
from server.turn.state_machine import Action, State


@pytest.mark.parametrize("raw", ["not json", "[]", '{"decision":"anything"}',
    json.dumps(dict(decision="backchannel", text="This is much too long for a feedback",
                    affect="calm", action="none")),
    json.dumps(dict(decision="backchannel", text="(微笑)嗯", affect="calm", action="smile")),
    json.dumps(dict(decision="backchannel", text="是吗？", affect="surprise", action="surprise"))])
def test_invalid_listener_output_fails_silent(raw):
    assert parse_decision(raw, "zh") == Decision()


def test_native_hindi_feedback_and_revision_boundaries():
    raw = json.dumps(dict(decision="backchannel", text="अच्छा", affect="happy", action="smile"), ensure_ascii=False)
    assert parse_decision(raw, "hi").text == "अच्छा"
    assert parse_decision(raw.replace("अच्छा", "okay"), "hi") == Decision()
    assert stable_prefix("今天终于收到", "今天终于收到了", "zh") == "今天终于收到"
    assert stable_prefix("मैं परेशान", "मैं परेशानी", "hi") == "मैं"


def test_long_user_turn_allows_three_low_frequency_voice_backchannels():
    listener = Listener(object())
    now = 100.0
    listener.last_spoken_at = 0.0
    assert listener._voice_feedback_allowed(now)

    listener.voice_feedback_count = 1
    listener.last_spoken_at = now
    assert not listener._voice_feedback_allowed(
        now + VOICE_FEEDBACK_MIN_GAP_SEC - 0.01
    )
    assert listener._voice_feedback_allowed(now + VOICE_FEEDBACK_MIN_GAP_SEC)

    listener.voice_feedback_count = MAX_VOICE_FEEDBACK_PER_TURN
    listener.last_spoken_at = 0.0
    assert not listener._voice_feedback_allowed(now)


def test_feedback_turn_timestamps_do_not_leak_into_formal_metrics():
    class Base:
        def __init__(self):
            self.metrics = NS(to_dict=lambda: {"formal": True})
        def _metrics_payload(self):
            return {"with_live_timing": True}
    s = wrap_session(Base)()
    auxiliary = object()
    s._listener.last_media_turn = auxiliary
    s._avatar_live = NS(turn=auxiliary)
    assert s._metrics_payload() == {"formal": True}
    s._avatar_live.turn = object()
    assert s._metrics_payload() == {"with_live_timing": True}


class Live:
    alive = True
    sid = "test"
    run_id = "test-run"
    LISTEN_PROMPT = "rest"
    turn = None

    def __init__(self):
        self.calls = []
        self.client = NS(set_prompt=self.prompt)

    async def prompt(self, *args, **kwargs):
        self.calls.append(("prompt", args, kwargs))

    async def begin_turn(self, queue):
        self.calls.append(("begin",))
        self.turn = NS(ended=False, aborted=False, started=asyncio.Event(), playback_task=None)
        return self.turn

    async def feed(self, pcm):
        self.calls.append(("feed", pcm))

    async def end_turn(self):
        self.turn.ended = True
        self.turn.playback_task = asyncio.create_task(asyncio.sleep(0))
        self.turn.started.set()

    async def resume_idle(self):
        self.calls.append(("resume",))

    def abort_playback(self):
        self.calls.append(("abort",))

    async def interrupt(self):
        self.calls.append(("interrupt",))


def session():
    live = Live()
    s = NS(_avatar_live=live, _closed=False, _collecting=True,
           _semantic_feedback_active=False, _frame_i=1, _preview=(1, "我今天终于考过了后来"),
           turn=NS(state=State.LISTENING, silence_ms=0), metrics=NS(t_commit=0),
           comps=NS(tts=NS(sample_rate=24000)), sid="test", lang="zh", spk_id="cloned-voice",
           cfg=NS(models=NS(tts_sample_rate=24000)), history=[{"role":"system","content":"persona"}])
    s._owns_live = lambda live: live.sid == s.sid
    s._interrupt_client_payload = lambda kind, live: {"type": kind}
    controller = Listener(s)
    s.messages = []

    async def send(obj):
        s.messages.append(obj)
        if obj["type"] == "feedback_done":
            controller.done.set()
    s.send_json = send

    async def tts(*args, **kwargs):
        assert kwargs["preempt"] is False
        yield b"\x00\x04" * 12000
    s._tts = tts
    return s, controller, live


def test_feedback_preserves_user_floor_history_and_cloned_voice():
    async def run():
        s, listener, live = session()
        before = list(s.history)
        await listener.speak(Decision("backchannel", "哇", "happy", "smile"), s._preview[1], 0)
        assert s.turn.state == State.LISTENING
        assert s.history == before
        assert s._collecting
        assert listener.spoken
        assert not s._semantic_feedback_active
        assert ("resume",) in live.calls
        assert not any(c[0] == "interrupt" for c in live.calls)
        assert any(m["type"] == "listener_feedback" for m in s.messages)
    asyncio.run(run())


@pytest.mark.parametrize('pcm', [bytes(48000), b'\x05\x00' * 24000, b'\x01'],
                         ids=['zero', 'floor-noise', 'odd-byte'])
def test_near_floor_or_invalid_feedback_never_opens_a_mouth_turn(pcm):
    async def run():
        s, listener, live = session()

        async def tts(*args, **kwargs):
            yield pcm

        s._tts = tts
        await listener.speak(Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0)
        assert not live.calls
        assert not listener.spoken
        assert listener.voice_feedback_count == 0
        assert not listener.events
        assert not s.messages
        assert not s._semantic_feedback_active
    asyncio.run(run())


def test_low_but_non_floor_feedback_is_not_discarded():
    async def run():
        s, listener, live = session()

        async def tts(*args, **kwargs):
            yield b'\x21\x00' * 12000  # Below the .005 onset threshold, above the noise floor.

        s._tts = tts
        await listener.speak(Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0)
        assert listener.spoken
        assert listener.voice_feedback_count == 1
        assert any(call[0] == 'feed' for call in live.calls)
    asyncio.run(run())


def test_unsent_or_cancelled_feedback_is_not_recorded_as_delivered():
    async def run():
        s, listener, live = session()
        queued = asyncio.Event()

        async def send(obj):
            s.messages.append(obj)
            if obj['type'] == 'feedback_done':
                queued.set()  # Sending finished, actual playback has not.

        s.send_json = send
        task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(queued.wait(), .3)
            assert not listener.spoken
            assert listener.voice_feedback_count == 0
            assert not listener.events
            assert not any(m['type'] == 'listener_feedback' for m in s.messages)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert not listener.events

    asyncio.run(run())


def test_started_signal_does_not_finish_feedback_before_pcm_task_exists():
    async def run():
        s, listener, live = session()
        ready = asyncio.Event()
        async def delayed_end():
            live.turn.ended = True
            live.turn.started.set()
            async def assign():
                await ready.wait()
                live.turn.playback_task = asyncio.create_task(asyncio.sleep(0))
            asyncio.create_task(assign())
        live.end_turn = delayed_end
        task = asyncio.create_task(listener.speak(Decision("backchannel", "嗯", "calm", "none"), s._preview[1], 0))
        await asyncio.sleep(.03)
        assert not any(m["type"] == "feedback_done" for m in s.messages)
        assert not task.done()
        ready.set()
        await task
        assert any(m["type"] == "feedback_done" for m in s.messages)
    asyncio.run(run())


def test_listener_respond_only_prepares_speculation_without_seizing_floor(monkeypatch):
    async def run():
        s, listener, live = session()
        s.asr = NS(text=s._preview[1])
        s.turn.turn_speech_ms = 2000
        s.cfg.models.persona = 'persona'
        s._spec = None
        calls = []

        async def decide(llm, payload, lang):
            return Decision('respond')

        async def start_spec(**kwargs):
            calls.append(kwargs)
            listener.epoch += 1

        s.comps.llm = object()
        s._start_spec = start_spec
        monkeypatch.setattr('engine.listening_feedback.decide', decide)
        monkeypatch.setattr('engine.listening_feedback.stable_prefix', lambda a, b, lang: b)
        await asyncio.wait_for(listener.run(0), .5)
        assert calls == [dict(preview_text=s._preview[1], arm_tts=False)]
        assert not live.calls
        assert s.turn.state == State.LISTENING
        assert not listener.media_active
        assert not listener.spoken

    asyncio.run(run())


def test_formal_audio_still_draining_blocks_feedback():
    s, listener, live = session()
    live.turn = NS(ended=True)
    s._open_playback_id = 7
    assert listener.available_live() is None


def test_shadow_preserves_existing_feedback_and_reset_clears_context(monkeypatch):
    monkeypatch.setenv("DH_SEMANTIC_FEEDBACK", "shadow")
    class Base:
        def __init__(self):
            self.calls = []
        async def _backchannel_after_listen(self):
            self.calls.append("original_feedback")
        async def on_control(self, msg):
            self.calls.append(msg["type"])
    async def run():
        s = wrap_session(Base)()
        await s._backchannel_after_listen()
        assert s.calls == ["original_feedback"]
        for kind in ["reset", "set_persona"]:
            s._listener.events.append({"kind": "voice", "text": "旧反馈"})
            await s.on_control({"type": kind})
            assert s._listener.events == []
    asyncio.run(run())


@pytest.mark.parametrize("change", ["revision", "voice", "commit", "pause", "speculative"])
def test_candidate_rechecked_after_tts(change):
    async def run():
        s, listener, live = session()
        async def tts(*args, **kwargs):
            yield b"\x00\x04" * 12000
            if change == "revision":
                s._preview = (1, "不是考过我说的是没过")
            elif change == "voice":
                s.spk_id = "replacement"
            elif change == "commit":
                s.metrics.t_commit = 1
            elif change == "pause":
                s.turn.state = State.ARMED
            else:
                s._avatar_live = NS(_early=object(), alive=True, sid="test")
        s._tts = tts
        await listener.speak(Decision("backchannel", "哇", "happy", "smile"), s._preview[1], 0)
        assert not live.calls
        assert not listener.spoken
    asyncio.run(run())


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_cancel_feedback_aborts_only_auxiliary_playback(cleanup_fails):
    async def run():
        s, listener, live = session()
        reached = asyncio.Event()
        async def end():
            reached.set()
            await asyncio.Event().wait()
        live.end_turn = end
        if cleanup_fails:
            async def failed_interrupt():
                live.calls.append(("interrupt",))
                raise ConnectionError("worker unavailable")
            live.interrupt = failed_interrupt
        task = asyncio.create_task(listener.speak(Decision("backchannel", "嗯", "calm", "attentive"), s._preview[1], 0))
        await reached.wait()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert ("interrupt",) in live.calls
        assert not s._semantic_feedback_active
        assert not listener.media_active
        assert listener.live is None
        assert s.turn.state == State.LISTENING
    asyncio.run(run())


@pytest.mark.parametrize('replacement', ['turn', 'owner'])
def test_cancelled_feedback_does_not_interrupt_replacement_playback(replacement):
    async def run():
        s, listener, live = session()
        sent = asyncio.Event()

        async def send(obj):
            s.messages.append(obj)
            if obj['type'] == 'feedback_done':
                sent.set()

        s.send_json = send
        task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(sent.wait(), .5)
            if replacement == 'turn':
                live.turn = NS(ended=False, aborted=False)
            else:
                s._owns_live = lambda candidate: False
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert ('abort',) not in live.calls
        assert ('interrupt',) not in live.calls
        assert not any(m['type'] == 'cut_audio' for m in s.messages)
        assert not listener.events
        assert not listener.media_active
        assert not s._semantic_feedback_active

    asyncio.run(run())


@pytest.mark.parametrize('own_queue', [False, True])
def test_cancel_during_begin_only_cleans_turn_with_its_queue(own_queue):
    async def run():
        s, listener, live = session()
        published = asyncio.Event()

        async def begin(queue):
            live.turn = NS(ended=False, aborted=False,
                           play_q=queue if own_queue else asyncio.Queue())
            published.set()
            await asyncio.Event().wait()

        live.begin_turn = begin
        task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(published.wait(), .5)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert (('abort',) in live.calls) is own_queue
        assert (('interrupt',) in live.calls) is own_queue
        assert any(m['type'] == 'cut_audio' for m in s.messages) is own_queue
        assert not listener.media_active
        assert not s._semantic_feedback_active
        assert not listener.events

    asyncio.run(run())


def draining_session():
    s, listener, live = session()
    s.ws = NS(_feedback=True, _bot_done=True, _held=[],
              video=NS(awaiting_epoch=False, _display='sync'), audio=NS(queued=.1))
    sent = asyncio.Event()

    async def send(obj):
        s.messages.append(obj)
        if obj['type'] == 'feedback_done':
            sent.set()

    s.send_json = send
    return s, listener, live, sent


@pytest.mark.parametrize('invalid', ['off', 'held', 'unreleased', 'long', 'nan',
                                    'owner', 'turn', 'closed', 'sender', 'formal'])
def test_feedback_drain_rejects_unreleased_or_unowned_tail(monkeypatch, invalid):
    monkeypatch.setenv('DH_FEEDBACK_DRAIN_ON_COMMIT', '1')

    async def run():
        s, listener, live, sent = draining_session()
        listener.task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(sent.wait(), .5)
            if invalid == 'off': monkeypatch.delenv('DH_FEEDBACK_DRAIN_ON_COMMIT')
            elif invalid == 'held': s.ws._held = [b'pcm']
            elif invalid == 'unreleased': s.ws.video.awaiting_epoch = True
            elif invalid == 'long': s.ws.audio.queued = .401
            elif invalid == 'nan': s.ws.audio.queued = float('nan')
            elif invalid == 'owner': s._owns_live = lambda candidate: False
            elif invalid == 'turn': live.turn = NS()
            elif invalid == 'closed': s._closed = True
            elif invalid == 'sender': live.turn.playback_task = None
            elif invalid == 'formal': s.ws._feedback = False
            await listener.stop(allow_finish=True)
            assert listener._drain_task is None
            assert listener.task is None
        finally:
            await listener.stop()

    asyncio.run(run())


@pytest.mark.parametrize('finish', ['complete', 'interrupt', 'timeout'])
def test_short_released_feedback_drain_is_bounded_and_interruptible(monkeypatch, finish):
    monkeypatch.setenv('DH_FEEDBACK_DRAIN_ON_COMMIT', '1')

    async def run():
        s, listener, live, sent = draining_session()
        listener.task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        original = listener.task
        try:
            await asyncio.wait_for(sent.wait(), .5)
            await asyncio.wait_for(listener.stop(allow_finish=True), .1)
            assert not original.done()
            assert listener.draining()
            waiter = asyncio.create_task(listener.wait_tail())
            await asyncio.sleep(0)
            assert not waiter.done()
            if finish == 'complete':
                live.turn._dh_playback_finished = True
                listener.done.set()
                await asyncio.wait_for(waiter, .5)
                assert listener.events == [dict(kind='voice', text='嗯', action='none')]
                assert ('interrupt',) not in live.calls
            elif finish == 'interrupt':
                await asyncio.wait_for(listener.stop(), .5)
                await asyncio.gather(waiter, return_exceptions=True)
                assert waiter.cancelled()
                assert ('interrupt',) in live.calls
            else:
                await asyncio.wait_for(waiter, .8)
                assert ('interrupt',) in live.calls
                assert not listener.events
            assert original.done()
            assert not listener.draining()
            assert not s._semantic_feedback_active
        finally:
            await listener.stop()

    asyncio.run(run())


def test_commit_dispatch_stays_free_and_reply_context_waits_for_heard_feedback(monkeypatch):
    monkeypatch.setenv('DH_FEEDBACK_DRAIN_ON_COMMIT', '1')

    class Base:
        async def _dispatch(self, action):
            self.dispatched.append(action)

        async def _cut_lingering_playback(self, reason):
            self.cut_context = list(self._listener.events)

    async def run():
        template, listener, live, sent = draining_session()
        s = wrap_session(Base)()
        s.__dict__.update(template.__dict__)
        s._listener = listener
        listener.session = s
        s.dispatched = []
        s.cut_context = None
        listener.task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(sent.wait(), .5)
            await asyncio.wait_for(s._dispatch(Action.COMMIT), .1)
            assert s.dispatched == [Action.COMMIT]
            reply = asyncio.create_task(s._cut_lingering_playback('new reply'))
            await asyncio.sleep(0)
            assert s.cut_context is None
            live.turn._dh_playback_finished = True
            listener.done.set()
            await asyncio.wait_for(reply, .5)
            assert s.cut_context == [dict(kind='voice', text='嗯', action='none')]
        finally:
            await listener.stop()

    asyncio.run(run())


def test_feedback_cleanup_rechecks_turn_after_cut_notification():
    async def run():
        s, listener, live = session()
        sent = asyncio.Event()

        async def send(obj):
            s.messages.append(obj)
            if obj['type'] == 'feedback_done':
                sent.set()
            elif obj['type'] == 'cut_audio':
                live.turn = NS(ended=False, aborted=False)

        s.send_json = send
        task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(sent.wait(), .5)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        assert ('abort',) in live.calls
        assert ('interrupt',) not in live.calls
        assert not listener.events

    asyncio.run(run())


def test_feedback_callbacks_never_mark_bot_speaking_or_finish_user_turn():
    class Base:
        def __init__(self):
            self.calls = []
        async def _on_live_playback_start(self):
            self.calls.append("bot_speaking")
        async def _on_live_timing(self, *args):
            self.calls.append("timing")
        async def on_control(self, msg):
            self.calls.append(msg["type"])
    async def run():
        s = wrap_session(Base)()
        s._semantic_feedback_active = s._listener.media_active = True
        s._listener.current = lambda epoch: True
        s._listener.valid_until = float("inf")
        s._listener.latest = lambda: ""
        s.turn = NS(state=State.LISTENING)
        await s._on_live_playback_start()
        await s._on_live_timing("first_chunk", {})
        await s.on_control({"type": "feedback_playback_done"})
        assert s._listener.done.is_set()
        assert s.calls == []
        s._semantic_feedback_active = False
        await s._on_live_playback_start()
        assert s.calls == ["bot_speaking"]
    asyncio.run(run())


def test_auxiliary_media_finisher_marks_completed_turn_without_formal_playback_lease():
    from engine.tests.test_playback_lifecycle import feedback_session

    class Base:
        async def on_control(self, msg):
            raise AssertionError('auxiliary completion must not finish the user turn')

    async def run():
        template, live = feedback_session()
        s = wrap_session(Base)()
        s.ws = template.ws
        s._owns_live = template._owns_live
        s._listener.live = live
        s._listener.last_media_turn = live.turn
        s._listener.media_active = True
        await s.on_control({'type': 'feedback_playback_done'})
        assert s._listener.done.is_set()
        assert live.turn._dh_playback_finished

    asyncio.run(run())


@pytest.mark.parametrize('finish', ['complete', 'interrupt', 'timeout'])
def test_commit_does_not_cancel_empty_pcm_before_active_finisher_ack(monkeypatch, finish):
    monkeypatch.setenv('DH_FEEDBACK_DRAIN_ON_COMMIT', '1')

    async def run():
        from engine.playback_lifecycle import mark_feedback_finished

        s, listener, live, sent = draining_session()
        s._listener = listener
        s.ws.audio.queued = 0
        s.ws._finisher = asyncio.create_task(asyncio.sleep(10))
        listener.task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        original = listener.task
        try:
            await asyncio.wait_for(sent.wait(), .5)
            await asyncio.wait_for(listener.stop(allow_finish=True), .1)
            assert listener.draining()
            assert not original.done()
            waiter = asyncio.create_task(listener.wait_tail())
            if finish == 'complete':
                # The real transport polls at 80ms; simulate that scheduling
                # window with no audio left, not another PCM write.
                await asyncio.sleep(.08)
                s.ws.video._display = 'listen'
                assert mark_feedback_finished(s)
                listener.done.set()
                await asyncio.wait_for(waiter, .5)
                assert listener.events == [dict(kind='voice', text='嗯', action='none')]
                assert ('interrupt',) not in live.calls
            elif finish == 'interrupt':
                await asyncio.wait_for(listener.stop(), .5)
                await asyncio.gather(waiter, return_exceptions=True)
                assert waiter.cancelled()
                assert ('interrupt',) in live.calls
                assert not listener.events
            else:
                await asyncio.wait_for(waiter, .5)
                assert ('interrupt',) in live.calls
                assert not listener.events
            assert original.done()
            assert not listener.draining()
        finally:
            await listener.stop()
            s.ws._finisher.cancel()
            await asyncio.gather(s.ws._finisher, return_exceptions=True)

    asyncio.run(run())


@pytest.mark.parametrize('finisher', ['missing', 'done'])
def test_empty_pcm_without_active_finisher_is_not_waitable(monkeypatch, finisher):
    monkeypatch.setenv('DH_FEEDBACK_DRAIN_ON_COMMIT', '1')

    async def run():
        s, listener, live, sent = draining_session()
        s.ws.audio.queued = 0
        if finisher == 'done':
            s.ws._finisher = asyncio.create_task(asyncio.sleep(0))
            await s.ws._finisher
        listener.task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(sent.wait(), .5)
            await listener.stop(allow_finish=True)
            assert listener._drain_task is None
            assert listener.task is None
            assert ('interrupt',) in live.calls
            assert not listener.events
        finally:
            await listener.stop()

    asyncio.run(run())


@pytest.mark.parametrize('paced', [False, True])
@pytest.mark.parametrize('allow_finish', [False, True])
def test_empty_pcm_commit_race_with_actual_transport_finisher(monkeypatch, paced, allow_finish):
    monkeypatch.setenv('DH_FEEDBACK_DRAIN_ON_COMMIT', '1')
    monkeypatch.setenv('DH_LIVEACT_PLAYBACK_PACING', '1' if paced else '0')

    async def run():
        import time
        from engine.media import AvatarVideoTrack, PcmAudioTrack, SessionTransport
        from engine.playback_lifecycle import mark_feedback_finished
        from engine.tests.test_media import POSTER, Socket, jpeg

        s, listener, live, sent = draining_session()
        s._listener = listener
        audio = PcmAudioTrack()
        video = AvatarVideoTrack(POSTER, clock=lambda: audio.position, audio=audio)
        for index in range(4):
            video.put_jpeg(jpeg('blue'), index * 50, index)
        video.begin_turn(0)
        video.start_speech(0)
        assert video._tick() and video._drawn == 0

        async def control(message):
            assert message == {'type': 'feedback_playback_done'}
            if listener.media_active:
                assert mark_feedback_finished(s)
                listener.done.set()

        transport = s.ws = SessionTransport(Socket(), audio, video, control=control)
        transport._feedback = transport._bot_done = True
        listener.task = asyncio.create_task(listener.speak(
            Decision('backchannel', '嗯', 'calm', 'none'), s._preview[1], 0))
        try:
            await asyncio.wait_for(sent.wait(), .5)
            audio.put(b'\x10\x00' * 1920, 24000)
            transport._watch_playback()
            await asyncio.sleep(0)  # Real finisher is now in its 80ms poll.
            assert not transport._finisher.done()
            # A late sender callback can consume these ready packets in one
            # batch; use the real recv path without spending wall time here.
            audio._started_at = time.monotonic() - 1
            for _ in range(4):
                await audio.recv()
            assert audio.position == .08 and audio.queued == 0
            assert video._tick() and video._drawn == 1
            await listener.stop(allow_finish=allow_finish)
            if allow_finish:
                assert listener.draining()
                await asyncio.wait_for(listener.wait_tail(), .5)
                assert live.turn._dh_playback_finished
                assert listener.events == [dict(kind='voice', text='嗯', action='none')]
                assert ('interrupt',) not in live.calls
            else:
                assert ('interrupt',) in live.calls
                assert not listener.events
            assert video._seen_frames == {('unknown', 0), ('unknown', 1)}
        finally:
            await listener.stop()
            finisher = transport._finisher
            transport.close()
            if finisher is not None:
                await asyncio.gather(finisher, return_exceptions=True)
            audio.stop()
            video.stop()

    asyncio.run(run())
