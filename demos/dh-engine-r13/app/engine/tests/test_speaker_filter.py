"""Speaker monitoring must preserve checks and leave other languages alone."""
from types import SimpleNamespace
import sys

import pytest

from engine import speaker_filter


class Gate:
    def decide(self, frame, vad, threshold):
        return False, 'check'

    def enroll(self):
        return True, 'locked'

    def check(self):
        self.checked = True
        self.last_sim = 0.12
        return False, 'ignore'

    def reset(self):
        self.checked = False


def test_monitor_preserves_checks_but_passes_audio():
    gate = Gate()
    speaker_filter.monitor(gate)
    assert gate.decide(None, .9, .5) == (True, 'check')
    assert gate._dh_would_keep is False
    assert gate.check() == (True, None)
    assert gate.checked and gate.last_sim == .12
    assert gate.enroll() == (True, 'locked')
    gate.reset()
    assert gate.check() == (True, None)


@pytest.mark.parametrize('mode', ['monitor', 'enforce'])
def test_language_scoping_and_override(monkeypatch, mode):
    class Session:
        def __init__(self, lang):
            self.lang, self.spk_gate = lang, Gate()

        async def _on_frame(self, frame):
            return frame

        async def close(self):
            pass

    monkeypatch.setitem(sys.modules, 'server.session', SimpleNamespace(Session=Session))
    monkeypatch.setattr(speaker_filter, '_installed', False)
    monkeypatch.setenv('DH_ZH_SPEAKER_FILTER', mode)
    speaker_filter.install()
    speaker_filter.install()
    for lang in ('zh', 'hi', 'en'):
        gate = Session(lang).spk_gate
        expected = (True, None) if lang == 'zh' and mode == 'monitor' else (False, 'ignore')
        assert gate.check() == expected


def test_invalid_mode_fails_visibly(monkeypatch):
    monkeypatch.setattr(speaker_filter, '_installed', False)
    monkeypatch.setenv('DH_ZH_SPEAKER_FILTER', 'typo')
    with pytest.raises(ValueError, match='DH_ZH_SPEAKER_FILTER'):
        speaker_filter.install()


class Embedder:
    def __init__(self, similarities):
        self.values = iter(similarities)
        self.lengths = []

    def embed(self, pcm):
        import numpy as np
        self.lengths.append(len(pcm))
        value = next(self.values)
        if isinstance(value, Exception):
            raise value
        return np.array([value, 0.0], dtype=np.float32)


def buffered_session(similarities, enrolled=True):
    import numpy as np
    class Vad:
        calls = 0

        def __call__(self, frame):
            self.calls += 1
            return .95 if frame[0] else .0

        def reset(self):
            pass

    gate = SimpleNamespace(enabled=True, threshold=.38, embedder=Embedder(similarities),
                           ref=np.array([1., 0.]) if enrolled else None,
                           last_sim=0., reset=lambda: None)
    session = SimpleNamespace(spk_gate=gate, vad=Vad(),
                              cfg=SimpleNamespace(audio=SimpleNamespace(sample_rate=16000, frame_ms=80),
                                                  turn=SimpleNamespace(vad_threshold=.5)))
    async def event(name):
        session.events.append(name)
    session.events = []
    session._emit_speaker_lock = event
    speaker_filter.balanced(session)
    return session


async def feed_buffer(session, values, received):
    import numpy as np
    import time
    async def downstream(current, frame):
        prob = current.vad(frame)
        received.append((frame.copy(), prob))
        if prob >= .5:
            current._last_speech_at = time.monotonic()
    for value in values:
        await session._dh_speaker_input.on_frame(np.full(1280, value, np.int16), downstream)


def test_matched_audio_passes_in_order_before_the_score_returns():
    import asyncio
    session = buffered_session([.65])
    received = []
    async def run():
        await feed_buffer(session, [0]*6, received)
        await feed_buffer(session, list(range(1, 10)), received)
        assert [frame[0] for frame, _ in received] == [0]*6+list(range(1, 10))
        assert not session.spk_gate.embedder.lengths
        await feed_buffer(session, [10], received)
        assert [frame[0] for frame, _ in received] == [0]*6+list(range(1, 11))
        await feed_buffer(session, list(range(11, 30)), received)
        assert all(prob == .95 for _, prob in received[6:])
        assert session._dh_speaker_input.vad.source.calls == 35
        assert len(session.spk_gate.embedder.lengths) == 1
    asyncio.run(run())


def test_sustained_other_speaker_is_blocked_then_owner_can_return():
    import asyncio
    session = buffered_session([.10, .12, .11, .7])
    received = []
    async def run():
        await feed_buffer(session, [0]*6+[100]*19, received)
        assert [frame[0] for frame, _ in received] == [0]*6+[100]*19
        await feed_buffer(session, [100]*6, received)
        assert session._dh_speaker_input.phase == 'reject'
        # The confirming frame has already been delivered. Silence starts after it.
        assert [frame[0] for frame, _ in received[:26]] == [0]*6+[100]*20
        assert all(not frame.any() and prob == 0 for frame, prob in received[26:])
        # A rejected speaker remains rejected through an ordinary clause pause.
        paused = len(received)
        await feed_buffer(session, [0]*10+[100]*10, received)
        assert all(not frame.any() and prob == 0 for frame, prob in received[paused:])
        # A longer gap allows a new speaker to be verified and admitted.
        await feed_buffer(session, [0]*15+[200]*10, received)
        assert [frame[0] for frame, _ in received[-10:]] == [200]*10
        assert all(prob == .95 for _, prob in received[-10:])
    asyncio.run(run())


def test_a_pause_already_delivered_is_not_held_for_the_next_score():
    """The turn sees a short answer's pause before the next utterance is scored."""
    import asyncio
    import threading
    session = buffered_session([.7])
    started, finish = threading.Event(), threading.Event()

    def embed(pcm):
        import numpy as np
        started.set()
        finish.wait(2)
        return np.array([.7, 0.])

    session.spk_gate.embedder.embed = embed
    received = []

    async def run():
        await feed_buffer(session, [0]*6+[10]*4+[0]*3, received)
        assert [frame[0] for frame, _ in received] == [0]*6+[10]*4+[0]*3
        assert session._dh_speaker_input.phase == 'allow'
        blocked = asyncio.create_task(feed_buffer(session, [0]*3+[20]*10, received))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            assert [frame[0] for frame, _ in received] == (
                [0]*6+[10]*4+[0]*6+[20]*10)
        finally:
            finish.set()
        await blocked
        assert session._dh_speaker_input.phase == 'allow'

    asyncio.run(run())


def test_one_low_score_does_not_discard_owner_or_reorder_a_breath():
    import asyncio
    session = buffered_session([.2, .6])
    received = []
    async def run():
        await feed_buffer(session, [0]*6+list(range(1, 11))+[0, 0], received)
        assert [frame[0] for frame, _ in received] == [0]*6+list(range(1, 11))+[0, 0]
        await feed_buffer(session, list(range(11, 16)), received)
        assert [frame[0] for frame, _ in received] == [0]*6+list(range(1, 11))+[0, 0]+list(range(11, 16))
    asyncio.run(run())


def test_sustained_barge_in_releases_blocked_speech_while_host_is_speaking():
    import asyncio
    session = buffered_session([0.10])
    session.turn = SimpleNamespace(state="speaking")
    session.cfg.turn.interrupt_vad_threshold = .75
    session.cfg.turn.interrupt_min_speech_ms = 320
    received = []

    async def run():
        # Enter the post-silence verification phase, where ordinary speech is
        # held until the speaker embedder returns a decision.
        await feed_buffer(session, [0] * 6, received)
        await feed_buffer(session, [100] * 4, received)
        assert [frame[0] for frame, _ in received] == [0] * 6 + [100] * 4
        assert session._dh_speaker_input.phase == "allow"
        assert not session.spk_gate.embedder.lengths

    asyncio.run(run())


def test_barge_in_fast_path_emits_interrupt_before_speaker_verification():
    import asyncio
    import numpy as np
    from server.turn.state_machine import Action, OpenTurn, TurnCfg

    session = buffered_session([0.10])
    cfg = TurnCfg(
        vad_threshold=.5,
        interrupt_vad_threshold=.75,
        interrupt_min_speech_ms=320,
    )
    turn = OpenTurn(cfg, frame_ms=80)
    turn.on_bot_speaking()
    session.turn = turn
    session.cfg.turn = cfg
    actions = []
    received = []

    async def downstream(current, frame):
        prob = current.vad(frame)
        received.append((frame.copy(), prob))
        for action in turn.on_frame(prob):
            if action not in actions:
                actions.append(action)

    async def run():
        await session._dh_speaker_input.on_frame(
            np.zeros(1280, dtype="int16"), downstream)
        for _ in range(5):
            await session._dh_speaker_input.on_frame(
                np.zeros(1280, dtype="int16"), downstream)
        for _ in range(4):
            await session._dh_speaker_input.on_frame(
                np.full(1280, 100, dtype="int16"), downstream)
        assert actions == [Action.INTERRUPT, Action.USER_SPEECH_START]
        assert not session.spk_gate.embedder.lengths

    asyncio.run(run())


def test_endless_vad_speech_forces_endpoint_without_dropping_audio(monkeypatch):
    import asyncio
    session = buffered_session([0.10])
    session.turn = SimpleNamespace(state="listening", user_speaking=False)
    monkeypatch.setattr(
        speaker_filter.BalancedInput, "MAX_CONTINUOUS_SPEECH_MS", 160)
    received = []

    async def run():
        await feed_buffer(session, [0] * 6, received)
        session.turn.user_speaking = True
        await feed_buffer(session, [100] * 5, received)
        frames = [frame for frame, _ in received[6:]]
        assert all(frame[0] == 100 for frame in frames)
        assert received[6][1] == .95
        assert all(prob == 0 for _, prob in received[7:])

    asyncio.run(run())


def test_endpoint_safety_counts_vad_flicker_inside_the_user_turn(monkeypatch):
    """A quiet frame must not restart the 15 s no-response safety timer."""
    import asyncio
    session = buffered_session([0.10])
    session.turn = SimpleNamespace(state="listening", user_speaking=True)
    monkeypatch.setattr(
        speaker_filter.BalancedInput, "MAX_CONTINUOUS_SPEECH_MS", 240)
    received = []

    async def run():
        # The old counter accumulated only voiced frames, so alternating
        # speech/noise reset it forever and the user never got an endpoint.
        await feed_buffer(session, [100, 0, 100, 0, 100], received)
        assert session._dh_speaker_input.forced_endpoint
        assert received[-1][0][0] == 100
        assert received[-1][1] == 0

    asyncio.run(run())


def test_forced_endpoint_unblocks_the_real_turn_state_machine(monkeypatch):
    import asyncio
    import numpy as np
    from server.turn.state_machine import Action, OpenTurn, TurnCfg

    session = buffered_session([0.10])
    cfg = TurnCfg(
        vad_start_ms=80,
        vad_silence_ms=80,
        min_speech_for_turn_ms=160,
        hard_timeout_ms=400,
    )
    turn = OpenTurn(cfg, frame_ms=80)
    turn.state = turn.state.LISTENING
    turn.user_speaking = True
    turn.turn_speech_ms = 800
    session.turn = turn
    session.cfg.turn = cfg
    monkeypatch.setattr(
        speaker_filter.BalancedInput, "MAX_CONTINUOUS_SPEECH_MS", 160)
    actions = []

    async def downstream(current, frame):
        prob = current.vad(frame)
        actions.extend(turn.on_frame(prob))

    async def run():
        await session._dh_speaker_input.on_frame(
            np.zeros(1280, dtype="int16"), downstream)
        for _ in range(3):
            await session._dh_speaker_input.on_frame(
                np.full(1280, 100, dtype="int16"), downstream)
        assert Action.REQUEST_EOT_CHECK in actions
        assert turn.state.value in {"ARMED", "SPEAKING"}

    asyncio.run(run())


def test_short_answer_and_embedding_failure_are_fail_open():
    import asyncio
    async def run():
        for scores, phrase in [([], [10]*4+[0]*3), ([RuntimeError('unavailable')], [10]*10)]:
            session = buffered_session(scores)
            received = []
            await feed_buffer(session, [0]*6+phrase, received)
            assert [frame[0] for frame, _ in received] == [0]*6+phrase
            assert not session._dh_speaker_input.pending
    asyncio.run(run())


def test_ambiguous_speech_has_a_bounded_buffer():
    import asyncio
    session = buffered_session([.3]*6)
    received = []
    async def run():
        await feed_buffer(session, [0]*6+[10]*30, received)
        assert len(received) == 36
        assert [frame[0] for frame, _ in received[-30:]] == [10]*30
        assert not session._dh_speaker_input.pending
    asyncio.run(run())


def test_enrollment_is_longer_and_never_discards_first_speech():
    import asyncio
    session = buffered_session([1.0], enrolled=False)
    received = []
    async def run():
        await feed_buffer(session, [10]*29, received)
        assert session.spk_gate.ref is None
        assert len(received) == 29
        await feed_buffer(session, [10], received)
        assert session.events == ['locked']
        assert session.spk_gate.embedder.lengths == [38400]
        assert len(received) == 30
    asyncio.run(run())


def test_explicit_scripted_input_bypasses_filter_without_changing_reference():
    import asyncio
    import numpy as np
    session = buffered_session([.1]*3)
    received = []
    async def run():
        await feed_buffer(session, [0]*6+[10]*20, received)
        assert session._dh_speaker_input.phase == 'reject'
        reference = session.spk_gate.ref.copy()
        async def downstream(current, frame):
            received.append((frame.copy(), current.vad(frame)))
        await session._dh_speaker_input.on_frame(np.full(1280, 99, np.int16), downstream, trusted=True)
        assert received[-1][0][0] == 99
        assert np.array_equal(session.spk_gate.ref, reference)
    asyncio.run(run())


def test_reset_during_verification_cannot_replay_old_buffer():
    import asyncio
    import threading
    session = buffered_session([])
    started, finish = threading.Event(), threading.Event()
    def embed(pcm):
        import numpy as np
        started.set()
        finish.wait(2)
        return np.array([.7, 0.])
    session.spk_gate.embedder.embed = embed
    received = []
    async def run():
        await feed_buffer(session, [0]*6+[10]*9, received)
        pending = asyncio.create_task(feed_buffer(session, [10], received))
        try:
            assert await asyncio.to_thread(started.wait, 1)
            # Released before the score returns, so a reset cannot replay it.
            assert [frame[0] for frame, _ in received] == [0]*6+[10]*10
            session.spk_gate.reset()
        finally:
            finish.set()
        await pending
        assert [frame[0] for frame, _ in received] == [0]*6+[10]*10
        assert not session._dh_speaker_input.pending
    asyncio.run(run())


def test_rejected_input_is_rechecked_without_a_long_silent_gap():
    import asyncio
    session = buffered_session([.1, .1, .1, .7])
    received = []

    async def run():
        await feed_buffer(session, [0]*6+[10]*20, received)
        assert session._dh_speaker_input.phase == 'reject'
        # An owner returning while background speech keeps VAD active must
        # recover; the old state never checks a speaker again without 1.2s silence.
        await feed_buffer(session, [200]*40, received)
        assert session._dh_speaker_input.phase == 'allow'
        assert [frame[0] for frame, _ in received[-10:]] == [200]*10
        assert len(session.spk_gate.embedder.lengths) == 4

    asyncio.run(run())


def test_rechecking_does_not_admit_a_continuous_other_speaker():
    import asyncio
    session = buffered_session([.1]*30)
    received = []

    async def run():
        await feed_buffer(session, [0]*6+[100]*120, received)
        assert len(session.spk_gate.embedder.lengths) >= 6
        assert [frame[0] for frame, _ in received[:26]] == [0]*6+[100]*20
        assert all(not frame.any() and prob == 0 for frame, prob in received[26:])

    asyncio.run(run())
