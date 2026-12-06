import asyncio

import numpy as np

from engine import scripted_message
from server.turn.speaker_lock import FirstSpeakerLock
from server.config import TurnCfg
from server.turn.state_machine import Action, OpenTurn, State


class Embedder:
    def embed(self, pcm_f32, sample_rate=16000):
        return np.array([1.0, 0.0] if pcm_f32.mean() >= 0 else [0.0, 1.0], dtype=np.float32)


class Session:
    def __init__(self):
        self.turn = None
        self.spk_gate = FirstSpeakerLock(Embedder(), min_lock_sec=0.72, frame_ms=80)
        self.events = []

    async def on_audio(self, raw):
        frame = np.frombuffer(raw, dtype=np.int16)
        keep, action = self.spk_gate.decide(frame, 0.0 if not frame.any() else 1.0, 0.5)
        if action == "enroll":
            keep, event = self.spk_gate.enroll()
            self.events.append(event)
        elif action == "check":
            keep, event = self.spk_gate.check()
            self.events.append(event)
        if not keep:
            self.events.append("dropped")


def frame(value):
    return np.full(1280, value, dtype=np.int16).tobytes()


def test_scripted_voice_after_live_speaker_does_not_change_the_lock():
    async def run():
        session = Session()
        for _ in range(9):
            await session.on_audio(frame(1000))
        assert session.spk_gate.locked
        original = session.spk_gate.ref.copy()
        await session.on_audio(frame(0))
        for _ in range(6):
            await scripted_message.feed(session, frame(-1000))
        assert "ignore" not in session.events
        assert "dropped" not in session.events
        np.testing.assert_array_equal(session.spk_gate.ref, original)
        await session.on_audio(frame(0))
        for _ in range(6):
            await session.on_audio(frame(-1000))
        assert "ignore" in session.events
        assert "dropped" in session.events

    asyncio.run(run())


def test_scripted_voice_cannot_enroll_as_first_speaker():
    async def run():
        session = Session()
        for _ in range(9):
            await scripted_message.feed(session, frame(-1000))
        assert session.spk_gate.ref is None
        await session.on_audio(frame(0))
        for _ in range(9):
            await session.on_audio(frame(1000))
        assert session.spk_gate.locked

    asyncio.run(run())


def test_explicit_end_commits_only_the_scripted_turn():
    async def run(scripted):
        turn = OpenTurn(TurnCfg())
        turn.state = State.LISTENING
        turn.user_speaking = True
        actions = []

        class FakeSession:
            _dh_scripted_turn = scripted
            _collecting = True

            async def _dispatch(self, action):
                actions.append(action)

        session = FakeSession()
        session.turn = turn
        committed = await scripted_message.finish(session)
        assert committed is scripted
        assert actions == ([Action.COMMIT] if scripted else [])
        if scripted:
            assert turn.state == State.SPEAKING
            assert not await scripted_message.finish(session)

    asyncio.run(run(True))
    asyncio.run(run(False))
