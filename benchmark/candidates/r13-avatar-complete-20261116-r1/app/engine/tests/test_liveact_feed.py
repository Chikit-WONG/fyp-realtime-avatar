"""The burst/real-min decoupling is opt-in and preserves the configured gate."""
import asyncio
from types import SimpleNamespace

from engine import liveact_feed  # must come first: it puts `server` on sys.path
from server.avatar.live import AvatarLive
from server.session import Session
from server.turn.state_machine import Action, State


class Stub:
    """Just the one method the patched function calls."""

    def __init__(self, stage: float) -> None:
        self._stage = stage

    def _speech_first_stage_sec(self) -> float:
        return self._stage


def test_off_by_default_changes_nothing(monkeypatch):
    monkeypatch.delenv("DH_LIVEACT_BURST_KEEP_REAL_MIN", raising=False)
    monkeypatch.delenv("DH_LIVEACT_BURST_FIRST_STAGE_ONLY", raising=False)
    before = AvatarLive._speech_real_min_sec
    assert liveact_feed.install() is False
    assert AvatarLive._speech_real_min_sec is before


def test_continuous_two_latent_schedule_uses_real_full_stage_pcm(monkeypatch):
    class Live:
        def _speech_real_min_sec(self): return .8
        def _speech_first_stage_sec(self): return .4
    monkeypatch.setattr('server.avatar.live.AvatarLive', Live)
    monkeypatch.setattr(liveact_feed, '_short_schedule_installed', False)
    monkeypatch.setenv('LIVEACT_CHUNK_SCHEDULE', '1,2')
    monkeypatch.delenv('DH_LIVEACT_BURST_KEEP_REAL_MIN', raising=False)
    assert liveact_feed._install_short_schedule_gate()
    live = Live()
    live.client = SimpleNamespace(chunk_schedule='1,2')
    live.turn = None
    assert live._speech_real_min_sec() == .4
    live.turn = SimpleNamespace(first_chunk_at=5)
    assert live._speech_real_min_sec() == .4
    live.client.chunk_schedule = '1,2,4'
    assert live._speech_real_min_sec() == .8
    live.client.chunk_schedule = '1,2'
    monkeypatch.setenv('DH_LIVEACT_BURST_KEEP_REAL_MIN', '1')
    assert live._speech_real_min_sec() == .8


def test_next_burst_opening_does_not_inherit_previous_steady_gate(monkeypatch):
    monkeypatch.setenv('DH_LIVEACT_BURST_FIRST_STAGE_ONLY', '1')
    monkeypatch.delenv('DH_LIVEACT_BURST_KEEP_REAL_MIN', raising=False)
    live = SimpleNamespace(fps=20, turn=SimpleNamespace(ended=True, first_chunk_at=5),
        _speech_real_min_sec=lambda: .8, _burst_enabled=lambda: True,
        _chunk_burst_pattern=lambda: (2, 4))
    assert liveact_feed.opening_real_min_sec(live) == .4
    live._burst_enabled = lambda: False
    assert liveact_feed.opening_real_min_sec(live) == .8


def test_keeps_the_configured_minimum_next_to_a_short_stage(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_BURST_KEEP_REAL_MIN", "1")
    monkeypatch.setenv("LIVEACT_SPEECH_REAL_MIN_SEC", "0.80")
    assert liveact_feed.install() is True
    # A 0.4 s burst stage no longer drags the gate down to 0.4 s.
    assert AvatarLive._speech_real_min_sec(Stub(0.4)) == 0.8
    # A stage longer than the configured value still wins, as upstream.
    assert AvatarLive._speech_real_min_sec(Stub(1.2)) == 1.2
    # No configured value: the stage is the requirement, as upstream.
    monkeypatch.delenv("LIVEACT_SPEECH_REAL_MIN_SEC")
    assert AvatarLive._speech_real_min_sec(Stub(0.4)) == 0.4


class TurnStub:
    """The turn fields `_speech_first_stage_sec` reads, plus STEADY_CHUNK_SEC."""

    STEADY_CHUNK_SEC = 0.80

    def __init__(self, first_chunk_at: float = 0.0) -> None:
        self.turn = SimpleNamespace(offset_sec=3.0, real_end_sec=3.44,
                                    first_chunk_at=first_chunk_at)
        self.asked = 0

    fps = 20

    def _burst_enabled(self) -> bool:
        return True  # upstream only returns the short stage while bursted

    def _chunk_burst_pattern(self):
        return (2, 4)

    def _speech_first_stage_sec(self) -> float:
        self.asked += 1
        return 0.40


def test_first_stage_only_keeps_the_steady_stage_long(monkeypatch):
    monkeypatch.setenv("DH_LIVEACT_BURST_FIRST_STAGE_ONLY", "1")
    assert liveact_feed.install() is True
    patched = AvatarLive._speech_first_stage_sec
    # Before the opening chunk is emitted the short stage owns admit and pad,
    # even when something already fed the turn's first 0.4 s (spec_open).
    opening = TurnStub(first_chunk_at=0.0)
    assert patched(opening) == 0.40
    # After the first chunk the steady stage is back for every later chunk.
    speaking = TurnStub(first_chunk_at=4.2)
    assert patched(speaking) == 0.80
    # No turn at all (idle/listen) is upstream's business.
    idle = TurnStub()
    idle.turn = None
    assert patched(idle) == 0.40
    assert AvatarLive._speech_first_stage_sec is patched


def test_pause_burst_stops_on_armed_pause_and_restarts_on_resume(monkeypatch):
    calls = []

    async def original(self, action):
        calls.append(("dispatch", action))

    class Live:
        async def set_user_speech_burst(self, active):
            calls.append(("burst", active))

    monkeypatch.setattr(Session, "_dispatch", original)
    monkeypatch.setattr(liveact_feed, "_pause_burst_installed", False)
    monkeypatch.setenv("DH_LIVEACT_PAUSE_BURST", "1")
    assert liveact_feed.install()
    session = SimpleNamespace(
        turn=SimpleNamespace(state=State.ARMED),
        _avatar_live=Live(),
        _owns_live=lambda live: True,
        _start_listen_burst=lambda: calls.append(("restart",)),
    )

    async def run():
        await Session._dispatch(session, Action.REQUEST_EOT_CHECK)
        await Session._dispatch(session, Action.REQUEST_EOT_CHECK)
        session.turn.state = State.LISTENING
        await Session._dispatch(session, Action.USER_SPEECH_RESUME)

    asyncio.run(run())
    assert calls == [
        ("burst", False),
        ("dispatch", Action.REQUEST_EOT_CHECK),
        ("dispatch", Action.REQUEST_EOT_CHECK),
        ("dispatch", Action.USER_SPEECH_RESUME),
        ("restart",),
    ]
