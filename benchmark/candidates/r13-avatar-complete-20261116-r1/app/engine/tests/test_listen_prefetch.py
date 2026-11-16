import asyncio
from types import SimpleNamespace

import pytest

from engine import listen_prefetch, listen_style


class PrefetchLive:
    LISTEN_PROMPT = "listen"
    fps = 20
    CONSUMED_AHEAD_SEC = 1.6
    RIGHT_CTX_SEC = 0.4
    alive = True
    run_id = "run-1"
    _closed = False

    def __init__(self):
        self.video_frames = 20
        self._prompt = "speak"
        self.turn = None
        self.calls = []
        self.idle_task = None

    def _speaking(self):
        return self.turn is not None and not self.turn.ended

    async def begin_turn(self, queue):
        self._prompt = "speak"
        self.turn = SimpleNamespace(
            offset_sec=1.0,
            real_end_sec=1.0,
            ended=False,
            aborted=False,
            playback_task=None,
            started=asyncio.Event(),
        )
        self.calls.append("begin")
        return self.turn

    async def end_turn(self):
        self.turn.ended = True
        self.calls.append("end")

    async def _start_playback(self, turn):
        turn.started.set()
        self.calls.append("start")

    async def reset_listen_prompt(self, *, delay=0.0, force=False):
        self._prompt = self.LISTEN_PROMPT
        self.calls.append("reset")

    async def _keep_idle_audio(self, *, force=False):
        self.calls.append(("keep", self._prompt))
        if self._prompt == self.LISTEN_PROMPT:
            self.video_frames += 16

    async def resume_idle(self):
        self.calls.append("resume")

    async def interrupt(self):
        self.calls.append("interrupt")

    async def detach_session(self, sid):
        self.calls.append(("detach", sid))

    async def close(self):
        self.calls.append("close")


@pytest.fixture
def installed(monkeypatch):
    import server.avatar.live as upstream

    original_idle = listen_style._idle
    monkeypatch.setattr(upstream, "AvatarLive", PrefetchLive)
    monkeypatch.setattr(listen_prefetch, "_installed", False)
    monkeypatch.setenv("DH_LISTEN_PREFETCH", "1")
    assert listen_prefetch.install()
    yield PrefetchLive
    listen_prefetch._installed = False
    listen_style._idle = original_idle


async def _wait_until(predicate, timeout=1.0):
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        if loop.time() >= deadline:
            raise AssertionError("condition not met")
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_listening_frames_start_before_speech_tail_or_playback(installed):
    live = installed()
    live.video_frames = 10
    turn = await live.begin_turn(asyncio.Queue())
    turn.real_end_sec = 3.0
    await live._start_playback(turn)

    await live.end_turn()
    await asyncio.sleep(0.05)
    assert "reset" not in live.calls
    assert live._dh_playback_pending is turn
    assert listen_style._idle(live) is False

    # Generated video is only through 1.0 s.  Together with the WAN/VAE
    # consumed frontier and one right-context lead it covers the 3.0 s end,
    # so listening generation starts before the sound actually runs out.
    live.video_frames = 20
    await _wait_until(lambda: live._dh_listen_prefetch_ready_for is turn)

    assert live.video_frames / live.fps < turn.real_end_sec
    assert live._prompt == live.LISTEN_PROMPT
    assert ("keep", live.LISTEN_PROMPT) in live.calls
    assert "resume" not in live.calls
    assert listen_style._idle(live) is False

    await live.resume_idle()
    assert live._dh_playback_pending is None
    assert live._dh_listen_prefetch_ready_for is None
    assert live.calls[-1] == "resume"
    assert listen_style._idle(live) is True


def test_transition_lead_defaults_to_liveact_right_context(monkeypatch):
    live = PrefetchLive()
    monkeypatch.delenv("DH_LISTEN_PREFETCH_LEAD_SEC", raising=False)
    assert listen_prefetch._transition_lead(live) == pytest.approx(.4)
    monkeypatch.setenv("DH_LISTEN_PREFETCH_LEAD_SEC", ".25")
    assert listen_prefetch._transition_lead(live) == pytest.approx(.25)


@pytest.mark.asyncio
async def test_playback_opening_does_not_switch_prompt_before_end_turn(installed):
    live = installed()
    turn = await live.begin_turn(asyncio.Queue())
    turn.real_end_sec = 3.0

    await live._start_playback(turn)
    await asyncio.sleep(0.05)
    assert live._dh_playback_pending is turn
    assert live._dh_listen_prefetch_ready_for is None
    assert "reset" not in live.calls


@pytest.mark.asyncio
async def test_tail_without_playback_does_not_hold_listening_cues(installed):
    live = installed()
    turn = await live.begin_turn(asyncio.Queue())
    turn.real_end_sec = 3.0
    turn.started.set()

    await live.end_turn()
    assert live._dh_playback_pending is None


@pytest.mark.asyncio
async def test_new_turn_cancels_prefetch_for_old_tail(installed):
    live = installed()
    old = await live.begin_turn(asyncio.Queue())
    old.real_end_sec = 3.0
    await live.end_turn()
    await asyncio.sleep(0.03)

    new = await live.begin_turn(asyncio.Queue())
    assert new is not old
    assert live._dh_playback_pending is None
    assert live._dh_listen_prefetch_ready_for is None
    assert live._dh_listen_prefetch_task is None


@pytest.mark.asyncio
async def test_interrupt_cancels_prefetch_without_starting_listen(installed):
    live = installed()
    live.video_frames = 0
    turn = await live.begin_turn(asyncio.Queue())
    turn.real_end_sec = 3.0
    await live.end_turn()
    await asyncio.sleep(0.03)

    await live.interrupt()
    assert live._dh_playback_pending is None
    assert live._dh_listen_prefetch_ready_for is None
    assert "reset" not in live.calls
