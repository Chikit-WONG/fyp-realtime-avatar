"""The speaking pose and the reply-aware listening cues."""
from __future__ import annotations

import asyncio
import os
from types import SimpleNamespace

import pytest

from engine import listen_style, motion


class FakeClient:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.base_url = "http://worker"
        self.client = self
        self.chunk_schedule = "1,2,4"
        self.prompt = "base"
        self.plan_id = ""
        self.plan_end_index = 0
        self.client = self

    async def set_prompt(self, run_id, text, *, stages=None, after=None, skip=0):
        self.calls.append(
            {"run_id": run_id, "text": text, "stages": stages, "after": after, "skip": skip}
        )
        return {"ok": True}

    async def post(self, _url, json):
        self.calls.append({
            "run_id": _url.split("/runs/")[1].split("/")[0],
            "text": json["prompt"],
            "stages": json["phases"][0]["stages"],
            "after": json["after"],
            "skip": 0,
        })
        self.plan_id = json["command_id"]
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"plan_version": 1, "command_id": self.plan_id},
        )

    async def get(self, _url):
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {
                "command_id": self.plan_id,
                "terminal": True,
                "end_index": self.plan_end_index,
            },
        )


class FakeTurn:
    def __init__(self, *, ended: bool, aborted: bool = False) -> None:
        self.ended = ended
        self.aborted = aborted


class FakeLive:
    """Enough of ``AvatarLive`` for the policy helpers."""

    LISTEN_PROMPT = listen_style.REST_PROMPT
    ACTION_HOLD_STAGES = 2

    def __init__(self, *, run_id: str = "run-1", fps: int = 20) -> None:
        self.client = FakeClient()
        self.run_id = run_id
        self.alive = True
        self._closed = False
        self.fps = fps
        self.video_frames = 0
        self.speech_end_sec = 0.0
        self.turn = None
        self.sid = "test"
        self._prompt = ""

    async def set_prompt(self, text: str) -> None:
        if text == self._prompt:
            return
        self._prompt = text
        await self.client.set_prompt(self.run_id, text)


def _reply(live: FakeLive, *, ended: bool, video_sec: float, speech_end: float) -> None:
    live.turn = FakeTurn(ended=ended)
    live.video_frames = int(video_sec * live.fps)
    live.speech_end_sec = speech_end


def test_recent_cheek_pose_is_restated_when_speech_starts():
    live = FakeLive()
    live._dh_visible_hand_prompt = listen_style.CHEEK_CUE
    live._dh_visible_hand_until = __import__("time").monotonic() + 5
    text = motion.speaking_prompt(live)
    assert "Rests the backs of the fingers of one hand lightly against one cheek" in text
    assert "The mouth moves naturally with the words." in text
    assert "The hand stays against the cheek." in text
    assert "Mouth stays closed" not in text
    assert "no talking" not in text
    assert text != motion.SPEAK_PROMPT


def test_hair_touch_is_not_rewritten_into_the_speaking_pose():
    live = FakeLive()
    live._dh_visible_hand_prompt = listen_style.HAIR_CUE_LEFT
    live._dh_visible_hand_until = __import__("time").monotonic() + 5
    assert motion.speaking_prompt(live) == motion.SPEAK_PROMPT


def test_expired_hand_pose_uses_the_ordinary_speaking_prompt():
    live = FakeLive()
    live._dh_visible_hand_prompt = listen_style.CHEEK_CUE
    live._dh_visible_hand_until = __import__("time").monotonic() - 1
    assert motion.speaking_prompt(live) == motion.SPEAK_PROMPT


def test_mid_reply_reset_keeps_the_cheek_after_the_hold_window():
    live = FakeLive()
    live._prompt = motion.speak_over_hand(listen_style.CHEEK_CUE)
    live._dh_visible_hand_prompt = listen_style.CHEEK_CUE
    live._dh_visible_hand_until = __import__("time").monotonic() - 1
    live._speaking = lambda: True
    text = motion.listen_reset_text(live)
    assert text == live._prompt
    assert "finish lowering" not in text
    live._speaking = lambda: False
    closed = motion.listen_reset_text(live)
    assert "The hand stays against the cheek." in closed
    assert "Mouth stays closed" in closed
    assert "finish lowering" not in closed


def test_reply_end_keeps_the_cheek_instead_of_lowering_it():
    live = FakeLive()
    live._prompt = motion.speak_over_hand(listen_style.CHEEK_CUE)
    text = motion.listening_prompt(live)
    assert "The hand stays against the cheek." in text
    assert "Mouth stays closed" in text
    assert "mouth moves naturally" not in text
    assert "finish lowering" not in text
    assert text != listen_style.REST_PROMPT


@pytest.mark.asyncio
async def test_rest_pose_after_cheek_speech_does_not_send_the_lowering_sentence():
    live = FakeLive()
    live._dh_visible_hand_prompt = listen_style.CHEEK_CUE
    live._dh_visible_hand_until = __import__("time").monotonic() + 5
    live._prompt = motion.speak_over_hand(listen_style.CHEEK_CUE)
    await motion.set_pose(live, "rest")
    sent = live.client.calls[-1]["text"]
    assert "The hand stays against the cheek." in sent
    assert "Mouth stays closed" in sent
    assert "finish lowering" not in sent
    assert live._dh_motion_pose == "rest"


@pytest.mark.asyncio
async def test_set_pose_speaks_over_a_recent_hand_cue():
    live = FakeLive()
    live._dh_visible_hand_prompt = listen_style.CHEEK_CUE
    live._dh_visible_hand_until = __import__("time").monotonic() + 5
    await motion.set_pose(live, "speak")
    sent = live.client.calls[-1]["text"]
    assert "The hand stays against the cheek." in sent
    assert live._dh_motion_pose == "speak"


def test_reply_audible_until_the_picture_reaches_the_end_of_speech():
    live = FakeLive()
    assert motion.reply_audible(live) is False
    _reply(live, ended=False, video_sec=3.0, speech_end=6.0)
    assert motion.reply_audible(live) is True
    # TTS stopped feeding, but the viewer is still hearing the sentence.
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    assert motion.reply_audible(live) is True
    _reply(live, ended=True, video_sec=6.4, speech_end=6.0)
    assert motion.reply_audible(live) is False
    live.turn = FakeTurn(ended=True, aborted=True)
    assert motion.reply_audible(live) is False


def test_reply_remains_open_until_media_playback_completes():
    live = FakeLive()
    _reply(live, ended=True, video_sec=12.0, speech_end=6.0)
    live._dh_reply_tail_turn = live.turn

    # Generated video frames can be seconds ahead of what the browser has
    # heard. They are not proof that playback has completed.
    assert motion.reply_audible(live) is True
    live._dh_reply_tail_turn = None
    assert motion.reply_audible(live) is False


def test_after_pose_follows_the_reply():
    live = FakeLive()
    assert motion.after_pose(live) == listen_style.REST_PROMPT
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    assert motion.after_pose(live) == motion.SPEAK_PROMPT


@pytest.mark.asyncio
async def test_set_pose_is_idempotent_and_emits_an_event():
    live = FakeLive()
    events: list[dict] = []
    motion.set_event_sink(events.append)
    try:
        await motion.set_pose(live, "speak")
        await motion.set_pose(live, "speak")
        assert [call["text"] for call in live.client.calls] == [motion.SPEAK_PROMPT]
        assert [event["kind"] for event in events] == ["pose"]
        await motion.set_pose(live, "rest")
        assert [call["text"] for call in live.client.calls][-1] == listen_style.REST_PROMPT
    finally:
        motion.set_event_sink(None)


@pytest.mark.asyncio
async def test_set_pose_repairs_a_stale_cached_pose_label():
    live = FakeLive()
    live._dh_motion_pose = "speak"
    live._prompt = listen_style.REST_PROMPT

    await motion.set_pose(live, "speak")

    assert live.client.calls[-1]["text"] == motion.SPEAK_PROMPT
    assert live._dh_motion_pose == "speak"


@pytest.mark.asyncio
async def test_pause_reaction_waits_for_the_reply_to_end(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_PAUSE_MIN_GAP_SEC", "0")
    _reply(live, ended=False, video_sec=1.0, speech_end=4.0)
    assert await motion.pause_reaction(live) is False
    assert live.client.calls == []
    _reply(live, ended=True, video_sec=5.0, speech_end=4.0)
    assert await motion.pause_reaction(live) is True
    call = live.client.calls[-1]
    assert call["stages"] == 1
    assert call["after"] == listen_style.REST_PROMPT
    assert call["text"] in listen_style.CUES_LISTEN
    # One reaction per pause: the throttle alone let a long silence repeat the
    # nod every 2.5 s (seen in the deployed gpu2 log on 2026-10-10).
    assert await motion.pause_reaction(live) is False
    motion.reset_pause_reaction(live)
    assert await motion.pause_reaction(live) is True
    assert len(live.client.calls) == 2
    # The throttle still applies within the same pause.
    motion.reset_pause_reaction(live)
    live._dh_motion_pause_at = asyncio.get_running_loop().time() + 10
    assert await motion.pause_reaction(live) is False


@pytest.mark.asyncio
async def test_cancel_pause_cancels_an_in_flight_cue():
    live = FakeLive()

    async def stalled():
        await asyncio.sleep(60)

    task = asyncio.create_task(stalled())
    live._dh_pause_task = task
    motion.cancel_pause(live)
    await asyncio.sleep(0)
    assert task.cancelled()
    assert live._dh_pause_task is None


def test_install_makes_the_idle_cue_aware_of_the_reply(monkeypatch):
    from server.avatar.live import AvatarLive

    assert motion.install() is True
    live = FakeLive()
    # ``_speaking()`` is False once TTS stops feeding; the old gate therefore
    # allowed an idle cue in the middle of the spoken sentence.
    live._speaking = lambda: False  # type: ignore[method-assign]
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    assert listen_style._idle(live) is False
    _reply(live, ended=True, video_sec=6.5, speech_end=6.0)
    assert listen_style._idle(live) is True
    assert AvatarLive.nudge_listen.__module__ in {"engine.motion", "engine.avatar_actions"}
    assert AvatarLive.begin_turn.__module__ == "engine.motion"


@pytest.mark.asyncio
async def test_gesture_falls_back_to_the_speaking_pose(monkeypatch):
    """A reply gesture must not revert to the listening statue mid-sentence."""
    from server.avatar.live import AvatarLive

    motion.install()
    live = FakeLive()
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    live._pending_action = "A person nods the head twice while speaking."
    await AvatarLive._flush_pending_action(live, skip=1)
    call = live.client.calls[-1]
    assert call["after"] == motion.SPEAK_PROMPT
    assert call["stages"] == FakeLive.ACTION_HOLD_STAGES
    assert call["skip"] == 1

    # While listening, the same gesture still reverts to the rest pose.
    live._pending_action = "A person nods the head twice while speaking."
    _reply(live, ended=True, video_sec=8.0, speech_end=6.0)
    await AvatarLive._flush_pending_action(live, skip=0)
    assert live.client.calls[-1]["after"] == live.LISTEN_PROMPT


@pytest.mark.asyncio
async def test_empty_flush_does_not_claim_the_speaking_pose():
    """Regression: an empty flush must not mark the pose as already applied.

    It did, so ``begin_turn`` skipped applying the speaking prompt and the
    whole reply played on the listening statue.
    """
    from server.avatar.live import AvatarLive

    motion.install()
    live = FakeLive()
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    live._pending_action = ""
    await AvatarLive._flush_pending_action(live, skip=0)
    assert live.client.calls == []
    assert getattr(live, "_dh_motion_pose", None) is None


async def _noop(*_args, **_kwargs) -> None:
    return None


@pytest.mark.asyncio
async def test_pause_watcher_nods_after_the_user_pauses(monkeypatch):
    monkeypatch.setenv("DH_MOTION_WATCH_SEC", "0.02")
    monkeypatch.setenv("DH_MOTION_PAUSE_ARMED_SEC", "0.0")
    monkeypatch.setenv("DH_MOTION_PAUSE_MIN_GAP_SEC", "0")
    live = FakeLive()
    _reply(live, ended=True, video_sec=5.0, speech_end=4.0)

    class State:
        name = "ARMED"

    class Turn:
        state = State()
        turn_speech_ms = 2000.0

    class Session:
        turn = Turn()
        _avatar_live = live

    session = Session()
    motion.attach(session)
    task = session._dh_motion_task
    try:
        for _ in range(100):
            if live.client.calls:
                break
            await asyncio.sleep(0.02)
        assert live.client.calls, "pause watcher never sent a cue"
        assert live.client.calls[-1]["after"] == listen_style.REST_PROMPT
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("DH_MOTION", "off")
    assert motion.enabled() is False


@pytest.mark.asyncio
async def test_closed_session_stops_pause_watcher(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setenv('DH_MOTION_WATCH_SEC', '0.001')
    session = SimpleNamespace(_closed=False, _avatar_live=FakeLive(), turn=None)
    motion.attach(session)
    task = session._dh_motion_task
    motion.attach(session)
    assert session._dh_motion_task is task
    session._closed = True
    await asyncio.wait_for(task, 0.1)
    await motion.detach(session)
    assert session._dh_motion_task is None


@pytest.mark.asyncio
async def test_pose_failure_does_not_suppress_retry():
    live = FakeLive()
    original = live.set_prompt

    async def swallowed_failure(_text):
        pass

    live.set_prompt = swallowed_failure
    await motion.set_pose(live, 'speak')
    assert getattr(live, '_dh_motion_pose', None) is None
    live.set_prompt = original
    await motion.set_pose(live, 'speak')
    assert live.client.calls[-1]['text'] == motion.SPEAK_PROMPT


@pytest.mark.asyncio
async def test_opening_reply_context_does_not_leak_to_other_task():
    live = FakeLive()

    async def other_task():
        await asyncio.sleep(0)
        return motion.after_pose(live)

    other = asyncio.create_task(other_task())
    token = motion._reply_open.set(True)
    try:
        assert motion.after_pose(live) == motion.SPEAK_PROMPT
        assert await other == listen_style.REST_PROMPT
    finally:
        motion._reply_open.reset(token)


@pytest.mark.asyncio
async def test_failed_pause_can_retry(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv('DH_MOTION_PAUSE_MIN_GAP_SEC', '0')
    original = live.client.set_prompt

    async def fail(*args, **kwargs):
        raise OSError('worker unavailable')

    live.client.set_prompt = fail
    assert await motion.pause_reaction(live) is False
    assert not getattr(live, '_dh_motion_pause_answered', False)
    live.client.set_prompt = original
    assert await motion.pause_reaction(live) is True


@pytest.mark.asyncio
async def test_pause_reaction_respects_disabled_face_cues(monkeypatch):
    live = FakeLive()
    live._dh_motion_pause_answered = False
    monkeypatch.setenv("DH_LISTEN_FACE_CUES", "0")

    assert await motion.pause_reaction(live) is False
    assert live.client.calls == []


@pytest.mark.asyncio
async def test_legacy_nudge_respects_disabled_face_cues(monkeypatch):
    from server.avatar.live import AvatarLive

    motion.install()
    live = FakeLive()
    monkeypatch.setenv("DH_LISTEN_FACE_CUES", "0")

    await AvatarLive.nudge_listen(live)

    assert live.client.calls == []


@pytest.mark.asyncio
async def test_resume_idle_noop_preserves_speaking_pose():
    from server.avatar.live import AvatarLive
    motion.install()
    live = FakeLive()
    live._dh_motion_pose = 'speak'
    live._dh_motion_gen = 7
    live._prompt = motion.SPEAK_PROMPT
    live._speaking = lambda: True
    await AvatarLive.resume_idle(live)
    assert live._dh_motion_pose == 'speak'
    assert live._dh_motion_gen == 7


@pytest.mark.asyncio
async def test_reply_settle_returns_directly_to_rest(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_REPLY_SETTLE", "1")
    _reply(live, ended=True, video_sec=8.0, speech_end=6.0)

    await motion.settle_pose_when_quiet(live)

    call = live.client.calls[-1]
    assert call["text"] == listen_style.REST_PROMPT
    assert call["stages"] is None
    assert call["after"] is None
    assert live._dh_motion_pose == "rest"
    assert live._prompt == listen_style.REST_PROMPT
    assert live._dh_reply_settled_turn is live.turn


@pytest.mark.asyncio
async def test_reply_tail_blocks_listening_cues_until_settle_finishes():
    motion.install()
    live = FakeLive()
    _reply(live, ended=True, video_sec=8.0, speech_end=6.0)
    live._speaking = lambda: False  # type: ignore[method-assign]
    live._dh_reply_tail_turn = live.turn
    assert listen_style._idle(live) is False
    live._dh_reply_tail_turn = None
    assert listen_style._idle(live) is True


@pytest.mark.asyncio
async def test_reply_settle_is_idempotent_while_the_prompt_is_in_flight(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_REPLY_SETTLE", "1")
    _reply(live, ended=True, video_sec=8.0, speech_end=6.0)
    entered = asyncio.Event()
    release = asyncio.Event()
    original = live.client.set_prompt

    async def blocked(*args, **kwargs):
        entered.set()
        await release.wait()
        return await original(*args, **kwargs)

    live.client.set_prompt = blocked
    first = asyncio.create_task(motion.apply_reply_settle(live))
    await asyncio.wait_for(entered.wait(), 0.2)
    assert await motion.apply_reply_settle(live) is False
    release.set()
    assert await asyncio.wait_for(first, 0.2) is True
    assert len(live.client.calls) == 1


@pytest.mark.asyncio
async def test_reply_settle_can_be_disabled(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_REPLY_SETTLE", "0")
    _reply(live, ended=True, video_sec=8.0, speech_end=6.0)

    await motion.settle_pose_when_quiet(live)

    call = live.client.calls[-1]
    assert call["text"] == listen_style.REST_PROMPT
    assert call["stages"] is None
    assert live._dh_motion_pose == "rest"


@pytest.mark.asyncio
async def test_reply_settle_skips_an_interrupted_turn(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_REPLY_SETTLE", "1")
    _reply(live, ended=True, video_sec=8.0, speech_end=6.0)
    live.turn.aborted = True

    await motion.settle_pose_when_quiet(live)

    assert live.client.calls == []


@pytest.mark.asyncio
async def test_reply_settle_aborts_when_the_reply_is_interrupted(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_REPLY_SETTLE", "1")
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    live.turn.aborted = True

    await motion.settle_pose_when_quiet(live)

    assert live.client.calls == []


@pytest.mark.asyncio
async def test_reply_settle_exits_promptly_when_a_new_turn_replaces_the_old_one(monkeypatch):
    live = FakeLive()
    monkeypatch.setenv("DH_MOTION_REPLY_SETTLE", "1")
    _reply(live, ended=True, video_sec=4.0, speech_end=6.0)
    old_turn = live.turn
    task = asyncio.create_task(motion.settle_pose_when_quiet(live))
    await asyncio.sleep(0)
    live.turn = FakeTurn(ended=False)
    live._dh_motion_gen = 2

    await asyncio.wait_for(task, 0.2)
    assert live.turn is not old_turn
    assert live.client.calls == []
