"""Ordinary replies and intentionally requested hand gestures use different controls."""
import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from engine import agent_control, avatar_actions as actions, listen_style
from server.avatar.live import AvatarLive
from server.llm.control import ReplyControl
from server.session import Session


def setup_module():
    actions.install()


def make_session():
    client = SimpleNamespace(set_prompt=AsyncMock())
    live = AvatarLive(client, sr=16000, fps=25, sid="cpu-motion", send_json=AsyncMock(),
                      send_bytes=AsyncMock(), on_playback_start=AsyncMock())
    live.run_id = "cpu-motion-run"
    live._run_done.clear()
    live._frames_task = asyncio.get_running_loop().create_future()
    live._prompt = live.LISTEN_PROMPT
    session = object.__new__(Session)
    session.sid = live.sid
    session.lang = "zh"
    session.cfg = SimpleNamespace(models=SimpleNamespace(persona_style="host"))
    session._tts_emo, session._applied_act, session._last_natural_act = "calm", None, None
    session._turn_seq = 1
    session._avatar_live = live
    session.send_json = AsyncMock()
    return session, live


def streamed_control(text, action):
    ctrl = ReplyControl(user_text=text)
    body = "我来说说。"
    packet = f"[emo=calm act={action}]\n{body}"
    spoken = "".join(ctrl.feed(packet[i:i + 3]) for i in range(0, len(packet), 3)) + ctrl.flush()
    assert spoken.strip() == body
    return ctrl


HAIR = json.dumps("The right hand briefly touches the hair at the right temple, then lowers.")


@pytest.mark.parametrize("text,field,action,stages", [
    ("请用一句话解释什么是人工智能。", "think", "none", 0),
    ("为什么有人思考时会托下巴？", "think", "none", 0),
    ("碰头发是什么意思？", "none", "none", 0),
    ("请用手指轻轻托一下下巴。", "touch_chin", "think", 2),
    ("请托着下巴把这三句话讲完。", "think_speaking", "think_speaking", 2),
    ("请碰一下头发再把手放下。", HAIR, "custom", 2),
])
def test_controls_reach_the_session_and_avatar(monkeypatch, text, field, action, stages):
    monkeypatch.setenv("DH_REPLY_MOTION", "on_request")

    async def run():
        session, live = make_session()
        ctrl = streamed_control("流式转写", field)
        assert ctrl.act == action
        ctrl.rebind(text)
        assert ctrl.act == action
        await session._apply_reply_control(ctrl)
        await session._apply_reply_control(ctrl)
        await asyncio.sleep(0)
        assert ctrl.act == action and ctrl.applied
        assert session._applied_act == action
        assert session.send_json.await_count == 1
        if action == "none":
            assert not live._pending_action and ctrl._dh_motion_spec is None
            assert not live.client.set_prompt.await_count
        else:
            spec = ctrl._dh_motion_spec
            assert live._dh_pending_gesture is spec
            assert live._pending_action == spec.prompt
            assert spec.needs_release and spec.release_stages == stages
            assert spec.reply_hold == (action == "think_speaking")
            if action == "custom":
                assert "hair" in spec.release
        live._frames_task.cancel()

    asyncio.run(run())


def test_quiet_answer_during_acknowledged_descent_keeps_its_owner(monkeypatch):
    monkeypatch.setenv("DH_REPLY_MOTION", "on_request")

    async def run():
        session, live = make_session()
        state = ((live.sid, live.run_id), live.video_frames, time.monotonic() - 1)
        live._dh_gesture = live._dh_gesture_dispatched = live._dh_release_owner = state
        live._dh_release_hold = True
        live._prompt = "continuing an acknowledged hand descent"
        ctrl = streamed_control("什么是人工智能？", "think")
        await session._apply_reply_control(ctrl)
        await asyncio.sleep(0)
        assert ctrl.act == "none" and not live._pending_action
        assert live._dh_release_hold and live._dh_release_owner is state
        assert live._dh_gesture_dispatched is state
        assert live._prompt == "continuing an acknowledged hand descent"
        live.client.set_prompt.assert_not_awaited()
        live._frames_task.cancel()

    asyncio.run(run())


@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_manual_motion_policy_overrides_idle_timer_and_queued_host_cue(monkeypatch, flag):
    monkeypatch.setenv("DH_REPLY_MOTION", "on_request")
    monkeypatch.setenv("DH_LISTEN_FACE_CUES", "0")
    if flag is None:
        monkeypatch.delenv("DH_LISTEN_HOST_ACTIONS", raising=False)
    else:
        monkeypatch.setenv("DH_LISTEN_HOST_ACTIONS", flag)

    async def run():
        session, live = make_session()
        live._dh_listen_next_at = time.monotonic() + 60
        live._dh_host_action_next_at = time.monotonic() - 1
        listen_style._tick(live)
        assert getattr(live, "_dh_listen_task", None) is None
        assert agent_control.AgentSession(session).action_reason(1) is None
        deadline = live._dh_host_action_next_at
        live._dh_listen_hand_action = "an earlier action still owns its release"
        live._dh_listen_cue_hold = True
        await listen_style._play_cue(live, host_action=True)
        assert live._dh_listen_hand_action == "an earlier action still owns its release"
        assert live._dh_listen_cue_hold and live._dh_host_action_next_at == deadline
        live.client.set_prompt.assert_not_awaited()
        live._frames_task.cancel()

    asyncio.run(run())


@pytest.mark.parametrize("flag,has_host", [(None, True), ("1", True), ("0", False)])
def test_idle_cue_and_director_share_legacy_setting(monkeypatch, flag, has_host):
    monkeypatch.delenv("DH_REPLY_MOTION", raising=False)
    if flag is None:
        monkeypatch.delenv("DH_LISTEN_HOST_ACTIONS", raising=False)
    else:
        monkeypatch.setenv("DH_LISTEN_HOST_ACTIONS", flag)
    play = AsyncMock()
    monkeypatch.setattr(listen_style, "_play_cue", play)

    async def run():
        session, live = make_session()
        live._dh_listen_next_at = time.monotonic() + 60
        live._dh_host_action_next_at = time.monotonic() - 1
        assert agent_control.AgentSession(session).action_reason(1) == ("visual_busy" if has_host else None)
        listen_style._tick(live)
        if has_host:
            await live._dh_listen_task
            play.assert_awaited_once_with(live, host_action=True)
        else:
            play.assert_not_awaited()
        live._frames_task.cancel()

    asyncio.run(run())


def test_eye_cues_still_work_when_enabled(monkeypatch):
    monkeypatch.setenv("DH_REPLY_MOTION", "on_request")
    monkeypatch.setenv("DH_LISTEN_FACE_CUES", "1")
    play = AsyncMock()
    monkeypatch.setattr(listen_style, "_play_cue", play)

    async def run():
        _, live = make_session()
        live._dh_listen_next_at = live._dh_host_action_next_at = time.monotonic() - 1
        listen_style._tick(live)
        await live._dh_listen_task
        play.assert_awaited_once_with(live, host_action=False)
        live._frames_task.cancel()

    asyncio.run(run())


@pytest.mark.parametrize("lang,legacy", [("zh", actions.ACTION_RULES), ("hi", actions.ACTION_RULES_HI)])
def test_prompt_parser_and_operator_agree_on_chin_controls(monkeypatch, lang, legacy):
    monkeypatch.delenv("DH_REPLY_MOTION", raising=False)
    assert actions.action_rules(lang) == legacy
    assert streamed_control("", "think").act == "think"
    assert streamed_control("", "touch_chin").act == "none"
    monkeypatch.setenv("DH_REPLY_MOTION", "on_request")
    rules = actions.action_rules(lang)
    assert "touch_chin" in rules and "think_speaking" in rules and "act=none" in rules
    assert "普通思考表情仍使用 think" not in rules
    assert "Ordinary incidental thought still uses think" not in rules
    assert streamed_control("", " THINK ").act == "none"
    assert actions.resolve_reply_motion("touch_chin") == actions.resolve_motion("think")
    assert actions.resolve_motion("think")[1] is actions.GESTURES["think"]
