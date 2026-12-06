"""Action decisions and holds on the production control path, without a GPU."""
import asyncio
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

import engine.app as gateway
from engine import avatar_actions as actions, listen_style, motion
from server.avatar.live import AvatarLive
from server.llm.control import ReplyControl, explicit_action, liveact_prompt, resolve_act
from server.session import Session

SEMANTIC_CASES = json.loads((Path(__file__).parent / "fixtures/avatar_actions/semantic_cases.json").read_text())["cases"]


@pytest.mark.parametrize("case", SEMANTIC_CASES, ids=lambda case: case["id"])
def test_captured_persona_decisions_are_parsed_without_keyword_overrides(case):
    # Captured model replies cover the field/execution contract; this offline
    # test does not re-evaluate a future model's semantic decisions.
    for size in (1, 7, 999):
        ctrl = ReplyControl(user_text=case["user"])
        text = case["captured_reply"]
        spoken = "".join(ctrl.feed(text[i:i+size]) for i in range(0, len(text), size)) + ctrl.flush()
        assert ctrl.act == case["expected_action"]
        assert "[emo=" not in spoken and "act=" not in spoken


@pytest.mark.parametrize("text", [
    "给我比个心", "飞个吻", "抱抱我", "向我挥手", "稍微露一下肩",
    "别挥手，比个心", "她今天给我比心了", "I want a hug", "ताली बजाओ",
])
def test_user_words_never_override_the_model_action(text):
    assert explicit_action(text) is None
    assert resolve_act("none", text) == "none"
    assert resolve_act("heart", text) == "heart"


@pytest.mark.parametrize("raw,expected", [
    ("heart", "heart"), ("kiss", "kiss"), ("neckline", "none"),
    ('"Tilts the head and rests one hand against the cheek."', "custom"),
    ("request_heart", "none"), ("request_neckline", "none"), ("unknown", "none"),
    ('""', "none"), ('"unterminated', "none"), (json.dumps("a" * 161), "none"),
    (json.dumps("Raise hand.\nWave."), "none"),
])
def test_model_field_selects_mapping_or_concise_description(raw, expected):
    assert resolve_act(raw, "text is not inspected") == expected


def test_clothing_adjustment_action_is_removed_from_every_registry():
    from server.llm import control

    assert "neckline" not in actions.GESTURES
    assert "neckline" not in control.ACTIONS
    assert "neckline" not in control.LIVEACT_ACTION
    assert "neckline" not in control.ACT_ALIAS
    assert "永远不要调整" in actions.ACTION_RULES
    assert "Never adjust" in actions.ACTION_RULES_HI


@pytest.mark.parametrize("size", [1, 3, 11, 999])
@pytest.mark.parametrize("raw,action", [
    ("heart", "heart"),
    (json.dumps('Tilts the head, rests a hand on the cheek [briefly], then lowers it.'), "custom"),
    (json.dumps('Raises a hand in a \"small\" arc.'), "custom"),
    (json.dumps("A" * 160), "custom"),
])
def test_mapped_and_custom_action_fields_never_enter_speech(size, raw, action):
    tag = f"[emo=happy act={raw}]\n给你看看。"
    ctrl = ReplyControl(user_text="请用双手组成爱心给我看")
    spoken = "".join(ctrl.feed(tag[i:i+size]) for i in range(0, len(tag), size)) + ctrl.flush()
    assert ctrl.act == action and ctrl.raw_act == raw
    assert spoken.strip() == "给你看看。"
    ctrl.rebind("给我比个心")
    assert ctrl.act == action


@pytest.mark.parametrize("raw", [
    json.dumps("a" * 170), json.dumps("a" * 400 + "[aside]" + "x" * 100),
    '\"unterminated',
])
@pytest.mark.parametrize("size", [1, 7, 999])
def test_invalid_or_oversized_action_is_discarded_without_leaking(size, raw):
    text = f"[emo=calm act={raw}]\n正常台词。"
    ctrl = ReplyControl()
    spoken = "".join(ctrl.feed(text[i:i+size]) for i in range(0, len(text), size)) + ctrl.flush()
    assert spoken.strip() == "正常台词。" and ctrl.act == "none"


class Live:
    """Use installed AvatarLive methods against a recording client."""
    _flush_pending_action = AvatarLive._flush_pending_action
    apply_action = AvatarLive.apply_action
    set_prompt = AvatarLive.set_prompt
    reset_listen_prompt = AvatarLive.reset_listen_prompt
    # ``opening_skip`` asks the run whether the turn burst is on; the fixture is a
    # plain object, so it answers through this hook (set per test).
    _burst_enabled = lambda self: False  # noqa: E731
    LISTEN_PROMPT = listen_style.REST_PROMPT
    STEADY_CHUNK_SEC = 0.8

    def __init__(self):
        self.sid, self.run_id = "sid-1", "run-1"
        self.alive, self._closed = True, False
        self.fps, self.video_frames = 20, 100
        self.turn = None
        self.speech_end_sec = 0
        self._prompt_reset_gen = 0
        self._prompt = self.LISTEN_PROMPT
        self._pending_action = ""
        self.client = SimpleNamespace(set_prompt=AsyncMock(return_value={"ok": True}))
        self.send_json = AsyncMock()

    def _speaking(self):
        return bool(self.turn and not self.turn.ended)


@pytest.fixture
def live(monkeypatch):
    instance = Live()
    async def submit(client, run_id, phases, after, skip, command_id):
        result = await client.set_prompt(run_id, phases[0]["prompt"],
            stages=phases[0]["stages"], after=after, skip=skip,
            phases=phases, command_id=command_id)
        client.plan_id = command_id
        return result
    async def read(client, run_id):
        state = instance._dh_gesture
        return {"command_id": client.plan_id, "terminal": True,
                "end_index": state[1] if state else 0}
    monkeypatch.setattr(actions, "submit_plan", submit)
    monkeypatch.setattr(actions, "read_plan", read)
    yield instance
    # Cancellation needs a running loop; async tests clear their tasks below.


def session(live):
    return SimpleNamespace(
        _tts_emo="calm", _applied_act=None, _last_natural_act=None,
        _host_holds_still=lambda: True, _owns_live=lambda item: item is live,
        _avatar_live=live, cfg=SimpleNamespace(models=SimpleNamespace(persona_style="host")),
        lang="zh", send_json=AsyncMock(),
    )


def reply(text, action, emotion="happy"):
    ctrl = ReplyControl(user_text=text)
    ctrl.feed(f"[emo={emotion} act={action}]\n你好呀。")
    return ctrl


@pytest.mark.asyncio
async def test_consecutive_contextual_actions_do_not_replace_an_owed_release(live):
    s = session(live)
    live.turn = SimpleNamespace(ended=False)
    try:
        for action in ("heart", "kiss", '"Tilts the head and rests one hand on the cheek."'):
            ctrl = reply("当前聊天内容", action)
            await Session._apply_reply_control(s, ctrl)
            assert ctrl.act != "none"
        assert live.client.set_prompt.await_count == 1
        ctrl = reply("继续刚才的话题", '"Tilts the head and rests one hand on the cheek."')
        await Session._apply_reply_control(s, ctrl)
        assert ctrl.act == "custom" and live.client.set_prompt.await_count == 1
        # A changed attitude does not start another motion, but an acknowledged
        # worker plan retains ownership until its hand release finishes.
        ctrl = reply("比心给我看", "none", "calm")
        await Session._apply_reply_control(s, ctrl)
        assert actions.busy(live)
        assert live.client.set_prompt.await_count == 1
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_none_is_not_replaced_by_an_emotion_based_action(live):
    s = session(live)
    ctrl = reply("今天真开心", "none")
    await Session._apply_reply_control(s, ctrl)
    assert ctrl.act == "none" and not live._pending_action
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_hindi_late_tag_can_select_one_action_without_repeating_it(live):
    s = session(live)
    s.lang = "hi"
    ctrl = ReplyControl(user_text="बहुत खुशी हुई")
    ctrl.feed("यह सुनकर बहुत अच्छा लगा।")
    await Session._apply_reply_control(s, ctrl)
    assert ctrl.applied and ctrl.act == "none"
    ctrl.feed("[emo=happy act=heart]")
    await Session._apply_reply_control(s, ctrl)
    assert live._pending_action == liveact_prompt("heart")
    await live._flush_pending_action()
    try:
        ctrl.feed("[emo=excited act=kiss]")
        await Session._apply_reply_control(s, ctrl)
        assert ctrl.act == "heart" and live.client.set_prompt.await_count == 1
        assert not live._pending_action
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
@pytest.mark.parametrize("tag_first", [True, False])
async def test_hindi_speech_keeps_english_custom_motion_out_of_spoken_stream(live, tag_first):
    s = session(live)
    s.lang = "hi"
    s._apply_reply_control = lambda ctrl: Session._apply_reply_control(s, ctrl)
    description = "Rests one hand against the cheek."
    spoken_line = "हाँ, मैं सुन रही हूँ। अपनी बात बताओ।"
    tag = f'[emo=gentle act={json.dumps(description)}]'
    text = tag + "\n" + spoken_line if tag_first else spoken_line + "\n" + tag

    async def source():
        for index in range(0, len(text), 3):
            yield text[index:index+3]

    ctrl = ReplyControl(user_text="एक हाथ गाल पर टिकाकर मेरी बात सुनो।")
    try:
        body = "".join([piece async for piece in Session._spoken_stream(s, source(), ctrl)])
        assert body.strip() == spoken_line
        assert ctrl.act == "custom" and description in live._pending_action
        assert description not in body and "act=" not in body
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_hand_gesture_has_release_in_the_same_worker_plan(live):
    try:
        await actions.perform(live, "heart")
        call = live.client.set_prompt.call_args
        assert call.kwargs["phases"][0] == {
            "prompt": liveact_prompt("heart"), "stages": 2,
        }
        assert call.kwargs["phases"][1]["stages"] == 2
        assert "lowers both hands" in call.kwargs["phases"][1]["prompt"]
        assert call.kwargs["after"] == actions.terminal_pose(live)
        assert actions.busy(live)
        await live.set_prompt("unrelated idle prompt")
        assert live.client.set_prompt.await_count == 1
        live.video_frames += 100
        await asyncio.wait_for(live._dh_gesture_task, 1)
        assert not actions.busy(live)
        # No timer-driven second RPC: the worker already owns the terminal.
        assert live.client.set_prompt.await_count == 1
    finally:
        actions.clear(live)


@pytest.mark.asyncio
async def test_held_pose_has_bounded_descent_and_stable_terminal_in_one_request(live, monkeypatch):
    monkeypatch.setenv("DH_ACTION_RELEASE_STAGES", "2")
    description = next(iter(actions.HELD_CUSTOM))
    try:
        await actions.perform(live, "custom", description)
        call = live.client.set_prompt.call_args
        assert call.kwargs["phases"][1]["stages"] == 2
        assert "away from the face first" in call.kwargs["phases"][1]["prompt"]
        assert call.kwargs["after"] == actions.terminal_pose(live)
        # Generation can be stalled arbitrarily; elapsed time cannot post a pose.
        await asyncio.sleep(0.3)
        assert live.client.set_prompt.await_count == 1 and actions.busy(live)
        live.video_frames += 100
        await asyncio.wait_for(live._dh_gesture_task, 1)
        assert not actions.busy(live)
    finally:
        actions.clear(live)


@pytest.mark.asyncio
async def test_terminal_tracks_current_speech_state_after_worker_completion(live, monkeypatch):
    monkeypatch.setenv("DH_MOTION", "1")
    live.turn = SimpleNamespace(ended=False)
    await actions.perform(live, "kiss")
    assert live.client.set_prompt.call_args.kwargs["after"] == motion.SPEAK_PROMPT
    live.turn.ended = True
    live.video_frames += 100
    await asyncio.wait_for(live._dh_gesture_task, 1)
    assert live.client.set_prompt.call_args.args[-1] == actions.terminal_pose(live)


@pytest.mark.asyncio
async def test_no_completion_claim_without_worker_ack_even_after_frame_budget(live, monkeypatch):
    pending = AsyncMock(return_value={"command_id": "0", "terminal": False})
    monkeypatch.setattr(actions, "read_plan", pending)
    try:
        await actions.perform(live, "heart")
        live.video_frames += 1000
        await asyncio.sleep(0.3)
        assert not actions.active(live) and actions.busy(live)
        assert listen_style._idle(live) is False
        assert live.client.set_prompt.await_count == 1
    finally:
        actions.clear(live)


def test_release_policy_is_explicit_and_head_only_custom_does_not_move_hands(live, monkeypatch):
    for key in (
        "wave", "heart", "thumbsup", "kiss", "coverlaugh", "think",
        "clap", "bow", "hug", "cup_ear", "peace", "ok", "salute",
    ):
        assert len(actions.plan_phases(live, actions.GESTURES[key])) == 2
    _, unknown = actions.resolve_motion(json.dumps("Nods once and lowers the chin."))
    assert not unknown.needs_release
    assert len(actions.plan_phases(live, unknown)) == 1
    _, cheek = actions.resolve_motion(json.dumps(
        "Rests the backs of the fingers against the cheek, fingers visible."))
    assert cheek.needs_release
    assert len(actions.plan_phases(live, cheek)) == 2
    assert actions.plan_phases(live, cheek)[1]["stages"] == 2
    assert "away from the face first" in actions.plan_phases(live, cheek)[1]["prompt"]
    monkeypatch.setenv("DH_ACTION_RELEASE_STAGES", "0")
    assert len(actions.plan_phases(live, actions.GESTURES["think"])) == 1


@pytest.mark.parametrize(
    "description,stages,phrase",
    [
        ("Rests one hand against the cheek.", 2, "away from the face first"),
        ("Raises both arms overhead in a relaxed stretch.", 2, "both hands"),
        ("Raises one hand in a small arc.", 1, "hand only downward"),
    ],
)
def test_custom_description_selects_matching_release(
    live, description, stages, phrase,
):
    _, spec = actions.resolve_motion(json.dumps(description))
    phases = actions.plan_phases(live, spec)
    assert len(phases) == 2
    assert phases[1]["stages"] == stages
    assert phrase in phases[1]["prompt"]


def test_head_only_custom_description_has_no_hand_release(live):
    _, spec = actions.resolve_motion(json.dumps("Tilts the head gently to one side."))
    assert not spec.needs_release
    assert actions.plan_phases(live, spec) == [{
        "prompt": spec.prompt,
        "stages": actions.hold_stages(live, spec.seconds),
    }]


def test_action_rules_require_concrete_hand_and_face_words():
    for rules in (actions.ACTION_RULES, actions.ACTION_RULES_HI):
        assert "hand/hands/arm/arms" in rules
        for word in ("cheek", "chin", "mouth", "ear", "temple", "forehead"):
            assert word in rules


def test_hug_release_uncrosses_both_arms(live):
    phases = actions.plan_phases(live, actions.GESTURES["hug"])
    assert len(phases) == 2
    assert "uncrosses both arms" in phases[1]["prompt"]
    assert "both hands to the sides" in phases[1]["prompt"]


def test_follow_on_poses_lower_a_raised_hand_instead_of_deleting_it():
    """Interrupt, speech, and anchored rest must not assert the hand is already gone.

    The next stage re-reads that sentence and deletes a hand that was still in
    front on the previous frame. Source indexes stay continuous.
    """
    snap = "hands empty and lowered"
    assert "smoothly finish lowering it along a continuous path" in motion.SPEAK_PROMPT
    assert snap not in motion.SPEAK_PROMPT
    assert "not raised" not in motion.SPEAK_PROMPT
    live = SimpleNamespace(
        LISTEN_PROMPT=listen_style.REST_PROMPT, sid="s", run_id="r", _dh_scene=None,
    )
    pose = actions.resting_pose(live)
    assert pose.count(listen_style.LISTEN_HAND_CONTINUITY) == 1
    assert snap not in pose
    bare = SimpleNamespace(LISTEN_PROMPT="listen", sid="s", run_id="r", _dh_scene=None)
    wrapped = actions.resting_pose(bare)
    assert wrapped.startswith(listen_style.LISTEN_HAND_CONTINUITY)
    assert snap not in wrapped
    live._dh_scene = SimpleNamespace(owner=("s", "r"), current="medium close-up.")
    anchored = actions.resting_pose(live)
    assert "smoothly finish lowering it along a continuous path" in anchored
    assert "Maintain the reached body posture" in anchored
    assert snap not in anchored


def test_release_prompt_ends_still_without_another_gesture():
    """The descent must not reuse the gesture wrapper.

    ``_KEEP`` asks for continuous movement and for the arms to keep moving in
    front of the body.  On the way down, that plus "keep the hand visible"
    reads as a new gesture: the hand comes back into frame and moves again.
    """
    text = actions.RELEASE_PROMPT
    assert text.startswith(actions._SHOT)
    assert "Moves the hand only downward, from where it already is" in text
    assert "does not rise and does not wave" in text
    assert "Once the hand is down it stays down" in text
    assert "no other gesture" in text
    assert "camera is locked off" in text
    assert "Natural continuous movement" not in text
    assert "arms move only in front" not in text
    assert "still visible" not in text
    assert actions._KEEP not in text


def test_thumbsup_sends_9816e79_verbatim():
    """This one gesture, and only this one, is pinned to 9816e79.

    The operator tested the 0.35.1/0.35.2 variants on gpu2 and asked for the
    0.34.0 thumbs up back: sentence, wrapper and window.  The wrapper is shared
    with every other gesture, so a later tidy-up would move this one too - hence
    a byte-for-byte assertion instead of a note.  The reason it wins is visual:
    at four blocks the model opens the hand back into a palm on the last block,
    while three blocks hold the thumbs up from +1.6 s to +2.4 s.
    """
    assert actions.GESTURES["thumbsup"].prompt == (
        "Continuous fixed-camera shot of the same person as the reference image. "
        "They raise their right hand beside their face, curl four fingers into their palm and "
        "extend their thumb upwards in a clear thumbs-up gesture, hold briefly, then lower their hand."
        " Natural slow continuous movement. Keep the same face, clothing, background and framing."
    )
    live = SimpleNamespace(STEADY_CHUNK_SEC=0.8)
    assert actions.GESTURES["thumbsup"].seconds == 2.4
    assert actions.hold_stages(live, actions.GESTURES["thumbsup"].seconds) == 3
    assert actions.hold_stages(live, 1.6) == 2
    with patch.dict(os.environ, {"DH_ACTION_MAX_HOLD_STAGES": "2"}):
        assert actions.hold_stages(live, 2.4) == 2
    # Every other gesture keeps the camera-lock wrapper.
    assert actions._KEEP in actions.GESTURES["heart"].prompt
    assert "framing" not in actions.GESTURES["heart"].prompt


@pytest.mark.asyncio
async def test_prompt_failure_is_reported_and_retry_is_possible(live):
    live.client.set_prompt.side_effect = RuntimeError("worker unavailable")
    with pytest.raises(RuntimeError, match="worker unavailable"):
        await actions.perform(live, "heart")
    assert not actions.busy(live)
    live.client.set_prompt.side_effect = None
    try:
        await actions.perform(live, "heart")
        assert actions.active(live)
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_worker_failure_does_not_abort_conversation(live):
    live.turn = SimpleNamespace(ended=False)
    live.client.set_prompt.side_effect = RuntimeError("worker unavailable")
    await Session._apply_reply_control(session(live), reply("给我比个心", "heart"))
    assert not actions.busy(live)


@pytest.mark.asyncio
async def test_cancellation_wins_over_inflight_action_request(live):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def send(*args, **kwargs):
        if kwargs.get("stages"):
            entered.set()
            await finish.wait()
        return {"ok": True}

    live.client.set_prompt.side_effect = send
    sending = asyncio.create_task(actions.perform(live, "heart"))
    await entered.wait()
    cancelling = asyncio.create_task(actions.cancel(live))
    await asyncio.sleep(0)
    finish.set()
    await asyncio.gather(sending, cancelling)
    assert not actions.busy(live)
    assert live.client.set_prompt.call_args.args[-1] == actions.terminal_pose(live)
    assert getattr(live, "_dh_gesture_task", None) is None


@pytest.mark.asyncio
async def test_cancel_keeps_an_acknowledged_worker_release_plan(live):
    try:
        await actions.perform(live, "heart")
        state = live._dh_gesture
        observer = live._dh_gesture_task
        assert actions.dispatched(live)
        await actions.cancel(live)
        assert live._dh_gesture is state
        assert live._dh_gesture_task is observer
        assert actions.busy(live)
        assert live.client.set_prompt.await_count == 1
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_operator_action_is_queued_without_replacing_acknowledged_release(live):
    try:
        await actions.perform(live, "wave")
        await actions.perform(live, "heart")
        assert live.client.set_prompt.await_count == 1
        assert actions.dispatched(live)
        assert live._dh_queued_operator_action[0] is actions.GESTURES["heart"]
    finally:
        actions.clear_queued_operator(live)
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_reply_action_cannot_replace_plan_while_worker_ack_is_in_flight(live):
    state = ((live.sid, live.run_id), live.video_frames + 10, time.monotonic() + 10)
    live._dh_gesture = state
    live._dh_gesture_dispatched = None
    live._dh_gesture_prompt = actions.GESTURES["wave"].prompt
    live._dh_release_hold = True
    live._dh_release_owner = state
    await live.apply_action(actions.GESTURES["heart"].prompt)
    assert live._dh_gesture is state
    assert live._dh_gesture_prompt == actions.GESTURES["wave"].prompt
    assert live.client.set_prompt.await_count == 0
    actions.clear(live)


@pytest.mark.asyncio
async def test_operator_action_keeps_only_latest_brief_request_until_release(live):
    state = ((live.sid, live.run_id), live.video_frames + 10, time.monotonic() + 10)
    live._dh_gesture = state
    live._dh_gesture_dispatched = state
    live._dh_release_hold = True
    live._dh_release_owner = state
    await actions.perform(live, "heart")
    await actions.perform(live, "kiss")
    assert live.client.set_prompt.await_count == 0
    assert live._dh_queued_operator_action[0] is actions.GESTURES["kiss"]
    actions.clear(live)
    await asyncio.sleep(0.1)
    assert live.client.set_prompt.await_count == 1
    assert live.client.set_prompt.call_args.args[1] == actions.GESTURES["kiss"].prompt
    actions.clear_queued_operator(live)
    actions.clear(live)


@pytest.mark.asyncio
async def test_expired_operator_action_is_not_replayed(live, monkeypatch):
    monkeypatch.setattr(actions, "OPERATOR_ACTION_TTL_SEC", 0.01)
    state = ((live.sid, live.run_id), live.video_frames + 10, time.monotonic() + 10)
    live._dh_gesture = state
    live._dh_gesture_dispatched = state
    live._dh_release_hold = True
    live._dh_release_owner = state
    await actions.perform(live, "heart")
    await asyncio.sleep(0.02)
    assert live.client.set_prompt.await_count == 0
    assert live._dh_queued_operator_action is None
    actions.clear_queued_operator(live)
    actions.clear(live)


def test_release_request_wakes_stage_observer_immediately(live):
    event = actions.release_event(live)
    assert not event.is_set()
    actions.request_release(live)
    assert event.is_set()


@pytest.mark.asyncio
async def test_interrupt_preparation_keeps_acknowledged_release_and_observer(live):
    try:
        await actions.perform(live, "custom", "Rests one hand against the cheek.")
        state = live._dh_gesture
        observer = live._dh_gesture_task
        assert actions.prepare_interrupt(live)
        assert live._dh_gesture is state
        assert live._dh_gesture_task is observer
        assert actions.dispatched(live)
        # AvatarLive.interrupt's forced listening reset is fenced while the
        # worker-owned release is still physical work in progress.
        await live.set_prompt(live.LISTEN_PROMPT)
        assert live.client.set_prompt.await_count == 1
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


def test_interrupt_preparation_clears_only_an_unacknowledged_request(live):
    state = ((live.sid, live.run_id), live.video_frames + 10, time.monotonic() + 10)
    live._dh_gesture = state
    live._dh_gesture_dispatched = None
    live._dh_release_hold = True
    assert actions.prepare_interrupt(live)
    assert not actions.busy(live)
    assert live._prompt == ""


@pytest.mark.asyncio
async def test_custom_motion_and_voice_cue_are_kept_separate(live):
    from engine import action_control, tts_delivery
    s = session(live)
    s._apply_reply_control = lambda ctrl: Session._apply_reply_control(s, ctrl)
    description = "Rests the right hand (palm open) against the cheek."
    text = f'[emo=gentle act={json.dumps(description)}]\n(轻声地说)我在听，你慢慢说。'

    async def source():
        for char in text:
            yield char

    ctrl = ReplyControl(user_text="我今天有点难过")
    plan = tts_delivery.Plan()
    token = tts_delivery._plan.set(plan)
    try:
        spoken = "".join([delta async for delta in Session._spoken_stream(s, source(), ctrl)])
        assert spoken.strip() == "我在听，你慢慢说。"
        assert ctrl.act == "custom"
        assert description in live._pending_action
        assert any(cue == "轻声地说" for cue in plan.cues.values())
        assert action_control.body_filter.get() is None
    finally:
        tts_delivery._plan.reset(token)
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_custom_operator_action_does_not_grow_mapped_registry(live):
    known = set(actions.GESTURES)
    try:
        description = "Rests one hand behind the ear as if listening."
        await actions.perform(live, "custom", description)
        call = live.client.set_prompt.call_args
        assert description[:-1] in call.args[1]
        # A custom description gets the same measured one-shot budget as a
        # mapped gesture (CUSTOM_SECONDS), followed by an explicit release.
        assert call.kwargs["stages"] == 2
        assert len(call.kwargs["phases"]) == 2
        assert "away from the face first" in call.kwargs["phases"][1]["prompt"]
        assert call.kwargs["phases"][1]["stages"] == 2
        assert call.kwargs["after"] == actions.terminal_pose(live)
        await live.set_prompt("unrelated listening cue")
        assert live.client.set_prompt.await_count == 1
        assert set(actions.GESTURES) == known
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_gesture_honours_the_opening_skip_when_the_turn_burst_is_on(live):
    """Upstream skips the burst's 2-latent opening block for actions; so do we.

    The gateway used to hard-code ``skip=0`` and bypass that protection, which
    cost a gesture its first block: measured on the lab worker, the cheek rest
    returned the picture in 1.95 s without the skip against 0.55-0.60 s with it,
    and its held hand measured 5.40-5.43 of sharpness against 6.62-6.87.
    """
    live._burst_enabled = lambda: True
    try:
        await actions.perform(live, "heart")
        assert live.client.set_prompt.call_args.kwargs["skip"] == 1
    finally:
        actions.clear(live)
        await asyncio.sleep(0)

    live._burst_enabled = lambda: False
    live.client.set_prompt.reset_mock()
    try:
        await actions.perform(live, "heart")
        assert live.client.set_prompt.call_args.kwargs["skip"] == 0
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


def test_stage_budget_follows_schedule():
    live = SimpleNamespace(STEADY_CHUNK_SEC=0.4)
    # The window is the gesture's own budget, in blocks: the lab measured the
    # cheek rest keeping the hand on the face 3.5 s at four blocks against 1.9 s
    # at two (same peak movement, so the long window only buys a stuck pose),
    # while the bow needs four or the palms never come together.
    assert actions.hold_stages(live, 3.2) == 8
    assert actions.hold_stages(live, 1.6) == 4
    blocks = {
        action: actions.hold_stages(SimpleNamespace(STEADY_CHUNK_SEC=0.8), spec.seconds)
        for action, spec in actions.GESTURES.items() if not spec.reply_hold
    }
    # Finite one-shot gestures keep their measured budgets. The new explicit
    # speech-owned hold has its separately bounded renewable eight-stage lease.
    held = {key: spec for key, spec in actions.GESTURES.items() if spec.reply_hold}
    assert {key: spec.chin_side for key, spec in held.items()} == {
        "think_speaking": "right", "think_speaking_left": "left"}
    for spec in held.values():
        assert actions.plan_phases(SimpleNamespace(STEADY_CHUNK_SEC=0.8), spec)[0]["stages"] == 8
    assert blocks["bow"] == 4
    # Two blocks for the held one-shot poses, three for the thumbs up (the
    # operator's frames show four re-opening the hand into a palm), four for the
    # bow, which needs the room to bring the palms together.
    assert blocks["thumbsup"] == 3
    assert set(blocks.values()) == {2, 3, 4}
    assert actions.CUSTOM_SECONDS == 1.6
    # An operator can still cap every gesture, which is the escape hatch when a
    # deployment wants the old behaviour back.
    with patch.dict(os.environ, {"DH_ACTION_MAX_HOLD_STAGES": "2"}):
        assert actions.hold_stages(live, 3.2) == 2
@pytest.mark.parametrize("action", ["heart", "kiss", "hug", "cup_ear"])
def test_internal_action_command_uses_stable_id(action):
    packet = {"type": "avatar_action", "command_id": "action-1", "action": action}
    assert gateway.validate_internal_packet(packet) == packet


@pytest.mark.parametrize(
    "action,phrase",
    [
        ("heart", "join their thumbs"),
        ("hug", "placing each hand on the opposite shoulder"),
        ("think", "fingers resting lightly under the chin"),
        ("cup_ear", "behind their ear"),
    ],
)
def test_rules_describe_what_the_mapped_id_actually_renders(action, phrase):
    """The prose and the prompt have to say the same thing.

    This drifted twice by accident: ``hug`` was described as "both open hands
    held over the chest" after that wording had been reverted, and ``think`` as
    "a hand near the chin" after its text was rewritten to name the fingers.  A
    model reading the rules builds its expectation of an id from the prose, so
    the two must not disagree.
    """
    assert phrase in actions.GESTURES[action].prompt, actions.GESTURES[action].prompt
    described = actions.ACTION_RULES + actions.ACTION_RULES_HI
    assert action in described


def test_internal_custom_action_requires_a_bounded_description():
    packet = {"type": "avatar_action", "command_id": "custom-1", "action": "custom"}
    for description in (None, "", "a" * 161, "bad\nline", 123):
        with pytest.raises(ValueError):
            gateway.validate_internal_packet({**packet, "description": description})
    valid = {**packet, "description": "Gently tilts the head to one side."}
    assert gateway.validate_internal_packet(valid) == valid


@pytest.mark.parametrize("action", ["none", "point", "beckon", "unknown", [], None])
def test_internal_action_command_rejects_unknown_or_unreliable_action(action):
    with pytest.raises(ValueError):
        gateway.validate_internal_packet({"type": "avatar_action", "command_id": "action-1", "action": action})


@pytest.mark.parametrize("description", [" " * 161 + "Wave.", "Wave." + " " * 161])
def test_custom_description_limit_includes_padding(description):
    assert actions.resolve_motion(json.dumps(description)) == ("none", None)


@pytest.mark.asyncio
async def test_superseded_operator_request_is_not_acknowledged(live):
    live._dh_gesture_lock = asyncio.Lock()
    await live._dh_gesture_lock.acquire()
    task = asyncio.create_task(actions.perform(live, "heart"))
    await asyncio.sleep(0)
    actions.clear(live)
    live._dh_gesture_lock.release()
    with pytest.raises(RuntimeError, match="superseded"):
        await task
    live.client.set_prompt.assert_not_called()


@pytest.mark.asyncio
async def test_detach_releases_io_before_slow_gesture_reset(live):
    live._io_lock = asyncio.Lock()
    def set_io(sid, *args):
        live.sid = sid
    live._set_io = set_io
    await actions.perform(live, "heart")
    entered = asyncio.Event()
    async def stalled(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()
    live.client.set_prompt.side_effect = stalled
    task = asyncio.create_task(AvatarLive.detach_session(live, live.sid))
    await asyncio.wait_for(entered.wait(), 1)
    try:
        assert live.sid == "parked"
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        actions.clear(live)


@pytest.mark.parametrize("size", [1, 7, 999])
def test_literal_newline_in_custom_action_does_not_leak_to_speech(size):
    text = '[emo=calm act="Tilts\nthe head."]\n正常台词。'
    ctrl = ReplyControl()
    spoken = "".join(ctrl.feed(text[i:i+size]) for i in range(0, len(text), size)) + ctrl.flush()
    assert spoken.strip() == "正常台词。"
    assert ctrl.act == "none"


@pytest.mark.asyncio
async def test_repeat_does_not_restart_an_unacknowledged_plan_after_budget(live, monkeypatch):
    monkeypatch.setattr(actions, "read_plan", AsyncMock(return_value={}))
    try:
        await actions.perform(live, "heart")
        live.video_frames += 1000
        await actions.perform(live, "heart")
        assert live.client.set_prompt.await_count == 1
    finally:
        actions.clear(live)

def test_bounded_plan_unsupported_falls_back_to_legacy_gesture():
    import asyncio

    class Live:
        _pending_action = ""

    calls = []

    async def original_flush(live, *, skip=0):
        calls.append((live._pending_action, skip))

    assert actions.unsupported_plan(RuntimeError("worker does not support bounded prompt plans"))
    assert not actions.unsupported_plan(RuntimeError("connection refused"))
    asyncio.run(actions.legacy_gesture(Live(), "cheek rest", 1, original_flush))
    assert calls == [("cheek rest", 1)]


@pytest.mark.asyncio
async def test_reply_ack_binds_actual_accepted_worker_plan(live):
    import hashlib
    spec = actions.GESTURES['think']
    live._pending_action = spec.prompt
    try:
        await live._flush_pending_action()
        event = live.send_json.call_args.args[0]
        plan = live.client.set_prompt.call_args.kwargs
        assert event == dict(type='avatar_action_plan', session_id=live.sid,
            run_id=live.run_id, command_id=plan['command_id'], plan_version=1,
            prompt_sha1=hashlib.sha1(plan['phases'][0]['prompt'].encode()).hexdigest(),
            action_source='reply')
        assert live.send_json.await_count == 1 and actions.dispatched(live)
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_failed_worker_submission_emits_no_ack(live, monkeypatch):
    live._pending_action = actions.GESTURES['think'].prompt
    monkeypatch.setattr(actions, 'submit_plan', AsyncMock(side_effect=RuntimeError('fixture rejected')))
    await live._flush_pending_action()
    assert live.send_json.await_count == 0 and not actions.dispatched(live)


@pytest.mark.asyncio
async def test_replaced_owner_emits_no_ack(live, monkeypatch):
    live._pending_action = actions.GESTURES['think'].prompt
    async def replace(*args):
        actions.clear(live)
        return {'plan_version': 1, 'command_id': args[-1]}
    monkeypatch.setattr(actions, 'submit_plan', replace)
    await live._flush_pending_action()
    assert live.send_json.await_count == 0 and not actions.dispatched(live)


@pytest.mark.asyncio
async def test_operator_ack_cannot_be_confused_with_reply(live):
    try:
        await actions.perform(live, 'think')
        assert live.send_json.call_args.args[0]['action_source'] == 'operator'
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_unavailable_client_does_not_drop_owned_release(live):
    live._pending_action = actions.GESTURES['think'].prompt
    live.send_json.side_effect = RuntimeError('fixture socket closed')
    try:
        await live._flush_pending_action()
        assert actions.dispatched(live) and actions.busy(live)
        live.video_frames += 100
        await asyncio.wait_for(live._dh_gesture_task, 1)
        assert not actions.busy(live)
    finally:
        actions.clear(live)
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_changed_run_after_submission_has_no_ack(live, monkeypatch):
    live._pending_action = actions.GESTURES['think'].prompt
    async def change_run(*args):
        live.run_id = 'different-run'
        return {'plan_version': 1, 'command_id': args[-1]}
    monkeypatch.setattr(actions, 'submit_plan', change_run)
    await live._flush_pending_action()
    await asyncio.wait_for(live._dh_gesture_task, 1)
    assert live.send_json.await_count == 0 and not actions.busy(live)
