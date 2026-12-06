"""The listening style: a still rest pose plus non-repeating one-shot cues."""
import asyncio
import os
import time
from types import SimpleNamespace
from unittest.mock import patch

from engine import listen_style  # must come first: it puts `server` on sys.path
from server.avatar.live import AvatarLive


class _Client:
    def __init__(self):
        self.calls = []
        self.base_url = "http://worker"
        self.client = self
        self.posts = []
        self.command_id = ""

    class _Response:
        def __init__(self, value):
            self.value = value

        def raise_for_status(self):
            pass

        def json(self):
            return self.value

    async def set_prompt(self, run_id, prompt, **kwargs):
        self.calls.append((run_id, prompt, kwargs))
        return {"status": "ok"}

    async def post(self, _url, json):
        self.posts.append(json)
        self.command_id = json["command_id"]
        return self._Response({
            "plan_version": 1, "command_id": self.command_id})

    async def get(self, _url):
        return self._Response({
            "command_id": self.command_id, "terminal": True, "end_index": 0})


class _Live:
    """Only what the cue scheduler reads off AvatarLive."""

    def __init__(self):
        self.alive = True
        self.run_id = "v-test"
        self._closed = False
        self._pending_action = ""
        self._listen_hold = False
        self._dh_listen_cue_hold = False
        self._rotating = False
        self.turn = None
        self.sid = "test"
        self.lang = "zh"
        self.video_frames = 1
        self.speaking = False
        self.client = _Client()
        self.LISTEN_PROMPT = listen_style.REST_PROMPT
        self._prompt = ""

    def _speaking(self):
        return self.speaking

    def due(self):
        self._dh_listen_next_at = time.monotonic() - 1.0

    def host_due(self):
        self.due()
        self._dh_host_action_next_at = time.monotonic() - 1.0


def test_off_keeps_the_previous_prompt(monkeypatch):
    monkeypatch.delenv("DH_LISTEN_STYLE", raising=False)
    before = AvatarLive.LISTEN_PROMPT
    assert listen_style.install(False) is False
    assert AvatarLive.LISTEN_PROMPT == before


def test_install_asks_for_stillness_not_attention_sway():
    assert listen_style.install(True) is True
    prompt = AvatarLive.LISTEN_PROMPT
    assert prompt == listen_style.REST_PROMPT
    # The persistent run is created from the config prompt, so that has to move
    # with it or the run opens on the upstream text.
    from server.config import CONFIG

    assert CONFIG.models.liveact_prompt == listen_style.REST_PROMPT
    # The pose the operator complained about came from asking for continuous
    # "attentive head adjustments"; the rest pose must forbid it instead.
    low = prompt.lower()
    assert "no head movement" in low and "no nodding" in low
    assert "no swaying side to side" in low
    assert "head adjustments" not in low
    # Mouth motion is not used as a breathing animation: LiveAct tends to turn
    # that into an open mouth. Blinks and eye cues keep the picture alive.
    assert "blink" in low
    assert "mouth closed and motionless" in low
    assert "teeth not visible" in low
    assert "breath" not in low


def test_bag_never_repeats_the_previous_cue():
    bag = listen_style._Bag()
    drawn = [bag.draw() for _ in range(40)]
    assert all(a != b for a, b in zip(drawn, drawn[1:]))
    assert set(drawn) == set(listen_style.CUES_LISTEN)


def test_cue_is_one_stage_then_hands_back_to_the_rest_pose():
    async def run():
        live = _Live()
        live.due()
        listen_style._tick(live)
        await live._dh_listen_task
        assert len(live.client.calls) == 1
        run_id, prompt, kwargs = live.client.calls[0]
        assert run_id == "v-test"
        assert prompt in listen_style.CUES_LISTEN
        assert kwargs["after"] == listen_style.REST_PROMPT
        assert kwargs["stages"] == 1
        assert live._dh_listen_next_at > time.monotonic()

    asyncio.run(run())


def test_cues_do_not_start_while_the_user_is_speaking():
    live = _Live()
    live._dh_idle_pacer = SimpleNamespace(
        video=SimpleNamespace(_user_talking=True))
    live.due()

    listen_style._tick(live)

    assert getattr(live, "_dh_listen_task", None) is None


def test_face_cues_can_be_disabled_without_disabling_body_actions():
    async def run():
        live = _Live()
        with patch.dict(os.environ, {"DH_LISTEN_FACE_CUES": "0"}):
            live.due()
            listen_style._tick(live)
            assert getattr(live, "_dh_listen_task", None) is None
            assert not live.client.calls
            assert live._dh_listen_next_at > time.monotonic()

            live._dh_host_idle_bag = SimpleNamespace(
                draw=lambda: listen_style.CHEEK_CUE)
            live.host_due()
            listen_style._tick(live)
            await live._dh_listen_task
            assert live.client.calls
            assert "backs of the fingers" in live.client.calls[0][1]

    asyncio.run(run())


def test_user_speech_cancels_an_in_flight_cue():
    async def run():
        live = _Live()
        started = asyncio.Event()
        release = asyncio.Event()

        async def stalled(*args, **kwargs):
            started.set()
            await release.wait()

        from engine import avatar_scene

        with patch.object(avatar_scene, "finite_prompt", stalled):
            live.due()
            listen_style._tick(live)
            await started.wait()
            listen_style.cancel(live)
            await asyncio.sleep(0)
            assert live._dh_listen_task is None
            assert live._dh_listen_cue_hold is False
            release.set()

    asyncio.run(run())


def test_user_speech_keeps_an_in_flight_listening_hand_release():
    async def run():
        live = _Live()
        live._dh_host_idle_bag = SimpleNamespace(
            draw=lambda: listen_style.HAIR_CUE_LEFT)
        started = asyncio.Event()
        release = asyncio.Event()

        async def hand_plan(*args, **kwargs):
            started.set()
            await release.wait()

        from engine import avatar_scene

        with patch.object(avatar_scene, "finite_prompt", hand_plan):
            live.host_due()
            listen_style._tick(live)
            await started.wait()
            task = live._dh_listen_task

            listen_style.cancel(live)
            await asyncio.sleep(0)

            # USER_SPEECH_START may proceed, but the visual owner must stay
            # alive until its already-selected hand descent has completed.
            assert live._dh_listen_task is task
            assert not task.done()
            assert live._dh_listen_cue_hold is True
            assert live._dh_listen_hand_action == listen_style.HAIR_CUE_LEFT

            release.set()
            await task
            assert live._dh_listen_cue_hold is False
            assert live._dh_listen_hand_action is None

    asyncio.run(run())


def test_host_idle_actions_are_safe_and_return_to_rest():
    async def run():
        live = _Live()
        live._dh_host_idle_bag = SimpleNamespace(
            draw=lambda: listen_style.CHEEK_CUE)
        live.host_due()
        listen_style._tick(live)
        await live._dh_listen_task
        assert live.client.posts == []
        assert len(live.client.calls) == 1
        _run_id, prompt, kwargs = live.client.calls[0]
        assert kwargs["stages"] == 1
        assert kwargs.get("phases") is None
        assert kwargs["after"] == listen_style.REST_PROMPT
        assert "backs of the fingers" in prompt
        assert "cheek" not in kwargs["after"]
        assert live._dh_host_action_next_at > time.monotonic()
        assert live._dh_listen_cue_hold is False
        assert live._listen_hold is False

    asyncio.run(run())


def test_each_hair_action_uses_one_side_and_has_a_matching_release():
    async def run():
        for side, other, cue in (
            ("left", "right", listen_style.HAIR_CUE_LEFT),
            ("right", "left", listen_style.HAIR_CUE_RIGHT),
        ):
            live = _Live()
            live._dh_host_idle_bag = SimpleNamespace(draw=lambda cue=cue: cue)
            live.host_due()
            listen_style._tick(live)
            await live._dh_listen_task
            assert not live.client.calls
            payload = live.client.posts[0]
            assert [phase["stages"] for phase in payload["phases"]] == [1, 1]
            action = payload["phases"][0]["prompt"].lower()
            release = payload["phases"][1]["prompt"].lower()
            assert action == cue.lower()
            assert f"the {side} hand makes one small movement" in action
            assert f"the {side} temple" in action
            assert f"the {other} hand stays lowered" in action
            assert f"do not touch the {other} side" in action
            assert f"lower the {side} hand once" in release
            assert f"from the {side} temple" in release
            assert payload["after"] == listen_style.REST_PROMPT
            assert f"the {side} hand stays on the {side} side" in action

    asyncio.run(run())


def test_host_action_does_not_pause_idle_audio(monkeypatch):
    from engine import avatar_scene

    seen = {}

    async def finite(live, *args, **kwargs):
        seen["cue_hold"] = live._dh_listen_cue_hold
        seen["speaking_hold"] = live._listen_hold

    monkeypatch.setattr(avatar_scene, "finite_prompt", finite)

    async def run():
        live = _Live()
        live._dh_host_idle_bag = SimpleNamespace(
            draw=lambda: listen_style.HAIR_CUE_LEFT)
        await listen_style._play_cue(live, host_action=True)
        assert seen == {"cue_hold": True, "speaking_hold": False}
        assert live._dh_listen_cue_hold is False
        assert live._listen_hold is False
        assert live._dh_visible_hand_prompt == listen_style.HAIR_CUE_LEFT
        remaining = live._dh_visible_hand_until - __import__("time").monotonic()
        assert 0 < remaining <= listen_style.VISIBLE_HAND_HOLD_SEC + 1

    asyncio.run(run())


def test_every_visible_hand_host_cue_has_a_release():
    # The cheek rest is one stage and then the ordinary rest prompt. A release
    # sentence that names the cheek is performed as a second touch.
    visible_hand = set(listen_style.HAIR_CUES)
    assert visible_hand <= set(listen_style.HOST_CUE_RELEASES)
    assert listen_style.CHEEK_CUE not in listen_style.HOST_CUE_RELEASES
    assert listen_style.CUES_HOST_IDLE_OTHER[2] not in listen_style.HOST_CUE_RELEASES


def test_host_idle_bag_rotates_without_repeating():
    bag = listen_style._Bag(lambda: listen_style.CUES_HOST_IDLE)
    drawn = [bag.draw() for _ in range(12)]
    assert all(a != b for a, b in zip(drawn, drawn[1:]))
    assert set(drawn) == set(listen_style.CUES_HOST_IDLE)


def test_host_idle_actions_choose_culturally_natural_vocabulary():
    zh = listen_style._host_cues(SimpleNamespace(lang="zh"))
    hi = listen_style._host_cues(SimpleNamespace(lang="hi"))
    assert not any("opposite forearm" in prompt for prompt in zh)
    assert hi == (*listen_style.HAIR_CUES, listen_style.CHEEK_CUE)
    assert not any("sleeve cuff" in prompt for prompt in zh + hi)
    assert not any("side seam" in prompt for prompt in zh + hi)
    assert not any("bangle" in prompt.lower() or "lap" in prompt.lower() for prompt in hi)


def test_host_idle_default_frequency_is_five_to_twenty_seconds():
    with patch.dict(os.environ, {}, clear=False):
        for key in ("DH_LISTEN_HOST_ACTION_MIN_SEC",
                    "DH_LISTEN_HOST_ACTION_MAX_SEC"):
            os.environ.pop(key, None)
        with patch.object(
            listen_style.random, "uniform", side_effect=lambda low, high: (low, high)
        ):
            assert listen_style._host_dwell() == (5.0, 20.0)


def test_host_frequency_honours_five_to_twenty_seconds():
    with patch.dict(os.environ, {"DH_LISTEN_HOST_ACTION_MIN_SEC": "5",
                                "DH_LISTEN_HOST_ACTION_MAX_SEC": "20"}):
        with patch.object(listen_style.random, "uniform", side_effect=lambda low, high: (low, high)):
            assert listen_style._host_dwell() == (5.0, 20.0)


def test_overdue_host_action_retries_without_waiting_for_eye_cue_dwell():
    async def run():
        live = _Live()
        live.host_due()
        live.speaking = True
        listen_style._tick(live)
        assert live._dh_listen_next_at > time.monotonic()
        live.speaking = False
        live._dh_host_idle_bag = SimpleNamespace(draw=lambda: listen_style.HAIR_CUE_LEFT)
        listen_style._tick(live)
        await live._dh_listen_task
        assert [p["stages"] for p in live.client.posts[0]["phases"]] == [1, 1]
    asyncio.run(run())


def test_host_idle_vocabulary_preserves_identity_and_clothing():
    cues = listen_style.CUES_HOST_IDLE_ZH + listen_style.CUES_HOST_IDLE_HI
    assert any("hair" in prompt.lower() for prompt in cues)
    for prompt in cues:
        low = prompt.lower()
        assert "same face" in low
        assert "clothing" in low or "clothes" in low
        assert "frame" in low or "framing" in low
        assert "mouth stays closed" in low
        assert "no head turn" in low
        assert "reveal" not in low
    assert len(listen_style.HAIR_CUES) == 2
    for side, other, prompt in (("left", "right", listen_style.HAIR_CUE_LEFT),
                                ("right", "left", listen_style.HAIR_CUE_RIGHT)):
        assert f"existing hairline at the {side} temple" in prompt
        assert f"{side} hand stays on the {side} side" in prompt.lower()
        assert f"{other} hand stays lowered" in prompt.lower()
        assert "keep the fingers visible" in prompt.lower()


def test_hair_touch_preserves_tied_hair_in_action_and_release():
    for cue in listen_style.HAIR_CUES:
        release, stages = listen_style.HOST_CUE_RELEASES[cue]
        assert stages == 1
        assert "barely any movement of the hair itself" in cue
        assert "single point" in cue
        assert "fingertips separate from the hair first" in release
        for prompt in (cue, release):
            assert listen_style.HAIR_CONTINUITY in prompt
            assert "tied hair stays securely tied" in prompt
            assert "no new loose hair" in prompt
            assert "same hairline, hair volume and outer silhouette" in prompt
        assert "smooth" not in cue


def test_random_cheek_rest_is_one_stage_without_a_second_cheek_prompt():
    async def run():
        live = _Live()
        live._dh_host_idle_bag = SimpleNamespace(draw=lambda: listen_style.CHEEK_CUE)
        live.host_due()
        listen_style._tick(live)
        await live._dh_listen_task
        assert live.client.posts == []
        assert len(live.client.calls) == 1
        _run_id, prompt, kwargs = live.client.calls[0]
        assert kwargs["stages"] == 1
        assert kwargs.get("phases") is None
        assert "backs of the fingers" in prompt
        assert kwargs["after"] == listen_style.REST_PROMPT
        assert "against" not in kwargs["after"]
        assert getattr(live, "_dh_visible_hand_prompt", None) in (None, "")

    asyncio.run(run())


def test_host_actions_can_be_disabled():
    async def run():
        live = _Live()
        live.host_due()
        with patch.dict(os.environ, {"DH_LISTEN_HOST_ACTIONS": "0"}):
            listen_style._tick(live)
            await live._dh_listen_task
        assert live.client.calls[0][1] in listen_style.CUES_LISTEN

    asyncio.run(run())


def test_no_cue_while_speaking_or_holding_an_action():
    async def run():
        for field, value in (("speaking", True), ("_listen_hold", True),
                             ("_dh_listen_cue_hold", True),
                             ("_pending_action", "nod"), ("_rotating", True)):
            live = _Live()
            setattr(live, field, value)
            live.due()
            listen_style._tick(live)
            assert getattr(live, "_dh_listen_task", None) is None, field
            assert live.client.calls == [], field

    asyncio.run(run())


def test_one_cue_at_a_time_then_the_next_dwell():
    async def run():
        live = _Live()
        live.due()
        listen_style._tick(live)
        first = live._dh_listen_task
        listen_style._tick(live)  # still in flight: must not stack a second one
        await first
        assert live._dh_listen_task is first
        assert len(live.client.calls) == 1
        live.due()
        listen_style._tick(live)
        await live._dh_listen_task
        assert len(live.client.calls) == 2

    asyncio.run(run())


def test_a_stuck_cue_does_not_stop_every_later_cue():
    """The worker's client has no read timeout; the cue must not hang forever."""

    class _Stuck(_Client):
        async def set_prompt(self, run_id, prompt, **kwargs):
            self.calls.append((run_id, prompt, kwargs))
            await asyncio.sleep(3600)

    async def run():
        live = _Live()
        live.client = _Stuck()
        live.due()
        listen_style._tick(live)
        task = live._dh_listen_task
        await asyncio.wait_for(asyncio.shield(task), timeout=30)
        assert len(live.client.calls) == 1
        # The task finished (cut by the timeout) and the next dwell is armed.
        assert live._dh_listen_next_at > time.monotonic()

    import os
    os.environ["DH_LISTEN_CUE_TIMEOUT_SEC"] = "0.5"
    try:
        asyncio.run(run())
    finally:
        os.environ.pop("DH_LISTEN_CUE_TIMEOUT_SEC", None)


def test_waiting_stays_still_with_the_mouth_closed():
    """Waiting is blinking and eye life: no nodding, no open mouth.

    The operator reported an occasional open mouth and head movement while the
    avatar was waiting (2026-10-10).  The old vocabulary asked for a nod, a head
    tilt and a glance, and none of those cues mentioned the mouth, so it drifted
    open in their tail - measured with the local judge on the recorded package
    (closed -> slightly_open -> open across a "deeper breath" cue).
    """
    for prompt in (*listen_style.CUES_LISTEN, listen_style.NUDGE_PROMPT):
        low = prompt.lower()
        assert "mouth" in low and ("closed" in low or "lips together" in low), prompt
        assert "no nodding" in low, prompt
        assert "head level and still" in low, prompt
        # Nothing may *ask* for a nod, a tilt or a glance.
        assert "nod the head" not in low and "tilt" not in low, prompt
        assert "glanc" not in low, prompt
    assert listen_style.CUES_LISTEN, "the waiting vocabulary may not be empty"
def test_listening_cue_stages_stay_at_one_block_under_the_burst():
    """Deliberately *not* the block-length rule upstream uses for its nod.

    Upstream holds a listening nod for two blocks on the 2-latent burst and one
    on steady 4-latent ("both about 0.8 s"), because a nod needs time to
    complete.  The gateway's cues are expression-only by design, and measured
    under the burst one block gives a 0.65-0.70 s eyelid closure against
    0.75-0.90 s at two, and a 2.25 s smile against up to 3.95 s: the longer
    window over-holds an expression.  So one block is the default, and the
    environment can still ask for more.
    """
    live = SimpleNamespace(_listen_burst_on=True)
    assert listen_style.cue_stages(live, "DH_LISTEN_CUE_STAGES") == 1
    live._listen_burst_on = False
    assert listen_style.cue_stages(live, "DH_LISTEN_CUE_STAGES") == 1
    with patch.dict(os.environ, {"DH_LISTEN_CUE_STAGES": "2"}):
        assert listen_style.cue_stages(live, "DH_LISTEN_CUE_STAGES") == 2


def test_user_speech_explicitly_replaces_worker_cue_even_with_rest_fallback():
    async def run():
        live = _Live()
        live._prompt = live.LISTEN_PROMPT
        listen_style.start_user_listening(live)
        assert listen_style.user_listening(live)
        assert not live.client.calls  # microphone event does not await worker
        await live._dh_user_rest_task
        assert live.client.calls == [(live.run_id, live.LISTEN_PROMPT, {})]
        live.host_due()
        listen_style._tick(live)
        assert live._dh_listen_task is None
        listen_style._schedule_user_rest(live)
        assert len(live.client.calls) == 1
    asyncio.run(run())


def test_user_rest_waits_for_action_release_and_retries(monkeypatch):
    from engine import avatar_actions
    async def run():
        live = _Live()
        occupied = True
        monkeypatch.setattr(avatar_actions, 'busy', lambda _: occupied)
        listen_style.start_user_listening(live)
        await live._dh_user_rest_task
        assert not live.client.calls
        assert live._dh_user_rest_pending
        occupied = False
        listen_style._schedule_user_rest(live)
        await live._dh_user_rest_task
        assert len(live.client.calls) == 1
    asyncio.run(run())


def test_commit_or_lease_change_fences_queued_user_rest():
    async def run():
        for change in ('commit', 'lease', 'reply'):
            live = _Live()
            live._dh_gesture_lock = asyncio.Lock()
            await live._dh_gesture_lock.acquire()
            listen_style.start_user_listening(live)
            await asyncio.sleep(0)
            if change == 'commit':
                listen_style.end_user_listening(live)
            elif change == 'lease':
                live.sid = 'next-session'
            else:
                live.speaking = True
            live._dh_gesture_lock.release()
            await asyncio.gather(live._dh_user_rest_task, return_exceptions=True)
            assert not live.client.calls
    asyncio.run(run())


def test_finite_action_waiting_on_lock_cannot_start_after_user_speech():
    from engine import avatar_scene
    async def run():
        live = _Live()
        live._dh_gesture_lock = asyncio.Lock()
        await live._dh_gesture_lock.acquire()
        cue = asyncio.create_task(avatar_scene.finite_prompt(
            live, 'raise hand', stages=1, after=live.LISTEN_PROMPT))
        await asyncio.sleep(0)
        listen_style.start_user_listening(live)
        live._dh_gesture_lock.release()
        assert not await cue
        await live._dh_user_rest_task
        assert all(prompt == live.LISTEN_PROMPT for _, prompt, _ in live.client.calls)
        assert not live.client.posts
    asyncio.run(run())


def test_user_listening_suppresses_pause_prompt():
    from engine import motion
    async def run():
        live = _Live()
        listen_style.start_user_listening(live)
        await live._dh_user_rest_task
        assert not await motion.pause_reaction(live)
        assert len(live.client.calls) == 1
    asyncio.run(run())
