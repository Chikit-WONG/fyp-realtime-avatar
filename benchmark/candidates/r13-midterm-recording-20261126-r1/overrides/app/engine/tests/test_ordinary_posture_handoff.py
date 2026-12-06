"""Exercise ordinary posture through the actual gateway rewind, marker and tail paths."""

import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from engine import (
    avatar_actions,
    avatar_scene,
    listen_prefetch,
    listen_style,
    motion,
    playback_rewind,
)
from server.avatar.live import AvatarLive
from server.avatar.liveact_client import FRAME_HEADER, FRAME_MAGIC
from server.config import CONFIG


def install_policy(patch, mode="on_request"):
    if mode is None:
        patch.delenv("DH_REPLY_MOTION", raising=False)
    else:
        patch.setenv("DH_REPLY_MOTION", mode)
    patch.setenv("DH_LISTEN_FACE_CUES", "0")
    patch.setenv("DH_LISTEN_HOST_ACTIONS", "0")
    for name in ("LISTEN_PROMPT", "LISTEN_CUE_PROMPT", "_keep_idle_audio"):
        patch.setattr(AvatarLive, name, getattr(AvatarLive, name))
    patch.setattr(CONFIG.models, "liveact_prompt", CONFIG.models.liveact_prompt)
    patch.setattr(listen_style, "_installed", listen_style._installed)
    listen_style.install(enabled_override=True)


class Worker:
    """Only the renderer and the HTTP wire are simulated; use the real marker format."""

    def __init__(self):
        self.prompt = CONFIG.models.liveact_prompt
        self.client = self
        self.base_url = "http://in-process"
        self.rest_writes = []
        self.reject = False
        self.opening_prompt = None
        self.marker = None

    async def set_prompt(self, run, prompt):
        assert run == self.live.run_id
        self.prompt = prompt
        self.rest_writes.append(prompt)
        return {"ok": True, "command_id": "cpu-rest"}

    async def post(self, url, *, json, timeout):
        assert json["mode"] == "opening"
        full = not json.get("head_only", False)
        cut = 143 if full else self.live.video_frames
        if url.endswith("/prepare"):
            data = dict(
                token="cpu-cut",
                generation=1,
                first_frame=cut,
                opening_supported=True,
                consumed_audio_seconds=9.2,
                head_only_supported=True,
                head_frames=4,
                head_prompt=self.prompt,
            )
            status = 200
        elif url.endswith("/commit") and self.reject:
            data, status = {"accepted": False, "error": "declined"}, 409
        else:
            assert url.endswith("/commit") and json["token"] == "cpu-cut"
            self.opening_prompt = json["prompt"]
            if full:
                self.prompt = json["prompt"]
            else:
                assert json["prompt"] == self.prompt
            self.marker = dict(token="cpu-cut", generation=1, first_frame=cut, mode="opening")
            async for _ in self.live.client.frames(self.live.run_id):
                raise AssertionError("a marker must not be displayed as an image")
            data = dict(
                accepted=True,
                mode="opening",
                first_frame=cut,
                generation=1,
                keep_seconds=cut / self.live.fps,
                restore_ms=3.0,
                head_only=not full,
            )
            status = 200
        return SimpleNamespace(status_code=status, json=lambda: data, raise_for_status=lambda: None)

    async def frames(self, run_id, **kwargs):
        payload = json.dumps(self.marker).encode()
        yield FRAME_HEADER.pack(
            FRAME_MAGIC, playback_rewind.MARKER_INDEX, 0, 0, 0, len(payload)
        ) + payload


def live_stream(worker):
    live = AvatarLive(
        worker,
        sr=24000,
        fps=20,
        sid="cpu-session",
        send_json=AsyncMock(),
        send_bytes=AsyncMock(),
        on_playback_start=AsyncMock(),
    )
    live.run_id = "cpu-run"
    live._run_done.clear()
    live._frames_task = asyncio.get_running_loop().create_future()
    live.video_frames = 152
    live.fed_samples = 240000
    live._keep_idle_audio = AsyncMock()
    live._dh_idle_pacer = SimpleNamespace(
        watermark=0.8,
        video=SimpleNamespace(
            _drawn=100,
            _audio=SimpleNamespace(queued=0.0),
            _retiring_pending=False,
            awaiting_epoch=False,
            _display="listen",
            _epoch=None,
            _retiring_epoch=None,
            _frame_ready=asyncio.Event(),
            _frames=[(n, 0, b"test", live.run_id) for n in range(101, 153)],
        ),
    )
    worker.live = live
    live.client = playback_rewind.ClientProxy(worker, live)
    return live


async def opening_then_tail(*, head_only=False, decline=False):
    worker = Worker()
    worker.reject = decline
    live = live_stream(worker)
    if head_only:
        live._dh_idle_pacer.listen_budget = SimpleNamespace(
            active=True,
            supported=True,
            committed_head=lambda target: 184,
            service=lambda frames, fps: 0.05,
        )
    try:
        reset_gen = live._prompt_reset_gen
        opened = await playback_rewind.try_opening(live, head_only=head_only)
        cached_at_open = live._prompt
        remote_at_open = worker.prompt
        at_open_gen = live._prompt_reset_gen
        turn = SimpleNamespace(ended=True, aborted=False, offset_sec=6.0, real_end_sec=7.5)
        live.turn = turn
        await listen_prefetch._switch_after_tail(live, turn)
        synced = worker.prompt == live._prompt == live.LISTEN_PROMPT
        # Playback completion goes through the same upstream idempotence check.
        await live.reset_listen_prompt(delay=0.0, force=True)
        return dict(
            opened=opened,
            cached_at_open=cached_at_open,
            opening=worker.opening_prompt,
            remote_at_open=remote_at_open,
            rest=live.LISTEN_PROMPT,
            synced_at_tail=synced,
            reported_ready=live._dh_listen_prefetch_ready_for is turn,
            rest_writes=len(worker.rest_writes),
            changed_reset_generation=at_open_gen != reset_gen,
        )
    finally:
        live._frames_task.cancel()


def test_full_open_and_silent_tail(monkeypatch):
    install_policy(monkeypatch)
    report = asyncio.run(opening_then_tail())
    assert report["opened"] and report["opening"] == motion.QUIET_SPEAK_PROMPT
    assert report["remote_at_open"] == report["opening"] and report["cached_at_open"] == ""
    assert report["rest"] == listen_style.QUIET_REST_PROMPT
    assert (
        report["changed_reset_generation"] and report["synced_at_tail"] and report["reported_ready"]
    )
    assert report["rest_writes"] == 1


@pytest.mark.parametrize("head_only,decline", [(True, False), (False, True)])
def test_unchanged_renderer_pose_needs_no_rest_write(monkeypatch, head_only, decline):
    install_policy(monkeypatch)
    report = asyncio.run(opening_then_tail(head_only=head_only, decline=decline))
    assert report["opened"] == (not decline)
    assert report["cached_at_open"] == report["rest"] == report["remote_at_open"]
    assert report["synced_at_tail"] and report["rest_writes"] == 0
    assert not report["changed_reset_generation"]


@pytest.mark.parametrize("bad_token,former_owner", [(True, False), (False, True)])
def test_only_the_owned_full_open_can_invalidate(monkeypatch, bad_token, former_owner):
    install_policy(monkeypatch)

    async def run():
        worker = Worker()
        live = live_stream(worker)
        try:
            video = live._dh_idle_pacer.video
            playback_rewind.reserve_video(video, "mine", 143, idle=True)
            video._rewind_pending["opening_prompt_owner"] = (
                "former" if former_owner else live.sid,
                live.run_id,
            )
            live._rewind_marker = asyncio.Event()
            worker.marker = dict(
                token="other" if bad_token else "mine",
                generation=1,
                first_frame=143,
                mode="opening",
            )

            async def consume():
                return [v async for v in live.client.frames(live.run_id)]

            if bad_token:
                with pytest.raises(RuntimeError, match="unowned"):
                    await consume()
            else:
                await consume()
            assert live._prompt == live.LISTEN_PROMPT
        finally:
            live._frames_task.cancel()

    asyncio.run(run())


def test_quiet_posture_reaches_start_and_both_motion_modes(monkeypatch):
    install_policy(monkeypatch)
    assert (
        CONFIG.models.liveact_prompt == AvatarLive.LISTEN_PROMPT == listen_style.QUIET_REST_PROMPT
    )
    for switch in ("0", "1"):
        monkeypatch.setenv("DH_MOTION", switch)
        live = SimpleNamespace(LISTEN_PROMPT=AvatarLive.LISTEN_PROMPT)
        speech = motion.speaking_prompt(live)
        rest = motion.listening_prompt(live)
        assert speech.startswith(listen_style.CONVERSATION_POSTURE) and rest.startswith(
            listen_style.CONVERSATION_POSTURE
        )
        assert "wrists" in speech and "chin" in rest and "articulate" in speech and "closed" in rest
        assert "blink" in rest and "smoothly finish lowering" not in speech + rest


def test_optional_face_cues_keep_the_same_body_posture(monkeypatch):
    install_policy(monkeypatch)
    monkeypatch.setenv("DH_LISTEN_FACE_CUES", "1")
    monkeypatch.setenv("DH_LISTEN_SMILE", "1")
    live = SimpleNamespace()
    cues = [listen_style.draw_cue(live) for _ in range(len(listen_style.CUES_LISTEN) + 1)]
    assert len(set(cues)) == len(cues)
    assert any("smile" in cue for cue in cues)
    for cue in [*cues, AvatarLive.LISTEN_CUE_PROMPT]:
        assert cue.startswith(listen_style.CONVERSATION_POSTURE)
        assert listen_style.LISTEN_HAND_CONTINUITY not in cue
    install_policy(monkeypatch, None)
    assert AvatarLive.LISTEN_CUE_PROMPT == listen_style.NUDGE_PROMPT


def test_real_action_retains_a_descent_with_scene_anchor(monkeypatch):
    # Startup adds the standard "nod" from the upstream voice/action registry.
    avatar_actions.install()
    install_policy(monkeypatch)
    live = SimpleNamespace(
        LISTEN_PROMPT=AvatarLive.LISTEN_PROMPT,
        sid="s",
        run_id="r",
        fps=20,
        STEADY_CHUNK_SEC=0.8,
        turn=None,
    )
    live._dh_scene = SimpleNamespace(owner=("s", "r"), current="The person stands beside a chair.")
    for name in ("nod", "think_speaking", '"The left hand touches the hair at the temple."'):
        action, spec = avatar_actions.resolve_reply_motion(name)
        assert spec is not None and action != "none"
        phases = avatar_actions.plan_phases(live, spec)
        assert phases[0]["prompt"].endswith(spec.prompt)
        assert "stands beside a chair" in phases[0]["prompt"]
        if spec.needs_release:
            assert len(phases) == 2 and phases[1]["stages"] > 0
            assert listen_style.CONVERSATION_POSTURE not in phases[1]["prompt"]
        terminal = avatar_actions.resting_pose(live)
        assert listen_style.LISTEN_HAND_CONTINUITY in terminal
        assert "person sitting" not in terminal and "stands beside a chair" in terminal
    assert avatar_scene.compose(live, live.LISTEN_PROMPT).endswith(listen_style.QUIET_REST_PROMPT)
    live.LISTEN_PROMPT = motion.QUIET_SPEAK_PROMPT
    assert avatar_scene.compose(live, live.LISTEN_PROMPT).endswith(motion.QUIET_SPEAK_PROMPT)


def test_recent_visible_hand_keeps_its_return_and_legacy_mode_keeps_its_base(monkeypatch):
    install_policy(monkeypatch)
    live = SimpleNamespace(
        _dh_visible_hand_prompt=listen_style.HAIR_CUE_LEFT,
        _dh_visible_hand_until=time.monotonic() + 10,
    )
    assert motion.speaking_prompt(live) == motion.SPEAK_PROMPT
    live._dh_visible_hand_until = 0
    assert motion.speaking_prompt(live) == motion.QUIET_SPEAK_PROMPT
    install_policy(monkeypatch, None)
    assert motion.speaking_prompt(live) == motion.SPEAK_PROMPT
    assert CONFIG.models.liveact_prompt == listen_style.REST_PROMPT
