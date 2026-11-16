import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from engine import avatar_scene as scene


def response(body):
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)


def live():
    http = SimpleNamespace(get=AsyncMock(return_value=response({"relocation_version": 1})),
                           post=AsyncMock())
    return SimpleNamespace(sid="s", run_id="r", alive=True, _closed=False,
                           video_frames=1000, STEADY_CHUNK_SEC=.8,
                           client=SimpleNamespace(client=http, base_url="http://worker"))


@pytest.mark.asyncio
async def test_cancelled_scheduler_keeps_worker_plan_owned_until_terminal():
    item = live()
    acknowledged = asyncio.Event()
    terminal = asyncio.Event()

    async def post(url, json):
        item.command_id = json["command_id"]
        acknowledged.set()
        return response({"plan_version": 1, "command_id": item.command_id})

    async def get(url):
        await terminal.wait()
        return response({"command_id": item.command_id, "terminal": True, "end_index": 1000})

    item.client.client.post.side_effect = post
    item.client.client.get.side_effect = get
    caller = asyncio.create_task(scene.finite_prompt(
        item, "hand up", stages=2, after="rest",
        phases=[("hand up", 2), ("hand down", 1)]))
    await acknowledged.wait()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert scene.cue_busy(item)
    assert await scene.finite_prompt(item, "other action", stages=1, after="rest") is False
    terminal.set()
    await item._dh_finite_prompt_task
    assert not scene.cue_busy(item)


@pytest.mark.asyncio
async def test_background_action_ack_keeps_ownership_until_terminal():
    item = live()
    terminal = asyncio.Event()

    async def post(url, json):
        item.command_id = json["command_id"]
        return response({"plan_version": 1, "command_id": item.command_id})

    async def get(url):
        await terminal.wait()
        return response({"command_id": item.command_id, "terminal": True, "end_index": 1000})

    item.client.client.post.side_effect = post
    item.client.client.get.side_effect = get
    assert await scene.finite_prompt(item, "eyes", stages=1, after="rest",
                                    phases=[("eyes", 1)], background=True)
    assert scene.cue_busy(item)
    terminal.set()
    await item._dh_finite_prompt_task
    assert not scene.cue_busy(item)


def move(key="m1", target="window"):
    return {"type": "avatar_relocate", "command_id": key, "target_id": target,
            "transition": {"description": "Move to the window.", "duration_ms": 2400}}


async def register(item):
    await scene.command(item, {"type": "avatar_target", "command_id": "t1",
                              "target_id": "window", "description": "Seated by the window."})


@pytest.mark.asyncio
async def test_motion_keeps_handoff_until_terminal_source_frame_is_sent(monkeypatch):
    from pathlib import Path
    from engine.media import AvatarVideoTrack

    monkeypatch.setenv("DH_LIVEACT_PLAYBACK_PACING", "1")
    item = live()
    video = AvatarVideoTrack(Path(__file__).parents[1] / "assets/avatar.jpeg")
    item._dh_idle_pacer = SimpleNamespace(video=video)
    await register(item)
    video.set_continuous_handoff(False)
    assert not video._continuous_handoff
    item.client.client.post.side_effect = lambda *a, **kw: response({
        "relocation_version": 1, "command_id": kw["json"]["command_id"]})
    await scene.command(item, move())
    assert video._continuous_handoff
    video.set_continuous_handoff(False)
    assert video._continuous_handoff
    record = scene.state(item).requests["m1"]
    record.update(status="anchored", end_index=100)
    video._drawn_run_id, video._drawn = item.run_id, 98
    assert not scene.busy(item)
    video.set_continuous_handoff(False)
    assert video._continuous_handoff  # Generation is ahead of presentation.
    video._drawn = 99
    video.set_continuous_handoff(False)
    assert not video._continuous_handoff
    item.run_id = "new-run"
    assert not video._scene_busy()
    await scene.close(item)


@pytest.mark.asyncio
async def test_move_dispatch_preserves_audio_and_retry_is_idempotent():
    item = live()
    await register(item)
    def ack(*args, **kwargs):
        body = kwargs["json"]
        return response({"relocation_version": 1, "command_id": body["command_id"]})
    item.client.client.post.side_effect = ack
    result = await scene.command(item, move())
    assert result["status"] == "accepted"
    assert scene.busy(item)
    assert await scene.command(item, move()) == result
    assert item.client.client.post.await_count == 1
    body = item.client.client.post.call_args.kwargs["json"]
    assert body["lock"] == "generated" and body["identity"] == "native"
    assert body["reference"] == "generated"
    assert body["phases"][0]["stages"] == 3
    with pytest.raises(ValueError, match="busy"):
        await scene.command(item, move("m2"))
    with pytest.raises(ValueError, match="different request"):
        await scene.command(item, move(target="elsewhere"))
    await scene.close(item)


@pytest.mark.asyncio
async def test_reanchor_requests_the_original_reference_target():
    item = live()
    await scene.command(item, {
        "type": "avatar_target",
        "command_id": "reanchor-target",
        "target_id": "dh_agent.reanchor_reference",
        "description": "The original front-facing reference composition.",
    })
    item.client.client.post.side_effect = lambda *a, **kw: response({
        "relocation_version": 1, "command_id": kw["json"]["command_id"]})
    await scene.command(item, move(target="dh_agent.reanchor_reference"))
    body = item.client.client.post.call_args.kwargs["json"]
    assert body["reference"] == "original"
    assert "complete currently visible environment" in body["after"]
    assert "Do not add, remove, replace, redesign or move" in body["after"]
    assert body["identity"] == "native"
    await scene.close(item)


@pytest.mark.asyncio
async def test_transient_move_holds_then_returns_and_locks_original_reference():
    item = live()
    await register(item)
    item.client.client.post.side_effect = lambda *a, **kw: response({
        "relocation_version": 1, "command_id": kw["json"]["command_id"]})
    packet = move()
    packet["_transient_original"] = True
    await scene.command(item, packet)
    body = item.client.client.post.call_args.kwargs["json"]
    assert body["reference"] == "original"
    assert [phase["stages"] for phase in body["phases"]] == [6, 6]
    assert "original relaxed pose" in body["phases"][0]["prompt"]
    assert "original relaxed pose" in body["phases"][1]["prompt"]
    assert "exact original front-facing reference" in body["phases"][1]["prompt"]
    assert "exact original front-facing reference" in body["after"]
    assert "original relaxed pose" in body["after"]
    current = scene.state(item)
    record = current.requests["m1"]
    current.task.cancel()
    await asyncio.gather(current.task, return_exceptions=True)
    item.client.client.get.return_value = response({
        "command_id": record["_worker_id"], "relocation_status": "anchored",
        "end_index": 800, "first_index": 784,
    })
    await scene.observe(item, current, record, "")
    assert current.current == ""
    assert scene.compose(item, "Speaking naturally.") == "Speaking naturally."


@pytest.mark.asyncio
async def test_old_worker_is_rejected_before_modifying_visual_state():
    item = live()
    item._pending_action = "keep this gesture"
    item.client.client.get.return_value = response({"plan_version": 1})
    await register(item)
    with pytest.raises(ValueError, match="does not support"):
        await scene.command(item, move())
    assert item._pending_action == "keep this gesture"
    item.client.client.post.assert_not_called()
    assert not scene.busy(item)


@pytest.mark.asyncio
async def test_unknown_dispatch_remains_idempotent_and_busy():
    item = live()
    await register(item)
    item.client.client.post.side_effect = TimeoutError()
    with pytest.raises(TimeoutError):
        await scene.command(item, move())
    result = await scene.command(item, move())
    assert result["status"] == "accepted"
    assert item.client.client.post.await_count == 1
    assert scene.busy(item)
    await scene.close(item)


@pytest.mark.asyncio
async def test_anchor_waits_for_terminal_generation_and_persists_target():
    item = live()
    current = scene.state(item)
    record = {"command_id": "m1", "target_id": "window", "status": "moving", "_worker_id": "1"}
    current.requests["m1"] = record
    item.client.client.get.return_value = response({"command_id": "1", "relocation_status": "anchored",
                                                   "end_index": 800, "first_index": 784})
    await scene.observe(item, current, record, "Seated by the window.")
    assert record["status"] == "anchored"
    assert current.current == "Seated by the window."
    assert not scene.busy(item)
    prompt = scene.compose(item, "Speaking naturally.")
    assert "window" in prompt and scene.compose(item, prompt) == prompt
    status = await scene.command(item, {"type": "avatar_relocation_status", "relocation_id": "m1"})
    assert "_worker_id" not in status and status["end_index"] == 800
    item.sid = "another-session"
    assert scene.compose(item, "idle") == "idle"
    assert scene.state(item).current == ""


@pytest.mark.asyncio
async def test_cue_waiting_on_visual_lock_does_not_overwrite_new_move():
    item = live()
    current = scene.state(item)
    item.client.set_prompt = AsyncMock()
    async with current.lock:
        task = asyncio.create_task(scene.finite_prompt(item, "blink", stages=1, after="rest"))
        await asyncio.sleep(0)
        current.requests["m1"] = {"status": "moving"}
    assert await task is False
    item.client.set_prompt.assert_not_called()
    await scene.close(item)


@pytest.mark.asyncio
async def test_finite_prompt_reports_acknowledged_prompt():
    item = live()
    item.client.set_prompt = AsyncMock()
    assert await scene.finite_prompt(item, "blink", stages=1, after="rest") is True
    item.client.set_prompt.assert_awaited_once_with(
        item.run_id, "blink", stages=1, after="rest"
    )


@pytest.mark.parametrize("duration", [True, 0, -1, 10001, 1.2, "4000"])
def test_bad_duration_rejected(duration):
    packet = move()
    packet["transition"]["duration_ms"] = duration
    with pytest.raises(ValueError):
        scene.validate(packet)


@pytest.mark.parametrize("description", ["", "\nmove", "x" * 1001, None])
def test_invalid_scene_text_rejected(description):
    with pytest.raises(ValueError):
        scene.validate({"type": "avatar_target", "target_id": "window", "description": description})


@pytest.mark.asyncio
async def test_definite_worker_rejection_is_failed_and_releases_busy_state():
    import httpx
    item = live()
    await register(item)
    request = httpx.Request("POST", "http://worker/prompt")
    error = httpx.HTTPStatusError("rejected", request=request, response=httpx.Response(409, request=request))
    item.client.client.post.side_effect = error
    with pytest.raises(httpx.HTTPStatusError):
        await scene.command(item, move())
    assert not scene.busy(item)
    result = await scene.command(item, move())
    assert result["status"] == "failed"
    assert item.client.client.post.await_count == 1
    await scene.close(item)


@pytest.mark.asyncio
async def test_simultaneous_duplicate_move_is_dispatched_once():
    item = live()
    await register(item)
    item.client.client.post.side_effect = lambda *a, **kw: response({
        "relocation_version": 1, "command_id": kw["json"]["command_id"]})
    results = await asyncio.gather(scene.command(item, move()), scene.command(item, move()))
    assert results[0] == results[1]
    assert item.client.client.post.await_count == 1
    await asyncio.wait_for(scene.close(item), 2)
    assert getattr(item, "_dh_scene", None) is None


@pytest.mark.asyncio
async def test_moving_guards_installed_gesture_pose_and_cue_paths():
    import engine.app  # install the same production wrappers
    from server.avatar.live import AvatarLive
    from engine import avatar_actions, motion
    item = live()
    item.client.set_prompt = AsyncMock()
    scene.state(item).requests["m1"] = {"status": "moving"}
    await AvatarLive.set_prompt(item, "old rest pose")
    await AvatarLive.apply_action(item, "wave")
    await AvatarLive.reset_listen_prompt(item, delay=0, force=True)
    await motion.set_pose(item, "speak")
    with pytest.raises(ValueError, match="busy"):
        await avatar_actions.perform(item, "wave")
    item.client.set_prompt.assert_not_called()
    await scene.close(item)


def test_standing_target_does_not_inherit_old_seated_rest_instruction():
    item = live()
    item.LISTEN_PROMPT = "The person sits very still."
    scene.state(item).current = "Standing beside the window."
    composed = scene.compose(item, item.LISTEN_PROMPT)
    assert "Standing beside the window" in composed
    assert "sits" not in composed
    assert "teeth not visible" in composed
    assert "mouth closed and motionless" in composed
    assert "breathing" not in composed.lower()


def test_reset_and_new_session_replace_closed_scene_owner():
    import engine.app
    from server.session import Session
    closed = SimpleNamespace(_closed=True)
    client = SimpleNamespace(chunk_schedule='1,2,4')
    base = SimpleNamespace(avatar_live=closed)
    bundle = SimpleNamespace(avatar=client, avatar_live=closed, base=base,
                             tts=SimpleNamespace(sample_rate=24000), liveact_lease=None)
    session = SimpleNamespace(_avatar_live=closed, comps=bundle,
        cfg=SimpleNamespace(models=SimpleNamespace(liveact_transport='push', liveact_persistent=True,
                                                   tts_sample_rate=24000)),
        send_json=AsyncMock(), send_bytes=AsyncMock(), _on_live_playback_start=AsyncMock(),
        _on_live_timing=AsyncMock())
    fresh = Session._live_avatar(session)
    assert fresh is not closed and not fresh._closed
    assert session._avatar_live is bundle.avatar_live is base.avatar_live is fresh

@pytest.mark.asyncio
async def test_close_during_capability_check_never_dispatches():
    item = live()
    await register(item)
    entered, release = asyncio.Event(), asyncio.Event()
    async def check(*args, **kwargs):
        entered.set()
        await release.wait()
        return response({"relocation_version": 1})
    item.client.client.get.side_effect = check
    task = asyncio.create_task(scene.command(item, move()))
    await entered.wait()
    await scene.close(item)
    release.set()
    with pytest.raises(ValueError, match="ended"):
        await task
    item.client.client.post.assert_not_called()
    assert item._dh_scene is None


@pytest.mark.asyncio
async def test_close_during_dispatch_does_not_resurrect_observer():
    item = live()
    await register(item)
    previous = item._dh_scene
    entered, release = asyncio.Event(), asyncio.Event()
    async def dispatch(*args, **kwargs):
        entered.set()
        await release.wait()
        raise TimeoutError()
    item.client.client.post.side_effect = dispatch
    task = asyncio.create_task(scene.command(item, move()))
    await entered.wait()
    await scene.close(item)
    release.set()
    with pytest.raises(TimeoutError):
        await task
    assert previous.task is None
    assert previous.requests['m1']['status'] == 'cancelled'
    assert item._dh_scene is None


@pytest.mark.asyncio
async def test_observer_discards_late_anchor_after_close():
    item = live()
    current = scene.state(item)
    record = {'status': 'moving', '_worker_id': '1'}
    current.requests['m1'] = record
    entered, release = asyncio.Event(), asyncio.Event()
    async def check(*args, **kwargs):
        entered.set()
        await release.wait()
        return response({'command_id': '1', 'relocation_status': 'anchored', 'end_index': 5})
    item.client.client.get.side_effect = check
    task = asyncio.create_task(scene.observe(item, current, record, 'stale destination'))
    await entered.wait()
    await scene.close(item)
    release.set()
    await task
    assert record['status'] == 'cancelled'
    assert current.current == ''


@pytest.mark.asyncio
async def test_target_normalization_preserves_opaque_command_id():
    item = live()
    await register(item)
    item.client.client.post.side_effect = lambda *a, **kw: response({
        'relocation_version': 1, 'command_id': kw['json']['command_id']})
    await scene.command(item, move(key=' m1 ', target=' window '))
    result = await scene.command(item, {'type': 'avatar_relocation_status', 'relocation_id': ' m1 '})
    assert result['command_id'] == ' m1 '
    await scene.close(item)


@pytest.mark.asyncio
@pytest.mark.parametrize('body,expected', [
    ({'command_id': '1', 'relocation_status': 'failed', 'message': 'capture failed'}, 'failed'),
    ({'command_id': '2'}, 'failed'),
    ({'command_id': '0'}, 'unknown'),
])
async def test_observation_failure_supersession_and_timeout(monkeypatch, body, expected):
    item = live()
    current = scene.state(item)
    record = {'status': 'accepted', '_worker_id': '1'}
    current.requests['m1'] = record
    item.client.client.get.return_value = response(body)
    clock = iter([0., 91.])
    monkeypatch.setattr(scene, 'time', SimpleNamespace(monotonic=lambda: next(clock, 91.)))
    # Do not patch the process-wide asyncio clock used by wait_for.
    await scene.observe(item, current, record, 'destination')
    assert record['status'] == expected
    assert scene.busy(item) is (expected == 'unknown')
    assert current.current == ''
    await scene.close(item)


@pytest.mark.asyncio
async def test_dead_run_cancels_observation_without_polling():
    item = live()
    current = scene.state(item)
    record = {'status': 'accepted', '_worker_id': '1'}
    current.requests['m1'] = record
    item.alive = False
    await scene.observe(item, current, record, 'destination')
    assert record['status'] == 'cancelled'
    item.client.client.get.assert_not_called()


@pytest.mark.asyncio
async def test_pose_waiting_on_lock_cannot_overwrite_move():
    import engine.app
    from server.avatar.live import AvatarLive
    item = live()
    item.client.set_prompt = AsyncMock()
    current = scene.state(item)
    async with current.lock:
        task = asyncio.create_task(AvatarLive.set_prompt(item, 'old listening pose'))
        await asyncio.sleep(0)
        current.requests['m1'] = {'status': 'moving'}
    await task
    item.client.set_prompt.assert_not_called()
    await scene.close(item)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_fails", [False, True, "cancelled"])
async def test_scene_close_requests_native_cancel_before_legacy_finish(cancel_fails):
    import engine.app
    from server.avatar.live import AvatarLive
    item = live()
    item.lease = None
    calls = []
    async def cancel(*args, **kwargs):
        calls.append('cancel')
        assert args[0].endswith('/api/runs/r/cancel')
        if cancel_fails == 'cancelled':
            raise asyncio.CancelledError()
        if cancel_fails:
            raise TimeoutError('cancel unavailable')
        return response({})
    async def finish(**kwargs):
        calls.append('finish')
        assert kwargs['force_cancel'] is True
    item.client.client.post.side_effect = cancel
    item.finish = finish
    scene.state(item).requests['m1'] = {'status': 'moving'}
    if cancel_fails == 'cancelled':
        with pytest.raises(asyncio.CancelledError):
            await AvatarLive.close(item)
    else:
        await AvatarLive.close(item)
    assert calls == ['cancel', 'finish']
    assert item._dh_scene is None and item._closed
