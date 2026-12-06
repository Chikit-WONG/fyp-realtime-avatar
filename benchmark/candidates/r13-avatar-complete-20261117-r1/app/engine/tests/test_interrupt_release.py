"""Interruption replaces only the remaining main action, preserving its descent."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from engine import avatar_actions as actions
from engine.action_plan import StreamPromptHold


def live():
    return SimpleNamespace(sid="s", run_id="r", LISTEN_PROMPT="listen",
                           client=object(), _dh_action_release_requested=("s", "r"))


def test_audio_interrupt_keeps_release_request_for_a_finite_listening_plan(monkeypatch):
    from engine import avatar_scene
    item = live()
    monkeypatch.setattr(avatar_scene, "cue_busy", lambda target: target is item)
    assert actions.prepare_interrupt(item)
    assert item._dh_action_release_requested == ("s", "r")


@pytest.mark.asyncio
async def test_main_action_interrupt_submits_only_release_then_listening(monkeypatch):
    item = live()
    phases = [{"prompt": "raise the left hand", "stages": 4},
              {"prompt": "lower the left hand from its current position", "stages": 2}]
    worker = StreamPromptHold()
    worker.set_spec("", phases=phases, after="speak", command_id="100")
    worker.advance()
    submit = AsyncMock()

    async def accept(client, run_id, selected, after, skip, command_id):
        worker.set_spec("", phases=selected, after=after, command_id=command_id)
        await submit(selected, after, skip)

    monkeypatch.setattr(actions, "submit_plan", accept)
    replacement = await actions.interrupt_release(item,
        {"command_id": "100", "phase": 0, "terminal": False}, "100", phases)
    assert replacement and replacement != "100"
    selected, after, skip = submit.await_args.args
    assert len(selected) == 1 and selected[0]["stages"] == 2
    assert "lower the left hand" in selected[0]["prompt"]
    assert "raise the left hand" not in selected[0]["prompt"]
    assert "Lips stay closed" in selected[0]["prompt"]
    assert skip == 0 and after == actions.resting_pose(item)
    worker.advance()
    assert not worker.terminal
    worker.advance()
    worker.advance()
    assert worker.terminal and worker.current == after
    # A repeated interruption must not restart the new release-only plan.
    actions.request_release(item)
    assert await actions.interrupt_release(item,
        {"command_id": replacement, "phase": 0}, replacement, selected) is None
    assert submit.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("status,owner", [
    ({"command_id": "100", "phase": 1, "terminal": False}, ("s", "r")),
    ({"command_id": "100", "phase": 2, "terminal": True}, ("s", "r")),
    ({"command_id": "101", "phase": 0, "terminal": False}, ("s", "r")),
    ({"command_id": "100", "phase": 0, "terminal": False}, ("old", "r")),
    ({"command_id": "100", "terminal": False}, ("s", "r")),
])
async def test_release_terminal_newer_owner_or_unknown_phase_is_left_intact(monkeypatch, status, owner):
    item = live()
    item._dh_action_release_requested = owner
    submit = AsyncMock()
    monkeypatch.setattr(actions, "submit_plan", submit)
    assert await actions.interrupt_release(item, status, "100", [
        {"prompt": "up", "stages": 2}, {"prompt": "down", "stages": 1}]) is None
    submit.assert_not_awaited()


@pytest.mark.asyncio
async def test_listening_plan_observer_follows_replacement_until_terminal():
    from engine import avatar_scene

    item = live()
    item.alive, item._closed, item.video_frames = True, False, 1000
    commands = []
    original_reads = 0

    def response(body):
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: body)

    async def post(url, json):
        commands.append(json)
        return response({"plan_version": 1, "command_id": json["command_id"]})

    async def get(url):
        nonlocal original_reads
        if len(commands) == 1:
            original_reads += 1
            actions.request_release(item)
            return response({"command_id": commands[0]["command_id"],
                             "phase": 0, "terminal": False})
        assert avatar_scene.cue_busy(item)
        return response({"command_id": commands[-1]["command_id"],
                         "phase": 1, "terminal": True, "end_index": 100})

    item.client = SimpleNamespace(base_url="http://worker",
                                  client=SimpleNamespace(post=post, get=get))
    assert await avatar_scene.finite_prompt(item, "hand at cheek", stages=3,
        after="listen", phases=[("hand at cheek", 3), ("lower hand", 2)])
    assert original_reads == 1 and len(commands) == 2
    assert len(commands[-1]["phases"]) == 1
    assert "lower hand" in commands[-1]["phases"][0]["prompt"]
    assert not avatar_scene.cue_busy(item)
