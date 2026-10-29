import asyncio
from types import SimpleNamespace

import pytest

from engine import agent_shot, avatar_scene


def live_stub():
    return SimpleNamespace(
        sid="session", run_id="run-1", alive=True, _closed=False,
        _lock=asyncio.Lock(), client=SimpleNamespace(),
        STEADY_CHUNK_SEC=0.8, fps=20, video_frames=0,
    )


def test_shot_validation_and_transition_graph():
    assert agent_shot.validate({
        "preset": "pan_left", "reason": "topic_change",
    }) == ("pan_left", "topic_change")
    with pytest.raises(ValueError, match="unknown shot preset"):
        agent_shot.validate({"preset": "crane", "reason": "variety"})
    assert agent_shot._transition_allowed("front", "push_in")
    assert agent_shot._transition_allowed("front", "phone_left")
    assert agent_shot._transition_allowed("front", "phone_right")
    assert agent_shot._transition_allowed("front", "lean_back")
    assert agent_shot._transition_allowed("pan_left", "front")
    assert not agent_shot._transition_allowed("pan_left", "pan_right")
    assert not agent_shot._transition_allowed("external", "pan_left")
    assert not agent_shot._transition_allowed("front", "front")
    assert agent_shot.DURATION_MS == 3200
    assert "two percent" in agent_shot.PRESETS["push_in"]["motion"]
    assert "approximately two percent" in agent_shot.PRESETS["pull_back"]["motion"]
    assert "one and a half degrees" in agent_shot.PRESETS["pan_left"]["motion"]
    assert "one and a half degrees" in agent_shot.PRESETS["pan_right"]["motion"]
    assert "two percent to the left" in agent_shot.PRESETS["phone_left"]["motion"]
    assert "two percent to the right" in agent_shot.PRESETS["phone_right"]["motion"]
    assert all("phone" not in profile["motion"].lower()
               and "selfie" not in profile["motion"].lower()
               for profile in agent_shot.PRESETS.values())
    assert "phone" not in agent_shot.PRESETS["push_in"]["target"].lower()
    assert "phone" not in agent_shot.PRESETS["pull_back"]["target"].lower()
    assert "against the chair" in agent_shot.PRESETS["lean_back"]["motion"]


def test_micro_shot_maps_preset_to_relocation_and_anchors_state(monkeypatch):
    packets = []

    async def command(live, packet):
        packets.append(packet)
        scene = avatar_scene.state(live)
        if packet["type"] == "avatar_target":
            scene.targets[packet["target_id"]] = packet["description"]
            return {"type": "avatar.target", "target_id": packet["target_id"]}
        record = {
            "command_id": packet["command_id"],
            "target_id": packet["target_id"],
            "status": "accepted",
        }
        scene.requests[packet["command_id"]] = record

        async def observe():
            record["status"] = "anchored"
            record["end_index"] = 40

        scene.task = asyncio.create_task(observe())
        return {"type": "avatar.relocation", **record}

    monkeypatch.setattr(avatar_scene, "command", command)
    monkeypatch.setenv("DH_AGENT_SHOT_MIN_INTERVAL_SECONDS", "0")

    async def run():
        live = live_stub()
        statuses = []

        async def status(payload):
            statuses.append(payload)

        result = await agent_shot.command(live, {
            "type": "agent.shot_intent",
            "command_id": "shot-1",
            "preset": "pan_left",
            "reason": "topic_change",
        }, status)
        assert result["status"] == "accepted"
        assert packets[0]["type"] == "avatar_target"
        assert packets[1]["type"] == "avatar_relocate"
        assert packets[1]["_transient_original"] is True
        assert packets[1]["transition"]["duration_ms"] == agent_shot.DURATION_MS
        await asyncio.wait_for(live._dh_agent_shot.monitor_task, 1)
        assert live._dh_agent_shot.current == "front"
        assert live._dh_agent_shot.pending_id is None
        assert statuses == [{
            "type": "avatar.shot_status",
            "command_id": "shot-1",
            "preset": "front",
            "status": "anchored",
            "reason": "topic_change",
        }]

    asyncio.run(run())


def test_visual_state_reports_external_scene_as_busy(monkeypatch):
    live = live_stub()
    monkeypatch.setattr(avatar_scene, "busy", lambda item: True)
    assert agent_shot.visual_state(live) == {
        "preset": "front",
        "busy": True,
        "relocation_id": None,
    }


def test_visual_state_tracks_platform_scene_changes():
    live = live_stub()
    scene = avatar_scene.state(live)
    state = agent_shot._state(live)
    state.current = "pan_left"
    state.destination = "agent destination"
    scene.current = "platform destination"
    assert agent_shot.visual_state(live)["preset"] == "external"
    scene.current = ""
    assert agent_shot.visual_state(live)["preset"] == "front"


def test_unknown_dispatch_keeps_observer_and_reports_terminal_status(monkeypatch):
    async def command(live, packet):
        scene = avatar_scene.state(live)
        if packet["type"] == "avatar_target":
            scene.targets[packet["target_id"]] = packet["description"]
            return {"type": "avatar.target", "target_id": packet["target_id"]}
        record = {
            "command_id": packet["command_id"],
            "target_id": packet["target_id"],
            "status": "accepted",
        }
        scene.requests[packet["command_id"]] = record

        async def observe():
            await asyncio.sleep(0)
            record["status"] = "anchored"
            scene.current = packet["transition"]["description"]

        scene.task = asyncio.create_task(observe())
        raise TimeoutError("dispatch outcome unknown")

    monkeypatch.setattr(avatar_scene, "command", command)
    monkeypatch.setenv("DH_AGENT_SHOT_MIN_INTERVAL_SECONDS", "0")

    async def run():
        live = live_stub()
        statuses = []

        async def status(payload):
            statuses.append(payload)

        result = await agent_shot.command(live, {
            "type": "agent.shot_intent",
            "command_id": "shot-unknown",
            "preset": "pan_left",
            "reason": "topic_change",
        }, status)
        assert result["status"] == "accepted_unknown"
        await asyncio.wait_for(live._dh_agent_shot.monitor_task, 1)
        assert live._dh_agent_shot.current == "front"
        assert statuses[-1]["status"] == "anchored"
        assert statuses[-1]["preset"] == "front"
        assert statuses[-1]["dispatch"] == "unknown"

    asyncio.run(run())
