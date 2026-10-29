"""The exact pure-Python state machine mounted into the worker."""
import pytest
from engine.action_plan import StreamPromptHold, validate_phases


def trace(hold, count):
    result = []
    for _ in range(count):
        hold.advance()
        result.append(hold.current)
    return result


@pytest.mark.parametrize("skip", [0, 1, 2])
@pytest.mark.parametrize("release", [0, 1, 2])
def test_each_finite_phase_runs_exactly_its_admitted_stages(skip, release):
    hold = StreamPromptHold()
    hold.current = "idle"
    phases = [{"prompt": "act", "stages": 2}]
    if release:
        phases.append({"prompt": "down", "stages": release})
    hold.set_spec("act", after="rest", skip=skip, phases=phases, command_id="1")
    assert trace(hold, skip + 2 + release + 8) == ["idle"] * skip + ["act"] * 2 + ["down"] * release + ["rest"] * 8
    assert hold.terminal
    assert hold.stages_left is None


def test_new_plan_during_release_skips_on_terminal_pose_not_old_motion():
    hold = StreamPromptHold()
    hold.set_spec("act", after="rest", phases=[{"prompt": "act", "stages": 1}, {"prompt": "down", "stages": 2}])
    assert trace(hold, 2) == ["act", "down"]
    hold.set_spec("new", after="rest", skip=1, phases=[{"prompt": "new", "stages": 1}])
    assert trace(hold, 5) == ["rest", "new", "rest", "rest", "rest"]


def test_audio_interrupt_does_not_remove_the_worker_owned_hand_release():
    """Gateway barge-in changes PCM, not this already-acknowledged plan."""
    hold = StreamPromptHold()
    hold.current = "listen"
    hold.set_spec(
        "cheek", after="listen", skip=1,
        phases=[
            {"prompt": "cheek", "stages": 2},
            {"prompt": "away-then-down", "stages": 2},
        ],
        command_id="7",
    )
    assert trace(hold, 2) == ["listen", "cheek"]
    # Simulate a real audio interruption: no prompt command is sent, so the
    # worker continues the atomic plan from the KV pose it has already made.
    assert trace(hold, 6) == [
        "cheek", "away-then-down", "away-then-down", "listen", "listen", "listen",
    ]
    assert hold.terminal


def test_stop_clears_all_old_phases_including_delayed_action():
    hold = StreamPromptHold()
    hold.set_spec("act", after="rest", skip=1, phases=[{"prompt": "act", "stages": 2}, {"prompt": "down", "stages": 1}])
    hold.set_spec("stopped", command_id="2")
    assert trace(hold, 20) == ["stopped"] * 20
    assert not hold.phases and hold.pending is None


@pytest.mark.parametrize("invalid", [[], {}, [None], [{"prompt": "", "stages": 1}], [{"prompt": "x", "stages": 0}], [{"prompt": "x", "stages": True}], [{"prompt": "x", "stages": 1.5}], [{"prompt": "x", "stages": 17}]])
def test_invalid_plan_does_not_replace_current_action(invalid):
    hold = StreamPromptHold()
    hold.set_spec("old", 2, "rest")
    with pytest.raises(ValueError):
        hold.set_spec("new", after="rest", phases=invalid)
    assert trace(hold, 3) == ["old", "old", "rest"]


def test_legacy_one_transition_is_unchanged():
    hold = StreamPromptHold()
    hold.set_spec("act", 2, "idle", skip=1)
    hold.advance()
    assert trace(hold, 4) == ["act", "act", "idle", "idle"]


def test_stop_fences_late_older_request_and_survives_api_restart(tmp_path):
    import json
    import threading
    from engine.action_plan import write_prompt_command
    plan = {"prompt": "act", "phases": [{"prompt": "act", "stages": 2}], "after": "rest", "command_id": "1"}
    write_prompt_command(tmp_path, plan, threading.Lock())
    stopped = write_prompt_command(tmp_path, {"prompt": "stopped"}, threading.Lock())
    assert int(stopped["command_id"]) > 1
    with pytest.raises(ValueError, match="stale"):
        write_prompt_command(tmp_path, {**plan, "command_id": "2"}, threading.Lock())
    assert json.loads((tmp_path / "stream_prompt.txt").read_text())["prompt"] == "stopped"


def test_duplicate_plan_cannot_restart_action(tmp_path):
    import threading
    from engine.action_plan import write_prompt_command
    plan = {"prompt": "act", "phases": [{"prompt": "act", "stages": 1}], "after": "rest", "command_id": "12"}
    write_prompt_command(tmp_path, plan, threading.Lock())
    previous = (tmp_path / "stream_prompt.txt").read_bytes()
    with pytest.raises(ValueError, match="stale"):
        write_prompt_command(tmp_path, plan, threading.Lock())
    assert (tmp_path / "stream_prompt.txt").read_bytes() == previous


@pytest.mark.parametrize("bad", [[], None, {"prompt": "x", "phases": []}, {"prompt": "x", "phases": [{"prompt": "x", "stages": 2}], "after": "rest", "command_id": "bad"}])
def test_malformed_request_leaves_previous_plan_intact(tmp_path, bad):
    import threading
    from engine.action_plan import write_prompt_command
    write_prompt_command(tmp_path, {"prompt": "old"}, threading.Lock())
    previous = (tmp_path / "stream_prompt.txt").read_bytes()
    with pytest.raises(ValueError):
        write_prompt_command(tmp_path, bad, threading.Lock())
    assert (tmp_path / "stream_prompt.txt").read_bytes() == previous


def test_step0_prefetch_stops_exactly_before_each_transition():
    hold = StreamPromptHold()
    hold.current = "idle"
    hold.set_spec("act", after="rest", skip=1, phases=[{"prompt": "act", "stages": 2}, {"prompt": "down", "stages": 1}])
    guards = []
    for _ in range(6):
        hold.advance()
        guards.append(hold.changes_next_stage())
    assert guards == [True, False, True, True, False, False]


def test_preview_never_consumes_a_phase_or_changes_its_queue():
    hold = StreamPromptHold()
    hold.set_spec("act", after="rest", phases=[{"prompt": "act", "stages": 1},
                                               {"prompt": "down", "stages": 1}])
    hold.advance()
    first, _ = hold.preview()
    second, _ = hold.preview()
    assert first.current == second.current == "down"
    assert hold.current == "act" and len(hold.phases) == 1
    assert first.phases is not hold.phases
    terminal, _ = first.preview()
    assert terminal.current == "rest" and terminal.terminal
    assert first.current == "down" and not first.terminal


@pytest.mark.parametrize("skip", [0, 1, 2])
@pytest.mark.parametrize("release", [0, 1, 2])
def test_reserved_admissions_equal_serial_execution_without_double_advance(skip, release):
    direct, prefetched = StreamPromptHold(), StreamPromptHold()
    phases = [{"prompt": "act", "stages": 2}]
    if release:
        phases.append({"prompt": "down", "stages": release})
    for hold in (direct, prefetched):
        hold.current = "idle"
        hold.set_spec("act", after="rest", skip=skip, phases=phases)
    for _ in range(15):
        direct.advance()
        reserved, _ = prefetched.preview()
        prefetched = reserved
        assert (prefetched.current, prefetched.stages_left, prefetched.skip_left,
                prefetched.phase_index, prefetched.terminal) == (
                    direct.current, direct.stages_left, direct.skip_left,
                    direct.phase_index, direct.terminal)


def test_late_stop_cannot_change_the_reserved_stage_context():
    current = StreamPromptHold()
    current.set_spec("act", 2, "rest", command_id="1")
    current.advance()
    reserved, _ = current.preview()
    stopped, _ = reserved.preview({"prompt": "stopped", "command_id": "2"})
    assert reserved.current == "act" and reserved.command_id == "1"
    assert stopped.current == "stopped" and stopped.command_id == "2"
    assert not stopped.phases and stopped.stages_left is None


@pytest.mark.asyncio
async def test_gateway_requires_ack_and_legacy_fallback_is_still_finite():
    import json
    import httpx
    from types import SimpleNamespace
    from engine.avatar_actions import submit_plan
    captured = []
    def handle(request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        client = SimpleNamespace(client=http, base_url="http://worker")
        with pytest.raises(RuntimeError, match="does not support"):
            await submit_plan(client, "r", [{"prompt": "act", "stages": 2}], "rest", 1, "3")
    assert captured[0]["stages"] == 2 and captured[0]["after"] == "rest"
