"""CPU-only stage ordering and cache-fence protocol checks."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import threading
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

plan = load("shot_plan", "liveact_experiments/stream_prompt_hold.py")
runtime = load("shot_runtime_test", "shot_runtime.py")


def test_lookahead_never_consumes_lock_on_live_state():
    hold = plan.StreamPromptHold()
    hold.set_spec("move", phases=[{"prompt": "move", "stages": 1}], after="stay",
                  lock="generated", command_id="123")
    hold.advance()
    for _ in range(3):
        preview, event = hold.preview()
        assert event == "settle" and not preview.terminal and preview.identity == "native"
        assert "move" in preview.current and "Do not return" in preview.current
        assert hold.current == "move" and hold.lock == "generated"
    assert hold.advance() == (hold.settle_prompt, "settle")
    hold.anchor_ready = True
    hold.advance()
    hold.advance()
    assert hold.preview()[1] == "lock"
    assert hold.advance() == ("stay", "lock")
    assert hold.advance() == (None, "")


def test_multi_phase_skip_and_subsequent_move_do_not_reuse_anchor_status():
    hold = plan.StreamPromptHold()
    hold.current = "idle"
    hold.set_spec("move", after="stay", skip=1,
                  phases=[{"prompt": "move", "stages": 1}, {"prompt": "settle", "stages": 1}],
                  lock="generated")
    hold.anchor_ready = True
    assert [hold.advance()[1] for _ in range(7)] == ["skip", "apply", "phase", "settle", "hold", "hold", "lock"]
    hold.relocation_status = "anchored"
    hold.set_spec("move again", stages=1, after="stay again", lock="generated")
    assert hold.relocation_status == "moving"


def test_invalid_identity_cannot_replace_command_file(tmp_path):
    body = {"prompt": "move", "after": "stay", "command_id": "123", "lock": "generated",
            "phases": [{"prompt": "move", "stages": 2}], "identity": "native"}
    assert plan.write_prompt_command(tmp_path, body, threading.Lock())["relocation_version"] == 1
    saved = (tmp_path / "stream_prompt.txt").read_bytes()
    body.update(command_id="124", identity="generated")
    with pytest.raises(ValueError):
        plan.write_prompt_command(tmp_path, body, threading.Lock())
    assert (tmp_path / "stream_prompt.txt").read_bytes() == saved


def test_original_reference_requires_a_generated_native_lock(tmp_path):
    body = {"prompt": "front", "after": "hold", "command_id": "123", "lock": "generated",
            "phases": [{"prompt": "front", "stages": 2}], "identity": "native",
            "reference": "original"}
    assert plan.write_prompt_command(tmp_path, body, threading.Lock())["relocation_version"] == 1
    saved = (tmp_path / "stream_prompt.txt").read_bytes()
    body.update(command_id="124", lock="")
    with pytest.raises(ValueError, match="requires a generated lock"):
        plan.write_prompt_command(tmp_path, body, threading.Lock())
    assert (tmp_path / "stream_prompt.txt").read_bytes() == saved


def test_prepares_only_completed_stable_keyframe_without_mutating_live_state(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(
        prepare_native_shot_steps=lambda *args: calls.append(args[-1]) or iter([{"static": {}, "banks": {}, "identity_banks": {}, "ready": True}]),
        advance_native_shot=lambda engine, iterator: next(iterator)))
    engine = SimpleNamespace(stream_step0=None)
    static = {"y": "live"}
    hold = SimpleNamespace(settling=True, settle_start_stage=5, command_id="123")
    for snapshot in ({}, {"stage_index": 2, "rgb": "old"}, {"stage_index": 5, "rgb": "already holding"}):
        runtime.prepare_ahead(engine, static, None, {"run_id": "r"}, hold, 6, snapshot)
    assert not calls and "_shot_prepared" not in static
    runtime.prepare_ahead(engine, static, None, {"run_id": "r"}, hold, 6,
                          {"stage_index": 4, "rgb": "stable"})
    assert calls == ["stable"] and static["y"] == "live"
    runtime.prepare_ahead(engine, static, None, {"run_id": "r"}, hold, 7,
                          {"stage_index": 6, "rgb": "later stable"})
    assert calls == ["stable"]
    assert static["_shot_prepared"]["source_stage"] == 4
    hold.settling = False
    runtime.prepare_ahead(engine, static, None, {}, hold, 7, {})
    assert "_shot_prepared" not in static


def test_original_reference_prepares_the_reference_image_not_a_generated_frame(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(
        cond_image_to_rgb_u8=lambda tensor: f"rgb:{tensor}",
        prepare_native_shot_steps=lambda *args: calls.append(args[-1]) or iter([
            {"static": {}, "banks": {}, "identity_banks": {}, "ready": True},
        ]),
        advance_native_shot=lambda engine, iterator: next(iterator),
    ))
    engine = SimpleNamespace(stream_step0=None)
    static = {"y": "live", "cond_image": "original-reference"}
    hold = SimpleNamespace(
        settling=True, settle_start_stage=5, command_id="123",
        reference="original",
    )
    runtime.prepare_ahead(
        engine, static, None, {"run_id": "r"}, hold, 6,
        {"stage_index": 4, "rgb": "generated-frame"},
    )
    assert calls == ["rgb:original-reference"]
    assert static["_shot_prepared"]["source_stage"] == -1


def test_boundary_commits_earlier_keyframe_without_waiting_for_latest_decoder(tmp_path, monkeypatch):
    calls = []
    class Future:
        def result(self):
            raise AssertionError("must not wait for the final frame")
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(
        commit_native_shot=lambda *args: calls.append("commit") or {"lock": "generated"}))
    engine = SimpleNamespace(_stream_prefetch_index=None, stream_step0=None,
                             _publish=lambda *a, **kw: calls.append("published"))
    hold = SimpleNamespace(command_id="123", settling=True, settle_start_stage=5)
    stage = SimpleNamespace(output_frames=SimpleNamespace(start=80, end=96))
    static = {"_shot_prepared": {"command_id": "123", "source_stage": 4,
                                "prepare_ms": 800, "prepared": {"ready": True}}}
    runtime.boundary(engine, static, None, {"run_id": "r"}, hold, "lock", stage, 8,
                     str(tmp_path / "stream_prompt.txt"), {}, [Future()])
    assert calls == ["commit", "published"]
    state = json.loads((tmp_path / "stream_prompt_state.json").read_text())
    assert state["relocation_status"] == "anchored" and state["keyframe_stage"] == 4
    assert "_shot_prepared" not in static and not hold.settling


def test_preparation_failure_is_reported_before_terminal_fence(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("reference preparation failed")
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(prepare_native_shot_steps=fail, advance_native_shot=lambda *a: None))
    hold = SimpleNamespace(command_id="123", settling=True, settle_start_stage=5)
    with pytest.raises(RuntimeError, match="reference preparation"):
        runtime.prepare_ahead(SimpleNamespace(stream_step0=None), {}, None,
            {"run_id": "r", "stream_prompt_path": str(tmp_path / "stream_prompt.txt")},
            hold, 6, {"stage_index": 4, "rgb": "stable"})
    assert hold.relocation_status == "failed"
    status = json.loads((tmp_path / "stream_prompt_state.json").read_text())
    assert status["command_id"] == "123" and status["relocation_status"] == "failed"


@pytest.mark.parametrize("pending", [None, {"command_id": "old", "source_stage": 4, "prepared": {"ready": True}},
                                     {"command_id": "123", "source_stage": 2, "prepared": {"ready": True}}])
def test_missing_superseded_or_unstable_keyframe_is_rejected(tmp_path, pending, monkeypatch):
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(prepare_native_shot_steps=lambda *a: iter(()), advance_native_shot=lambda *a: None))
    engine = SimpleNamespace(_stream_prefetch_index=None, stream_step0=None)
    hold = SimpleNamespace(command_id="123", settling=True, settle_start_stage=5)
    stage = SimpleNamespace(output_frames=SimpleNamespace(start=80, end=96))
    static = {} if pending is None else {"_shot_prepared": pending}
    with pytest.raises(RuntimeError, match="keyframe"):
        runtime.boundary(engine, static, None, {}, hold, "lock", stage, 8,
                         str(tmp_path / "stream_prompt.txt"), {}, [])
    assert json.loads((tmp_path / "stream_prompt_state.json").read_text())["relocation_status"] == "failed"


@pytest.mark.parametrize("dist,roi,graph,supported", [(False,"full",False,1), (False,"full",True,0),
                                                      (True,"full",False,0), (False,"kv",False,0)])
def test_capabilities_require_supported_execution(tmp_path, monkeypatch, dist, roi, graph, supported):
    monkeypatch.setattr(runtime, "detector_ready", lambda: True)
    runtime.write_capabilities(tmp_path, SimpleNamespace(use_dist=dist, stream_step0=SimpleNamespace(graph=graph)), roi, roi)
    assert runtime.capabilities(tmp_path) == supported


def test_new_run_drops_generated_shot_but_preserves_existing_reference_mode():
    attention = SimpleNamespace(_speed_anchor_enabled=True, _speed_ref_k="k", _speed_ref_v="v")
    engine = SimpleNamespace(wan_i2v_model=SimpleNamespace(blocks=[SimpleNamespace(self_attn=attention)]),
                             _speed_anchor=SimpleNamespace(), _shot_reference_banks="banks")
    runtime.clear_run_anchor(engine)
    assert attention._speed_anchor_enabled and hasattr(engine, "_speed_anchor")
    engine._speed_anchor.shot_generated = True
    runtime.clear_run_anchor(engine)
    assert not attention._speed_anchor_enabled
    assert not hasattr(engine, "_speed_anchor") and not hasattr(engine, "_shot_reference_banks")
    assert not hasattr(attention, "_speed_ref_k")


def test_native_face_reference_requires_a_detector(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, 'detector_ready', lambda: False)
    runtime.write_capabilities(tmp_path, SimpleNamespace(use_dist=False, stream_step0=None), 'full', 'full')
    assert runtime.capabilities(tmp_path) == 0


def test_stable_video_continues_until_preparation_is_ready():
    hold = plan.StreamPromptHold()
    hold.set_spec("move", stages=1, after="stay", lock="generated", command_id="123")
    hold.advance()
    assert hold.advance() == (hold.settle_prompt, "settle")
    hold.advance()
    hold.advance()
    for _ in range(4):
        assert hold.advance() == (None, "settle_wait")
        assert hold.current == hold.settle_prompt and not hold.terminal
    preview, event = hold.preview(anchor_ready=True)
    assert event == "lock" and preview.terminal and not hold.terminal
    newer, event = hold.preview({"prompt": "other", "stages": 1, "after": "other stay",
        "lock": "generated", "command_id": "124"}, anchor_ready=False)
    assert newer.command_id == "124" and not newer.terminal and event == "hold"


def test_preparation_is_sliced_and_cancel_closes_the_generator(monkeypatch):
    calls = []
    def slices(*args):
        try:
            for ready in (False, True):
                calls.append(ready)
                yield {"ready": ready}
        finally:
            calls.append("closed")
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(
        prepare_native_shot_steps=slices, advance_native_shot=lambda engine, iterator: next(iterator)))
    engine = SimpleNamespace(stream_step0=None)
    hold = SimpleNamespace(command_id="123", settling=True, settle_start_stage=5)
    static = {}
    runtime.prepare_ahead(engine, static, None, {"run_id": "r"}, hold, 6,
                          {"stage_index": 4, "rgb": "keyframe"})
    assert calls == [False] and not runtime.is_prepared(static, "123")
    runtime.prepare_ahead(engine, static, None, {"run_id": "r"}, hold, 6, {})
    assert calls == [False]
    runtime.prepare_ahead(engine, static, None, {"run_id": "r"}, hold, 7, {})
    assert calls == [False, True] and runtime.is_prepared(static, "123")
    assert not runtime.is_prepared(static, "124")
    runtime.discard_preparation(static)
    assert calls[-1] == "closed" and not static


def test_versioned_prefetch_does_not_commit_main_conditions(tmp_path, monkeypatch):
    from concurrent.futures import Future
    applied = []
    done = Future(); done.set_result(None)
    producer = SimpleNamespace(graph=False, rebase_shot_async=lambda tensors, version: (
        applied.append((tensors, version)) or done))
    engine = SimpleNamespace(stream_step0=producer, _stream_prefetch_index=8,
        _publish=lambda *a, **kw: None)
    hold = SimpleNamespace(command_id="123", settling=True, settle_start_stage=5)
    prepared = {"ready": True, "static": {"y": "new"}, "producer": "host tensors"}
    static = {"y": "old", "_shot_prepared": {"command_id": "123", "source_stage": 4,
              "prepare_ms": 500, "prepared": prepared}}
    upcoming = runtime.prefetch_version(engine, static, hold, 8)
    assert static["y"] == "old" and upcoming["y"] == "new" and upcoming["_shot_version"] == "123"
    assert applied == [("host tensors", "123")]
    def commit(engine, static, prepared):
        static["y"] = prepared["static"]["y"]
        return {}
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(commit_native_shot=commit))
    stage = SimpleNamespace(output_frames=SimpleNamespace(start=80, end=96))
    runtime.boundary(engine, static, None, {"run_id": "r"}, hold, "lock", stage, 8,
                     str(tmp_path / "stream_prompt.txt"), {}, [])
    assert static["y"] == "new" and static["_shot_version"] == "123"
    assert len(applied) == 1  # no second auxiliary update at the main fence


@pytest.mark.parametrize("fail", [False, True])
def test_native_mode_warmup_restores_original_conditions_and_both_rings(monkeypatch, fail):
    monkeypatch.setattr(runtime, 'detector_ready', lambda: True)
    monkeypatch.setenv('LIVEACT_DIT_WARM_ALL_PHASES', '1')
    calls = []
    token = SimpleNamespace(shape=(1, 180, 40, 128))
    banks = {0: {0: (token, token)}, 1: {0: (token, token)}}
    old = SimpleNamespace(banks={1000: "full0", 900: "full1"},
                          configure=lambda *args: calls.append("restore flags"))
    warm = SimpleNamespace()
    def anchor(model, warm_banks):
        assert warm_banks == {1000: banks[0], 900: banks[1]}
        return warm
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(
        IdentitySpeedAnchor=anchor, identity_reference_banks=lambda *a: (banks, "face clip")))
    producer = SimpleNamespace(start_run=lambda *args, reference_bank: calls.append(reference_bank))
    static = {"y": "y", "clip_context": "full clip", "ref_target_masks": "mask"}
    engine = SimpleNamespace(_speed_anchor=old, wan_i2v_model="model", stream_step0=producer, pipeline_vae=True,
        _reset_kv_cache=lambda: calls.append("reset main"))
    def prime(*args, **kwargs):
        assert engine._speed_anchor is warm and static["clip_context"] == "face clip"
        assert kwargs == {"reference_only": True}
        if fail:raise RuntimeError("warmup failed")
        return 123
    engine._warmup_flexible_plan = prime
    invoke = lambda: runtime.warm_native_mode(engine, SimpleNamespace(cache_capacity_latents=15),
        SimpleNamespace(timesteps=[1000, 900, 0]), static, None, {"run_id": "r"})
    if fail:
        with pytest.raises(RuntimeError, match="warmup failed"):invoke()
    else:invoke()
    assert engine._speed_anchor is old and static["clip_context"] == "full clip"
    assert calls == [banks[0], "restore flags", "reset main", "full0"]


def test_unavailable_native_detector_does_not_block_ordinary_idle(monkeypatch):
    monkeypatch.setattr(runtime, 'detector_ready', lambda: False)
    assert runtime.warm_native_mode(None, None, None, None, None, {}) == 0.0


def test_final_motion_keyframe_survives_newer_hold_frames(monkeypatch):
    selected = []
    monkeypatch.setitem(sys.modules, "shot_rebase", SimpleNamespace(
        prepare_native_shot_steps=lambda *args: selected.append(args[-1]) or iter([{"ready": True}]),
        advance_native_shot=lambda engine, iterator: next(iterator)))
    frames = {"keyframe_window": (4, 5)}
    runtime.remember_frame(frames, 4, "reached destination")
    runtime.remember_frame(frames, 5, "later hold")
    runtime.remember_frame(frames, 6, "even later hold")
    assert frames["stage_index"] == 6 and frames["candidate_stage"] == 4
    hold = SimpleNamespace(command_id="new", settling=True, settle_start_stage=5, motion_start_stage=4)
    static = {}
    runtime.prepare_ahead(SimpleNamespace(stream_step0=None), static, None, {"run_id": "r"}, hold, 6, frames)
    assert selected == ["reached destination"] and static["_shot_prepared"]["source_stage"] == 4
    runtime.discard_preparation(static)
    runtime.prepare_ahead(SimpleNamespace(stream_step0=None), static, None, {"run_id": "r"}, hold, 6,
                          {"stage_index": 3, "rgb": "previous idle"})
    assert not static and len(selected) == 1


def test_settle_prompt_keeps_the_last_motion_target_until_commit():
    hold = plan.StreamPromptHold()
    hold.set_spec("first", phases=[{"prompt": "first", "stages": 1},
                                  {"prompt": "reach the right side", "stages": 1}],
                  after="remain on the right", lock="generated")
    hold.advance(); hold.advance()
    prompt, event = hold.advance()
    assert event == "settle" and "reach the right side" in prompt and "Do not return" in prompt
    assert hold.after == "remain on the right" and not hold.terminal


def test_missing_next_stage_does_not_mutate_auxiliary_reference(monkeypatch):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    import shot_runtime
    source = (Path(__file__).parents[1] / 'demo.py').read_text()
    tree = ast.parse(source)
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == '_stream_prefetch_next')
    from liveact_experiments.kv_anchor import enabled
    namespace = {'kv_anchor_enabled': enabled, 'experiment_api': None}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<prefetch>', 'exec'), namespace)
    calls = []
    monkeypatch.setattr(shot_runtime, 'prefetch_version', lambda *args: calls.append('rebase'))
    def missing(index):
        raise IndexError(index)
    engine = SimpleNamespace(stream_step0=SimpleNamespace(submit=lambda *a, **k: calls.append('submit')))
    result = namespace['_stream_prefetch_next'](engine, 9, SimpleNamespace(stage=missing),
        {'_shot_prefetch_hold': object()}, {}, True, None, None, None, 0, next_context=[])
    assert result is None
    assert calls == []


@pytest.mark.parametrize('noise_fails', [False, True])
def test_reference_prefetch_is_ordered_after_noise_and_before_submission(monkeypatch, noise_fails):
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    import shot_runtime
    tree = ast.parse((Path(__file__).parents[1] / 'demo.py').read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == '_stream_prefetch_next')
    from liveact_experiments.kv_anchor import enabled
    namespace = {'kv_anchor_enabled': enabled, 'experiment_api': None}
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<prefetch>', 'exec'), namespace)
    calls = []
    def noise(*args, **kwargs):
        calls.append('noise')
        if noise_fails:
            raise RuntimeError('noise failed')
        return 'noise'
    def rebase(*args):
        calls.append('rebase')
        return {'context': [], '_shot_version': 'new'}
    def submit(*args, **kwargs):
        calls.append('submit')
        assert kwargs['shot_version'] == 'new'
    monkeypatch.setattr(shot_runtime, 'prefetch_version', rebase)
    engine = SimpleNamespace(args=SimpleNamespace(seed=42), _initial_noise=noise,
                             stream_step0=SimpleNamespace(submit=submit))
    args = (engine, 9, SimpleNamespace(stage=lambda i: object()),
        {'_shot_prefetch_hold': object()}, {}, True, None, None, None, 0)
    if noise_fails:
        with pytest.raises(RuntimeError, match='noise failed'):
            namespace['_stream_prefetch_next'](*args, next_context=[])
        assert calls == ['noise']
    else:
        assert namespace['_stream_prefetch_next'](*args, next_context=[]) is True
        assert calls == ['noise', 'rebase', 'submit']
        assert engine._stream_prefetch_index == 9
