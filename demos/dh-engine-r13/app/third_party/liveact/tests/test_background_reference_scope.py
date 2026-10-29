"""CPU contracts for the persistent decoder's run-scoped colour reference."""
import ast
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reference_scope(monkeypatch):
    # Load the actual constructor without importing CUDA/model dependencies.
    tree = ast.parse((ROOT / 'fast_sr.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BackgroundColorLock')
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__']
    scope = {}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), 'fast_sr.py', 'exec'), scope)
    module = types.ModuleType('fast_sr')
    module.BackgroundColorLock = scope['BackgroundColorLock']
    monkeypatch.setitem(sys.modules, 'fast_sr', module)
    tree = ast.parse((ROOT / 'pipeline_vae_worker.py').read_text())
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'select_background_reference')
    exec(compile(ast.Module(body=[helper], type_ignores=[]), 'pipeline_vae_worker.py', 'exec'), scope)
    return module.BackgroundColorLock, scope['select_background_reference']


def test_retains_same_run_and_discards_previous_avatar(reference_scope):
    factory, select = reference_scope
    old, key = select(factory(), None, 'portrait-A')
    old.reference = object()
    old.seen_frames = 9
    old.corrected_stages = 3
    old._lum_lo, old._lum_hi = .1, .9
    same, key = select(old, key, 'portrait-A')
    assert same is old and same.seen_frames == 9
    fresh, key = select(same, key, 'portrait-B')
    assert fresh is not old
    assert fresh.reference is None and fresh.seen_frames == 0
    assert fresh.corrected_stages == 0
    assert fresh._lum_lo is None and fresh._lum_hi is None
    returned, key = select(fresh, key, 'portrait-A')
    assert returned is not old and returned is not fresh
    assert returned.reference is None and returned.seen_frames == 0


@pytest.mark.parametrize('invalid', [None, '', '  ', 17])
def test_rejects_unscoped_requests_when_enabled(reference_scope, invalid):
    factory, select = reference_scope
    with pytest.raises(ValueError, match='background_reference_id'):
        select(factory(), None, invalid)


def test_disabled_lock_needs_no_reference(reference_scope):
    _, select = reference_scope
    assert select(None, None, None) == (None, None)


def test_decode_protocol_carries_run_id_before_colour_correction():
    demo = (ROOT / 'demo.py').read_text()
    worker = (ROOT / 'pipeline_vae_worker.py').read_text()
    # Decode jobs own the revision captured at submission, rather than reading
    # a later mutable run revision while an older chunk is still decoding.
    expression = next(value for node in ast.walk(ast.parse(demo)) if isinstance(node, ast.Dict)
                      for key, value in zip(node.keys, node.values)
                      if isinstance(key, ast.Constant) and key.value == 'background_reference_id'
                      and any(isinstance(n, ast.Name) and n.id == 'shot_revision' for n in ast.walk(value)))
    code = compile(ast.Expression(expression), 'demo.py', 'eval')
    for run, revision, expected in [('A', 0, 'A'), ('A', 1, 'A:shot:1'), ('B', 1, 'B:shot:1')]:
        assert eval(code, {'__builtins__': {}}, {'run_id': run, 'shot_revision': revision}) == expected
    assert "'reference_policy': 'per_run'" in demo
    assert worker.index('bg_lock, background_reference_id = select_background_reference(') < worker.index('videos = vae.decode(latent)')
    assert "'background_reference_id': background_reference_id" in worker
