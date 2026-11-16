"""Execute the actual demo audio-wait loop with an unfunded PCM window.

No model import is needed: a committed rewind must be serviced before the
next audio read, even though the caller holds the feed lock until its ACK.
"""
import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest


DEMO = Path(os.getenv('LIVEACT_REWIND_DEMO', str(Path(__file__).resolve().parents[1] / 'demo.py')))


def audio_wait(which=0):
    tree = ast.parse(DEMO.read_text())
    stages = [n for n in ast.walk(tree) if isinstance(n, ast.For)
              and isinstance(n.iter, ast.Name) and n.iter.id == 'stage_indices']
    assert len(stages) == 1
    loops = [node for node in ast.walk(stages[0]) if isinstance(node, ast.While)
             and any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                     and n.func.id == 'try_stream_audio_features' for n in ast.walk(node))]
    assert len(loops) == 2
    return compile(ast.fix_missing_locations(ast.Module(body=[sorted(loops, key=lambda n:n.lineno)[which]], type_ignores=[])), str(DEMO), 'exec')


class AudioRead(Exception):
    pass


def test_real_stage_entry_labels_restart_before_any_current_stage_work(monkeypatch):
    from liveact_experiments.idle_interrupt import require_restart
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1')
    tree=ast.parse(DEMO.read_text())
    stage_loop=next(n for n in ast.walk(tree) if isinstance(n,ast.For)
                    and isinstance(n.iter,ast.Name) and n.iter.id=='stage_indices')
    entry=ast.For(target=ast.Name(id='stage_index',ctx=ast.Store()),
                  iter=ast.List(elts=[ast.Constant(11)],ctx=ast.Load()),
                  body=[stage_loop.body[0]],orelse=[])
    job=SimpleNamespace(stage=10,mode='interrupt')
    calls=[]
    def apply(request):
        assert request is job and request.audio_wait=='stage'
        require_restart(request,11);calls.append(request);return True
    exec(compile(ast.fix_missing_locations(ast.Module(body=[entry],type_ignores=[])),str(DEMO),'exec'),
         dict(rewind_controller=SimpleNamespace(take=lambda:job),apply_playback_rewind=apply))
    assert calls==[job]


@pytest.mark.parametrize('which', [0, 1])
@pytest.mark.parametrize('accepted', [True, False])
def test_wait_services_queued_rewind_before_requesting_more_pcm(accepted, which):
    from liveact_experiments.playback_rewind import Controller, Request
    controller = Controller(SimpleNamespace(), None)
    job = Request('token', 10, 137, 1, __import__('threading').Event())
    controller.pending = job
    applied = []
    def apply(request):
        assert request is job
        applied.append(request)
        controller.complete(request, result={'accepted': accepted})
        return accepted
    def snapshot(*args, **kwargs):
        raise AudioRead('no new PCM is available while begin_turn awaits ACK')
    namespace = dict(rewind_controller=controller, apply_playback_rewind=apply,
                     rewound_while_waiting=False, rewound_in_resync=False, try_stream_audio_features=snapshot,
                     experiment_api=SimpleNamespace(_stream_audio_lock=__import__('threading').RLock(), _stream_rewind_bytes={'r':0}), run_id='r', stream_features=None,
                     stream_pcm_path=None, stream_done_path=None, stream_audio_sr=24000,
                     required_audio_sec=100, _encode_stream_audio=None, fps=20,
                     stage=SimpleNamespace(output_frames=SimpleNamespace(end=2000)))
    if accepted:
        exec(audio_wait(which), namespace)
        assert namespace['rewound_while_waiting' if which==0 else 'rewound_in_resync'] is True
    else:
        with pytest.raises(AudioRead):
            exec(audio_wait(which), namespace)
        assert namespace['rewound_while_waiting'] is False
    assert applied == [job]
    assert job.done.is_set() and not controller.busy


def test_wait_does_not_swallow_fatal_partial_restore():
    from liveact_experiments.playback_rewind import Controller, Request
    controller = Controller(SimpleNamespace(), None)
    controller.pending = Request('token', 10, 137, 1, __import__('threading').Event())
    def partial_restore(request):
        raise RuntimeError('partial model rewind')
    with pytest.raises(RuntimeError, match='partial model rewind'):
        exec(audio_wait(), dict(rewind_controller=controller, apply_playback_rewind=partial_restore))


@pytest.mark.parametrize('anchor,rewind,expected', [(False,False,False), (True,False,True), (False,True,True)])
def test_rewind_owns_slot_tracking_without_enabling_anchor_rebasing(monkeypatch, anchor, rewind, expected):
    from liveact_experiments import playback_rewind
    monkeypatch.setenv('LIVEACT_PLAYBACK_REWIND', '1' if rewind else '0')
    tree = ast.parse(DEMO.read_text())
    initializers = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'kv_tracker' for t in n.targets)
                    and isinstance(n.value, ast.IfExp)]
    assert len(initializers) == 1
    namespace = dict(KvSlotTracker=object, kv_anchor_enabled=lambda: anchor, rewind_impl=playback_rewind)
    exec(compile(ast.fix_missing_locations(ast.Module(body=initializers, type_ignores=[])), str(DEMO), 'exec'), namespace)
    assert (namespace['kv_tracker'] is not None) is expected
