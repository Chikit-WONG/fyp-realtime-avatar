from concurrent.futures import Future
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest

from liveact_experiments.head_audio import apply
from liveact_experiments.playback_rewind import Controller, Request


def setup(tmp_path):
    path=tmp_path/'audio.pcm'
    path.write_bytes(bytes(4500))
    prediction=object()
    producer=SimpleNamespace(result_lock=threading.Condition(),error=None,results={7:prediction})
    c=Controller(SimpleNamespace(),producer)
    c.head_wait=dict(generation=0,required_audio_sec=2.8,observed=time.monotonic())
    records=[]
    api=SimpleNamespace(_stream_audio_lock=threading.RLock(),_stream_rewind_bytes={},
        _stream_consumed_until={'r':2.2},_stream_kv_anchor={'r':123},
        runs=SimpleNamespace(require=lambda _:SimpleNamespace(frames=SimpleNamespace(push=records.extend))))
    job=Request('token',7,40,1,threading.Event())
    job.mode='opening';job.head_only=True;job.prompt='same condition'
    args=[job,c,api,'r',7,SimpleNamespace(output_frames=range(40,48)),
          'same condition',producer,[],str(path),1000,20.]
    return args,path,records,prediction


def test_head_replacement_keeps_completed_prediction_and_only_cuts_pcm(tmp_path):
    args,path,records,prediction=setup(tmp_path)
    assert apply(*args)
    job,c,api=args[:3]
    assert path.stat().st_size==4000
    assert args[7].results[7] is prediction
    assert job.done.is_set() and job.result['head_only'] and c.generation==1
    assert api._stream_rewind_bytes=={'r':4000}
    assert api._stream_consumed_until=={'r':2.} and not api._stream_kv_anchor
    assert len(records)==1


@pytest.mark.parametrize('change', ['prompt','stage','generation','funded','producer','decode','jpeg','expired','finite'])
def test_changed_or_busy_head_fails_before_mutating_pcm(tmp_path,change):
    args,path,_,_=setup(tmp_path)
    finite=False
    if change=='prompt':args[6]='different condition'
    if change=='stage':args[4]=8
    if change=='generation':args[0].generation=2
    if change=='funded':path.write_bytes(bytes(5600))
    if change=='producer':args[7].results.clear()
    if change=='decode':args[8]=[Future()]
    if change=='jpeg':args[2]._last_frame_future=Future()
    if change=='expired':args[1].head_wait['observed']-=1.
    if change=='finite':finite=True
    before=path.read_bytes()
    assert not apply(*args,finite=finite)
    assert path.read_bytes()==before
    assert args[0].done.is_set() and args[0].result=={'fatal':False}
    assert args[1].generation==0


def test_marker_failure_after_cut_is_fatal(tmp_path):
    args,path,_,_=setup(tmp_path)
    def fail(_):raise OSError('marker sink failed')
    args[2].runs.require=lambda _:SimpleNamespace(frames=SimpleNamespace(push=fail))
    with pytest.raises(RuntimeError,match='partial head audio replacement'):
        apply(*args)
    assert path.stat().st_size==4000
    assert args[0].result=={'fatal':True} and args[0].done.is_set()
