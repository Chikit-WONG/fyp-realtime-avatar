"""CPU checks of historical gesture admission and actual Flask negotiation."""
import os,sys,copy,threading,time
from pathlib import Path
from types import SimpleNamespace as N
sys.path.insert(0,'/opt/liveact/tests')
import pytest
from test_chunk_schedule_api import service,run_payload,_rewind_controller
from liveact_experiments.playback_rewind import journal_admission,gesture_checkpoint
from liveact_experiments.stream_prompt_hold import StreamPromptHold

def historical_controller():
    c=_rewind_controller();c.audio_wait_poll=True
    h=StreamPromptHold();h.set_spec('hand on cheek',2,'relaxed')
    c.main.entries[11].metadata=dict(eligible=False,gesture_history=True,prompt_hold=h)
    return c

@pytest.mark.parametrize('state',['ordinary','hold','pending','locked','scene_terminal','anchor'])
@pytest.mark.parametrize('enabled',[False,True])
def test_capture_keeps_unlocked_history_only(state,enabled):
    h=StreamPromptHold();anchor=None
    if state=='hold':h.set_spec('gesture',2,'listen')
    if state=='pending':h.set_spec('gesture',2,'listen',skip=1)
    if state in ('locked','scene_terminal'):
        h.set_spec('move',1,'end',lock='generated')
        if state=='scene_terminal':h.lock='';h.stages_left=None
    if state=='anchor':anchor=1
    retain,ordinary=journal_admission(h,anchor,enabled)
    # Scene terminal without an active lock is handled by the existing shot version/anchor guards.
    expected=state in ('ordinary','scene_terminal') or enabled and state in ('hold','pending')
    assert retain==expected

@pytest.mark.parametrize('enabled',[False,True])
def test_offer_requires_explicit_history_capability(enabled):
    c=historical_controller()
    if not enabled:
        with pytest.raises(ValueError):c.offer(21,30,allow_inflight=True)
    else:
        o=c.offer(21,30,allow_inflight=True,allow_gesture_history=True)
        assert o['first_frame']==36 and o['gesture_history_used'] and o['oldest_common_frame']==20
        j=c.commit(o['token'],21,'listen',interrupt_restart=True,gesture_history=True)
        assert j.gesture_history

@pytest.mark.parametrize('prepared,committed',[(True,False),(False,True)])
def test_commit_cannot_change_reserved_capability(prepared,committed):
    c=_rewind_controller();o=c.offer(21,30,allow_gesture_history=prepared)
    with pytest.raises(ValueError):c.commit(o['token'],21,'listen',interrupt_restart=True,gesture_history=committed)
    assert c.pending is None

@pytest.mark.parametrize('fault',['lock','identity','reference','no_mark'])
def test_history_cannot_admit_scene_or_unmarked_checkpoint(fault):
    c=historical_controller();m=c.main.entries[11].metadata
    if fault=='no_mark':m['gesture_history']=False
    else:setattr(m['prompt_hold'],fault,'generated')
    assert not gesture_checkpoint(m)
    with pytest.raises(ValueError):c.offer(21,30,allow_inflight=True,allow_gesture_history=True)


def test_restored_action_is_replaced_by_listening_without_reusing_old_prediction():
    h=StreamPromptHold();h.set_spec('old gesture',2,'old end',skip=1)
    selected,event=h.preview(dict(prompt='listen'))
    assert selected.current=='listen' and selected.pending is None and selected.stages_left is None
    assert not selected.command_id and not selected.lock and h.pending is not None


def prepare(service,monkeypatch,flag='1'):
    client,api,_,_=service
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1');monkeypatch.setenv('LIVEACT_GESTURE_REWIND_HISTORY',flag)
    run=client.post('/api/runs',json=run_payload(chunk_schedule=[1,2,4],stream_audio_sample_rate=24000)).get_json()['run_id']
    pcm=api.runs.require(run).directory/'stream_audio.pcm';pcm.write_bytes(b'\x01\x00'*48000)
    c=historical_controller();api._playback_rewinds[run]=c
    body=dict(minimum_frame=21,preferred_frame=30,mode='interrupt',interrupt_restart=True,gesture_history=True)
    return client,api,run,pcm,c,body

@pytest.mark.parametrize('fault',['disabled','non_restart','opening','head','idle','completed'])
def test_http_rejects_invalid_history_request_before_pcm_mutation(service,monkeypatch,fault):
    client,api,run,pcm,c,body=prepare(service,monkeypatch,'0' if fault=='disabled' else '1')
    before=pcm.read_bytes()
    if fault=='non_restart':body['interrupt_restart']=False
    if fault=='opening':body['mode']='opening'
    if fault=='head':body['head_only']=True
    if fault=='idle':body['idle_boundary']=True
    if fault=='completed':(pcm.parent/'stream_audio.done').touch()
    response=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=body)
    assert response.status_code==409 and c.pending is None and pcm.read_bytes()==before


def test_http_commit_requires_owner_ack_and_leaves_pcm_to_owner(service,monkeypatch):
    client,api,run,pcm,c,body=prepare(service,monkeypatch)
    o=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=body)
    assert o.status_code==200,o.get_json()
    offer=o.get_json();assert offer['gesture_history_supported'] and offer['gesture_history_used']
    before=pcm.read_bytes();responses=[]
    def send():
        with client.application.test_client() as other:
            responses.append(other.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(token=offer['token'],played_frame=21,
                prompt='listen',mode='interrupt',interrupt_restart=True,gesture_history=True)))
    thread=threading.Thread(target=send);thread.start();deadline=time.monotonic()+2
    while c.pending is None and time.monotonic()<deadline:time.sleep(.005)
    job=c.take()
    try:
        assert job is not None and job.gesture_history and job.interrupt_restart
        assert pcm.read_bytes()==before
    finally:
        if job:c.complete(job,dict(accepted=True,gesture_history=True,gesture_history_used=True,interrupt_restart=True))
        thread.join(3)
    assert not thread.is_alive() and responses[0].status_code==200


def test_live_owner_and_gpu_fences_still_present():
    source=Path('/opt/liveact/demo.py').read_text()
    start=source.index('            def apply_playback_rewind(job):');end=source.index('            for stage_index in stage_indices:',start)
    code=source[start:end]
    assert 'if prompt_hold.stages_left is not None or prompt_hold.pending or prompt_hold.lock:' in code
    for value in ('scene changed after rewind reservation','future.result(timeout=30)',
                  'rewind_main.restore','partial model rewind','rewind_impl.gesture_checkpoint(entry.metadata)'):
        assert value in code
    if 'rewind_impl.restore_owned_pair(' in code:
        # Independent owners may overlap, but both must finish before the ACK.
        # Functional failure/timeout and two-GPU exact-value tests live in
        # test_restart_latency.py; the old serial implementation is still checked.
        assert code.index('models_mutated = True') < code.index('rewind_impl.restore_owned_pair(')
        assert 'lambda: rewind_main.restore(rewind_impl.cache_view(' in code
        assert code.index('rewind_impl.restore_owned_pair(') < code.index('rewind_controller.complete(job, result)')
        from liveact_experiments.playback_rewind import restore_owned_pair
        assert callable(restore_owned_pair)
    else:
        assert 'self.stream_step0.rewind_async(job.stage).result(timeout=30)' in code

