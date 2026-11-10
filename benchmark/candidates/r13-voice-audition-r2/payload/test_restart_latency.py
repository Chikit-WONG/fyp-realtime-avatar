"""Exact owner synchronization and negotiated restart size, through real Flask routes."""
from pathlib import Path
from types import SimpleNamespace as N
from concurrent.futures import ThreadPoolExecutor,Future
import threading,time,sys,copy
import pytest,torch
sys.path.insert(0,'/opt/liveact/tests')
from test_chunk_schedule_api import service,_idle_interrupt_run,_rewind_controller
from liveact_experiments import playback_rewind as mod
from liveact_experiments.flex_plan import RuntimeFlexChunkPlan,FlexChunkPlan

def test_owner_restores_overlap_and_ack_waits_both():
    main=threading.get_ident();entered=threading.Event();main_finished=threading.Event();ids=[]
    def producer():
        ids.append(threading.get_ident());entered.set()
        assert main_finished.wait(2),'main restore never overlapped producer'
        return 'producer fenced'
    with ThreadPoolExecutor(max_workers=1) as pool:
        p=N(rewind_async=lambda stage:pool.submit(producer))
        def restore():
            assert threading.get_ident()==main
            assert entered.wait(2)
            main_finished.set()
            return {'exact':'main'}
        state,phases=mod.restore_owned_pair(p,restore,12,2.)
    assert state=={'exact':'main'} and ids[0]!=main and phases['parallel_owners']
    assert phases['pair_wall_ms']>=phases['main_restore_ms']>=0

@pytest.mark.parametrize('fault',['main','producer'])
def test_any_owner_failure_is_fatal_and_drained(fault):
    finished=threading.Event();future=Future()
    class Producer:
        def rewind_async(self,stage):
            if fault=='producer':future.set_exception(ValueError('bad producer suffix'))
            else:future.set_result(None)
            return future
    def main():
        if fault=='main':raise ValueError('bad main suffix')
        return {}
    with pytest.raises(RuntimeError,match='fatal'):
        mod.restore_owned_pair(Producer(),main,12,1.)
    assert future.done()

def test_timeout_cannot_ack_partial_pair():
    class Pending:
        def __init__(self):self.waited=False
        def result(self,timeout):
            self.waited=True
            assert 0<timeout<=.1
            raise TimeoutError('owner missing')
    f=Pending()
    with pytest.raises(RuntimeError,match='fatal'):
        mod.restore_owned_pair(N(rewind_async=lambda _:f),lambda:{},12,.1)
    assert f.waited

def test_single_owner_uses_same_thread_without_fake_other_ack():
    ident=threading.get_ident()
    def restore():assert threading.get_ident()==ident;return {'a':1}
    value,phases=mod.restore_owned_pair(None,restore,1)
    assert value=={'a':1} and not phases['parallel_owners']

SHORT=hasattr(mod,'requested_restart_frames')

@pytest.mark.skipif(not SHORT,reason='AC keeps original eight-frame protocol')
@pytest.mark.parametrize('frames',[4,8])
def test_real_prepare_commit_negotiates_size_without_mutating_old_pcm(service,monkeypatch,frames):
    client,run,path,controller=_idle_interrupt_run(service,monkeypatch)
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1')
    before=path.read_bytes()
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=dict(
        minimum_frame=37,preferred_frame=52,mode='interrupt',interrupt_restart=True,restart_frames=frames))
    assert offer.status_code==200
    assert offer.get_json()['interrupt_restart_frames']==frames and path.read_bytes()==before
    responses=[]
    def send():
        with client.application.test_client() as other:
            responses.append(other.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(
                token=offer.get_json()['token'],played_frame=37,prompt='listen',mode='interrupt',
                interrupt_restart=True,restart_frames=frames)))
    t=threading.Thread(target=send);t.start();end=time.monotonic()+2
    while controller.pending is None and time.monotonic()<end:time.sleep(.005)
    job=controller.take()
    try:
        assert job is not None and job.restart_frames==frames and path.read_bytes()==before
    finally:
        if job:controller.complete(job,dict(accepted=True,interrupt_restart=True,restart_frames=frames,keep_seconds=2.6,total_audio_seconds=2.6))
        t.join(2)
    assert not t.is_alive() and responses[0].status_code==200
    assert responses[0].get_json()['restart_frames']==frames

@pytest.mark.skipif(not SHORT,reason='AC keeps original eight-frame protocol')
@pytest.mark.parametrize('value',[0,1,2,3,16,True,None,'4',4.0])
def test_invalid_size_rejected_before_reservation_or_pcm(service,monkeypatch,value):
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1');before=path.read_bytes()
    response=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=dict(
        minimum_frame=37,preferred_frame=52,mode='interrupt',interrupt_restart=True,restart_frames=value))
    assert response.status_code==409 and c.pending is None and c.reservation is None
    assert path.read_bytes()==before

@pytest.mark.skipif(not SHORT,reason='AC keeps original eight-frame protocol')
@pytest.mark.parametrize('prepared,committed',[(4,8),(8,4)])
def test_commit_cannot_change_prepared_size(service,monkeypatch,prepared,committed):
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1');before=path.read_bytes()
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=dict(
        minimum_frame=37,preferred_frame=52,mode='interrupt',interrupt_restart=True,restart_frames=prepared)).get_json()
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json=dict(
        token=offer['token'],played_frame=37,prompt='listen',mode='interrupt',interrupt_restart=True,restart_frames=committed))
    assert response.status_code==409 and not response.get_json()['fatal'] and c.pending is None and path.read_bytes()==before

@pytest.mark.skipif(not SHORT,reason='AC keeps original eight-frame protocol')
@pytest.mark.parametrize('fault',['crossed','scene','wrong_mode','head','disabled'])
def test_short_restart_preserves_ownership_guards(service,monkeypatch,fault):
    client,run,path,c=_idle_interrupt_run(service,monkeypatch)
    monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','1');before=path.read_bytes()
    offer=client.post(f'/api/runs/{run}/audio/rewind/prepare',json=dict(
        minimum_frame=37,preferred_frame=52,mode='interrupt',interrupt_restart=True,restart_frames=4)).get_json()
    body=dict(token=offer['token'],played_frame=37,prompt='listen',mode='interrupt',interrupt_restart=True,restart_frames=4)
    if fault=='crossed':body['played_frame']=52
    if fault=='scene':c.main.entries.clear()
    if fault=='wrong_mode':body['mode']='opening'
    if fault=='head':body['head_only']=True
    if fault=='disabled':monkeypatch.setenv('LIVEACT_INTERRUPT_RESTART','0')
    response=client.post(f'/api/runs/{run}/audio/rewind/commit',json=body)
    assert response.status_code==409 and not response.get_json()['fatal'] and c.pending is None and path.read_bytes()==before

@pytest.mark.skipif(not SHORT,reason='AC keeps original eight-frame protocol')
@pytest.mark.parametrize('size',[1,2])
def test_short_first_chunk_preserves_prefix_and_returns_to_steady(size):
    plan=RuntimeFlexChunkPlan(FlexChunkPlan((1,2,4)));plan.stage(15)
    old=copy.deepcopy(plan)
    changed=mod.restore_opening_plan(plan,12,first_latents=size)
    assert changed.generated_before(12)==old.generated_before(12)
    assert changed.stage(12).output_frames.start==old.stage(12).output_frames.start
    assert changed.stage(12).latent_count==size
    stages=[changed.stage(i) for i in range(12,22)]
    assert stages[0].output_frames.end-stages[0].output_frames.start==size*4
    assert all(x.latent_count in (2,4) for x in stages[1:])
    assert any(x.latent_count==4 for x in stages[1:4])
    assert all(x.cache_write_latents.end<=changed.cache_capacity_latents for x in stages)
    assert all(a.output_frames.end==b.output_frames.start for a,b in zip(stages,stages[1:]))
    # Actual runtime may insert an extra2 at a full-cache phase; retain that
    # guard rather than forcing a shape that crosses the cache capacity.
    import ast
    from dataclasses import replace
    from liveact_experiments.chunk_plan import HalfOpenRange
    path=Path('/opt/liveact/liveact_experiments/dit_warmup.py')
    tree=ast.parse(path.read_text());tree.body=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='runtime_shapes']
    ns=dict(replace=replace,HalfOpenRange=HalfOpenRange);exec(compile(tree,str(path),'exec'),ns)
    def key(st):return st.role,st.cache_write_latents.start,st.latent_count,st.compress_before,st.cache_valid_before_latents if st.compress_before else None
    covered={key(st) for st in ns['runtime_shapes'](plan.base)}
    assert all(key(st) in covered for st in stages)

    assert plan._counts==old._counts

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='needs the allocated two renderer H100s')
def test_two_cuda_owners_restore_exact_fp8_and_scales_before_ack():
    from test_coalesced_undo import cache,stage,mutate,assert_exact
    from liveact_experiments.playback_rewind import UndoJournal
    owner={};caller=threading.get_ident()
    def setup(index):
        with torch.cuda.device(index):
            c=cache('cuda:'+str(index),torch.float8_e4m3fn);bank=UndoJournal(max_bytes=1000000,host=False)
            before=copy.deepcopy(c);ptr={(k,n):v.data_ptr() for k,l in c.items() for n,v in l.items() if torch.is_tensor(v)}
            for i in range(3):
                st=stage(i,2,25,True);assert bank.capture(c,st,1,dict(stage=i));mutate(c,st)
            return c,bank,before,ptr
    def setup_producer():
        owner['thread']=threading.get_ident();owner['data']=setup(1)
    def undo_producer():
        assert threading.get_ident()==owner['thread']
        with torch.cuda.device(1):
            cc,j,w,ptr=owner['data'];j.restore(cc,0)
            assert torch.cuda.current_stream().query()
            assert_exact(cc,w,ptr)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(setup_producer).result(10)
        with torch.cuda.device(0):
            cc,j,w,ptr=setup(0)
            def main_restore():
                assert threading.get_ident()==caller
                return j.restore(cc,0)
            state,phases=mod.restore_owned_pair(N(rewind_async=lambda _:pool.submit(undo_producer)),main_restore,0,10)
            assert state==dict(stage=0) and torch.cuda.current_stream().query()
            assert_exact(cc,w,ptr)
    assert owner['thread']!=caller and phases['parallel_owners']

