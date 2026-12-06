import copy
from types import SimpleNamespace
import pytest

torch = pytest.importorskip('torch')
from liveact_experiments.playback_rewind import UndoJournal, Controller, StageCursor, dirty_ranges
from liveact_experiments.flex_plan import FlexChunkPlan


def cache(device='cpu', fp8=False):
    return {i:dict(k=torch.arange(60,device=device,dtype=torch.float32).reshape(1,30,2).to(torch.float8_e4m3fn if fp8 else torch.float32),
                   v=torch.arange(60,device=device,dtype=torch.float32).reshape(1,30,2).to(torch.float8_e4m3fn if fp8 else torch.float32),
                   k_scale=torch.ones(1,30,1,device=device),v_scale=torch.ones(1,30,1,device=device),
                   valid_tokens=14, write_start=10, write_end=14) for i in range(2)}


def test_dirty_intervals_include_compaction_destinations_but_not_identity():
    plan=FlexChunkPlan((1,2,4))
    for index in range(30):
        stage=plan.stage(index)
        ranges=dirty_ranges(stage,2)
        assert all(a>=4 for a,b in ranges) if stage.role=='steady' else True
        if stage.compress_before:
            assert ranges[0][0]==4
            assert any(a<=stage.cache_write_tokens(2).start and b>=stage.cache_write_tokens(2).end for a,b in ranges)


@pytest.mark.parametrize('fp8',[False,True])
def test_exact_undo_across_multiple_compressions_preserves_addresses_and_scales(fp8):
    kv=cache(fp8=fp8)
    plan=FlexChunkPlan((1,2,4))
    bank=UndoJournal(max_entries=12,max_bytes=10**7)
    snapshots={}; pointers={i:{n:t.data_ptr() for n,t in layer.items() if isinstance(t,torch.Tensor)} for i,layer in kv.items()}
    for index in range(12,20):
        stage=plan.stage(index)
        snapshots[index]=copy.deepcopy(kv)
        bank.capture(kv,stage,2,{'stage':index})
        for layer in kv.values():
            for name in ('k','v','k_scale','v_scale'):
                for a,b in dirty_ranges(stage,2): layer[name][:,a:b].fill_(index)
            layer['valid_tokens']=stage.cache_valid_tokens(2).end
    assert bank.restore(kv,14)=={'stage':14}
    for i,layer in kv.items():
        for name,value in layer.items():
            if isinstance(value,torch.Tensor):
                assert value.data_ptr()==pointers[i][name]
                assert torch.equal(value.float(),snapshots[14][i][name].float())
            else: assert value==snapshots[14][i][name]


def test_expired_history_rejects_without_modifying_cache():
    kv=cache();bank=UndoJournal(max_entries=2,max_bytes=10**7);plan=FlexChunkPlan((1,2,4))
    for index in range(10,14): bank.capture(kv,plan.stage(index),2,{'eligible':True})
    before=copy.deepcopy(kv)
    with pytest.raises(ValueError):bank.restore(kv,10)
    assert torch.equal(kv[0]['k'],before[0]['k'])
    assert len(bank.boundaries())==2


def test_two_device_offer_requires_matching_history_and_future_floor():
    bank=UndoJournal(max_entries=8,max_bytes=10**7);kv=cache();plan=FlexChunkPlan((1,2,4))
    for index in range(10,15):bank.capture(kv,plan.stage(index),2,{'eligible':True})
    producer=SimpleNamespace(rewind_boundaries=lambda:bank.boundaries())
    c=Controller(bank,producer)
    cut=plan.stage(11).output_frames.start
    offer=c.offer(cut-1,cut)
    assert offer['stage']==11
    with pytest.raises(ValueError):c.commit(offer['token'],cut)
    job=c.commit(offer['token'],cut-1)
    assert c.take() is job
    with pytest.raises(ValueError):c.offer(cut-1,cut)
    c.complete(job,{'ok':True})
    assert job.done.is_set() and c.generation==1


def test_stage_cursor_replays_only_explicit_rewind():
    c=StageCursor(5)
    assert next(c)==0 and next(c)==1
    c.seek(1)
    assert list(c)==[1,2,3,4]


@pytest.mark.parametrize('devices',[('cpu','cpu'),('cuda:0','cuda:1')])
def test_pair_of_real_device_journals_restores_fp8_and_compaction(devices):
    if devices[0].startswith('cuda') and torch.cuda.device_count()<2:
        pytest.skip('two CUDA devices required')
    from liveact_experiments.flex_plan import compact_kv_memory
    plan=FlexChunkPlan((1,2,4))
    banks=[UndoJournal(max_entries=10,max_bytes=10**7) for _ in devices]
    caches=[cache(d,True) for d in devices]
    expected=[]
    for c in caches:expected.append(copy.deepcopy(c))
    for index in range(10,17):
        stage=plan.stage(index)
        if index==12:expected=[copy.deepcopy(c) for c in caches]
        for bank,c in zip(banks,caches):
            bank.capture(c,stage,2,{'stage':index})
            for layer in c.values():
                # Execute the real compaction destinations, then normal writes.
                if stage.compress_before:
                    def fold(x):
                        return x.reshape(1,5,2,2).float().mean(1).to(x.dtype)
                    compact_kv_memory(layer['k'],layer['v'],2,
                                      stage.cache_valid_before_latents*2,fold,fold)
                a,b=stage.cache_write_tokens(2).start,stage.cache_write_tokens(2).end
                for name in ('k','v','k_scale','v_scale'):layer[name][:,a:b].fill_(index)
    for bank,c,reference in zip(banks,caches,expected):
        bank.restore(c,12)
        for i in c:
            for name in ('k','v','k_scale','v_scale'):
                assert torch.equal(c[i][name].float().cpu(),reference[i][name].float().cpu())


def test_dirty_range_contract_matches_active_fp8_quantization():
    # Independent existing model helper is the production mutation contract.
    from model_liveact.model_memory import resolve_kv_cache_dirty_ranges
    for schedule in ((1,2),(1,2,4)):
        plan=FlexChunkPlan(schedule)
        for index in range(40):
            stage=plan.stage(index);w=stage.cache_write_tokens(2)
            actual=resolve_kv_cache_dirty_ranges(w.start,w.end,stage.cache_valid_tokens(2).end,
                frame_seqlen=2,compress_source_tokens=stage.cache_valid_before_latents*2 if stage.compress_before else None)
            assert tuple(actual)==dirty_ranges(stage,2)


@pytest.mark.parametrize('devices',[('cpu','cpu'),('cuda:0','cuda:1')])
@pytest.mark.parametrize('target',[12,14])
def test_step0_rewind_command_is_fenced_on_owner_and_does_not_reuse_predictions(monkeypatch,devices,target):
    from contextlib import nullcontext
    if devices[0]=='cpu':
        monkeypatch.setattr(torch.cuda,'device',lambda *_:nullcontext())
        monkeypatch.setattr(torch.cuda,'synchronize',lambda *_:None)
        monkeypatch.setattr(torch,'autocast',lambda *a,**k:nullcontext())
    elif torch.cuda.device_count()<2:
        pytest.skip('two CUDA devices required')
    _exercise_step0_rewind(monkeypatch, devices, target)


def _exercise_step0_rewind(monkeypatch, devices, target):
    import queue, threading
    from liveact_experiments.step0_stream import StreamingStepZero

    p=object.__new__(StreamingStepZero)
    p.device=torch.device(devices[1]);p.graph=False;p.frame_len=2;p.capacity=15
    p.cache=cache(devices[1],True);p.rewind_journal=None
    p.queue=queue.Queue();p.stop=threading.Event();p.decode_busy=threading.Event()
    p.results={};p.result_lock=threading.Condition();p.error=None
    p.stages_done=0;p.compute_ms=[];p.raw_model=SimpleNamespace(blocks=[])
    p.y=torch.zeros(1,1,64,1,1);p.clip_context=p.ref_target_masks=torch.zeros(1)
    p.reference_bank=None;p.timestep_values=[1000,900]
    calls=[];entered=threading.Event();resume=threading.Event()
    def model(noise,**kw):
        calls.append(threading.get_ident())
        value=float(noise[0].float().item())
        if target==14 and value==14:
            entered.set();assert resume.wait(3)
        a,b=kw['start_idx'],kw['end_idx']
        for layer in kw['kv_cache'].values():
            for name in ('k','v','k_scale','v_scale'):layer[name][:,a:b].fill_(value%100+17.)
        return [noise[0].clone()]
    p.model=model
    p.thread=threading.Thread(target=p._produce,daemon=True);p.thread.start()
    plan=FlexChunkPlan((1,2,4));expected=None
    monkeypatch.setenv('LIVEACT_PLAYBACK_REWIND','1')
    try:
        # Actual warmup revisits a stage with different shape/write phases.
        # It must not create production rollback history or kill the owner.
        # The first forward on this producer thread includes cold device work.
        # Allow the normal 30 s take budget once. The replay checks the warm path.
        for warmup_timeout in (30.0, 3.0):
            p.submit(10,plan.stage(10),torch.tensor([10.]),[])
            prediction, _, _ = p.take(10, devices[0], timeout=warmup_timeout)
            assert prediction.item() == 10.0
        assert p.rewind_journal is None
        p.enable_playback_rewind_async().result(timeout=3)
        assert p.rewind_journal is not None
        pending=None
        for index in range(10,15):
            if index==target:expected=copy.deepcopy(p.cache)
            p.submit(index,plan.stage(index),torch.tensor([float(index)]),[])
            if index==14 and target==14:
                assert entered.wait(3)
                pending=p.rewind_async(target)
                assert not pending.done()  # Undo queues behind the live forward.
                resume.set();pending.result(timeout=3)
            else:p.take(index,devices[0],timeout=3)
        with pytest.raises(ValueError):p.rewind_async(99).result(timeout=3)
        assert p.thread.is_alive()
        if pending is None:p.rewind_async(target).result(timeout=3)
        assert p.rewind_boundaries()==tuple((i,plan.stage(i).output_frames.start) for i in range(10,target))
        for layer in p.cache:
            for name in ('k','v','k_scale','v_scale'):
                assert torch.equal(p.cache[layer][name].float().cpu(),expected[layer][name].float().cpu())
        p.submit(target,plan.stage(target),torch.tensor([999.]),[])
        got,_,_=p.take(target,devices[0],timeout=3)
        assert got.item()==999.
        assert set(calls)=={p.thread.ident}
    finally:p.close_run()


def test_explicit_device_journal_avoids_host_staging(monkeypatch):
    from liveact_experiments.playback_rewind import journal
    monkeypatch.setenv('LIVEACT_PLAYBACK_REWIND_JOURNAL_HOST','0')
    monkeypatch.setenv('LIVEACT_PLAYBACK_REWIND_JOURNAL_MB','8192')
    bank = journal()
    assert not bank.host and bank.max_bytes == 8*1024**3


def test_only_opening_can_reserve_latest_inflight_boundary():
    bank=UndoJournal(max_entries=8,max_bytes=10**7);kv=cache();plan=FlexChunkPlan((1,2,4))
    for index in range(10,13):bank.capture(kv,plan.stage(index),2,{'eligible':True})
    c=Controller(bank,SimpleNamespace(rewind_boundaries=lambda:bank.boundaries()))
    cut=plan.stage(12).output_frames.start
    with pytest.raises(ValueError):c.offer(cut-1,cut)
    offer=c.offer(cut-1,cut,allow_inflight=True)
    assert offer['stage']==12
    job=c.commit(offer['token'],cut-1,mode='opening')
    assert c.take() is job and job.mode=='opening'
