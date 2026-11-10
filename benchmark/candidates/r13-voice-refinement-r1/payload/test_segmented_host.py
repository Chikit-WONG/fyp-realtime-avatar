"""Exact KV/scales under variable snapshot sizes, bounded reuse, and owner fences."""
import copy,random
from types import SimpleNamespace as N
import pytest,torch
from liveact_experiments.playback_rewind import UndoJournal,dirty_ranges,host_snapshot_ranges,journal


def cache(device='cpu'):
    return {i:{'k':torch.randn(1,48,2,4,device=device).to(torch.float8_e4m3fn),
               'v':torch.randn(1,48,2,4,device=device).to(torch.float8_e4m3fn),
               'k_scale':torch.rand(1,48,2,1,device=device),
               'v_scale':torch.rand(1,48,2,1,device=device),'valid_tokens':2} for i in range(2)}


def stage(i,n=14,start=0,compress=False):
    return N(index=i,output_frames=N(start=i*16,end=i*16+16),compress_before=compress,
             cache_valid_before_latents=24,cache_write_tokens=lambda frame:N(start=start,end=start+n))


def mutate(c,s):
    for layer in c.values():
        for name in ('k','v','k_scale','v_scale'):
            for a,b in dirty_ranges(s,1):layer[name][:,a:b].copy_(torch.full_like(layer[name][:,a:b],(s.index%7)+1))
        layer['valid_tokens']=s.index+3


def equal(c,expected):
    for key,layer in c.items():
        for name,t in layer.items():
            if torch.is_tensor(t):assert torch.equal(t.view(torch.uint8),expected[key][name].view(torch.uint8)),(key,name)
            else:assert t==expected[key][name]


@pytest.mark.parametrize('width',[1,2,3,7])
@pytest.mark.parametrize('frame',[1,2,5])
def test_partition_preserves_exact_mutation_union(width,frame):
    ranges=((1,10),(17,38))
    pieces=host_snapshot_ranges(ranges,frame,width)
    assert [i for a,b in pieces for i in range(a,b)]==[i for a,b in ranges for i in range(a,b)]
    assert max(b-a for a,b in pieces)<=width*frame


@pytest.mark.parametrize('bad',[-1,True,1.5,'2'])
def test_invalid_segment_configuration(bad):
    with pytest.raises(ValueError):UndoJournal(host_segment_latents=bad)


def test_legacy_default_and_production_factory(monkeypatch):
    assert UndoJournal().host_segment_latents==0
    monkeypatch.setenv('LIVEACT_PLAYBACK_REWIND_JOURNAL_MB','32768')
    j=journal();assert j.host_segment_latents==2 and j.max_entries==32 and j.history_frames==128
    assert j.host_pool_cap==8*1024**3 and j.device_cap==16*1024**3 and j.device_headroom==10*1024**3


def test_actual_shape_ratio_counterexample_reuses_without_new_storage():
    # GPU trace: two14-latent buffers idle when18-latent fallback allocates anew.
    # This CPU replay scales tensor sizes; it is a pool-shape reproducer, not GPU timing.
    outcomes={}
    for segment in (0,2):
        c=cache();j=UndoJournal(max_entries=8,max_bytes=24000,host_pool_bytes=12000,host_segment_latents=segment)
        initial=copy.deepcopy(c)
        for i in range(2):j.capture(c,stage(i,14),1);mutate(c,stage(i,14))
        j.restore(c,0);equal(c,initial)
        assert j.host_pool_bytes>0
        assert j.capture(c,stage(2,18),1)
        outcomes[segment]=j.last_capture_stats
        mutate(c,stage(2,18));j.restore(c,2);equal(c,initial)
    assert outcomes[0]['new_host_bytes']>0
    assert outcomes[2]['new_host_bytes']==0 and outcomes[2]['pool_reused_bytes']==outcomes[2]['size']


@pytest.mark.parametrize('cap',[1600,3200,6400])
def test_random_variable_ranges_restore_exact_and_remain_bounded(cap):
    rng=random.Random(800074);c=cache();j=UndoJournal(max_entries=9,max_bytes=cap,host_pool_bytes=1200,host_segment_latents=2,history_frames=128)
    ptr={(k,n):v.data_ptr() for k,d in c.items() for n,v in d.items() if torch.is_tensor(v)}
    snapshots={}
    for i in range(90):
        n=rng.choice([1,2,4,8,14,18]);start=rng.randrange(0,9);s=stage(i,n,start,compress=(i%3==0))
        snapshots[i]=copy.deepcopy(c);assert j.capture(c,s,1);mutate(c,s)
        assert j.bytes+j.host_pool_bytes<=cap and j.host_pool_bytes<=j.host_pool_cap
        assert j.bytes==sum(e.bytes for e in j.entries.values())
        assert j.bytes==sum(t.numel()*t.element_size() for e in j.entries.values() for ps in e.values.values() for t in ps)
        for e in j.entries.values():
            parts=[t for ps in e.values.values() for t in ps];assert len({t.data_ptr() for t in parts})==len(parts)
        if i%13==12:
            target=min(j.entries);j.restore(c,target);equal(c,snapshots[target])
    target=min(j.entries);j.restore(c,target);equal(c,snapshots[target])
    assert all(c[k][n].data_ptr()==ptr[k,n] for k,n in ptr)
    j.clear();assert j.bytes==j.host_pool_bytes==0 and not j.entries and not j.host_pool


def test_fence_before_segment_recycling_and_clear():
    c=cache();j=UndoJournal(max_entries=1,max_bytes=24000,host_pool_bytes=12000,host_segment_latents=2)
    j.capture(c,stage(0),1);e=j.entries[0];ptr={t.data_ptr() for ps in e.values.values() for t in ps};seen=[]
    class Fence:
        def synchronize(self):
            assert not any(t.data_ptr() in ptr for t in j.host_pool);seen.append('wait')
    e.event=Fence();j.capture(c,stage(1,18),1);assert seen
    assert j.last_capture_stats['pool_reused_bytes']>0
    j.entries[1].event=N(synchronize=lambda:seen.append('clear'))
    j.clear();assert seen[-1]=='clear' and j.bytes+j.host_pool_bytes==0


def test_missing_history_fails_before_any_cache_write():
    c=cache();j=UndoJournal(max_entries=1,max_bytes=24000,host_pool_bytes=12000,host_segment_latents=2)
    for i in range(3):j.capture(c,stage(i),1);mutate(c,stage(i))
    before=copy.deepcopy(c)
    with pytest.raises((ValueError,KeyError,RuntimeError)):j.restore(c,0)
    equal(c,before)


@pytest.mark.parametrize('ordinal',[0,1])
def test_two_owner_gpu_segment_copies_and_restore(ordinal):
    if not torch.cuda.is_available() or torch.cuda.device_count()<2:pytest.skip('requires the two allocated owner GPUs')
    with torch.cuda.device(ordinal):
        c=cache('cuda:'+str(ordinal));j=UndoJournal(max_entries=2,max_bytes=24000,host=True,host_pool_bytes=12000,host_segment_latents=2)
        snapshots={}
        for i in range(12):
            snapshots[i]=copy.deepcopy(c);s=stage(i,14 if i%2==0 else 18,compress=(i%3==0));assert j.capture(c,s,1);mutate(c,s)
        target=min(j.entries);j.restore(c,target);equal(c,snapshots[target])
        assert torch.cuda.current_stream().query()
        assert j.host_pool and all(t.is_pinned() and not t.is_cuda for t in j.host_pool)
        assert j.last_capture_stats['owner_device']=='cuda:'+str(ordinal)
        assert j.bytes+j.host_pool_bytes<=j.max_bytes
        j.clear()
