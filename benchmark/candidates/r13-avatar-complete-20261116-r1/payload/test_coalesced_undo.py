"""Exact whole-cache equivalence, overlap reduction, and validate-before-write."""
import copy, random
from types import SimpleNamespace as N
import pytest
import torch
from liveact_experiments.playback_rewind import UndoJournal, dirty_ranges

def stage(i,left,right,compress=False):
    return N(index=i,output_frames=N(start=i*8),compress_before=compress,
             cache_valid_before_latents=32,
             cache_write_tokens=lambda frame_len:N(start=left,end=right))

def cache(device,dtype):
    return {i:{'k':torch.randn(1,40,2,4,device=device).to(dtype),
               'v':torch.randn(1,40,2,4,device=device).to(dtype),
               'k_scale':torch.rand(1,40,2,1,device=device),
               'v_scale':torch.rand(1,40,2,1,device=device),
               'valid_tokens':4,'write_start':0,'write_end':0}
            for i in range(3)}

def mutate(c,st):
    for layer in c.values():
        for n in ('k','v','k_scale','v_scale'):
            for a,b in dirty_ranges(st,1):
                layer[n][:,a:b].copy_(torch.full(layer[n][:,a:b].shape,float(st.index+1),device=layer[n].device).to(layer[n].dtype))
        layer['valid_tokens']+=1
        layer['active_range_fp8']=(st.index,st.index+3)

def assert_exact(c,want,pointers):
    for k in c:
        assert set(c[k])==set(want[k])
        for n,t in c[k].items():
            if torch.is_tensor(t):
                assert t.data_ptr()==pointers[k,n]
                assert torch.equal(t.view(torch.uint8),want[k][n].view(torch.uint8)),(k,n)
            else:assert t==want[k][n]

@pytest.mark.parametrize('seed',range(20))
@pytest.mark.parametrize('dtype',[torch.float32,torch.float8_e4m3fn])
def test_random_overlaps_restore_exact_full_cache(seed,dtype):
    rng=random.Random(seed);c=cache('cpu',dtype)
    j=UndoJournal(max_entries=8,max_bytes=1000000,host=True)
    target=rng.randrange(0,7);want=None
    pointers={(k,n):v.data_ptr() for k,l in c.items() for n,v in l.items() if torch.is_tensor(v)}
    for i in range(8):
        if i==target:want=copy.deepcopy(c)
        left=rng.randrange(2,26);right=rng.randrange(left+1,40)
        st=stage(i,left,right,i%3==1)
        assert j.capture(c,st,1,metadata=dict(stage=i))
        mutate(c,st)
    assert j.restore(c,target)==dict(stage=target)
    assert_exact(c,want,pointers)
    assert j.last_restore_stats['copied_bytes']<=j.last_restore_stats['legacy_bytes']
    assert list(j.entries)==list(range(target))
    assert j.bytes==sum(e.bytes for e in j.entries.values())

@pytest.mark.parametrize('fault',['gap','shape','dtype','missing_tensor','missing_entry'])
def test_invalid_transaction_does_not_write(fault):
    c=cache('cpu',torch.float32);j=UndoJournal(max_bytes=1000000)
    for i in range(3):
        st=stage(i,2,25,True);j.capture(c,st,1);mutate(c,st)
    if fault=='gap':j.entries.pop(1)
    if fault=='shape':j.entries[2].values[0,'k'][0]=torch.empty(1,1,2,4)
    if fault=='dtype':j.entries[2].values[0,'k'][0]=j.entries[2].values[0,'k'][0].double()
    if fault=='missing_tensor':j.entries[2].values.pop((0,'k_scale'))
    before=copy.deepcopy(c)
    ptr={(k,n):v.data_ptr() for k,l in c.items() for n,v in l.items() if torch.is_tensor(v)}
    with pytest.raises(ValueError):j.restore(c,9 if fault=='missing_entry' else 0)
    assert_exact(c,before,ptr)

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires the allocated two H100 renderer GPUs')
@pytest.mark.parametrize('index',[0,1])
def test_cuda_pinned_exact_async_restore_and_fence(index):
    with torch.cuda.device(index):
        c=cache('cuda:'+str(index),torch.float8_e4m3fn)
        j=UndoJournal(max_bytes=1000000,host=True);want=copy.deepcopy(c)
        ptr={(k,n):v.data_ptr() for k,l in c.items() for n,v in l.items() if torch.is_tensor(v)}
        for i in range(8):
            st=stage(i,2,25,True);assert j.capture(c,st,1);mutate(c,st)
        assert all(t.is_pinned() for e in j.entries.values() for parts in e.values.values() for t in parts)
        j.restore(c,0)
        assert torch.cuda.current_stream().query(),'restore acknowledged before copies finished'
        assert_exact(c,want,ptr)
        assert j.last_restore_stats['copied_bytes']*8==j.last_restore_stats['legacy_bytes']
