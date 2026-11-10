"""Whole-cache byte equality and bounded GPU/host history selection."""
import copy
from types import SimpleNamespace as N
import pytest
import torch
from liveact_experiments.playback_rewind import UndoJournal,device_storage_allowed,dirty_ranges

@pytest.mark.parametrize('size,resident,free,cap,headroom,want',[
 (10,20,30,30,20,True),(11,20,30,30,20,False),
 (10,20,29,30,20,False),(1,30,100,30,10,False),
 (0,0,10,0,10,True),(10,0,10,20,0,True)])
def test_memory_policy_boundaries(size,resident,free,cap,headroom,want):
    assert device_storage_allowed(size,resident,free,cap=cap,headroom=headroom)==want

@pytest.mark.parametrize('args',[(-1,0,10),(1,-1,10),(1,0,-1)])
def test_invalid_memory_estimates_fail(args):
    with pytest.raises(ValueError):device_storage_allowed(*args)


def stage(i):
    return N(index=i,output_frames=N(start=i*8),compress_before=i%2==1,
        cache_valid_before_latents=32,cache_write_tokens=lambda n:N(start=2+i,end=27+i))


def make_cache(device):
    return {i:{'k':torch.randn(1,40,2,4,device=device).to(torch.float8_e4m3fn),
               'v':torch.randn(1,40,2,4,device=device).to(torch.float8_e4m3fn),
               'k_scale':torch.rand(1,40,2,1,device=device),
               'v_scale':torch.rand(1,40,2,1,device=device),
               'valid_tokens':4,'write_start':0,'write_end':0} for i in range(2)}


def exercise(device,mixed=False,force_fallback=False):
    c=make_cache(device);want=copy.deepcopy(c)
    ptr={(i,n):t.data_ptr() for i,d in c.items() for n,t in d.items() if torch.is_tensor(t)}
    j=UndoJournal(max_bytes=1000000,host=False,device_cap=0 if force_fallback else 1<<20,device_headroom=0)
    for i in range(6):
        if mixed:j.device_cap=0 if i%2 else 1<<20
        st=stage(i);assert j.capture(c,st,1,metadata={'index':i})
        for d in c.values():
            for n,t in d.items():
                if torch.is_tensor(t):
                    for a,b in dirty_ranges(st,1):t[:,a:b].copy_(torch.full(t[:,a:b].shape,i+1,device=device).to(t.dtype))
            d['valid_tokens']+=1;d['active_range_fp8']=(i,i+3)
    gpu_bytes=sum(t.numel()*t.element_size() for e in j.entries.values() for parts in e.values.values() for t in parts if t.is_cuda)
    if str(device).startswith('cuda'):
        if force_fallback:assert gpu_bytes==0 and j.host_fallback_count==6
        elif mixed:assert gpu_bytes>0 and j.host_fallback_count==3 and j.device_capture_count==3
        else:assert gpu_bytes==j.bytes and j.device_capture_count==6 and j.host_fallback_count==0
        assert all(t.is_cuda or t.is_pinned() for e in j.entries.values() for parts in e.values.values() for t in parts)
    assert j.restore(c,0)=={'index':0}
    if str(device).startswith('cuda'):assert torch.cuda.current_stream().query()
    for i,d in c.items():
        assert d.keys()==want[i].keys()
        for n,t in d.items():
            if torch.is_tensor(t):
                assert t.data_ptr()==ptr[i,n]
                assert torch.equal(t.view(torch.uint8),want[i][n].view(torch.uint8))
            else:assert t==want[i][n]
    assert not j.entries and j.bytes==0
    assert j.last_restore_stats['host_read_bytes']+j.last_restore_stats['device_read_bytes']==j.last_restore_stats['copied_bytes']
    j.clear();assert not j.entries and j.bytes==0


def test_device_preferred_still_works_without_cuda():exercise('cpu')

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires allocated two H100 renderer GPUs')
@pytest.mark.parametrize('index',[0,1])
@pytest.mark.parametrize('mode',['device','mixed','fallback'])
def test_real_gpu_and_mixed_snapshots_restore_all_fp8_bytes(index,mode):
    with torch.cuda.device(index):exercise('cuda:'+str(index),mixed=mode=='mixed',force_fallback=mode=='fallback')
