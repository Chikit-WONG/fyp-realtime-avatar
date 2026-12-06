"""Byte-exact reuse, bounded retained storage, and completed-copy ownership."""
import copy
from types import SimpleNamespace as N
import pytest,torch
from liveact_experiments.playback_rewind import UndoJournal,dirty_ranges

def make(device='cpu'):
 return {i:{'k':torch.randn(1,40,2,4,device=device).to(torch.float8_e4m3fn),
            'v':torch.randn(1,40,2,4,device=device).to(torch.float8_e4m3fn),
            'k_scale':torch.rand(1,40,2,1,device=device),'v_scale':torch.rand(1,40,2,1,device=device),'valid_tokens':2} for i in range(2)}
def stage(i):
 return N(index=i,output_frames=N(start=i*8,end=i*8+8),compress_before=i%2==1,cache_valid_before_latents=24,cache_write_tokens=lambda n:N(start=2+i%6,end=10+i%6))
def mutate(c,s):
 for d in c.values():
  for n in ('k','v','k_scale','v_scale'):
   for a,b in dirty_ranges(s,1):d[n][:,a:b].copy_(torch.full(d[n][:,a:b].shape,s.index%10,device=d[n].device).to(d[n].dtype))
  d['valid_tokens']=s.index

def exercise(device='cpu',cap=24000):
 c=make(device);j=UndoJournal(max_entries=4,max_bytes=cap,host=True,host_pool_bytes=12000,history_frames=128);snaps={};reuse=0
 ptr={(k,n):v.data_ptr() for k,d in c.items() for n,v in d.items() if torch.is_tensor(v)}
 for i in range(45):
  snaps[i]=copy.deepcopy(c);s=stage(i);assert j.capture(c,s,1,{'i':i});mutate(c,s)
  assert j.bytes+j.host_pool_bytes<=j.max_bytes and j.host_pool_bytes<=j.host_pool_cap
  reuse+=j.last_capture_stats['pool_reused_bytes']
 assert reuse>0
 target=min(j.entries);j.restore(c,target)
 for k,d in c.items():
  for n,v in d.items():
   if torch.is_tensor(v):assert v.data_ptr()==ptr[k,n] and torch.equal(v.view(torch.uint8),snaps[target][k][n].view(torch.uint8))
   else:assert v==snaps[target][k][n]
 assert j.bytes==0 and not j.entries and j.host_pool_bytes>0
 if str(device).startswith('cuda'):
  assert torch.cuda.current_stream().query()
  assert all(t.is_pinned() and not t.is_cuda for t in j.host_pool)
 j.clear();assert j.bytes==j.host_pool_bytes==0 and not j.host_pool

@pytest.mark.parametrize('cap',[16000,24000,48000])
def test_exact_reuse_and_combined_byte_ceiling(cap):exercise(cap=cap)

def test_zero_pool_preserves_legacy_capture_storage():
 c=make();j=UndoJournal(max_entries=2,max_bytes=24000)
 for i in range(8):j.capture(c,stage(i),1)
 assert j.host_pool_bytes==0 and j.host_pool_cap==0

def test_reuse_waits_before_buffer_becomes_visible():
 c=make();j=UndoJournal(max_entries=1,max_bytes=24000,host_pool_bytes=12000)
 j.capture(c,stage(0),1);old=j.entries[0];addresses={t.data_ptr() for v in old.values.values() for t in v};seen=[]
 class Event:
  def synchronize(self):
   assert all(t.data_ptr() not in addresses for t in j.host_pool);seen.append(True)
 old.event=Event();j.capture(c,stage(2),1)
 assert seen and j.last_capture_stats['pool_reused_bytes']>0

def test_clear_drops_scene_storage_after_wait():
 c=make();j=UndoJournal(max_entries=1,max_bytes=24000,host_pool_bytes=12000)
 j.capture(c,stage(0),1);j.capture(c,stage(1),1);j.clear()
 assert not j.entries and not j.host_pool and j.bytes+j.host_pool_bytes==0

def test_shape_and_dtype_mismatch_cannot_reuse_alias():
 j=UndoJournal(host_pool_bytes=1000,max_bytes=1000)
 a=torch.zeros(1,3,dtype=torch.float32);j.host_pool=[a];j.host_pool_bytes=12
 b,reused=j._host_snapshot_storage(torch.ones(1,3,dtype=torch.uint8));assert not reused and b.dtype==torch.uint8
 b,reused=j._host_snapshot_storage(torch.ones(1,4));assert not reused and b.shape==(1,4)
 b,reused=j._host_snapshot_storage(torch.ones(1,3));assert reused and b.data_ptr()==a.data_ptr()

@pytest.mark.parametrize('bad',[-1,True,1.5,'1024'])
def test_invalid_pool_setting(bad):
 with pytest.raises(ValueError):UndoJournal(host_pool_bytes=bad)

def test_oversize_capture_clears_history_and_pool():
 c=make();j=UndoJournal(max_entries=1,max_bytes=24000,host_pool_bytes=12000)
 j.capture(c,stage(0),1);j.capture(c,stage(1),1);j.max_bytes=1
 assert not j.capture(c,stage(2),1);assert j.bytes+j.host_pool_bytes==0

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires the two allocated renderer GPUs')
@pytest.mark.parametrize('device_index',[0,1])
def test_owner_cuda_to_pinned_reuse_byte_exact(device_index):
 with torch.cuda.device(device_index):exercise('cuda:'+str(device_index))
