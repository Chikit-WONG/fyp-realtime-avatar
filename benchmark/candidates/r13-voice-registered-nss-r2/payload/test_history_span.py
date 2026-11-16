"""Source-time retention and exact byte restoration with bounded history."""
import copy,random
from types import SimpleNamespace as N
import pytest,torch
from liveact_experiments.playback_rewind import UndoJournal,Controller,dirty_ranges

def st(i,start,frames):
 return N(index=i,output_frames=N(start=start,end=start+frames),compress_before=(i%3==1),cache_valid_before_latents=24,cache_write_tokens=lambda n:N(start=2+i%8,end=10+i%8))
def cache():
 return {0:{'k':torch.randn(1,40,2,2).to(torch.float8_e4m3fn),'v':torch.randn(1,40,2,2).to(torch.float8_e4m3fn),'k_scale':torch.rand(1,40,2,1),'v_scale':torch.rand(1,40,2,1),'valid_tokens':10}}
def mutate(c,s):
 for d in c.values():
  for n in ('k','v','k_scale','v_scale'):
   for a,b in dirty_ranges(s,1):d[n][:,a:b].copy_(torch.full(d[n][:,a:b].shape,float(s.index%16)).to(d[n].dtype))
  d['valid_tokens']=s.index;d['active_range_fp8']=(2,16)
def exact(c,want):
 assert c.keys()==want.keys()
 for key in c:
  assert c[key].keys()==want[key].keys()
  for n,v in c[key].items():
   if torch.is_tensor(v):assert torch.equal(v.view(torch.uint8),want[key][n].view(torch.uint8))
   else:assert v==want[key][n]
def new(**kw):
 return UndoJournal(max_entries=32,max_bytes=1000000,history_frames=128,**kw)
@pytest.mark.parametrize('frames',[4,8,16])
def test_equal_source_time_not_equal_stage_count(frames):
 c=cache();j=new();snap={};frame=0
 for i in range(64):
  snap[i]=copy.deepcopy(c);s=st(i,frame,frames);j.capture(c,s,1,dict(stage=i));mutate(c,s);frame+=frames
  oldest=next(iter(j.entries.values())).first_frame
  assert min(frame,128)<=frame-oldest<128+frames
  assert len(j.entries)<=32 and j.bytes<=j.max_bytes
 target=min(j.entries);ptr={n:v.data_ptr() for n,v in c[0].items() if torch.is_tensor(v)}
 j.restore(c,target);exact(c,snap[target]);assert all(c[0][n].data_ptr()==v for n,v in ptr.items())
@pytest.mark.parametrize('seed',range(12))
def test_variable_native_bursts_restore_full_fp8_and_scales(seed):
 rng=random.Random(seed);c=cache();j=new();snap={};frame=0
 for i in range(120):
  frames=rng.choice([4,8,16]);s=st(i,frame,frames);snap[i]=copy.deepcopy(c)
  j.capture(c,s,1,dict(stage=i));mutate(c,s);frame+=frames
  span=frame-next(iter(j.entries.values())).first_frame
  assert span>=min(frame,128) and span<144 and len(j.entries)<=32
 target=rng.choice(list(j.entries));assert j.restore(c,target)==dict(stage=target);exact(c,snap[target])
 # Replaying from the same stage after undo must remain a contiguous journal.
 frame2=st(target,0,8);j.capture(c,frame2,1,dict(stage=target))
 assert list(j.entries)==list(range(min(j.entries),target+1))
def test_eight_entry_producer_race_reproduced_and_horizon_retains_it():
 for horizon in (False,True):
  main=new() if horizon else UndoJournal(max_entries=8,max_bytes=1000000)
  prod=new() if horizon else UndoJournal(max_entries=8,max_bytes=1000000)
  cm,cp=cache(),cache();snap=None
  for i in range(935,943):
   s=st(i,7665+(i-935)*8,8)
   if i==935:snap=copy.deepcopy(cp)
   for j,c in ((main,cm),(prod,cp)):j.capture(c,s,1,{'eligible':True});mutate(c,s)
  producer=N(rewind_boundaries=prod.boundaries);ctl=Controller(main,producer)
  offer=ctl.offer(7655,7665,allow_inflight=True)
  req=ctl.commit(offer['token'],7654,interrupt_restart=True)
  # Producer owns one already-enqueued future stage before its rewind command.
  s=st(943,7729,8);prod.capture(cp,s,1,{'eligible':True});mutate(cp,s)
  if horizon:
   prod.restore(cp,req.stage);exact(cp,snap)
  else:
   before=copy.deepcopy(cp)
   with pytest.raises(ValueError,match='no longer resident'):prod.restore(cp,req.stage)
   exact(cp,before)
def test_memory_ceiling_can_shorten_horizon_but_never_overruns():
 c=cache();probe=new();probe.capture(c,st(0,0,8),1);limit=probe.bytes*2
 j=UndoJournal(max_entries=32,max_bytes=limit,history_frames=128)
 for i in range(40):
  j.capture(c,st(i,i*8,8),1);mutate(c,st(i,i*8,8));assert j.bytes<=limit
 assert j.evictions['bytes']>0
 before=copy.deepcopy(c)
 with pytest.raises(ValueError):j.restore(c,0)
 exact(c,before)
def test_legacy_default_count_unchanged():
 c=cache();j=UndoJournal(max_bytes=1000000)
 for i in range(20):j.capture(c,st(i,i*8,8),1)
 assert len(j.entries)==8 and j.history_frames is None
def test_hard_entry_ceiling_remains():
 c=cache();j=UndoJournal(max_entries=3,max_bytes=1000000,history_frames=128)
 for i in range(20):j.capture(c,st(i,i*8,8),1)
 assert len(j.entries)==3 and j.evictions['entries']>0
@pytest.mark.parametrize('bad',[0,-1,True,1.5,'128'])
def test_invalid_horizon_rejected(bad):
 with pytest.raises(ValueError):UndoJournal(history_frames=bad)
def test_scene_clear_still_discards_everything():
 c=cache();j=new()
 for i in range(4):j.capture(c,st(i,i*8,8),1)
 j.clear();assert not j.entries and j.bytes==0
 with pytest.raises(ValueError):j.restore(c,1)
def test_played_prefix_reservation_still_rejected():
 c=cache();j=new()
 for i in range(4):j.capture(c,st(i,i*8,8),1,{'eligible':True})
 ctl=Controller(j);offer=ctl.offer(8,16,allow_inflight=True)
 with pytest.raises(ValueError,match='playback crossed'):ctl.commit(offer['token'],16)

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires the two allocated renderer GPUs')
@pytest.mark.parametrize('device_index',[0,1])
def test_real_gpu_history_horizon_and_exact_owned_restore(device_index):
 with torch.cuda.device(device_index):
  c=cache()
  for layer in c.values():
   for name,value in layer.items():
    if torch.is_tensor(value):layer[name]=value.to('cuda:'+str(device_index))
  j=new(host=False,device_cap=1000000,device_headroom=0);snap={}
  for i in range(40):
   snap[i]=copy.deepcopy(c);s=st(i,i*8,8);j.capture(c,s,1,{'eligible':True});mutate(c,s)
  assert len(j.entries)==16 and j.bytes<=j.max_bytes
  target=min(j.entries);j.restore(c,target);assert torch.cuda.current_stream().query()
  exact(c,snap[target]);assert j.last_restore_stats['host_read_bytes']==0
