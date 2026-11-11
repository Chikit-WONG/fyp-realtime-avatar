"""Exact pageable fallback and transfer completion under the original byte bounds."""
import copy, inspect
from types import SimpleNamespace as N
import pytest, torch
import liveact_experiments.playback_rewind as mod
from test_host_pool import make,stage,mutate

@pytest.mark.parametrize('bad',[0,1,None,'false',[],{}])
def test_pageable_mode_requires_boolean(bad):
 with pytest.raises(ValueError):mod.UndoJournal(host_pin_memory=bad)

def test_default_direct_constructor_remains_pinned():
 assert mod.UndoJournal().host_pin_memory is True

def test_pageable_pool_allocation_does_not_request_pinning(monkeypatch):
 real=torch.empty_like;calls=[]
 def allocate(source,**kw):calls.append(kw);return real(source,**kw)
 monkeypatch.setattr(torch,'empty_like',allocate)
 j=mod.UndoJournal(host_pool_bytes=1000,host_pin_memory=False)
 x,reused=j._host_snapshot_storage(torch.zeros(1,3))
 assert not reused and calls==[dict(device='cpu',pin_memory=False)]
 assert x.device.type=='cpu' and not x.is_pinned()

@pytest.mark.parametrize('cap',[16000,24000,48000])
def test_pageable_reuse_exact_and_budget(cap):exercise('cpu',cap)

def exercise(device,cap=24000):
 c=make(device);j=mod.UndoJournal(max_entries=4,max_bytes=cap,host=True,host_pool_bytes=12000,history_frames=128,host_pin_memory=False)
 snaps={};reuse=0;addresses={(k,n):v.data_ptr() for k,d in c.items() for n,v in d.items() if torch.is_tensor(v)}
 for i in range(45):
  snaps[i]=copy.deepcopy(c);s=stage(i);assert j.capture(c,s,1,{'i':i});mutate(c,s)
  stats=j.last_capture_stats;assert stats['host_pin_memory'] is False
  assert stats['combined_bytes']==j.bytes+j.host_pool_bytes<=j.max_bytes
  assert all(not t.is_pinned() and not t.is_cuda for e in j.entries.values() for parts in e.values.values() for t in parts)
  reuse+=stats['pool_reused_bytes']
 assert reuse>0
 target=min(j.entries);assert j.restore(c,target)=={'i':target}
 for k,d in c.items():
  for n,v in d.items():
   if torch.is_tensor(v):
    assert v.data_ptr()==addresses[k,n]
    assert torch.equal(v.view(torch.uint8),snaps[target][k][n].view(torch.uint8))
   else:assert v==snaps[target][k][n]
 if str(device).startswith('cuda'):assert torch.cuda.current_stream().query()
 assert j.host_pool_bytes>0 and not j.entries
 j.clear();assert not j.host_pool and j.bytes+j.host_pool_bytes==0

def test_pageable_copy_is_explicitly_blocking_on_capture_and_restore():
 # Boundary behavior, not simply spelling: a fake CUDA source and pageable saved
 # buffer must select synchronous transfer in both actual expressions.
 import ast
 tree=ast.parse(inspect.getsource(mod.UndoJournal));expr=[]
 for node in ast.walk(tree):
  if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='copy_':
   kw=next((k.value for k in node.keywords if k.arg=='non_blocking'),None)
   if kw is not None:expr.append(compile(ast.Expression(kw),'transfer-policy','eval'))
 assert len(expr)==2
 for source_cuda,saved_cuda,pinned in [(True,False,False),(True,False,True),(True,True,False),(False,False,False)]:
  saved=N(is_cuda=saved_cuda,is_pinned=lambda:pinned);tensor=N(is_cuda=source_cuda)
  flags=[eval(code,{},dict(saved=saved,tensor=tensor)) for code in expr]
  if source_cuda and not saved_cuda and not pinned:assert flags==[False,False]
  if not source_cuda:assert flags==[False,False]

def test_missing_history_pageable_rejects_before_mutation():
 c=make();before=copy.deepcopy(c);j=mod.UndoJournal(host_pin_memory=False)
 with pytest.raises(ValueError):j.restore(c,99)
 for k,d in c.items():
  for n,v in d.items():
   if torch.is_tensor(v):assert torch.equal(v.view(torch.uint8),before[k][n].view(torch.uint8))

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires the two allocated renderer GPUs')
@pytest.mark.parametrize('device_index',[0,1])
def test_owner_cuda_pageable_restore_and_reuse_exact(device_index):
 with torch.cuda.device(device_index):exercise('cuda:'+str(device_index))

@pytest.mark.skipif(torch.cuda.device_count()<2,reason='requires the two allocated renderer GPUs')
def test_pageable_and_pinned_pools_cannot_cross_modes():
 with torch.cuda.device(0):
  source=torch.zeros(1,3,device='cuda:0');old=torch.zeros(1,3,pin_memory=True)
  j=mod.UndoJournal(host_pin_memory=False,host_pool_bytes=1000);j.host_pool=[old];j.host_pool_bytes=12
  new,reused=j._host_snapshot_storage(source)
  assert not reused and not new.is_pinned() and new.data_ptr()!=old.data_ptr()
