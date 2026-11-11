"""Bounded exact paired GPU rollback and pinned-copy timing before model startup."""
import gc,json,os,time
from pathlib import Path
import numpy as np
import pytest,torch
from liveact_experiments.playback_rewind import journal
assert torch.cuda.device_count()==2
assert all(torch.cuda.get_device_capability(i)==(9,0) for i in range(2))
for i in range(2):
 with torch.cuda.device(i):
  bank=journal();assert bank.host and bank.max_entries==8 and bank.max_bytes==32768*1024**2
result=pytest.main(['-q','-p','no:cacheprovider','/opt/liveact/tests/test_playback_rewind.py'])
assert result==0,result
# 1GiB roundtrips; allocation and transfers measured separately. No model FPS inference.
rows=[]
for i in range(2):
 with torch.cuda.device(i):
  source=torch.full((1024**3,),37,dtype=torch.uint8,device='cuda');torch.cuda.synchronize()
  stamp=time.monotonic();host=torch.empty_like(source,device='cpu',pin_memory=True)
  alloc=(time.monotonic()-stamp)*1000
  stamp=time.monotonic();host.copy_(source,non_blocking=True);torch.cuda.synchronize();d2h=(time.monotonic()-stamp)*1000
  source.zero_();torch.cuda.synchronize();stamp=time.monotonic();source.copy_(host,non_blocking=True);torch.cuda.synchronize();h2d=(time.monotonic()-stamp)*1000
  assert bool(torch.all(source==37))
  rows.append(dict(ordinal=i,bytes=source.numel(),pin_allocation_ms=alloc,d2h_ms=d2h,h2d_ms=h2d,exact=True))
  del source,host;gc.collect();torch.cuda.empty_cache()
Path('/state/host-history-gpu-preflight.json').write_text(json.dumps(dict(passed=True,pytest_exit=result,copy_samples=rows,notes='1GiB synthetic copy; not end-to-end latency'),indent=2))
