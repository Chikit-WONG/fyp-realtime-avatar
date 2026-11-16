"""Actual installed PyTorch setting + exact pinned transfers on both owned GPUs."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pytest,torch
from allocator_probe import inspect

def test_actual_allocator_settings():
    assert inspect()['passed']

@pytest.mark.parametrize('ordinal',[0,1])
def test_actual_pinned_exact_transfers(ordinal):
    if not torch.cuda.is_available() or torch.cuda.device_count()<2:pytest.skip('requires two allocated owner GPUs')
    # No model state is touched. Validate real pinned storage and completion on its owner.
    with torch.cuda.device(ordinal):
        host=torch.arange(1024*1024,dtype=torch.int64,pin_memory=True)
        assert host.is_pinned()
        device=host.to(device='cuda:'+str(ordinal),non_blocking=True)
        out=torch.empty_like(host,pin_memory=True)
        out.copy_(device,non_blocking=True)
        torch.cuda.current_stream(ordinal).synchronize()
        assert torch.equal(host,out)
        assert inspect()['passed']
