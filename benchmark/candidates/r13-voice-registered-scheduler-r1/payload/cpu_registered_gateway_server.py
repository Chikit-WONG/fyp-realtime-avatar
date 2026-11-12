"""Actual gateway.main under explicit CPU scheduler/qualification fixtures."""
from pathlib import Path
from unittest.mock import patch
import os,sys
assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert os.environ.get('R13_CPU_NO_REAL_SLURM')=='1'
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'payload'));sys.path.insert(0,'/app')
import torch
assert not torch.cuda.is_initialized()
import registered_gateway
from cpu_startup_fixture import startup_context,dump
job=os.environ['R13_CPU_FIXTURE_JOB'];assert job in ('999913','999914')
with startup_context(ROOT,ROOT/'state'/job/'gateway-entry-fixture',job=job) as fixture:
    actual_run=registered_gateway.uvicorn.run
    def started(*args,**kwargs):
        dump(ROOT/'state'/job/'gateway-main-startup.json',dict(actual_main_executed=True,actual_Uvicorn_started_next=True,
            scheduler_source_and_qualification_are_explicit_fixtures=True,events=fixture['events'],real_Slurm_job=False,GPU_used=False))
        return actual_run(*args,**kwargs)
    with patch.object(registered_gateway.uvicorn,'run',started):registered_gateway.main()
assert not torch.cuda.is_initialized()
