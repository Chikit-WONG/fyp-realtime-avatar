"""Explicit CPU/model-fixture gateway host, never a production entry."""
import os,sys
from pathlib import Path
assert os.environ.get('R13_CPU_FIXTURE')=='1' and os.environ.get('CUDA_VISIBLE_DEVICES')==''
sys.path.insert(0,'/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261111-r1/payload')
import torch
assert not torch.cuda.is_initialized()
import registered_gateway,uvicorn
uvicorn.run(registered_gateway.app,host='127.0.0.1',port=18507,access_log=False)
