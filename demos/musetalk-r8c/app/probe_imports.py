"""Actual empty-mask dependency/class-import gate; never construct models."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',type=Path,required=True);p.add_argument('--model-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--rehash',action='store_true');a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('Explicit empty CUDA mask required')
    if not (Path(sys.prefix)/'conda-meta/history').is_file():raise ValueError('Actual Conda prefix required')
    if a.out.exists():raise ValueError('Preserve previous CPU import evidence')
    os.environ.pop('FYP_MUSE_CONFIG',None);os.environ['FYP_MUSE_ALLOW_LOAD']='0'
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from muse_core.preflight import inspect
    proof=inspect(a.model_root,a.source_root,rehash=a.rehash,imports=True)
    names=('fastapi','uvicorn','httpx','anyio','r8_engine','r8_state','r8_protocol','r8_server','planner.dialogue','planner.warmup','muse_core.adapter')
    imported=[importlib.import_module(name) for name in names]
    import torch
    import r8_server
    if torch.cuda.is_initialized() or r8_server.app.state.engine is not None:raise ValueError('CPU probe unexpectedly initialized an engine or CUDA')
    proof.update(passed=True,r8_imports=list(names),real_model_loaded=False,torch_cuda_initialized=False,
        unconfigured_app_engine_is_none=True,scope='Actual CPU imports and source/cache validation, not GPU/model/browser/E2E acceptance')
    a.out.write_text(json.dumps(proof,indent=2)+'\n',encoding='utf8',newline='\n');print(json.dumps({'passed':True,'gpu_used':False,'out':str(a.out)}))


if __name__=='__main__':main()
