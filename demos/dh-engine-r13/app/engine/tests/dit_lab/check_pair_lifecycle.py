"""Exercise the streaming step0 packed-weight copy and wide-buffer refresh."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fp4',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    spec=importlib.util.spec_from_file_location('pair_lifecycle_fp4',args.fp4)
    fp4=importlib.util.module_from_spec(spec);sys.modules[spec.name]=fp4;spec.loader.exec_module(fp4)
    torch.manual_seed(42)
    def make(device):
        with torch.cuda.device(device):
            children=[]
            for _ in range(2):
                linear=torch.nn.Linear(5120,5120).to(device=device,dtype=torch.bfloat16)
                child=fp4.FP4Linear(linear,options=fp4.FP4GemmOptions())
                child.materialize_fp4_weight(device)
                children.append(child)
            return fp4.FP4ProjectionPair(*children)
    main_device=torch.device('cuda:0');aux_device=torch.device('cuda:1')
    source=make(main_device);aux=make(aux_device)
    assert not torch.equal(source._wide_weight.cpu(),aux._wide_weight.cpu())
    aux.load_state_dict(source.state_dict(),strict=True)
    for original,copy in zip((source.first,source.second),(aux.first,aux.second)):
        for key in ('_fp4_weight','_fp4_weight_scale','_w_global_scale'):
            setattr(copy,key,getattr(original,key).to(aux_device))
        copy._weight_cache_device=aux_device;copy._last_weight_version=None;copy._fp16_weight_cpu=None;copy._fp16_bias_cpu=None
    with torch.cuda.device(aux_device):
        assert aux._refresh_wide_cache_if_ready()
    checks={}
    for key in ('_wide_weight','_wide_weight_scale','_wide_weight_global','_wide_bias'):
        a,b=getattr(source,key).cpu(),getattr(aux,key).cpu()
        if a.dtype==torch.float8_e4m3fn:a,b=a.view(torch.uint8),b.view(torch.uint8)
        checks[key]=torch.equal(a,b)
    assert all(checks.values())
    results=[]
    with torch.inference_mode():
        for tokens in (257,512):
            x=torch.randn(1,tokens,5120,device=main_device,dtype=torch.bfloat16)
            with torch.cuda.device(main_device):expected=source(x)
            with torch.cuda.device(aux_device):actual=aux(x.to(aux_device))
            exact=all(torch.equal(a.cpu(),b.cpu()) for a,b in zip(expected,actual))
            assert exact
            results.append(dict(tokens=tokens,cross_device_output_exact=exact))
    args.output.write_text(json.dumps(dict(buffers=checks,checks=results),indent=2)+'\n')
    print('streaming packed-weight copy and wide refresh exact on both devices')


if __name__=='__main__':main()
