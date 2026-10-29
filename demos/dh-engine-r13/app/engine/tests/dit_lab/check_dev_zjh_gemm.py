"""Screen upstream fusion kernels against the deployed M256 dispatcher."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import sys

import torch
from lightx2v_kernel.gemm import scaled_nvfp4_quant

MODULES = {}
BASELINE = None


@torch.library.custom_op('dev_zjh_trial::epilogue', mutates_args=())
def epilogue(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
             alpha: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor,
             gate: torch.Tensor, tile: int) -> torch.Tensor:
    out = torch.empty_like(residual)
    MODULES[tile].epilogue(out, residual, a, b, sa, sb, alpha, bias, gate)
    return out


@epilogue.register_fake
def fake_epilogue(a,b,sa,sb,alpha,bias,residual,gate,tile):
    return torch.empty_like(residual)


@torch.library.custom_op('dev_zjh_trial::pair', mutates_args=())
def pair(a: torch.Tensor, b: torch.Tensor, sa: torch.Tensor, sb: torch.Tensor,
         alpha: torch.Tensor, bias: torch.Tensor, tile: int) -> torch.Tensor:
    out = torch.empty((a.shape[0],b.shape[0]),device=a.device,dtype=torch.bfloat16)
    MODULES[tile].pair(out,a,b,sa,sb,alpha,bias)
    return out


@pair.register_fake
def fake_pair(a,b,sa,sb,alpha,bias,tile):
    return a.new_empty((a.shape[0],b.shape[0]),dtype=torch.bfloat16)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    spec.loader.exec_module(mod)
    return mod


def quant(value):
    scale=(2688.0/value.abs().max().clamp(min=1e-5)).float()
    a,sa=scaled_nvfp4_quant(value,scale)
    return a,sa,scale


def measure(fn):
    for _ in range(3): fn()
    torch.cuda.synchronize()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): out=fn()
    return graph,out


def ms(graph):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(30):graph.replay()
    b.record();b.synchronize()
    return a.elapsed_time(b)/30


def compare(base,candidate):
    a,ao=measure(base);b,bo=measure(candidate)
    pairs=[]
    for i in range(9):
        if i%2: bt,at=ms(b),ms(a)
        else:at,bt=ms(a),ms(b)
        pairs.append([at,bt])
    return dict(baseline_ms=statistics.median(x[0] for x in pairs),candidate_ms=statistics.median(x[1] for x in pairs),samples_ms=pairs)


def main():
    global BASELINE
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--m256-helper',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    BASELINE=module('m256_dispatcher',args.m256_helper).cutlass_scaled_nvfp4_mm
    for tile in (128,256):
        MODULES[tile]=module(f'dev_zjh_gemm_m{tile}',args.build/f'm{tile}/dev_zjh_gemm_m{tile}.so')
    torch.manual_seed(42);torch.set_num_threads(4)
    rows=[]
    with torch.inference_mode():
        w,sw,wg=quant(torch.randn(5120,5120,device='cuda',dtype=torch.bfloat16)*.02)
        bias=torch.randn(5120,device='cuda',dtype=torch.bfloat16)*.01
        gate=torch.randn(5120,device='cuda',dtype=torch.bfloat16)*.1
        for m in (1170,2340,4680):
            a,sa,ag=quant(torch.randn(m,5120,device='cuda',dtype=torch.bfloat16))
            alpha=1/(wg*ag)
            residual=torch.randn(m,5120,device='cuda',dtype=torch.bfloat16)
            base=torch.compile(lambda: residual+BASELINE(a,w,sa,sw,alpha,bias)*gate,fullgraph=True)
            expected=base()
            for tile in (128,256):
                candidate=lambda:epilogue(a,w,sa,sw,alpha,bias,residual,gate,tile)
                actual=candidate();torch.cuda.synchronize()
                row=dict(role='epilogue',m=m,tile=tile,mismatch=int(torch.count_nonzero(actual!=expected)),max_abs=float((actual-expected).abs().max()))
                if row['mismatch']==0:row.update(compare(base,candidate))
                rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='samples_ms'}),flush=True)
        # Pair retains independent weight scales; include both baseline activation
        # quantizations and the candidate split+contiguous in the measured chain.
        w2,sw2,wg2=quant(torch.randn(5120,5120,device='cuda',dtype=torch.bfloat16)*.03)
        bias2=torch.randn_like(bias)*.02
        wide_w=torch.cat([w,w2]);wide_s=torch.cat([sw,sw2]);wide_g=torch.cat([wg.expand(5120),wg2.expand(5120)]);wide_bias=torch.cat([bias,bias2])
        for m in (257,512):
            x=torch.randn(m,5120,device='cuda',dtype=torch.bfloat16)
            def baseline():
                a,sa,ag=quant(x);b,sb,bg=quant(x)
                return BASELINE(a,w,sa,sw,1/(wg*ag),bias),BASELINE(b,w2,sb,sw2,1/(wg2*bg),bias2)
            base=torch.compile(baseline,fullgraph=True);expected=base()
            for tile in (128,256):
                def candidate():
                    a,sa,ag=quant(x)
                    out=pair(a,wide_w,sa,wide_s,1/(ag*wide_g),wide_bias,tile)
                    left,right=out.split(5120,dim=1)
                    return left.contiguous(),right.contiguous()
                candidate=torch.compile(candidate,fullgraph=True)
                actual=candidate()
                row=dict(role='cross_kv',m=m,tile=tile,mismatch=sum(int(torch.count_nonzero(a!=b)) for a,b in zip(actual,expected)),max_abs=max(float((a-b).abs().max()) for a,b in zip(actual,expected)))
                if row['mismatch']==0:row.update(compare(base,candidate))
                rows.append(row);print(json.dumps({k:v for k,v in row.items() if k!='samples_ms'}),flush=True)
    args.output.write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
