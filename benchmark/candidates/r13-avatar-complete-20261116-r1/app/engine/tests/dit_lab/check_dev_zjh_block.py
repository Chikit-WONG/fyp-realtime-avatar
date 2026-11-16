"""Compare compiled Wan block outputs and KV effects before a fusion deployment."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-root',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(args.source_root))
    base_fp4=load('dev_zjh_base_fp4',args.baseline/'fp4_gemm.py')
    sys.modules['fp4_gemm']=base_fp4
    base=load('model_liveact.dev_zjh_base',args.baseline/'model_liveact/model_memory.py')
    cand_fp4=load('dev_zjh_candidate_fp4',args.candidate/'fp4_gemm.py')
    sys.modules['fp4_gemm']=cand_fp4
    cand=load('model_liveact.dev_zjh_candidate',args.candidate/'model_liveact/model_memory.py')
    torch.manual_seed(42);torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=True;torch.backends.cudnn.allow_tf32=True;torch.backends.cuda.matmul.allow_tf32=True
    torch._dynamo.config.recompile_limit=128
    raw_a=base.WanAttentionBlock('i2v_cross_attn',5120,13824,40).eval().cuda().bfloat16()
    raw_b=cand.WanAttentionBlock('i2v_cross_attn',5120,13824,40).eval().cuda().bfloat16()
    raw_b.load_state_dict(raw_a.state_dict())
    base_fp4.enable_fp4_gemm(raw_a,options=base_fp4.FP4GemmOptions())
    cand_fp4.enable_fp4_gemm(raw_b,options=cand_fp4.FP4GemmOptions())
    rk=torch.randn(1,2340,40,128,device='cuda',dtype=torch.bfloat16);rv=torch.randn_like(rk)
    for raw in (raw_a,raw_b):
        raw.self_attn._speed_ref_k=rk;raw.self_attn._speed_ref_v=rv
    a,b=torch.compile(raw_a,dynamic=False),torch.compile(raw_b,dynamic=False)
    freqs=torch.cat([base.rope_params(1024,44),base.rope_params(1024,42),base.rope_params(1024,42)],dim=1).cuda()
    results=[]
    with torch.inference_mode():
        for valid,start,length,compress,anchor in [(11700,7020,4680,False,True),(17550,12870,4680,False,True),(11700,7020,4680,True,True),(10530,8190,2340,True,True),(9360,8190,1170,True,True),(11700,7020,4680,True,False)]:
            for raw in (raw_a,raw_b):raw.self_attn._speed_anchor_enabled=anchor
            for gate_dtype in (torch.bfloat16,torch.float32):
                for skip_audio in (True,False):
                    x=torch.randn(1,length,5120,device='cuda',dtype=torch.bfloat16)
                    e=torch.randn(1,6,5120,device='cuda',dtype=gate_dtype)*.1
                    context=torch.randn(1,769,5120,device='cuda',dtype=torch.bfloat16)
                    audio=torch.randn(1,15,32,768,device='cuda',dtype=torch.bfloat16)
                    shape=(1,17550,40,128)
                    cache=dict(k=(torch.randn(shape,device='cuda')*16).to(torch.float8_e4m3fn),v=(torch.randn(shape,device='cuda')*16).to(torch.float8_e4m3fn),k_scale=torch.rand(1,17550,40,1,device='cuda')*.1,v_scale=torch.rand(1,17550,40,1,device='cuda')*.1,fp8_kv_cache=True,active_range_fp8=True,offload_cache=False,mean_memory=False,valid_tokens=valid,write_start=start,write_end=start+length,compress_source_tokens=17550)
                    other={k:v.clone() if torch.is_tensor(v) else v for k,v in cache.items()}
                    kw=dict(e=e,seq_lens=torch.tensor([length]),grid_sizes=((length//1170,45,26),),freqs=freqs,context=context,context_lens=None,start_idx=start,end_idx=start+length,update_cache=compress,audio_embedding=audio,skip_audio=skip_audio)
                    expected=a(x,kv_cache=cache,**kw);actual=b(x,kv_cache=other,**kw)
                    row=dict(length=length,valid=valid,compress=compress,anchor=anchor,gate_dtype=str(gate_dtype),skip_audio=skip_audio,output_mismatch=int(torch.count_nonzero(actual!=expected)),max_abs=float((actual-expected).abs().max()),cache={})
                    for key in ('k','v','k_scale','v_scale'):
                        av,bv=cache[key],other[key]
                        if av.dtype==torch.float8_e4m3fn:av,bv=av.view(torch.uint8),bv.view(torch.uint8)
                        row['cache'][key]=int(torch.count_nonzero(av!=bv))
                    results.append(row);print(json.dumps(row),flush=True)
                    args.output.write_text(json.dumps(results,indent=2)+'\n')
                    assert row['output_mismatch']==0 and not any(row['cache'].values()),'block output or KV changed'


if __name__=='__main__':main()
