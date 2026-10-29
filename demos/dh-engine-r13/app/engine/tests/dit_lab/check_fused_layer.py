"""Standalone CUDA contract checks; never run from the gateway process."""
import sys,torch,os,json,importlib.util,statistics
from importlib.machinery import SourceFileLoader
import argparse
from pathlib import Path
parser=argparse.ArgumentParser(description="Compare compiled attention outputs and FP8 cache side effects")
parser.add_argument('--source-root',type=Path,required=True)
parser.add_argument('--baseline',type=Path,required=True)
parser.add_argument('--candidate',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--compress-source-tokens',type=int,default=16380,
                    choices=(16380,17550))
parser.add_argument('--production-cudnn',action='store_true')
args=parser.parse_args()
if args.production_cudnn:
 torch.backends.cudnn.benchmark=True
 torch.backends.cudnn.allow_tf32=True
 torch.backends.cuda.matmul.allow_tf32=True
if args.baseline.resolve()==args.candidate.resolve():
 raise ValueError('baseline and candidate must be separate source files')
sys.path.insert(0,str(args.source_root))
os.environ['LIVEACT_NVFP4_M256']='0'
os.environ['LIVEACT_FUSED_KV_INPUTS']='0'
spec=importlib.util.spec_from_file_location('model_liveact.baseline_check',str(args.baseline),loader=SourceFileLoader('model_liveact.baseline_check',str(args.baseline)));baseline=importlib.util.module_from_spec(spec);sys.modules[spec.name]=baseline;spec.loader.exec_module(baseline)
from fp4_gemm import enable_fp4_gemm,FP4GemmOptions
os.environ['LIVEACT_FUSED_KV_INPUTS']='1'
spec=importlib.util.spec_from_file_location('model_liveact.fused_trial',str(args.candidate));candidate=importlib.util.module_from_spec(spec);sys.modules[spec.name]=candidate;spec.loader.exec_module(candidate)
torch._dynamo.config.cache_size_limit=128
torch._dynamo.config.recompile_limit=128
torch.set_num_threads(4);torch.manual_seed(42);torch.cuda.set_device(0)
a=baseline.WanSelfAttention(5120,40).eval().to(device='cuda',dtype=torch.bfloat16)
b=candidate.WanSelfAttention(5120,40).eval().to(device='cuda',dtype=torch.bfloat16);b.load_state_dict(a.state_dict())
for model in (a,b):
 enable_fp4_gemm(model,options=FP4GemmOptions())
 model._speed_anchor_enabled=True
rk=torch.randn(1,2340,40,128,device='cuda',dtype=torch.bfloat16);rv=torch.randn_like(rk)
for model in (a,b):model._speed_ref_k=rk;model._speed_ref_v=rv
freqs=torch.cat([baseline.rope_params(1024,44),baseline.rope_params(1024,42),baseline.rope_params(1024,42)],dim=1).cuda()
raw_models=(a,b)
a,b=torch.compile(a,dynamic=False),torch.compile(b,dynamic=False)
results=[]
for valid,start,length,compress,anchor in [(11700,7020,4680,False,True),(16380,11700,4680,False,True),(11700,9360,2340,False,True),(12870,8190,4680,False,True),(17550,12870,4680,False,True),(10530,8190,2340,False,True),(9360,8190,1170,False,True),(11700,7020,4680,True,True),(12870,8190,4680,True,True),(11700,7020,4680,False,False)]:
 for model in raw_models:model._speed_anchor_enabled=anchor
 x=torch.randn(1,length,5120,device='cuda',dtype=torch.bfloat16)
 shape=(1,17550,40,128);cache={'k':(torch.randn(shape,device='cuda')*16).to(torch.float8_e4m3fn),'v':(torch.randn(shape,device='cuda')*16).to(torch.float8_e4m3fn),'k_scale':torch.rand(1,17550,40,1,device='cuda')*.1,'v_scale':torch.rand(1,17550,40,1,device='cuda')*.1,'fp8_kv_cache':True,'active_range_fp8':True,'offload_cache':False,'mean_memory':False,'valid_tokens':valid,'write_start':start,'write_end':start+length}
 if compress:cache['compress_source_tokens']=args.compress_source_tokens
 other={k:v.clone() if torch.is_tensor(v) else v for k,v in cache.items()}
 kwargs={'grid_sizes':((length//1170,45,26),),'seq_lens':torch.tensor([length]),'freqs':freqs,'start_idx':start,'end_idx':start+length,'update_cache':compress}
 with torch.inference_mode():
  expected=a(x,kv_cache=cache,**kwargs)[0];actual=b(x,kv_cache=other,**kwargs)[0]
  report={'production_cudnn':args.production_cudnn,'compress':compress,'anchor':anchor,'valid':valid,'start':start,'length':length,'output_mismatch':int(torch.count_nonzero(expected!=actual)),'max_abs':float((expected-actual).abs().max()),'cache':{}}
  for key in ['k','v','k_scale','v_scale']:
   av,bv=cache[key],other[key]
   if av.dtype==torch.float8_e4m3fn:av,bv=av.view(torch.uint8),bv.view(torch.uint8)
   report['cache'][key]=int(torch.count_nonzero(av!=bv))
  print(json.dumps(report),flush=True);results.append(report)
  # Report all correctness failures before any performance claim.
json.dump(results,args.output.open('w'),indent=2)

assert all(x["output_mismatch"]==0 and not any(x["cache"].values()) for x in results), "attention or cache changed"
