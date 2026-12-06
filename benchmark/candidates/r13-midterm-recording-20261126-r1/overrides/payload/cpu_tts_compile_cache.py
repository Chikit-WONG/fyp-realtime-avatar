"""Actual installed Triton cold/hot compilation with an explicit target; no GPU launch."""
import hashlib,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import compile_cache as cache
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
proof=cache.verify_container('admission','voxcpm-omni')
entry=(cache.c.APP/'deploy/entrypoints/voxcpm-omni.sh').read_text()
for key,leaf in [('TRITON_CACHE_DIR','triton'),('TORCHINDUCTOR_CACHE_DIR','torchinductor'),('VLLM_CACHE_ROOT','vllm')]:
    line='export '+key+'="${'+key+':-$cache/'+leaf+'}"'
    assert line in entry and not os.environ.get(key)
    os.environ[key]='/runtime-cache/voxcpm-omni/'+leaf
import torch,triton,triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
assert not torch.cuda.is_initialized()

@triton.jit
def storage_probe(X,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    i=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    x=tl.load(X+i,i<N,other=0)
    tl.store(Y+i,x+1,i<N)

source=ASTSource(storage_probe,signature={'X':'*fp32','Y':'*fp32','N':'constexpr','BLOCK':'constexpr'},
                 constexprs={'N':128,'BLOCK':128})
target=GPUTarget('cuda',90,32)
cold=triton.compile(source,target=target)
hot=triton.compile(source,target=target)
assert cold.kernel==hot.kernel and cold.metadata==hot.metadata
assert cold.module is None and hot.module is None and cold.function is None and hot.function is None
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,actual_cold_and_hot_compile=True,explicit_target='cuda-sm90-warp32',
   kernel_sha256=hashlib.sha256(cold.kernel).hexdigest(),kernel_bytes=len(cold.kernel),
   kernel_launched=False,cuda_initialized=False,models_loaded=False,compile_cache=proof,
   role='voxcpm-omni',exact_original_entrypoint_cache_defaults=True,triton_version=triton.__version__,torch_version=torch.__version__)))
