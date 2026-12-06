"""Read the actual allocator settings without creating a CUDA context."""
import json,os,time
BASE='backend:native'
REGISTER='backend:native,pinned_use_cuda_host_register:True,pinned_num_register_threads:8'
def inspect():
    import torch
    a=os.environ.get('PYTORCH_ALLOC_CONF');b=os.environ.get('PYTORCH_CUDA_ALLOC_CONF')
    if a not in (BASE,REGISTER) or a!=b:raise RuntimeError('Unexpected allocator environment pair')
    initialized=torch.cuda.is_initialized()
    settings=torch.cuda.memory._snapshot()['allocator_settings']
    expected=(a==REGISTER)
    if settings['pinned_use_cuda_host_register']!=expected:raise RuntimeError('Host-register mode not effective')
    if settings['pinned_num_register_threads']!=(8 if expected else 1):raise RuntimeError('Mapping thread count not effective')
    if torch.cuda.is_initialized()!=initialized:raise RuntimeError('Settings inspection initialized CUDA')
    return dict(passed=True,torch_version=torch.__version__,configuration=a,
                pinned_use_cuda_host_register=settings['pinned_use_cuda_host_register'],
                pinned_num_register_threads=settings['pinned_num_register_threads'],
                cuda_initialized=initialized,epoch=time.time())
if __name__=='__main__':print(json.dumps(inspect(),sort_keys=True))
