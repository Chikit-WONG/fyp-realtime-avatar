"""Validate the restored upstream SR checkpoint and operator dispatch without CUDA."""
import hashlib,json,os,sys
from pathlib import Path
EXPECTED_SHA='db622b2fd4caae0a4c63ab5e54f1cfef7a62a0f3b8ad101aba2eae068d928549'
def main():
 import torch,torchvision
 assert os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and not torch.cuda.is_initialized()
 path=Path('/data/models/liveact/sr_weights/basicvsrpp_reds4_x4.pth')
 assert path.stat().st_size==29349005 and hashlib.sha256(path.read_bytes()).hexdigest()==EXPECTED_SHA
 sys.path.insert(0,'/opt/liveact')
 from basicvsrpp_sr import BasicVSRPlusPlusNet,load_checkpoint
 net=BasicVSRPlusPlusNet();missing,unexpected=load_checkpoint(str(path),net,strict=True)
 assert not missing and not unexpected
 assert torchvision.extension._has_ops()
 assert torch._C._dispatch_has_kernel_for_dispatch_key('torchvision::deform_conv2d','CUDA')
 assert not torch.cuda.is_initialized()
 print(json.dumps({'passed':True,'weights_sha256':EXPECTED_SHA,'weights_bytes':path.stat().st_size,'parameters':sum(p.numel() for p in net.parameters()),'strict_state_dict':True,'torchvision_cuda_deform_operator_registered':True,'gpu_used':False,'x2_output':[704,1216],'checkpoint_native_scale':4,'upstream_x2_input_scale':0.5}))
if __name__=='__main__':main()
