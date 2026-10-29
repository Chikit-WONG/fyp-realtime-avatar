"""Build the guarded Sage V preprocessor before starting a worker."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    os.environ.setdefault('MAX_JOBS','1')
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST','12.0')
    load(name='liveact_sage_v_fusion_sm120',sources=[str(args.source.resolve())],
         extra_cuda_cflags=['-O3','-std=c++17','-U__CUDA_NO_HALF_OPERATORS__',
                            '-U__CUDA_NO_HALF_CONVERSIONS__','--use_fast_math',
                            '-gencode=arch=compute_120,code=sm_120'],
         extra_cflags=['-O3','-std=c++17'],build_directory=str(args.output.resolve()),verbose=True)
    library=args.output/'liveact_sage_v_fusion_sm120.so'
    report=dict(torch=torch.__version__,torch_cuda=torch.version.cuda,
                source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(),
                library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    (args.output/'build-report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
