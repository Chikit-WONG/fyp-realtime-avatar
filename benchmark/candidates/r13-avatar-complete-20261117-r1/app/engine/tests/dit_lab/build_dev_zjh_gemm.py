"""Build upstream epilogue and pair kernels in isolation; never install a package."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch
from torch.utils.cpp_extension import load


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--patches', type=Path, required=True)
    p.add_argument('--cutlass', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    source = args.output / 'source'
    shutil.copytree(args.source, source, ignore=shutil.ignore_patterns('build', '.git', '__pycache__'))
    for name in ('lightx2v_nvfp4_attention_epilogue.patch', 'lightx2v_nvfp4_multi_projection.patch'):
        with (args.patches / name).open() as patch:
            subprocess.run(['patch', '-p1', '-d', str(source)], stdin=patch, check=True)
    original = (source / 'csrc/gemm/nvfp4_scaled_mm_kernels_sm120.cu').read_text()
    os.environ.setdefault('MAX_JOBS', '1')
    reports = []
    for tile in (128, 256):
        folder = args.output / f'm{tile}'
        folder.mkdir()
        text = original if tile == 128 else original.replace('Shape<_128,_128,_128>', 'Shape<_256,_128,_128>')
        text += '''
#include <torch/extension.h>
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
 m.def("epilogue", &cutlass_scaled_nvfp4_mm_gate_residual_sm120);
 m.def("pair", &cutlass_scaled_nvfp4_mm_per_col_alpha_sm120);
}
'''
        cu = folder / 'trial.cu'
        cu.write_text(text)
        started = time.monotonic()
        load(name=f'dev_zjh_gemm_m{tile}', sources=[str(cu)],
             extra_include_paths=[str(args.cutlass / 'include'), str(args.cutlass / 'tools/util/include'), str(source / 'include'), str(source / 'csrc')],
             extra_cuda_cflags=['-O3', '-std=c++17', '--use_fast_math', '--expt-relaxed-constexpr',
                               '--expt-extended-lambda', '-gencode=arch=compute_120a,code=sm_120a'],
             build_directory=str(folder), verbose=True)
        reports.append(dict(tile=tile, build_seconds=time.monotonic()-started))
        (args.output / 'build-report.json').write_text(json.dumps(reports, indent=2)+'\n')


if __name__ == '__main__':
    main()
