#!/usr/bin/env python3
"""Patch SageAttention 2.2 CUDA launches to respect PyTorch's current stream.

Apply to upstream eb615cf6cf4d221338033340ee2de1c37fbdba4a before
building an isolated extension. Legacy-stream launches are not captured by
CUDA graphs and race with producer kernels on nondefault streams.
"""
import argparse
from pathlib import Path
import re


def patch_tree(root):
    count = 0
    for path in sorted((Path(root) / 'csrc').rglob('*.cu')):
        source = path.read_text()
        replacements = 0
        def launch(match):
            nonlocal replacements
            args = [a.strip() for a in match.group(1).split(',')]
            if len(args) not in (2, 3):
                return match.group(0)
            if len(args) == 2:
                args.append('0')
            args.append('at::cuda::getCurrentCUDAStream()')
            replacements += 1
            return '<<<' + ', '.join(args) + '>>>'
        updated = re.sub(r'<<<([^<>\n]+)>>>', launch, source)
        if replacements:
            updated = '#include <ATen/cuda/CUDAContext.h>\n' + updated
            path.write_text(updated)
            count += replacements
            print(f'{path.relative_to(root)}: {replacements} launches')
    return count


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    a = p.parse_args()
    if not (a.source / 'csrc/fused/fused.cu').is_file():
        p.error('expected a SageAttention 2.2 source tree')
    print(f'Patched {patch_tree(a.source)} CUDA launches')
