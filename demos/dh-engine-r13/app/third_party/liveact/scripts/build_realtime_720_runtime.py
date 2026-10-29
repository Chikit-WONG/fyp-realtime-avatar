#!/usr/bin/env python3
"""Build stream-safe SageAttention into an isolated runtime directory."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from patch_sage_cuda_streams import patch_tree

SAGE_COMMIT = 'eb615cf6cf4d221338033340ee2de1c37fbdba4a'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path,
                        help='Local SageAttention v2.2.0 checkout (pinned commit)')
    parser.add_argument('--fp4-runtime', required=True, type=Path,
                        help='Directory containing an already built lightx2v_kernel package')
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).resolve().parents[1] / '.runtime/realtime-720')
    args = parser.parse_args()
    source = args.source.resolve()
    fp4 = args.fp4_runtime.resolve() / 'lightx2v_kernel'
    output = args.output.resolve()
    commit = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != SAGE_COMMIT:
        parser.error(f'expected SageAttention commit {SAGE_COMMIT}, got {commit}')
    if not (fp4 / '__init__.py').is_file():
        parser.error('--fp4-runtime must contain lightx2v_kernel/__init__.py')
    if output.exists():
        parser.error('--output must be a new directory; select a new path for a rebuild')
    patched = patch_tree(source)
    env = dict(os.environ)
    env.setdefault('TORCH_CUDA_ARCH_LIST', '12.0')
    # Use the active environment and its matching CUDA toolkit. No site-packages
    # installation or private PyTorch version-check overrides are performed.
    subprocess.run([sys.executable, 'setup.py', 'build_ext', '--inplace'],
                   cwd=source, env=env, check=True)
    output.mkdir(parents=True)
    ignore = shutil.ignore_patterns('__pycache__', '*.pyc')
    shutil.copytree(source / 'sageattention', output / 'sageattention', ignore=ignore)
    shutil.copytree(fp4, output / 'lightx2v_kernel', ignore=ignore)
    license_path = source / 'LICENSE'
    if license_path.is_file():
        shutil.copy2(license_path, output / 'SageAttention-LICENSE')
    (output / 'manifest.json').write_text(json.dumps({
        'sage_commit': commit, 'patched_cuda_launches_this_run': patched,
        'cuda_arch_list': env['TORCH_CUDA_ARCH_LIST'],
        'python': sys.version, 'fp4_runtime_source': str(fp4),
    }, indent=2))
    print(f'Runtime built at {output}. Run tests/test_sage_streams.py before inference.')


if __name__ == '__main__':
    main()
