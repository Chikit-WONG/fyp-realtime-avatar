"""Capture actual integrated runtime without disclosing credentials or env dumps.

The parent preparation step supplies and validates model/source provenance in
common-metadata-input.json. This script supplements it with the current job,
allocated GPUs, exact Conda/PyTorch runtime and an independent source inventory.
It does not claim to rehash all model weights on an allocated GPU node.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def planned_arms():
    return {
        'e': {'gateway': 'app_e', 'budget_module': 'reply_audio_budget_e',
              'backend': 'cudnn_norm', 'audio_admission': 'early_chunks', 'buffer_s': .55},
        'g': {'gateway': 'app', 'budget_module': 'reply_audio_budget',
              'backend': 'cudnn_norm', 'audio_admission': 'validated_stream', 'buffer_s': .55},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = Path(os.environ['LIVEACT_ROOT']).resolve()
    env_root = Path(os.environ['FYP_CONDA_ROOT']).resolve()
    if not args.out.resolve().is_relative_to(root / 'results'):
        raise ValueError('Metadata output must stay inside candidate results')
    provenance = json.loads((root / 'common-metadata-input.json').read_text())
    keys = ('checkpoint_sha256', 'audio_encoder_sha256', 'source_snapshot_sha256', 'arm_source_sha256')
    if any(not re.fullmatch('[0-9a-f]{64}', str(provenance.get(key, ''))) for key in keys):
        raise ValueError('Missing or invalid preparation provenance digests')
    code = {}
    for folder in ('source/LiveAct', 'deployment', 'vendor'):
        for path in sorted((root / folder).rglob('*')):
            if path.is_file() and path.suffix in ('.py', '.sh', '.sbatch', '.js', '.html', '.css') and not any(
                part in ('__pycache__', '.git', 'uploads', 'hls_output') for part in path.parts):
                code[path.relative_to(root).as_posix()] = file_sha(path)
    records = {}
    for name in ('liveact', 'asr', 'qwen', 'cosyvoice'):
        prefix = env_root / name
        value = json.loads(subprocess.check_output([str(prefix / 'bin/python'), '-I', '-c',
            'import json,sys; from pathlib import Path; print(json.dumps({"version":sys.version.split()[0],'
            '"genuine_conda":(Path(sys.prefix)/"conda-meta/history").is_file() and sys.prefix==sys.base_prefix}))'], text=True))
        if value['genuine_conda'] is not True:
            raise ValueError('The selected interpreter is not genuine Conda')
        value['history_sha256'] = file_sha(prefix / 'conda-meta/history')
        records[name] = value
    import torch
    import triton
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    uuids = subprocess.check_output(['nvidia-smi', '--id=' + visible, '--query-gpu=uuid', '--format=csv,noheader'], text=True).splitlines()
    if len(uuids) != 3 or len(set(uuids)) != 3:
        raise ValueError('Expected exactly three distinct allocated GPUs')
    data = {key: provenance[key] for key in keys}
    data.update(job_id=os.environ['SLURM_JOB_ID'], node=socket.gethostname(), gpu_uuids=uuids,
        size='320*544', fps=20, steps=3, seed=42, compile=False, fp8_kv_cache=True, fp8_gemm=True,
        runtime={'python': sys.version.split()[0], 'torch': torch.__version__, 'cuda': torch.version.cuda,
                 'cudnn': torch.backends.cudnn.version(), 'triton': triton.__version__,
                 'conda': records, 'container_sha256': provenance.get('container_sha256')},
        integration_source_sha256=canonical_sha(code), source_files=code,
        parent_receipt_sha256=provenance.get('parent_receipt_sha256'),
        seed_policy='Renderer seed42; native LLM/TTS per-trial seeds and actual text/PCM hashes recorded by gateway',
        commit='liveact-e-20261022-r3-on-cuDNN-helper-4ef1bce9aab8f43fc707099243dfb7ac5092d048',
        experiment_scope='Fresh paired original E versus validated-stream G; both cuDNN/norm and 0.55s buffer; 80 formal E2E turns plus four G smoke turns',
        prior_results_included_in_primary_analysis=False)
    args.out.mkdir(parents=True, exist_ok=True)
    output = args.out / 'common-runtime.json'
    if output.exists():
        raise ValueError('Refusing to overwrite prior runtime metadata')
    data['planned_arms'] = planned_arms()
    data['gateway_files'] = {name: code['deployment/' + name] for name in
        ('app_e.py', 'reply_audio_budget_e.py', 'app.py', 'reply_audio_budget.py')}
    data['provenance_scope'] = 'Planned arms only; successful blocks and actual counters are recorded separately'
    output.write_text(json.dumps(data, indent=2) + '\n')
    print('Recorded actual common allocation/runtime, source digests and planned arm factors')


if __name__ == '__main__':
    main()
