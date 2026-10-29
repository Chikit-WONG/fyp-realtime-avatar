"""Run the unchanged v8 demo with an opt-in per-process backend adapter."""
import importlib.util
import os
from pathlib import Path
import runpy
import signal
import sys

from cudnn_backend import LiveActBackend, mode_features


def main():
    root = Path(os.environ['LIVEACT_ROOT'])
    mode = os.environ.get('FYP_BACKEND', 'cudnn_norm')
    # Validate before creating caches or importing CUDA. Each arm is a fresh
    # torchrun process; the two independent factors are never hot-switched.
    mode_features(mode)
    report = Path(os.environ.get('FYP_BACKEND_REPORT_DIR',
                                str(root / 'results' / ('backend-' + os.environ['SLURM_JOB_ID']))))
    rank = int(os.environ['LOCAL_RANK'])
    # The first candidate warmup found a missing _norm.json in the shared
    # Triton cache. Use the repository's guarded, node-local, per-rank cache
    # setup before importing torch/Triton. Apply this storage policy to both
    # modes; it changes no kernel, checkpoint, precision or generation setting.
    cache_source = root / 'vendor/SoulX-LiveAct_CuDNN/scripts/hopper_runtime_cache.py'
    cache_spec = importlib.util.spec_from_file_location('_fyp_rank_runtime_cache', cache_source)
    if cache_spec is None or cache_spec.loader is None:
        raise RuntimeError('Cannot load per-rank runtime cache configuration')
    cache_module = importlib.util.module_from_spec(cache_spec)
    cache_spec.loader.exec_module(cache_module)
    cache_module.configure_rank_cache(report)
    source = root / 'source/LiveAct'
    sys.path.insert(0, str(root / 'deployment'))
    sys.path.insert(0, str(source))
    import torch
    torch.cuda.set_device(rank)
    sys.argv[0] = str(source / 'demo.py')
    with LiveActBackend(mode=mode,
                        vendor_root=root / 'vendor/SoulX-LiveAct_CuDNN',
                        report_path=report / f'backend-rank{rank}.json',
                        report_interval=5.0) as backend:
        def terminate(signum, frame):
            # Save counters without unpatching kernels under an active worker.
            # Then preserve normal process-group termination semantics.
            try:
                backend.write_report()
            finally:
                signal.signal(signum, signal.SIG_DFL)
                os.kill(os.getpid(), signum)
        signal.signal(signal.SIGTERM, terminate)
        runpy.run_path(str(source / 'demo.py'), run_name='__main__')


if __name__ == '__main__':
    main()
