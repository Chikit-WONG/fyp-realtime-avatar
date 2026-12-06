"""Common startup proof for both arms; then execute the unchanged demo entry."""
import json,runpy,sys
from pathlib import Path
from allocator_probe import inspect
if __name__=='__main__':
    from compile_cache import verify_container
    verify_container('worker')
    proof=inspect()
    with Path('/state/allocator-runtime.json').open('x') as f:json.dump(proof,f,indent=2)
    print('[FypHostAllocator] '+json.dumps(proof,sort_keys=True),flush=True)
    sys.argv[0]='/opt/liveact/demo.py'
    sys.path[0]='/opt/liveact'
    runpy.run_path('/opt/liveact/demo.py',run_name='__main__')
