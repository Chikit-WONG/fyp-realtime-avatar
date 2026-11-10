"""Source and single-phase ownership gates for a future voice deployment.

CPU tests use explicit file, Slurm, and qualification fixtures. This module
neither launches a model nor creates a reservation or public voice asset.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time


def source_digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=True).encode('utf-8')).hexdigest()


def verify_entry(root, frozen, binding, executing_files, runtime):
    root = Path(root)
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError('absolute real deployment root required')
    for component in (root, *root.parents):
        if component.is_symlink():
            raise ValueError('linked deployment ancestor is not allowed')
    files = frozen.get('files')
    if frozen.get('schema') != 1 or not isinstance(files, dict) or not files:
        raise ValueError('versioned nonempty frozen source manifest required')
    actual = source_digest(files)
    if actual != frozen.get('payload_sha256') or actual != binding.get('payload_sha256'):
        raise ValueError('frozen manifest digest is not the bound payload')
    runtime.compile_manifest(root, files)
    for path in executing_files:
        path = Path(path)
        if path.resolve() != path or not path.is_relative_to(root):
            raise ValueError('entry dependency is outside the deployment')
        relative = path.relative_to(root).as_posix()
        if relative not in files or hashlib.sha256(path.read_bytes()).hexdigest() != files[relative]:
            raise ValueError('executing entry dependency is not in the frozen payload')
    return actual


def verify_phase(ready, binding, action, output, runtime):
    if action not in ('references', 'register', 'auditions'):
        raise ValueError('unknown phase')
    job = binding['job']
    base = 'state/' + job + '/'
    paths = [ready.get(k) for k in ('assets', 'voice_cache', 'proxy_log', 'tts_configuration_path')]
    paths.append(output)
    if any(not isinstance(p, str) or not p.startswith(base) for p in paths):
        raise ValueError('every mutable path and configuration must belong to this job')
    for name in ('omni_url', 'gateway_url'):
        runtime.local_url(ready[name])
    if ready['omni_url'].rstrip('/') == ready['gateway_url'].rstrip('/'):
        raise ValueError('separate bound service endpoints required')
    deadline = ready.get('deadline_epoch')
    if type(deadline) not in (int, float) or not 0 < deadline - time.time() <= 7200:
        raise ValueError('expired or invalid bounded runtime')


def phase_succeeded(action, result):
    # Complete transport/registration only, never a quality/listening verdict.
    if action == 'register':
        return isinstance(result, dict) and result.get('registered_via_unchanged_authenticated_route') is True
    field, count = ('generation_response_complete', 6) if action == 'references' else ('synthesis_complete', 5)
    return (action in ('references', 'auditions') and isinstance(result, list) and
            len(result) == count and all(isinstance(row, dict) and row.get(field) is True for row in result))


@contextmanager
def phase_lock(path):
    """Hold one OS lock across the whole job's serial audition phase.

    Never use a stale PID as ownership, never truncate a preexisting lock file,
    and never wait or retry a competing phase. The controller must create the
    containing job state directory before this entry runs.
    """
    path = Path(path)
    if path.is_symlink() or not path.parent.is_dir():
        raise ValueError('existing owned job state directory required')
    stream = path.open('a+b')
    held = False
    try:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        held = True
        yield
    finally:
        if held:
            if os.name == 'nt':
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()
