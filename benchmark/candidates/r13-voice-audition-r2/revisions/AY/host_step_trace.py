"""Opt-in bounded HOST observations; never CUDA events, tensors or gate control."""
import itertools
import json
import os
import re
import threading
import time

MAX_MARKS = 32
MARKER = '[FypHostStepPhase] '
_ids = itertools.count(1)
_safe = re.compile(r'^[A-Za-z0-9_.:-]{1,160}$')


def _text(value):
    return value if isinstance(value, str) and _safe.fullmatch(value) else None


def _integer(value):
    return value if type(value) is int and value >= 0 else None


def _generation(scope):
    return _integer(getattr(scope[1], 'generation', None)) if scope is not None else None


def begin(engine, scope, stage, stage_index, step_index):
    if os.environ.get('LIVEACT_HOST_STEP_PHASE_TRACE', '0') != '1':
        return None
    try:
        item = dict(version=1, kind='host_step', invocation_id=next(_ids),
                    job=_text(os.environ.get('SLURM_JOB_ID')),
                    node=_text(os.environ.get('SLURMD_NODENAME')),
                    slurm_step=_text(os.environ.get('SLURM_STEP_ID')),
                    pid=os.getpid(), thread=threading.get_ident(),
                    rank=_integer(getattr(engine,'rank',None)),
                    device=_text(str(engine.device)),
                    run=_text(scope[0]) if scope is not None else None,
                    worker_generation=_generation(scope), source_generation=None,
                    stage=_integer(stage_index), step=_integer(step_index),
                    first=_integer(stage.output_frames.start),
                    last=_integer(stage.output_frames.end-1),
                    marks=[], dropped_marks=0, error=None, complete=False)
        mark(item,'entry')
        return item
    except Exception:
        return None


def mark(trace, name, stamp=None):
    if trace is None:
        return
    try:
        if len(trace['marks']) >= MAX_MARKS:
            trace['dropped_marks'] += 1
            return
        trace['marks'].append([name, time.perf_counter() if stamp is None else stamp])
    except Exception:
        pass


def fail(trace, exception_type):
    if trace is not None:
        trace['error'] = _text(exception_type) or 'UnknownException'


def finish(trace, scope):
    if trace is None:
        return
    try:
        trace['end_worker_generation'] = _generation(scope)
        trace['end_run'] = _text(scope[0]) if scope is not None else None
        mark(trace,'finish')
        trace['complete'] = (not trace['error'] and not trace['dropped_marks']
                             and any(x[0]=='function_return_ready' for x in trace['marks']))
        # Diagnostic sink failure must not change the model result or exception.
        print(MARKER + json.dumps(trace, separators=(',',':'), allow_nan=False),flush=True)
    except Exception:
        pass
