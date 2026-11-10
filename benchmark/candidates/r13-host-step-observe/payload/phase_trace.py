"""Bounded host-only diagnostic trace. Never controls CUDA, ownership or release."""
import itertools
import json
import os
import threading
import time

_FYP_DECODE_IDS = itertools.count(1)

def _fyp_decode_trace(run, generation, stage_index, stage, producer, archive):
    if os.environ.get('LIVEACT_DECODE_PHASE_TRACE', '0') != '1':
        return None
    return dict(trace_id=f'{os.getpid()}:{next(_FYP_DECODE_IDS)}',
                pid=os.getpid(), run=run, worker_generation=generation,
                source_generation=None, stage=stage_index,
                first_frame=int(stage.output_frames.start),
                last_frame=int(stage.output_frames.end)-1,
                frames=int(stage.frame_count),
                producer_id=id(producer) if producer is not None else None,
                archive=bool(archive), marks=[], dropped_marks=0)

def _fyp_decode_mark(trace, name):
    if trace is not None:
        if len(trace['marks']) < 32:
            trace['marks'].append(dict(name=name, perf=time.perf_counter(),
                                      thread=threading.get_ident()))
        else:
            trace['dropped_marks'] += 1

def _fyp_decode_finish(future, trace):
    if trace is None:
        return
    # Registered after the original gate-clear callback. No wait or CUDA call.
    try:
        _fyp_decode_mark(trace, 'future_callback_after_original_gate_clear')
        error=None if future.cancelled() else future.exception()
        trace['outcome']='cancelled' if future.cancelled() else 'failed' if error else 'complete'
        trace['error']=type(error).__name__ if error else None
        print('[FypDecodePhase] '+json.dumps(trace,separators=(',',':')),flush=True)
    except Exception:
        # Diagnostics must not change original Future/error/cleanup behavior.
        pass
