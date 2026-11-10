"""Bounded opt-in host timestamps; never schedules, synchronizes or clears gates."""
import json
import os
import threading
import time

FIELDS=('trace_id','pid','run','worker_generation','source_generation','stage',
        'first_frame','last_frame','frames','producer_id','rank')
LIMIT=48

def enabled():
    return os.getenv('LIVEACT_BACKEND_PHASE_TRACE','0')=='1'

def identity(value):
    if not enabled() or not isinstance(value,dict):
        return None
    result={k:value.get(k) for k in FIELDS}
    if (not isinstance(result['trace_id'],str) or not 0<len(result['trace_id'])<=128
            or not isinstance(result['run'],str) or not 0<len(result['run'])<=256):
        return None
    for key in FIELDS[1:]:
        if key=='run':continue
        item=result[key]
        if item is not None and (isinstance(item,bool) or not isinstance(item,int)):
            return None
    if (not all(isinstance(result[k],int) for k in ('pid','stage','first_frame','last_frame','frames'))
            or result['frames']<=0 or result['last_frame']-result['first_frame']+1!=result['frames']):
        return None
    return result

def request_fields(value):
    item=identity(value)
    return {'_fyp_boundary':item} if item is not None else {}

def begin(value,side):
    item=identity(value)
    if item is None:return None
    return dict(version=1,side=side,identity=item,observer_pid=os.getpid(),
                observer_thread=threading.get_ident(),marks=[],dropped_marks=0)

def now():
    return time.perf_counter_ns() if enabled() else None

def mark(trace,name,stamp=None):
    if trace is None:return
    if len(trace['marks'])<LIMIT:
        trace['marks'].append(dict(name=name,perf_ns=time.perf_counter_ns() if stamp is None else stamp))
    else:
        trace['dropped_marks']+=1

def finish(trace,error=None):
    if trace is None:return
    try:
        trace['outcome']='failed' if error else 'complete'
        trace['error']=error
        print('[FypBackendBoundary] '+json.dumps(trace,separators=(',',':')),flush=True)
    except Exception:
        # Missing output stays missing during qualification/review. Preserve
        # the original connection/Future exception and cleanup behavior.
        pass
