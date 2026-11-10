"""Bounded host-only colour diagnostics. No tensors, CUDA, waits or gate control."""
import contextlib
import itertools
import json
import os
import re
import threading
import time

MAX_MARKS = 32
MARKER = '[FypColourPhase] '
_calls = itertools.count(1)
_local = threading.local()
_safe = re.compile(r'[A-Za-z0-9_.:-]{1,160}')
_identity_fields = ('trace_id','pid','rank','run','worker_generation','source_generation',
                    'stage','first_frame','last_frame','frames','producer_id')


def _text(value):
    return value if isinstance(value,str) and _safe.fullmatch(value) else None


def _integer(value):
    return value if type(value) is int and value >= 0 else None


def _begin(boundary, part):
    if os.environ.get('LIVEACT_COLOUR_PHASE_TRACE','0') != '1':
        return None
    try:
        identity = boundary.get('identity',{}) if isinstance(boundary,dict) else {}
        identity = {k:(_text(identity.get(k)) if k in ('trace_id','run') else _integer(identity.get(k))) for k in _identity_fields}
        trace = dict(version=1,kind='colour',invocation_id=next(_calls),
                     job=_text(os.environ.get('SLURM_JOB_ID')),
                     node=_text(os.environ.get('SLURMD_NODENAME')),
                     slurm_step=_text(os.environ.get('SLURM_STEP_ID')),
                     observer_pid=os.getpid(),observer_thread=threading.get_ident(),
                     backend_side=boundary.get('side') if isinstance(boundary,dict) and boundary.get('side')=='backend' else None,
                     part=part if part in ('prefix','final') else None,
                     identity=identity,marks=[],dropped_marks=0,mark_errors=0,error=None,
                     overlap=False,complete=False)
        _mark(trace,'entry')
        return trace
    except Exception:
        return None


def _mark(trace,name):
    if trace is None:
        return
    try:
        if len(trace['marks']) >= MAX_MARKS:
            trace['dropped_marks'] += 1
            return
        stamp=time.perf_counter_ns()
        if type(stamp) is not int or stamp < 0:
            trace['mark_errors'] += 1
            return
        trace['marks'].append([name,stamp])
    except Exception:
        trace['mark_errors'] += 1


def mark(name):
    _mark(getattr(_local,'trace',None),name)


def _finish(trace):
    if trace is None:
        return
    try:
        _mark(trace,'finish')
        trace['complete'] = bool(not trace['error'] and not trace['dropped_marks'] and not trace['mark_errors']
                                 and not trace['overlap']
                                 and trace['marks'] and trace['marks'][0][0]=='entry'
                                 and trace['marks'][-1][0]=='finish'
                                 and any(m[0]=='function_return_ready' for m in trace['marks']))
        print(MARKER+json.dumps(trace,separators=(',',':'),allow_nan=False),flush=True)
    except Exception:
        pass


@contextlib.contextmanager
def observe(boundary,part):
    previous=getattr(_local,'trace',None)
    trace=_begin(boundary,part)
    if trace is not None and previous is not None:
        trace['overlap']=True
        previous['overlap']=True
    _local.trace=trace
    try:
        yield
    except BaseException as exc:
        if trace is not None:
            trace['error']=_text(type(exc).__name__) or 'UnknownException'
        raise
    else:
        _mark(trace,'function_return_ready')
    finally:
        _finish(trace)
        _local.trace=previous


def validate(record):
    """Validate a single emitted host record; cross-record ambiguity is separate."""
    reasons=[]
    if not isinstance(record,dict):return ['not_object']
    if type(record.get('version')) is not int or record.get('version')!=1 or record.get('kind')!='colour':reasons.append('wrong_record_type')
    for key in ('job','node','slurm_step'):
        if _text(record.get(key)) is None:reasons.append('missing_or_invalid_'+key)
    if not isinstance(record.get('job'),str) or not re.fullmatch(r'[1-9][0-9]{0,9}',record['job']):reasons.append('invalid_job')
    if not isinstance(record.get('node'),str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,159}',record['node']):reasons.append('invalid_node')
    if not isinstance(record.get('slurm_step'),str) or not re.fullmatch(r'(?:batch|extern|[0-9]{1,10})',record['slurm_step']):reasons.append('invalid_slurm_step')
    if record.get('backend_side')!='backend':reasons.append('missing_backend_side')
    if record.get('part') not in ('prefix','final'):reasons.append('missing_part')
    for key in ('invocation_id','observer_pid','observer_thread'):
        if _integer(record.get(key)) is None or record[key]==0:reasons.append('missing_or_invalid_'+key)
    identity=record.get('identity')
    if not isinstance(identity,dict):return reasons+['missing_identity']
    for key in ('trace_id','run'):
        if _text(identity.get(key)) is None:reasons.append('missing_or_invalid_'+key)
    for key in ('pid','rank','worker_generation','stage','first_frame','last_frame','frames'):
        if _integer(identity.get(key)) is None:reasons.append('missing_or_invalid_'+key)
    if identity.get('pid')==0:reasons.append('invalid_worker_pid')
    if 'source_generation' not in identity or (identity['source_generation'] is not None and _integer(identity['source_generation']) is None):
        reasons.append('invalid_source_generation')
    if all(type(identity.get(k)) is int for k in ('first_frame','last_frame','frames')):
        if identity['frames']<=0 or identity['last_frame']-identity['first_frame']+1!=identity['frames']:
            reasons.append('invalid_frame_range')
    if record.get('complete') is not True or record.get('error') or record.get('dropped_marks')!=0 or record.get('mark_errors')!=0 or record.get('overlap'):
        reasons.append('incomplete_failed_dropped_or_overlap')
    marks=record.get('marks')
    if not isinstance(marks,list) or not marks:return reasons+['missing_marks']
    if len(marks)>MAX_MARKS:reasons.append('too_many_marks')
    if any(not isinstance(m,list) or len(m)!=2 or not isinstance(m[0],str) or type(m[1]) is not int or m[1]<0 for m in marks):
        return reasons+['invalid_mark']
    names=[m[0] for m in marks]
    if len(names)!=len(set(names)):reasons.append('duplicate_mark')
    if any(b[1]<a[1] for a,b in zip(marks,marks[1:])):reasons.append('non_monotonic')
    if names[0]!='entry' or names[-2:]!=['function_return_ready','finish']:reasons.append('missing_completion_marks')
    branches=[x for x in ('return_warmup','return_no_drift','return_sparse','return_corrected') if x in names]
    if len(branches)!=1:reasons.append('missing_or_ambiguous_branch')
    pairs=[('float_start','float_host_return')]
    if branches==['return_warmup']:
        pairs.append(('warmup_accumulate_start','warmup_reference_ready'))
        if 'warmup_quantile_start' in names:
            pairs += [('warmup_quantile_start','warmup_quantile_host_return'),('warmup_lum_lo_start','warmup_lum_lo_end'),('warmup_lum_hi_start','warmup_lum_hi_end')]
    elif branches:
        pairs += [('border_diff_start','border_diff_host_return'),('trigger_scalar_start','trigger_scalar_end')]
        if branches!=['return_no_drift']:
            pairs += [('inliers_start','inliers_host_return'),('inlier_scalar_start','inlier_scalar_end')]
        if branches==['return_corrected']:
            pairs += [('gather_start','gather_host_return'),('solve_all_start','solve_all_host_return'),('apply_start','apply_host_return')]
            pairs += [('lstsq_'+str(i)+'_start','lstsq_'+str(i)+'_host_return') for i in range(3)]
    for a,b in pairs:
        if a not in names or b not in names or names.index(a)>=names.index(b):reasons.append('missing_or_unordered_'+a)
    # Match the original control-flow order, including every optional warmup
    # group as a whole. A missing start cannot hide remaining scalar marks.
    expected=['entry','float_start','float_host_return']
    if branches==['return_warmup']:
        expected += ['warmup_accumulate_start','warmup_reference_ready']
        warm=['warmup_quantile_start','warmup_quantile_host_return','warmup_lum_lo_start','warmup_lum_lo_end','warmup_lum_hi_start','warmup_lum_hi_end']
        if any(n in names for n in warm):expected += warm
    elif len(branches)==1:
        expected += ['border_diff_start','border_diff_host_return','trigger_scalar_start','trigger_scalar_end']
        if branches!=['return_no_drift']:
            expected += ['inliers_start','inliers_host_return','inlier_scalar_start','inlier_scalar_end']
        if branches==['return_corrected']:
            expected += ['gather_start','gather_host_return','solve_all_start']
            for i in range(3):expected += ['lstsq_'+str(i)+'_start','lstsq_'+str(i)+'_host_return']
            expected += ['solve_all_host_return','apply_start','apply_host_return']
    if len(branches)==1:expected += branches+['function_return_ready','finish']
    if names!=expected:reasons.append('unexpected_or_missing_phase_sequence')
    return reasons
