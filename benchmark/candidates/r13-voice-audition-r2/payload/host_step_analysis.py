"""Conservative raw-byte LF reader. No cross-run or nearby-frame joins."""
import hashlib
import json
import math
from pathlib import Path

MARKER=b'[FypHostStepPhase] '
REQUIRED=('job','node','slurm_step','pid','thread','rank','device','run',
          'worker_generation','stage','step','first','last','invocation_id')
ORDER=('entry','configure_start','configure_end','pre_sync_start','pre_sync_end',
       'original_timer_start','model_start','model_return','advance_start','advance_return',
       'tail_sync_start','tail_sync_end','original_timer_end','function_return_ready','finish')
INTERVALS={
    'cache_configure_host':('configure_start','configure_end'),
    'pre_existing_sync_host':('pre_sync_start','pre_sync_end'),
    'model_invocation_host':('model_start','model_return'),
    'advance_host':('advance_start','advance_return'),
    'tail_existing_sync_host':('tail_sync_start','tail_sync_end'),
    'original_wan_host':('original_timer_start','original_timer_end'),
    'whole_function_host':('entry','function_return_ready')}


def validate(d):
    reasons=[]; times={}
    if not isinstance(d,dict): return ['not_object'],times
    if d.get('version')!=1 or d.get('kind')!='host_step': reasons.append('schema')
    if any(d.get(k) is None for k in REQUIRED): reasons.append('unknown_identity')
    for k in ('pid','thread','rank','worker_generation','stage','step','first','last','invocation_id'):
        if type(d.get(k)) is not int or d[k]<0: reasons.append('invalid_'+k)
    for k in ('job','node','slurm_step','device','run'):
        if not isinstance(d.get(k),str) or not d[k]: reasons.append('invalid_'+k)
    if type(d.get('first')) is int and type(d.get('last')) is int and d['last']<d['first']: reasons.append('frame_range')
    if d.get('end_worker_generation')!=d.get('worker_generation') or d.get('end_run')!=d.get('run'): reasons.append('identity_changed_during_call')
    if d.get('source_generation') is not None: reasons.append('unexpected_source_generation')
    if d.get('error') or d.get('complete') is not True: reasons.append('incomplete_or_failed')
    if d.get('dropped_marks')!=0: reasons.append('dropped_marks')
    marks=d.get('marks',[])
    if not isinstance(marks,list) or len(marks)>32: return reasons+['invalid_marks'],times
    if any(not isinstance(x,list) or len(x)!=2 for x in marks): return reasons+['malformed_mark'],times
    names=[x[0] for x in marks]
    if names!=list(ORDER): reasons.append('missing_duplicate_or_reordered_marks')
    stamps=[x[1] for x in marks]
    if any(type(x) not in (int,float) or not math.isfinite(x) for x in stamps): return reasons+['invalid_clock'],times
    # Original timer end uses the original elapsed arithmetic; rounding can be <1ns.
    if any(b<a-1e-9 for a,b in zip(stamps,stamps[1:])): reasons.append('clock_regression')
    if not reasons: times=dict(marks)
    return reasons,times


def analyze_bytes(raw, path='<bytes>'):
    rows=[]; decoder=json.JSONDecoder()
    for lf,line in enumerate(raw.split(b'\n'),1):
        offset=0; occurrence=0
        while True:
            at=line.find(MARKER,offset)
            if at<0: break
            occurrence+=1; offset=at+len(MARKER)
            location=dict(raw_LF=lf,occurrence=occurrence,byte_column=at,path=str(path))
            try:
                suffix=line[offset:].decode('utf8'); item,used=decoder.raw_decode(suffix)
                offset+=len(suffix[:used].encode('utf8'))
            except (UnicodeError,json.JSONDecodeError) as exc:
                rows.append(dict(**location,verified=False,reasons=['parse_error'],error=type(exc).__name__,record=None,intervals_ms={}))
                continue
            reasons,marks=validate(item)
            intervals={k:(marks[b]-marks[a])*1000 for k,(a,b) in INTERVALS.items()} if not reasons else {}
            rows.append(dict(**location,verified=not reasons,reasons=reasons,record=item,intervals_ms=intervals))
    keys={}
    key_fields=('job','node','slurm_step','pid','thread','run','worker_generation','invocation_id')
    for row in rows:
        d=row['record']
        if isinstance(d,dict) and all(type(d.get(k)) in (str,int) for k in key_fields):
            key=tuple(d[k] for k in key_fields)
            keys.setdefault(key,[]).append(row)
    for group in keys.values():
        if len(group)>1:
            first=tuple(group[0]['record'].get(k) for k in REQUIRED)
            reason='conflicting_identity' if any(tuple(r['record'].get(k) for k in REQUIRED)!=first for r in group) else 'duplicate_identity'
            for row in group:
                row['verified']=False; row['reasons'].append(reason); row['intervals_ms']={}
    valid=[r for r in rows if r['verified']]
    for r in valid:
        d=r['record']; ts=dict(d['marks']); overlaps=[]
        for other in valid:
            if r is other: continue
            o=other['record']
            if tuple(d[k] for k in ('job','node','slurm_step','pid','thread','run','worker_generation')) != tuple(o[k] for k in ('job','node','slurm_step','pid','thread','run','worker_generation')): continue
            ots=dict(o['marks'])
            if max(ts['entry'],ots['entry'])<min(ts['function_return_ready'],ots['function_return_ready']): overlaps.append([other['raw_LF'],other['occurrence']])
        r['overlapping_same_thread_records']=overlaps
        if overlaps:
            r['verified']=False; r['reasons'].append('overlapping_same_thread_invocations'); r['intervals_ms']={}
    return dict(source_sha256=hashlib.sha256(raw).hexdigest(),rows=rows,
                verified=sum(x['verified'] for x in rows),unverified=sum(not x['verified'] for x in rows),
                source_generation='unknown',cross_record_join_performed=False,
                scope='Host spans. original_wan/whole_function enclose smaller spans and must not be summed with them. No pure kernel, CUDA event or DiT causality conclusion.')


def analyze_file(path): return analyze_bytes(Path(path).read_bytes(),path)
