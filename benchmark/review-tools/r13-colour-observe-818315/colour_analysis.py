"""Original-byte LF parser. Host interval nesting is reported, never summed."""
import hashlib
import json
import colour_trace

PAIR_NAMES=[('float_start','float_host_return'),('warmup_accumulate_start','warmup_reference_ready'),
            ('warmup_quantile_start','warmup_quantile_host_return'),('warmup_lum_lo_start','warmup_lum_lo_end'),
            ('warmup_lum_hi_start','warmup_lum_hi_end'),('border_diff_start','border_diff_host_return'),
            ('trigger_scalar_start','trigger_scalar_end'),('inliers_start','inliers_host_return'),
            ('inlier_scalar_start','inlier_scalar_end'),('gather_start','gather_host_return'),
            ('solve_all_start','solve_all_host_return'),('apply_start','apply_host_return')]
PAIR_NAMES += [('lstsq_'+str(i)+'_start','lstsq_'+str(i)+'_host_return') for i in range(3)]


def analyse_bytes(data,expected_scope=None):
    rows=[]
    marker=colour_trace.MARKER.encode()
    for lf,line in enumerate(data.split(b'\n'),1):
        if marker not in line:continue
        row=dict(raw_LF=lf,raw_sha256=hashlib.sha256(line).hexdigest(),record=None,reasons=[],intervals=[])
        try:
            value=json.loads(line.split(marker,1)[1]);row['record']=value
            row['reasons']=colour_trace.validate(value)
        except (ValueError,TypeError,UnicodeError):row['reasons']=['invalid_JSON']
        if expected_scope is not None and isinstance(row['record'],dict):
            for key in ('job','node','slurm_step'):
                if expected_scope.get(key) is None or row['record'].get(key)!=expected_scope[key]:row['reasons'].append('external_scope_mismatch_'+key)
        rows.append(row)
    invocations={};identities={}
    for row in rows:
        r=row['record']
        if not isinstance(r,dict) or not isinstance(r.get('identity'),dict):continue
        ident=r['identity']
        # Entire invocation namespace, irrespective of stage changes.
        key=tuple(r.get(k) for k in ('job','node','slurm_step','observer_pid','observer_thread','invocation_id'))
        identity_key=tuple(r.get(k) for k in ('job','node','slurm_step','observer_pid','part'))+tuple(ident.get(k) for k in ('trace_id','pid','rank','run','worker_generation','stage','first_frame','last_frame','frames'))
        try:invocations.setdefault(key,[]).append(row);identities.setdefault(identity_key,[]).append(row)
        except TypeError:row['reasons'].append('unhashable_identity')
    for groups,reason in [(invocations,'reused_invocation'),(identities,'ambiguous_repeated_backend_identity')]:
        for group in groups.values():
            if len(group)>1:
                for row in group:row['reasons'].append(reason)
    threads={}
    for row in rows:
        r=row['record']
        if not isinstance(r,dict):continue
        keys=('job','node','slurm_step','observer_pid','observer_thread')
        if any(not isinstance(r.get(k),(str,int)) or isinstance(r.get(k),bool) for k in keys):continue
        marks=r.get('marks')
        if not isinstance(marks,list) or len(marks)<2:continue
        if any(not isinstance(m,list) or len(m)!=2 or type(m[1]) is not int or m[1]<0 for m in marks):continue
        if marks[0][0]!='entry' or marks[-1][0]!='finish' or marks[-1][1]<marks[0][1]:continue
        key=tuple(r[k] for k in keys)
        threads.setdefault(key,[]).append(row)
    for group in threads.values():
        active=[]
        for row in sorted(group,key=lambda x:x['record']['marks'][0][1]):
            start=row['record']['marks'][0][1]
            active=[x for x in active if x['record']['marks'][-1][1]>start]
            for other in active:
                row['reasons'].append('overlapping_thread_interval');other['reasons'].append('overlapping_thread_interval')
            active.append(row)
    for row in rows:
        row['reasons']=sorted(set(row['reasons']))
        if row['reasons']:continue
        marks=dict(row['record']['marks'])
        for first,last in PAIR_NAMES:
            if first in marks and last in marks:
                row['intervals'].append(dict(start=first,end=last,host_ms=(marks[last]-marks[first])/1e6,nested_parent=first=='solve_all_start'))
    return dict(records=len(rows),format_and_identity_valid=sum(not r['reasons'] for r in rows),
                externally_scoped_valid=sum(not r['reasons'] for r in rows) if expected_scope is not None else 0,
                rows=rows,source_generation_policy='Unknown remains unknown; never substituted by worker generation.',
                scope='Host spans only. solve_all contains individual lstsq spans. No interval totals, CUDA completion, kernel time, DiT bottleneck or pixel gain are inferred.')
