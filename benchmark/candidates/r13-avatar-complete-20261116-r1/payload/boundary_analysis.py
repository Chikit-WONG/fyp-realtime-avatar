"""Raw LF, occurrence-preserving host trace validation; no nearest-stage joins."""
import json
from collections import defaultdict
IDENTITY=('trace_id','pid','run','worker_generation','source_generation','stage','first_frame','last_frame','frames','producer_id')
PREFIX=b'[FypBackendBoundary] '
def parse(raw,scope,capture_scope=None):
    rows=[];errors=[];offset=0;decoder=json.JSONDecoder()
    for line_number,line in enumerate(raw.split(b'\n'),1):
        start=0;occurrence=0
        while True:
            at=line.find(PREFIX,start)
            if at<0:break
            occurrence+=1;start=at+len(PREFIX)
            try:
                text=line[start:].decode('utf8');value,used=decoder.raw_decode(text)
                rows.append(dict(scope=scope,capture_scope=capture_scope,raw_LF=line_number,occurrence=occurrence,byte_offset=offset+at,value=value,trailing_bytes=len(text[used:].encode('utf8'))))
                start+=len(text[:used].encode('utf8'))
            except (UnicodeDecodeError,ValueError) as exc:
                errors.append(dict(scope=scope,raw_LF=line_number,occurrence=occurrence,byte_offset=offset+at,error=type(exc).__name__))
        offset+=len(line)+1
    return rows,errors
def validate(row):
    v=row['value'];issues=[]
    if not isinstance(row.get('capture_scope'),str) or not row['capture_scope']:issues.append('missing_verified_job_node_step_scope')
    if not isinstance(v,dict):return ['not_object']
    ident=v.get('identity',{});marks=v.get('marks')
    if not isinstance(ident,dict) or set(ident)!=set(IDENTITY):issues.append('identity_fields')
    else:
        if not isinstance(ident['trace_id'],str) or not isinstance(ident['run'],str):issues.append('identity_type')
        for key in IDENTITY:
            if key in ('trace_id','run'):continue
            x=ident[key]
            if x is not None and (type(x) is not int):issues.append('identity_type')
        try:
            if ident['frames']<=0 or ident['last_frame']-ident['first_frame']+1!=ident['frames']:issues.append('frame_range')
        except TypeError:issues.append('frame_range')
    if v.get('version')!=1 or v.get('side') not in ('client','backend'):issues.append('schema')
    if v.get('outcome')!='complete' or v.get('error') is not None:issues.append('failed_or_cancelled')
    if v.get('dropped_marks')!=0:issues.append('truncated_marks')
    if not isinstance(marks,list) or not marks or len(marks)>48:return issues+['marks']
    if any(not isinstance(m,dict) or not isinstance(m.get('name'),str) or type(m.get('perf_ns')) is not int for m in marks):return issues+['mark_type']
    if len({m['name'] for m in marks})!=len(marks):issues.append('duplicate_mark')
    if any(b['perf_ns']<a['perf_ns'] for a,b in zip(marks,marks[1:])):issues.append('nonmonotonic')
    names={m['name'] for m in marks}
    needed={'request_pickle_start','request_pickle_done','connect_start','connect_done','request_send_done','first_response_received','final_response_received','socket_closed'} if v.get('side')=='client' else {'accepted','request_received','latent_transfer_start','latent_transfer_host_return','decode_body_start','decode_original_sync_start','decode_original_sync_end','final_pickle_start','final_pickle_done','final_send_done','connection_scope_end'}
    if not needed<=names:issues.append('missing_phase')
    return sorted(set(issues))
def correlate(rows,parse_errors=()):
    grouped=defaultdict(list);invalid=[]
    for row in rows:
        issues=validate(row)
        if issues:invalid.append(dict(location={k:row[k] for k in ('scope','raw_LF','occurrence','byte_offset')},issues=issues,value=row['value']))
        ident=row['value'].get('identity') if isinstance(row['value'],dict) else None
        if not isinstance(ident,dict):continue
        key=(row.get('capture_scope'),json.dumps({k:ident.get(k) for k in IDENTITY},sort_keys=True,separators=(',',':')))
        grouped[key].append(row)
    pairs=[];unpaired=[]
    for key,group in grouped.items():
        client=[r for r in group if r['value'].get('side')=='client'];backend=[r for r in group if r['value'].get('side')=='backend']
        reasons=[]
        if len(client)!=1 or len(backend)!=1:reasons.append('not_unique_one_client_one_backend')
        if any(validate(r) for r in group):reasons.append('invalid_member')
        if reasons:unpaired.append(dict(capture_scope=key[0],identity=json.loads(key[1]),reasons=reasons,locations=[{k:r[k] for k in ('scope','raw_LF','occurrence','byte_offset')} for r in group]));continue
        c=client[0];b=backend[0];cm={m['name']:m['perf_ns'] for m in c['value']['marks']};bm={m['name']:m['perf_ns'] for m in b['value']['marks']}
        # Linux monotonic clocks on the same node only. Caller must establish host scope.
        if not cm['connect_start']<=bm['accepted']<=bm['request_received']<=cm['final_response_received']:
            unpaired.append(dict(capture_scope=key[0],identity=json.loads(key[1]),reasons=['host_interval_inconsistent']));continue
        spans={}
        for a,z in [('request_pickle_start','request_pickle_done'),('connect_start','connect_done'),('request_send_done','first_response_received')]:spans['client_'+a+'_to_'+z]=(cm[z]-cm[a])/1e6
        for a,z in [('accepted','request_received'),('latent_transfer_start','latent_transfer_host_return'),('decode_body_start','decode_original_sync_end'),('decode_original_sync_start','decode_original_sync_end'),('final_pickle_start','final_pickle_done'),('final_pickle_done','final_send_done')]:spans['backend_'+a+'_to_'+z]=(bm[z]-bm[a])/1e6
        for part in ('prefix','final'):
            for phase in ('colour','sr','colour_sr_original_sync','pixel_pack_host_copy'):
                a=f'{part}_{phase}_start';z=f'{part}_{phase}_end'
                if a in bm and z in bm:spans['backend_'+phase+'_'+part]=(bm[z]-bm[a])/1e6
        pairs.append(dict(capture_scope=key[0],identity=json.loads(key[1]),client_scope=c['scope'],backend_scope=b['scope'],client_raw_LF=c['raw_LF'],backend_raw_LF=b['raw_LF'],host_spans_ms=spans,source_generation_known=json.loads(key[1])['source_generation'] is not None))
    return dict(pairs=pairs,unpaired=unpaired,invalid=invalid,parse_errors=list(parse_errors),scope='Host wall intervals including transport, scheduling and original synchronization. Decode body includes prefix processing/send if triggered. Not pure CUDA kernel time, GPU throughput, presentation or physical acceptance; spans may overlap and must not be summed.')
