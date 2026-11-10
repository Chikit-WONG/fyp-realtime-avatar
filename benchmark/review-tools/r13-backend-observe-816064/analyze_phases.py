"""Read raw-LF host probes; keep elapsed intervals separate from CUDA and presentation."""
import argparse,collections,hashlib,json,math,re
from pathlib import Path
MARKERS=re.compile(rb'\[(FypDecodePhase|FypProducerPhase)\] ')
REQUIRED=['submitted_before_original_gate_set','task_started','latent_host_copy_done',
          'exchange_start','final_response_received','response_and_first_frame_processing_done',
          'rgb_dump_done_or_disabled','task_body_end','future_callback_after_original_gate_clear']
def finite(x):return isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
def parse(path):
    path=Path(path);raw=path.read_bytes();file_sha=hashlib.sha256(raw).hexdigest();rows=[];errors=[];offset=0;occurrences=collections.Counter()
    for lf,line in enumerate(raw.split(b'\n'),1):
        for m in MARKERS.finditer(line):
            kind=m.group(1).decode();occurrences[kind]+=1
            ref=dict(file=str(path.resolve()),file_sha256=file_sha,
                     lf=lf,byte_offset=offset+m.start(),marker_occurrence=occurrences[kind])
            try:
                value=json.JSONDecoder().raw_decode(line[m.end():].decode('utf8'))[0]
                if not isinstance(value,dict):raise ValueError('record is not object')
                rows.append(dict(kind=kind,ref=ref,data=value))
            except (ValueError,UnicodeError) as e:errors.append(dict(ref=ref,error=str(e)))
        offset+=len(line)+1
    return rows,errors
def decode(row):
    d=row['data'];r=dict(ref=row['ref'],record=d,valid=False,errors=[])
    try:
        assert isinstance(d.get('trace_id'),str) and d['trace_id'],'trace_id'
        assert isinstance(d.get('pid'),int) and d['pid']>0,'pid'
        assert d.get('outcome')=='complete','non-complete outcome'
        assert d.get('dropped_marks')==0,'dropped or missing mark count'
        assert isinstance(d.get('marks'),list) and len(d['marks'])<=32,'marks'
        stamps={};prefix=[];prefix_open=None;previous=-math.inf
        for m in d['marks']:
            name=m['name'];stamp=m['perf']
            assert isinstance(name,str) and finite(stamp) and stamp>=previous,'non-monotonic or invalid clock'
            assert isinstance(m.get('thread'),int),'thread identity missing'
            previous=stamp
            if name=='prefix_callback_start':
                assert prefix_open is None,'nested prefix callback'
                prefix_open=stamp
            elif name=='prefix_callback_end':
                assert prefix_open is not None,'prefix end without start'
                prefix.append([prefix_open,stamp]);prefix_open=None
            else:
                assert name not in stamps,'duplicate phase name'
                stamps[name]=stamp
        assert prefix_open is None,'incomplete prefix callback'
        assert all(n in stamps for n in REQUIRED),'required mark missing'
        assert [stamps[n] for n in REQUIRED]==sorted(stamps[n] for n in REQUIRED),'required phases out of order'
        for a,b in prefix:assert stamps['exchange_start']<=a<=b<=stamps['final_response_received'],'prefix outside exchange'
        has_publish='remainder_publish_start' in stamps
        publish_names=['remainder_publish_start','remainder_publish_returned','hls_write_done_or_disabled','archive_write_done_or_disabled']
        assert all(n in stamps for n in publish_names) if has_publish else not any(n in stamps for n in publish_names),'incomplete publish phases'
        if has_publish:
            ordered=['rgb_dump_done_or_disabled']+publish_names+['task_body_end']
            assert [stamps[n] for n in ordered]==sorted(stamps[n] for n in ordered),'publish phases out of order'
        assert all(isinstance(d.get(n),int) for n in ['first_frame','last_frame','frames']),'frame indices'
        assert d['frames']>0 and d['last_frame']-d['first_frame']+1==d['frames'],'frame range mismatch'
        r['scope_verified']=bool(isinstance(d.get('run'),str) and d['run'] and
            isinstance(d.get('worker_generation'),int) and d['worker_generation']>=0 and
            isinstance(d.get('producer_id'),int) and d['producer_id']>0)
        r['source_generation_verified']=d.get('source_generation') is not None
        def ms(a,b):return (stamps[b]-stamps[a])*1000
        r['durations_ms']=dict(queue_and_submit_to_task=ms(REQUIRED[0],REQUIRED[1]),
            latent_host_copy=ms('task_started','latent_host_copy_done'),
            exchange_host_elapsed=ms('exchange_start','final_response_received'),
            prefix_callback_host_elapsed=sum((b-a)*1000 for a,b in prefix),
            final_response_to_body_end=ms('final_response_received','task_body_end'),
            body_to_after_clear_callback=ms('task_body_end',REQUIRED[-1]),
            entire_observed_guard_window=ms(REQUIRED[0],REQUIRED[-1]))
        if has_publish:
            r['durations_ms'].update(publish_enqueue=ms(publish_names[0],publish_names[1]),
                hls_write_or_disabled=ms(publish_names[1],publish_names[2]),
                archive_write_or_disabled=ms(publish_names[2],publish_names[3]))
        r.update(valid=True,stamps=stamps,prefix_callback_intervals=prefix)
    except (AssertionError,KeyError,TypeError,ValueError) as e:r['errors'].append(str(e))
    return r
def analyze(paths):
    rows=[];errors=[]
    for path in paths:
        a,b=parse(path);rows+=a;errors+=b
    traces=[decode(r) for r in rows if r['kind']=='FypDecodePhase']
    identities=collections.Counter((t['ref']['file'],t['record'].get('pid'),str(t['record'].get('trace_id'))) for t in traces)
    for t in traces:
        key=(t['ref']['file'],t['record'].get('pid'),str(t['record'].get('trace_id')))
        if identities[key]!=1:t['valid']=False;t['errors'].append('duplicate trace identity')
    waits=[]
    for row in rows:
        if row['kind']!='FypProducerPhase':continue
        d=row['data'];w=dict(ref=row['ref'],record=d,status='unverified',host_overlaps=[])
        a,b=d.get('gate_start_perf'),d.get('gate_end_perf')
        if not (finite(a) and finite(b) and b>=a and isinstance(d.get('pid'),int) and isinstance(d.get('producer_id'),int)):
            w['reason']='missing or invalid host interval and identity';waits.append(w);continue
        reported=d.get('decoder_gate_wait_ms')
        if not finite(reported) or abs(reported-(b-a)*1000)>.02:
            w['reason']='elapsed field does not agree with host interval';waits.append(w);continue
        intervals=[]
        for t in traces:
            x=t['record']
            if not (t['valid'] and t['scope_verified'] and t['ref']['file']==row['ref']['file']
                    and x['pid']==d['pid'] and x['producer_id']==d['producer_id']):continue
            st=t['stamps'];left=max(a,st[REQUIRED[0]]);right=min(b,st[REQUIRED[-1]])
            if right<=left:continue
            intervals.append((left,right,x['trace_id']))
            w['host_overlaps'].append(dict(trace_id=x['trace_id'],run=x['run'],
                worker_generation=x['worker_generation'],source_generation=x.get('source_generation'),
                decode_stage=x['stage'],decode_first=x['first_frame'],decode_last=x['last_frame'],
                decode_ref=t['ref'],observed_guard_window_overlap_ms=(right-left)*1000,
                post_final_response_host_overlap_ms=max(0,min(b,st['task_body_end'])-max(a,st['final_response_received']))*1000))
        boundaries=sorted({a,b}|{v for left,right,_ in intervals for v in (left,right)})
        unique=ambiguous=uncovered=0.
        for left,right in zip(boundaries,boundaries[1:]):
            middle=(left+right)/2
            n=sum(x<=middle<y for x,y,_ in intervals)
            if n==0:uncovered+=(right-left)*1000
            elif n==1:unique+=(right-left)*1000
            else:ambiguous+=(right-left)*1000
        w.update(unique_observed_window_overlap_ms=unique,ambiguous_overlap_ms=ambiguous,uncovered_ms=uncovered)
        w['status']='ambiguous_overlapping_traces' if ambiguous>0 else 'multiple_scopes' if len(intervals)>1 else 'one_host_interval_match' if intervals else 'no_host_interval_match'
        # No causal assignment: gate is polled every 5 ms and clear is bracketed, not timestamped.
        w['causal_attribution_verified']=False
        waits.append(w)
    return dict(schema=1,raw_LF=True,parse_errors=errors,decode_traces=traces,producer_waits=waits,
        summary=dict(traces=len(traces),valid_traces=sum(t['valid'] for t in traces),
                     producer_records=len(waits),parse_errors=len(errors)),
        limitations=['Host-clock intervals only; no CUDA event/kernel/DMA-completion measurement.',
        'Final response receipt differs from prefix callback and is later than backend completion.',
        'Publish return is enqueue, not JPEG completion or native/browser presentation.',
        'Original gate set/clear lie inside observation brackets; producer polls at 5 ms.',
        'Producer interval overlap is not causal proof; stage number is never a join key.',
        'Source generation remains unknown when absent; worker generation is independent.',
        'Only records in the same raw log and matching process/producer identities are correlated.'])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('logs',nargs='+',type=Path);ap.add_argument('--out',required=True,type=Path)
    args=ap.parse_args();assert len({p.resolve() for p in args.logs})==len(args.logs),'duplicate input path'
    result=analyze(args.logs);args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result['summary']))
if __name__=='__main__':main()
