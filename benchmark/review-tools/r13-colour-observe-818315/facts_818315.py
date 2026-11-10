from pathlib import Path
import json,hashlib,statistics,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');J=P/'output/r13-colour-observe-20261110-r1/job-818315';R=J/'review'
read=lambda n:json.loads((R/n).read_text('utf8'))
d=read('recorded-counterexamples.json')['arms']['AY'];raw=read('raw-session-correspondence.json')['AY'];hosts=read('AY-host-step-phases.json')['raw']['rows'];calls=read('calls.json')['AY'];audit=read('full-call-audit.json')['AY'];runtime=read('compact-runtime-proof.json')['arms']['AY'];backend=read('AY-backend-boundary.json')['host_trace']['pairs']
def host_short(x):
 r=x['record'];return dict(raw_LF=x['raw_LF'],occurrence=x['occurrence'],identity={k:v for k,v in r.items() if k!='marks'},intervals_ms=x['intervals_ms'],verified=x['verified'])
events=[]
for phase,evs in d['whole_call'].items():
 for ev in evs:
  boundaries=ev['source_worker'];pairs=[]
  for x in boundaries:
   for sw in x['source_to_worker']:
    for dc in sw['decode_candidates']:
     dr=dc['record'];hs=[h for h in hosts if h['verified'] and all(h['record'].get(k)==dr.get(k) for k in ['pid','run','worker_generation','stage']) and h['record']['first']==dr['first_frame'] and h['record']['last']==dr['last_frame']]
     pairs.append(dict(engine_source=sw['source'],decode_ref=dc['ref'],decode_identity={k:v for k,v in dr.items() if k!='marks'},decode_durations=dc['durations_ms'],host_candidates=[host_short(h) for h in hs],source_generation_kept_independent=True))
  emits=[x['boundary']['emitted']['event'] for x in boundaries if x['boundary'].get('emitted')]
  overlapping=[]
  if len(emits)==2:
   lo,hi=[e['mono_ns']/1e9 for e in emits]
   for h in hosts:
    marks=dict(h['record']['marks']);start=marks.get('entry');end=marks.get('finish')
    if start is not None and end is not None and min(hi,end)>max(lo,start):overlapping.append(host_short(h)|dict(window_overlap_ms=(min(hi,end)-max(lo,start))*1000))
  events.append(dict(phase=phase,event=ev['event'],source_decode_host_candidates=pairs,host_time_overlaps=overlapping,overlap_scope='Temporal overlap only. Independent source/worker generations and before/after restore scopes remain explicit. Do not attach an earlier-generation maximum to a later source frame or add nested/parallel spans.'))
ep=R/'host-step-event-correlation.json';ep.write_text(json.dumps(dict(job='818315',events=events,limits=['Rank-0 main worker only; no new producer observer.','Source generation absent from worker observations.','Model invocation may include host scheduling/collectives and previously queued work; not pure DiT/CUDA kernel duration.','No paired AZ runtime or causal optimization result; PreSTP gate remains false.']),indent=2)+'\n','utf8')
maxdc=d['largest_exchanges'][0];maxback=max(backend,key=lambda x:x['host_spans_ms'].get('backend_colour_final',0))
natural=[]
for x in raw['natural_tail']:
 s=x['start']['event'];want=list(range(s['first_index'],s['last_index']+1));em=[z['event']['index'] for z in x['emitted']];src=[z['event']['index'] for z in x['source']]
 natural.append(dict(session=x['session'],start_LF=x['start']['raw_LF'],first=s['first_index'],last=s['last_index'],source_generation=s['generation'],continuous_source=src==want,continuous_emitted=em==want,exact_native_terminal=bool(x['exact_native_terminal']),drained_is_sending_only=True))
facts=dict(job='818315',epoch=time.time(),captured_arms=['AY'],missing_arms=['AZ'],complete_calls={p:c['input_sequence_complete'] for p,c in calls.items()},paired_calls=0,paired_comparison_available=False,comparison_commands_returned_zero_without_producing_media=True,
 formal_descriptive=read('summary.json')['AY']['formal_complete_descriptive'],early_late=[{k:v for k,v in x.items() if k!='full_interval'} for x in read('latencies.json') if x['call'].startswith('stress-')],
 whole_call=dict(events=sum(len(c['events']) for c in audit.values()),display_or_callback_250=sum(1 for c in audit.values() for e in c['events'] if max(e['display_gap_ms'],e['callback_gap_ms'])>=250),source_forward_500=sum(1 for c in audit.values() for e in c['events'] if (e['source_advance_ms'] or 0)>=500),max_gap_ms=max(e['display_gap_ms'] for c in audit.values() for e in c['events']),unknown_callbacks=sum(c['unmatched_callbacks'] for c in audit.values()),terminal_gaps=[dict(phase=p,gap=c['terminal_gap']) for p,c in audit.items() if c['terminal_gap']],clock_anomalies=[dict(phase=p,anomalies=c['clock_anomalies']) for p,c in audit.items() if c['clock_anomalies']],fourth_ordinary_post_events={p:sum(e['end_ms']>=v['injection']['scheduled_start_t_ms']-v['origin_ms'] for e in v['all_events']) for p,v in d['fourth_ordinary'].items()},warmup_events=len(audit['warmup']['events'])),
 raw_log=dict(events=raw['raw_event_count'],derived_events=raw['derived_event_count'],derived_equals_raw_in_order=raw['derived_equals_raw_in_order'],parse_errors=raw['parse_errors'],SHA=raw['raw_log_sha256'],linked_proofs=len(read('raw-linked-runtime-proofs.json')['AY']['linked']),unmatched_links=len(read('raw-linked-runtime-proofs.json')['AY']['unmatched'])),
 decode=read('AY-decode-host-phases.json')['summary'],max_exchange=dict(ref=maxdc['ref'],identity={k:v for k,v in maxdc['record'].items() if k!='marks'},durations_ms=maxdc['durations_ms']),max_colour_backend=maxback,backend_stats=d['backend_stats'],host_step=read('host-step-phase-proof.json'),colour=read('colour-phase-proof.json'),host_step_largest={k:dict(raw_LF=v[0]['raw_LF'],identity={kk:vv for kk,vv in v[0]['record'].items() if kk!='marks'},interval_ms=v[0]['interval_ms']) for k,v in read('AY-host-step-phases.json')['largest_separate_intervals'].items()},
 ordinary=dict(wait=len(raw['ordinary']),admit=sum(len(x['admits']) for x in raw['ordinary']),all_counts_agree=all(x['byte_counts_agree'] for x in raw['ordinary']),below_minimum=sum(x['below_minimum'] for x in raw['ordinary']),all_waits_have_emitted=all(x['pre_admit_emitted'] for x in raw['ordinary']),PCM_content_dump=False,short_force_flush_covered=False,reserve=d['reserve']),
 owned=[dict(session=x['raw']['session'],end_minus_one=x['raw']['complete']['event']['end_index']-1,source_generation=x['raw']['complete']['event']['generation'],phases=x['phases'],contiguous=x['contiguous'],exact_native=x['raw']['exact_native_observed'],emitted=bool(x['raw']['exact_emitted_end_minus_one']),browser=bool(x['raw']['exact_browser_end_minus_one']),after_adopt_gate=x['after_adopt_native_gate_verified']) for x in d['owned']],natural_tail=natural,
 runtime={k:v for k,v in runtime.items() if k not in ['prime','segments','allocator']},prime=[{k:v for k,v in x.items() if k not in ['window_refs','source_ref']} for x in runtime['prime']],loop_raw_record_count=len(read('event-loop-raw-lines.json')['AY']['lag_lines']),limits=['Service-ready missing for AZ; GPU admission and valid launch identity do not establish runtime.','Input complete and generated/emitted/native/browser evidence are separate from physical playback.','No GPU PCM content dump/short-flush coverage, no new producer observer or source generation in worker traces.','No causal speedup, colour subphase, pixel benefit, pure DiT bottleneck, pruning or PreSTP acceptance.'],accepted=False)
(R/'review-facts.json').write_text(json.dumps(facts,indent=2,ensure_ascii=False)+'\n','utf8')
print(json.dumps({k:facts[k] for k in ['whole_call','ordinary','owned','natural_tail','prime']},ensure_ascii=False))
