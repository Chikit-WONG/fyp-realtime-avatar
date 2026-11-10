"""New-job raw occurrence, independent generations, clocks and conservative scopes."""
import collections,hashlib,importlib.util,json,statistics,sys
from pathlib import Path
W=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('raw816064',W/'raw_review_816064.py');rawmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(rawmod)
P=rawmod.P;J=rawmod.J;V=rawmod.V
read=lambda n:json.loads((V/n).read_text('utf8'))
def put(n,x):(V/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def stats(vals):
 vals=sorted(vals);return dict(n=len(vals),median=statistics.median(vals),p95=vals[int(.95*(len(vals)-1))],maximum=vals[-1]) if vals else dict(n=0)
raw=read('raw-session-correspondence.json');rt=read('runtime-correlation.json');calls=read('calls.json');out={};runtime={}
vad=read('vad-owner-proof.json');pub=read('prompt-state-proof.json');seg=read('segmented-host-proof.json');pcm=read('ordinary-pcm-proof.json')
for step in sorted(J.glob('step-*')):
 a=step.name.rsplit('-',1)[-1];rows,errors=rawmod.parse_engine(step/'private-diagnostics/engine.log');assert not errors
 d=read(a+'-decode-host-phases.json');b=read(a+'-backend-boundary.json');scoped={};fourth={};owned=[]
 for phase,c in raw[a]['calls'].items():
  assert len(c['session_ids'])==1 and c['derived_full_call_equal'];sid=c['session_ids'][0]
  session=[r for r in rows if r['session']==sid];gaps=[]
  for g in c['gaps']:
   ends=[q['emitted']['event'] for q in g['boundaries'] if q.get('emitted')]
   lo=min(q['mono_ns'] for q in ends)-500000000;hi=max(q['mono_ns'] for q in ends)+500000000
   context=[r for r in session if lo<=r['event'].get('mono_ns',0)<=hi and r['event']['stage'] not in ('audio_received','audio_output','video_received','video_presented','selected')]
   emits=[r for r in session if lo<=r['event'].get('mono_ns',0)<=hi and r['event']['stage']=='emitted']
   worker=[x for x in d['decode_traces'] if x['record']['run']==ends[0]['run'] and x['stamps']['submitted_before_original_gate_set']*1e9<=hi and x['stamps']['future_callback_after_original_gate_clear']*1e9>=lo]
   producers=[x for x in d['producer_waits'] if x['record'].get('gate_start_perf',0)*1e9<=hi and x['record'].get('gate_end_perf',0)*1e9>=lo]
   correspondences=[]
   for end in g['boundaries']:
    sr=end.get('source_candidates',[]);links=[]
    for source in sr:
     e=source['event'];windows=[r for r in session if r['event']['stage']=='listen_window' and r['event'].get('run')==e['run'] and r['event'].get('first',1e99)<=e['index']<r['event'].get('end',-1) and 0<=e['mono_ns']-r['event'].get('mono_ns',0)<10_000_000_000]
     ids={(r['event']['generation'],r['event']['index'],r['event']['first'],r['event']['end']) for r in windows}
     traces=[x for x in d['decode_traces'] if x['record']['run']==e['run'] and (x['record']['worker_generation'],x['record']['stage'],x['record']['first_frame'],x['record']['last_frame']+1) in ids]
     backend=[p for p in b['host_trace']['pairs'] if any(all(p['identity'][k]==x['record'][k] for k in ('trace_id','run','worker_generation','stage','first_frame','last_frame')) for x in traces)]
     links.append(dict(source=source,worker_windows=windows,decode_candidates=traces,backend_pairs=backend,unique_decode_identity=len(traces)==1,scope='Source generation is independent of listen_window/worker generation. Window plus run/stage/range and time bound supplies candidate identity; ambiguous candidates stay unverified.'))
    correspondences.append(dict(boundary=end,source_to_worker=links))
   actual=next(x for x in rt[a]['gaps'][phase] if x['event']==g['event']);flats=[]
   for aa,zz in zip(actual['rtc'],actual['rtc'][1:]):
    if all(aa.get(k)==zz.get(k) for k in ('callbacks','framesDecoded','framesReceived','bytesReceived')):flats.append(dict(before=aa,after=zz,ms=zz['t_ms']-aa['t_ms']))
   gaps.append(dict(event=g['event'],raw_engine_context=context,source_worker=correspondences,overlapping_decode_intervals=worker,overlapping_producer_gate_intervals=producers,sampled_RTC_flats=flats,scope='Overlaps are not additive and do not prove unique causal allocation. Unknown RTP is never filled.'))
  scoped[phase]=gaps
  inj=c['injections']
  if len(inj)>=4:
   # The stored injections contain actual browser monotonic timestamps.
   fourth[phase]=dict(injection=inj[3],origin_ms=c['recording_origin_ms'],all_events=c['whole_call']['events'])
 for o in raw[a]['owned']:
  plans=o['worker_plans'];parts=collections.Counter()
  for q in plans:parts[q['event']['phase']]+=q['event']['end_index']-q['event']['first_index']
  contiguous=all(x['event']['end_index']==y['event']['first_index'] for x,y in zip(plans,plans[1:]));e=o['complete']['event']
  assert plans and contiguous and plans[-1]['event']['terminal'] and plans[-1]['event']['end_index']==e['end_index']
  assert parts=={0:32,1:8}
  gate=o['gates'][0]['event'];assert e['presented_index']>=e['end_index']-1 and e['presented_observed_mono']>gate['after_mono']
  owned.append(dict(raw=o,phases=dict(parts),contiguous=contiguous,after_adopt_native_gate_verified=True,native_age_at_complete_ms=(e['mono_ns']/1e9-e['presented_observed_mono'])*1000,scope='Exact end-1 separately reported. Native callback does not establish physical display.'))
 reserves=[r for r in rows if r['event']['stage']=='handoff_reserve_state'];issues=[];actualstats={}
 if a=='AX':
  for r in reserves:
   e=r['event']
   if not (0<=e['no_progress_ms']<=e['elapsed_ms']+.001 and e['actual_deficit_ms']<=e['required_budget_ms']):issues.append(r)
  actualstats={k:stats([r['event'][k] for r in reserves]) for k in ('required_budget_ms','actual_deficit_ms','elapsed_ms','no_progress_ms','best_deficit_ms')}
 assert not issues
 assert all(o['byte_counts_agree'] for o in raw[a]['ordinary'])
 stagecounts=collections.Counter(r['event']['stage'] for r in rows)
 bd=b['host_trace']['pairs']; spans=sorted({k for p in bd for k in p['host_spans_ms']})
 top=sorted(d['decode_traces'],key=lambda x:x['durations_ms']['exchange_host_elapsed'],reverse=True)[:5]
 out[a]=dict(raw_log_sha256=raw[a]['raw_log_sha256'],whole_call=scoped,fourth_ordinary=fourth,owned=owned,
  decode_stats={k:stats([x['durations_ms'][k] for x in d['decode_traces']]) for k in d['decode_traces'][0]['durations_ms']},largest_exchanges=top,
  backend_stats={k:stats([p['host_spans_ms'][k] for p in bd if k in p['host_spans_ms']]) for k in spans},backend_pair_count=len(bd),
  reserve=dict(snapshots=len(reserves),fields=actualstats,issues=issues,ordinary_wait=len(raw[a]['ordinary']),ordinary_admit=sum(len(o['admits']) for o in raw[a]['ordinary']),inventory=len(raw[a]['idle_inventory']),all_bytes_agree=True,below_minimum=sum(bool(o['below_minimum']) for o in raw[a]['ordinary']),deferred_stage_counts={k:v for k,v in stagecounts.items() if any(w in k for w in ('ordinary','deferred','cancel','reserve','idle_ready'))},PCM_content_dump=False,scope='Snapshot intervals can span ordinary and replacement waits. No timeout was reproduced; AW lacks exact required/progress fields. No below-minimum/force-flush branch observed.'))
 closes=[x['closes'][0] for x in vad[a]['sessions'].values()];x=rt[a];pr=x['interrupt_restart'];prime=[]
 for q in pr:
  sid=raw[a]['calls'][q['phase']]['session_ids'][0];sr=[r for r in rows if r['session']==sid];fw=q['first_window'];fs=q['first_source']
  exact_windows=[r for r in sr if any(r['event']==w for w in fw)];exact_source=[r for r in sr if r['event']==fs]
  assert len(exact_windows)==len(fw) and len(exact_source)==1 and len({w['run'] for w in fw})==1 and fs['run']==fw[0]['run']
  assert all(w['generation']==q['ack']['generation'] and w['first']==q['ack']['first_frame'] for w in fw)
  prime.append(dict(phase=q['phase'],session=sid,worker_generation=q['ack']['generation'],source_generation=fs['generation'],sample_exact=q['prime_sample_arithmetic_exact'],sample_count=q['ack']['restart_prime']['appended_samples'],window_refs=exact_windows,source_ref=exact_source[0],false_to_true_ms=q['not_ready_to_ready_ms'],ack_to_source_ms=q['ack_to_source_ms']))
 assert all(z['two_owners_before_ack'] for z in x['ACKs']) and all(z['sample_exact'] for z in prime)
 runtime[a]=dict(ACKs=len(x['ACKs']),two_owners_before_ACK=True,prime=prime,VAD_sessions=len(closes),VAD_frames=sum(c['snapshot']['completed'] for c in closes),max_native=max(c['snapshot']['max_inflight'] for c in closes),max_input=max(c['input_peak'] for c in closes),input_cap=8,threads_exited=all(not c['snapshot']['thread_alive'] for c in closes),resets=sum(c['snapshot']['resets_applied'] for c in closes),publication_count=pub[a]['publication_count'],terminals=pub[a]['terminal_count'],memory_errors=pub[a]['errors'],HTTP409=pub[a]['http409'],segments=seg[step.name],allocator=json.loads((step/'allocator-runtime.json').read_text('utf8')))
put('recorded-counterexamples.json',dict(job='816064',arms=out,scope='Original byte LF, occurrence and actual sessions. Host phases overlap, source and worker generations are independent, no pure CUDA/kernel/DiT bottleneck or causal speedup inferred.'))
put('compact-runtime-proof.json',dict(arms=runtime,limits=dict(idle_pool_GiB=8,combined_GiB=32,history_per_GPU_GiB=16,driver_free_GiB=10,source_frames=128,entries=32,host_segment_latents=2),scope='No per-token endpoints from segment counts, no physical playback claim; VAD reset and >1 native concurrency untriggered. Each exact prime window/source checked within actual session; generation roles retained.'))
selection=dict(dense=[['AW','warmup',2.5,3.8],['AW','pair-1',.8,4.2],['AW','pair-1',39.2,46.2],['AW','stress-early',39.3,41.2],['AW','stress-late',82.2,83.8],['AX','pair-1',50.6,52.1],['AX','pair-2',38.3,40.0],['AX','stress-early',37.5,39.1]],full=[['AW','warmup'],['AW','pair-1'],['AW','stress-early'],['AW','stress-late'],['AX','pair-1'],['AX','pair-2'],['AX','stress-early']],scope='Selected from this job whole-call audit, including startup, longest hold, source advances, fourth ordinary and exact owned endpoint. All captures remain in immutable export.')
put('counterexample-selection.json',selection)
print(json.dumps({a:dict(gaps=sum(len(x) for x in o['whole_call'].values()),backend=o['backend_pair_count'],ordinary=o['reserve']['ordinary_wait'],inventory=o['reserve']['inventory'],runtime_ACKs=runtime[a]['ACKs']) for a,o in out.items()}))
