"""Occurrence-preserving counterexample and owned-plan supplement for 814404."""
import collections,hashlib,json,sys
from pathlib import Path
J=Path(sys.argv[1]).resolve();V=J/'review'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(n,x):(V/n).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
raw=read(V/'raw-session-correspondence.json');rt=read(V/'runtime-correlation.json');owned=read(V/'owned-action-proof.json');result={};plans={}
for step in sorted(J.glob('step-*')):
 arm=step.name.rsplit('-',1)[-1];ep=step/'private-diagnostics/engine.log';wp=step/'private-diagnostics/liveact.log';el=ep.read_bytes().split(b'\n');wl=wp.read_bytes().split(b'\n');events=[];session=0
 for i,b in enumerate(el,1):
  if b'avtrace ' not in b:continue
  e=json.loads(b.decode('utf8','replace').split('avtrace ',1)[1])
  if e['stage']=='run_switch':session+=1
  events.append(dict(raw_LF=i,session=session,event=e))
 detail={}
 for phase,gaps in rt[arm]['gaps'].items():
  scope=[r for r in events if r['session']==raw[arm]['phase_sessions'][phase]];entries=[]
  for g in gaps:
   endpoints=[x['emitted'] for x in g['boundaries'] if x['emitted']]
   if not endpoints:entries.append(dict(browser=g,identity_context_unavailable=True));continue
   lo=min(x['mono_ns'] for x in endpoints)-500_000_000;hi=max(x['mono_ns'] for x in endpoints)+500_000_000
   if len(endpoints)==1:
    duration=max(g['event']['display_gap_ms'] or 0,g['event']['callback_gap_ms'])
    if g['boundaries'][0]['emitted'] is None:lo-=int(duration*1e6)
    else:hi+=int(duration*1e6)
   context=[r for r in scope if lo<=r['event'].get('mono_ns',0)<=hi]
   states=[r for r in context if r['event']['stage'] not in ['audio_received','audio_output','video_received','video_presented','selected']]
   flats=[];stats=g['rtc'];keys=['callbacks','framesDecoded','framesReceived','bytesReceived']
   for a,b in zip(stats,stats[1:]):
    if all(a.get(k)==b.get(k) for k in keys):flats.append(dict(start_recording_ms=a['recording_ms'],end_recording_ms=b['recording_ms'],flat_ms=b['t_ms']-a['t_ms'],before=a,after=b))
   entries.append(dict(browser=g,raw_engine_context=states,clock_window_ns=[lo,hi],sampled_RTC_flats=flats,unknown_identity_inferred=False,causal_stack_attribution=False))
  detail[phase]=entries
 # Exact ActionPlan release command and 32+8 frame boundaries, independent of
 # whether the native callback happened to sample the exact terminal frame.
 records=owned[arm]['stress-early']['records'];assert len(records)==1;o=records[0];terminal=raw[arm]['owned'][0];end=terminal['complete']['event']['end_index'];run=terminal['complete']['event']['run'];cmd=str(o['ack']['release_id']);actual=[]
 for i,b in enumerate(wl,1):
  t=b.decode('utf8','replace');prefix='[ActionPlan]['+run+'] '
  if prefix not in t:continue
  e=json.loads(t.split(prefix,1)[1])
  if str(e.get('command_id'))==cmd:actual.append(dict(raw_LF=i,run=run,event=e))
 assert len(actual)==4 and actual[-1]['event']['end_index']==end and actual[0]['event']['first_index']==end-40
 assert all(a['event']['end_index']==b['event']['first_index'] for a,b in zip(actual,actual[1:]))
 assert sum(x['event']['end_index']-x['event']['first_index'] for x in actual if x['event']['phase']==0)==32
 assert actual[-1]['event']['phase']==1 and actual[-1]['event']['end_index']-actual[-1]['event']['first_index']==8
 plans[arm]=dict(worker_sha256=sha(wp),worker_phases=actual,offer_ACK=o,native_gate=terminal,exact_native_end_minus_one_verified=terminal['exact_native_end_minus_one_verified'],scope='Exact end-1 is emitted and browser mapped. Native sampling reached end, not exact end-1; this missing native endpoint is unverified, not inherited from the previous job.')
 result[arm]=dict(engine_sha256=sha(ep),worker_sha256=sha(wp),all_call_gaps=detail)

phases=read(V/'AW-decode-host-phases.json');slow=max(phases['decode_traces'],key=lambda x:x['durations_ms']['exchange_host_elapsed']);assert slow['record']['first_frame']==4097
step=J/'step-002-AW';wl=(step/'private-diagnostics/liveact.log').read_bytes().split(b'\n');lf=slow['ref']['lf'];stage=slow['record']['stage'];cadences=[];producers=[]
for i,b in enumerate(wl,1):
 t=b.decode('utf8','replace')
 for marker,dest in [('[FypCadence] ',cadences),('[FypProducerPhase] ',producers)]:
  if marker in t:
   body=t.split(marker,1)[1];e,end=json.JSONDecoder().raw_decode(body);dest.append(dict(raw_LF=i,event=e,trailing_raw_text=body[end:]))
cadence=next(x for x in reversed(cadences) if x['raw_LF']<lf and x['event'].get('stage')==stage and x['event'].get('first_frame')==slow['record']['first_frame'])
following=[x for x in phases['decode_traces'] if x['record']['worker_generation']==slow['record']['worker_generation'] and x['record']['stage']==stage+1 and x['ref']['lf']>lf]
wait=next(x for x in phases['producer_waits'] if x['ref']['lf']>lf and x['record']['index']==stage+2)
context=[dict(raw_LF=i,text=wl[i-1].decode('utf8','replace')) for i in range(cadence['raw_LF'],wait['ref']['lf']+2)]
gaps=result['AW']['all_call_gaps']['pair-3'];gap=next(x for x in gaps if x['browser']['event']['source_indices']==[4096,4097])
relevant=[r for r in gap['raw_engine_context'] if r['event']['stage'] in ['listen_window','listen_service','source','emitted'] and r['event'].get('index') in [stage,stage+1,stage+2,4096,4097]]
put('recorded-counterexamples.json',dict(job='814404',all_whole_call_raw_context=result,largest_decode_exchange=dict(trace=slow,next_trace=following,producer_wait=wait,worker_cadence=cadence,worker_original_LF=context,source_gap=gap['browser']['event'],engine_records=relevant,source_generation=0,worker_generation=slow['record']['worker_generation'],source_generation_in_probe=None,causal_DiT_kernel_verified=False,scope='The exact subsequent source4097 arrives after the 4781ms host exchange. Producer501 waits on overlapping519/520 observed windows; do not add overlaps or call exchange pure VAE/kernel. Model/existing_sync includes queues and original sync.'),limitations=['Sampled flat counters bound receive/decode progression, not packet-level network diagnosis.','Instantaneous loop stacks do not explain an entire delay.','All unknown identities, repeated stages and multi-window ambiguities retained.']))
put('owned-raw-plan-proof.json',plans)
print(json.dumps(dict(gaps={a:sum(len(x) for x in d['all_call_gaps'].values()) for a,d in result.items()},slow_exchange_ms=slow['durations_ms']['exchange_host_elapsed'],producer_wait_status=wait['status'],exact_native_end_minus_one={a:x['exact_native_end_minus_one_verified'] for a,x in plans.items()})))
