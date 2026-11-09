"""Raw-byte LF, occurrence and session evidence for completed job 814404.

Read-only with respect to the immutable export; writes derived review proofs.
Unknown feedback and failed waits remain unknown/failed.
"""
import collections, gzip, hashlib, json, math, sys
from pathlib import Path
J=Path(sys.argv[1]).resolve(); V=J/'review'; P=J.parents[2]
sys.path.insert(0,str(P/'fyp-realtime-avatar'))
from benchmark.r13_handoff import align, frame_time
def read(p):return json.loads(p.read_text('utf-8-sig'))
def key(e):return json.dumps(e,sort_keys=True,separators=(',',':'))
def put(n,d):(V/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
calls=read(V/'calls.json');metrics=read(V/'metrics.json');audit=read(V/'full-call-audit.json');result={}
assert (V/'blind-observations.json').is_file()
for step in sorted(J.glob('step-*')):
 arm=step.name.rsplit('-',1)[-1]; path=step/'private-diagnostics/engine.log';raw=path.read_bytes();lines=raw.split(b'\n');rows=[];offset=0;sid=0;bykey=collections.defaultdict(list);sessions=collections.defaultdict(list);parse_errors=[]
 for lf,line in enumerate(lines,1):
  text=line.decode('utf8','replace');e=None
  try:
   if 'avtrace ' in text:e=json.loads(text.split('avtrace ',1)[1])
   elif 'gesture history offer:' in text or 'playback rewind applied:' in text:
    marker='gesture history offer:' if 'gesture history offer:' in text else 'playback rewind applied:'
    e=dict(stage='gesture_history_offer' if marker.startswith('gesture') else 'playback_rewind_ack',wall=text[:23],detail=json.loads(text.split(marker,1)[1].strip()))
  except ValueError as exc:parse_errors.append(dict(raw_LF=lf,byte_offset=offset,error=str(exc),text=text))
  if e is not None:
   if e['stage']=='run_switch':sid+=1
   r=dict(raw_LF=lf,byte_offset=offset,order=len(rows),session=sid,event=e)
   rows.append(r);sessions[sid].append(r);bykey[key(e)].append(r)
  offset+=len(line)+1
 trace=[json.loads(l) for l in gzip.decompress((step/'trace.jsonl.gz').read_bytes()).split(b'\n') if l.strip()]
 assert [r['event'] for r in rows]==trace,(arm,'raw LF extraction differs from immutable trace')
 assert not parse_errors,(arm,parse_errors)
 def ref(e):
  if e is None:return None
  e={k:v for k,v in e.items() if k!='trace_LF'};matches=bykey[key(e)]
  assert len(matches)==1,(arm,'ambiguous occurrence',e,len(matches))
  return matches[0]
 def getscope(r):return sessions[r['session']]
 def raw_span(lo,hi):return [dict(raw_LF=i,text=lines[i-1].decode('utf8','replace')) for i in range(lo,hi+1)]
 phases={};mapped={};whole={};fourth={}
 for phase,c in calls[arm].items():
  b=read(Path(c['metrics_file']));joined,_=align(b['frames'],trace);origin=metrics[arm][phase]['recording_origin_ms'];ids=sorted({ref(e)['session'] for _,e in joined if e})
  assert len(ids)==1,(arm,phase,ids)
  phases[phase]=ids[0];mapped[phase]=joined;transitions=[];gaps=[]
  for (f0,e0),(f1,e1) in zip(joined,joined[1:]):
   same=bool(e0 and e1 and e0['run']==e1['run']);advance=e1['source_pts_ms']-e0['source_pts_ms'] if same else None
   if max(frame_time(f1)-frame_time(f0),f1['t_ms']-f0['t_ms'])>=250 or advance is not None and advance>=500:
    gaps.append(dict(before=ref(e0),after=ref(e1),before_frame=f0,after_frame=f1,start_ms=frame_time(f0)-origin,end_ms=frame_time(f1)-origin,source_advance_ms=advance))
   if e0 and e1 and (not same or e0['generation']!=e1['generation']):transitions.append(dict(before=ref(e0),after=ref(e1),start_ms=frame_time(f0)-origin,end_ms=frame_time(f1)-origin))
  unknown=[dict(frame=f,recording_ms=frame_time(f)-origin,exact_identity_verified=False) for f,e in joined if e is None]
  whole[phase]=dict(session=ids[0],gaps=gaps,all_generation_or_run_transitions=transitions,unknown_callbacks=unknown,last_callback=joined[-1][0],last_emitted=ref(joined[-1][1]),terminal_gap=audit[arm][phase]['terminal_gap'])
  if len(c['turns'])==4:
   turn=c['turns'][3];t=turn['input_start_ms']-origin
   fourth[phase]=dict(turn=turn,input_recording_ms=t,gaps_after_input=[g for g in audit[arm][phase]['events'] if g['end_ms']>=t])
 def phase_for(r):return next((p for p,s in phases.items() if s==r['session']),None)
 ordinary=[]
 for o in read(V/'ordinary-pcm-proof.json')[arm]['occurrences']:
  start=ref(o['start']);admit=ref(o['admit']);begin=ref(o['original_begin']);opened=ref(o['playback_open']);reserve=ref(o['preceding_original_reserve_ready']);em=[ref(e) for e in o['pre_admit_emitted']]
  assert all(r['session']==start['session'] for r in em)
  complete=all(r is not None for r in [admit,begin,opened,reserve]);end_order=admit['order'] if admit else getscope(start)[-1]['order']+1
  if complete:
   assert all(r['session']==start['session'] for r in [admit,begin,opened,reserve])
   assert start['order']<=reserve['order']<admit['order']<opened['order']<begin['order']
   assert admit['event']['buffered_pcm_bytes']==begin['event']['pcm_bytes']
   assert admit['event']['generation']==start['event']['generation'] and admit['event']['run']==start['event']['run']
  states=[r for r in getscope(start) if start['order']<r['order']<end_order and r['event']['stage']=='handoff_reserve_state']
  ordinary.append(dict(occurrence=o['occurrence'],phase=phase_for(start),start=start,reserve=reserve,admit=admit,playback_open=opened,original_begin=begin,end_order=end_order,wait_ms=o['wait_to_admit_ms'],emitted_count=len(em),first_emitted=em[:1],last_emitted=em[-1:],complete=complete,below_minimum=o['below_minimum_admission'],reserve_states=states,PCM_content_dump_present=False))
 inventory=[]
 for row in rows:
  e=row['event']
  if e['stage']!='fyp_idle_ready_inventory':continue
  scope=getscope(row);before=[r for r in scope if r['order']<row['order']];after=[r for r in scope if r['order']>row['order']]
  windows=[r for r in before if r['event']['stage']=='listen_window' and r['event'].get('run')==e['run'] and r['event'].get('generation')==e['generation'] and abs(r['event'].get('required',-1)*1000-e['target_ms'])<1e-6]
  selected=[r for r in before if r['event']['stage']=='selected' and r['event'].get('run')==e['run'] and r['event'].get('generation')==e['source_generation'] and r['event'].get('index')==e['drawn']]
  admission=next((r for r in after if r['event']['stage']=='idle_admission' and r['event'].get('run')==e['run']),None)
  enclosing=[o for o in ordinary if o['start']['session']==row['session'] and o['start']['order']<row['order']<o['end_order']]
  ok=bool(windows and selected and admission and abs(admission['event']['target_ms']-e['target_ms'])<1e-6 and len(enclosing)==1)
  parent=enclosing[0] if len(enclosing)==1 else None
  if parent:ok=ok and parent['start']['event']['generation']==e['source_generation']
  states=[r for r in (parent['reserve_states'] if parent else []) if r['order']>row['order']]
  snap=next((r for r in states if r['event'].get('same_pacer') and r['event'].get('display')=='listen' and not r['event'].get('pending') and r['event'].get('retiring') is None and abs(r['event'].get('budget_ms',-1)-e['ready_inventory_ms'])<1e-6 and abs(r['event'].get('drawn',-1)*1000-e['drawn']*50)<1e-6),None)
  inventory.append(dict(marker=row,phase=phase_for(row),announced_window=windows[-1:],selected=selected[-1:],actual_admission=admission,matching_reserve_snapshot=snap,ordinary_occurrence=parent['occurrence'] if parent else None,ordinary_complete=parent['complete'] if parent else False,original_reserve_ready=parent['reserve'] if parent else None,expected_silence_samples=math.ceil(e['target_ms']*24-1e-7)-round(e['fed_ms']*24),source_and_worker_generations_separate=True,raw_correspondence_verified=ok,content_directly_verified=False))
 tails=[]
 for o in read(V/'natural-tail-proof.json')[arm]['occurrences']:
  start=ref(o['start']);finish=ref(o['finish']);e=start['event'];scope=getscope(start);em=[ref(x) for x in o['emitted']]
  assert finish and all(r['session']==start['session'] for r in em+[finish])
  assert [r['event']['index'] for r in em]==list(range(e['first_index'],e['last_index']+1))
  # Feedback must precede a new generation/flush/retirement/turn boundary.
  invalidating={'run_switch','playback_open','flush','hold','stop','retire','splice'}
  boundary=next((r for r in scope if r['order']>em[-1]['order'] and (r['event']['stage'] in invalidating or r['event']['stage']=='emitted' and r['event'].get('generation')!=e['generation'])),None)
  end=boundary['order'] if boundary else scope[-1]['order']+1
  native=[r for r in scope if em[-1]['order']<r['order']<end and r['event']['stage']=='video_presented' and r['event'].get('run')==e['run'] and r['event'].get('index')==e['last_index']]
  sources=[r for r in scope if r['order']<finish['order'] and r['event']['stage']=='source' and r['event'].get('run')==e['run'] and r['event'].get('generation')==e['generation'] and e['first_index']<=r['event'].get('index',-1)<=e['last_index']]
  tails.append(dict(phase=phase_for(start),start=start,finish=finish,source_arrivals=sources,emitted=em,exact_terminal_native=native,feedback_boundary=boundary,browser_exact_indices=o['browser_tail_indices_observed'],drained_means_presented=False))
 owned=[]
 for o in read(V/'presented-terminal-proof.json')[arm]['completion_records']:
  complete=ref(o['complete']);gate=ref(o['gate_starts'][0]);scope=getscope(complete);e=complete['event']
  adopts=[r for r in scope if r['order']<complete['order'] and r['event']['stage']=='fyp_owned_release_adopted' and r['event'].get('run')==e['run'] and str(r['event'].get('release_id'))==str(e['command_id'])];assert len(adopts)==1
  after=max(gate['order'],adopts[0]['order']);middle=[r for r in scope if after<r['order']<complete['order'] and r['event'].get('run')==e['run']]
  native=[r for r in middle if r['event']['stage']=='video_presented' and r['event'].get('index')==e['end_index']-1]
  em=[r for r in middle if r['event']['stage']=='emitted' and r['event'].get('generation')==e['generation'] and r['event'].get('index')==e['end_index']-1]
  browser=[dict(frame=f,event=ref(x)) for f,x in mapped[phase_for(complete)] if x and x.get('index')==e['end_index']-1 and x.get('generation')==e['generation'] and x.get('run')==e['run']]
  owned.append(dict(phase=phase_for(complete),adopt=adopts,gate=gate,complete=complete,exact_required_native=native,exact_required_same_generation_emitted=em,exact_end_minus_one_browser=browser,reported_strict_at_or_above=o['strictly_observed'],exact_native_end_minus_one_verified=bool(native and em)))
 failures=[]
 for lf,line in enumerate(lines,1):
  if b'TimeoutError: idle reserve unavailable for continuous handoff' not in line:continue
  preceding=next(r for r in reversed(rows) if r['raw_LF']<lf);scope=getscope(preceding);waits=[o for o in ordinary if o['start']['session']==preceding['session'] and o['start']['raw_LF']<lf and not o['complete']]
  failures.append(dict(phase=phase_for(preceding),session=preceding['session'],exception_raw_LF=lf,raw_context=raw_span(max(1,lf-28),min(len(lines),lf+8)),ordinary_waits=[o['occurrence'] for o in waits],last_reserve=next((r for r in reversed(scope) if r['raw_LF']<lf and r['event']['stage']=='handoff_reserve_state'),None),terminal_no_callback=whole[phase_for(preceding)]['terminal_gap']))
 result[arm]=dict(engine_sha256=hashlib.sha256(raw).hexdigest(),raw_trace_count=len(rows),export_trace_exact=True,parse_errors=parse_errors,phase_sessions=phases,session_boundaries=[dict(session=s,first_raw_LF=x[0]['raw_LF'],last_raw_LF=x[-1]['raw_LF']) for s,x in sessions.items()],whole_call=whole,fourth_ordinary=fourth,ordinary=ordinary,idle_inventory=inventory,natural_tails=tails,owned=owned,reserve_failures=failures,limitations=['Native feedback omits generation; scope uses same session, matching emitted generation and exact index.','Pointer owner identity is bound-source behavior, not a raw pointer dump.','PCM byte counts and expected samples are not GPU content dumps.','Unknown RTP callbacks are retained without nearest-frame joining.'])
put('raw-session-correspondence.json',result)
print(json.dumps({a:dict(raw_events=x['raw_trace_count'],failed_waits=sum(not o['complete'] for o in x['ordinary']),inventory_verified=sum(o['raw_correspondence_verified'] for o in x['idle_inventory']),inventory=len(x['idle_inventory']),owned_exact_native=[o['exact_native_end_minus_one_verified'] for o in x['owned']],failures=len(x['reserve_failures'])) for a,x in result.items()}))
