import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Occurrence/session evidence from the current job original byte-LF logs."""
import collections,gzip,hashlib,json,re,sys
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
J=Path(sys.argv[1]).resolve();V=J/'review'
sys.path.insert(0,str(P/'fyp-realtime-avatar'))
from benchmark.r13_handoff import align,frame_time
from benchmark.r13_full_call import audit,observation_end
D=json.JSONDecoder()
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(n,d):(V/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')
def canonical(e):return json.dumps(e,sort_keys=True,separators=(',',':'),ensure_ascii=False)
def parse_engine(path):
 rows=[];errors=[];offset=0;session=0
 pattern=re.compile(rb'avtrace |gesture history offer:|playback rewind applied:')
 for lf,line in enumerate(path.read_bytes().split(b'\n'),1):
  for occurrence,m in enumerate(pattern.finditer(line),1):
   try:
    data,used=D.raw_decode(line[m.end():].decode('utf8').lstrip())
    assert isinstance(data,dict)
   except (ValueError,UnicodeError,AssertionError) as exc:
    errors.append(dict(raw_LF=lf,occurrence=occurrence,byte_offset=offset+m.start(),error=repr(exc)));continue
   kind=m.group().decode()
   if kind!='avtrace ':
    data=dict(stage='gesture_history_offer' if kind.startswith('gesture') else 'playback_rewind_ack',wall=line[:23].decode('utf8'),detail=data)
   if data.get('stage')=='run_switch':session+=1
   rows.append(dict(raw_LF=lf,occurrence=occurrence,byte_offset=offset+m.start(),session=session,event=data))
  offset+=len(line)+1
 return rows,errors
def parse_plans(path):
 rows=[];errors=[];offset=0
 pattern=re.compile(rb'\[ActionPlan\]\[([^\]]+)\]\s*')
 for lf,line in enumerate(path.read_bytes().split(b'\n'),1):
  for occurrence,m in enumerate(pattern.finditer(line),1):
   try:e,_=D.raw_decode(line[m.end():].decode('utf8'))
   except (ValueError,UnicodeError) as exc:errors.append(dict(raw_LF=lf,error=repr(exc)));continue
   rows.append(dict(raw_LF=lf,occurrence=occurrence,byte_offset=offset+m.start(),run=m[1].decode(),event=e))
  offset+=len(line)+1
 return rows,errors
def main():
 assert (V/'blind-observations.json').exists() and (V/'full-call-audit.json').exists()
 calls=read(V/'calls.json');metrics=read(V/'metrics.json');existing=read(V/'full-call-audit.json');result={}
 for step in capture_steps(J,'raw_session_review'):
  arm=step.name.rsplit('-',1)[-1];path=step/'private-diagnostics/engine.log';rows,errors=parse_engine(path)
  trace=[r['event'] for r in rows];refs={id(r['event']):r for r in rows}
  def ref(e):return None if e is None else refs[id(e)]
  derived=[json.loads(x) for x in gzip.decompress((step/'trace.jsonl.gz').read_bytes()).split(b'\n') if x.strip()]
  same=([canonical(x) for x in trace]==[canonical(x) for x in derived])
  bysession=collections.defaultdict(list)
  for r in rows:bysession[r['session']].append(r)
  callproof={}
  for phase,c in calls[arm].items():
   browser=read(Path(c['metrics_file']));joined,coverage=align(browser['frames'],trace);origin=metrics[arm][phase]['recording_origin_ms']
   sids=sorted({refs[id(e)]['session'] for f,e in joined if e is not None});problems=[]
   if len(sids)!=1:problems.append('browser capture does not uniquely map to one actual run_switch session')
   bounds={n:origin+t*1000 for n,t in c['anchors'].items() if isinstance(t,(int,float))}
   whole=audit(joined,origin,bounds,observation_end(browser));gaps=[]
   for g in whole['events']:
    adjacent=[(a,b) for a,b in zip(joined,joined[1:]) if abs(frame_time(a[0])-origin-g['start_ms'])<.01 and abs(frame_time(b[0])-origin-g['end_ms'])<.01]
    if len(adjacent)!=1:problems.append('ambiguous adjacent callback boundary');gaps.append(dict(event=g,candidates=len(adjacent)));continue
    ends=[]
    for f,e in adjacent[0]:
     src=[]
     if e is not None:
      er=refs[id(e)];src=[r for r in bysession[er['session']] if r['event'].get('stage')=='source' and all(r['event'].get(k)==e.get(k) for k in ('run','generation','index')) and r['byte_offset']<=er['byte_offset']]
     ends.append(dict(browser=f,emitted=ref(e),source_candidates=src,source_exact_unique=len(src)==1))
    gaps.append(dict(event=g,boundaries=ends))
   exact=[e for f,e in joined if e is not None]
   indexed={}
   for f,e in joined:
    if e is not None:indexed.setdefault((refs[id(e)]['session'],e.get('run'),e.get('generation'),e.get('index')),[]).append(dict(browser_ms=frame_time(f),callback_ms=f['t_ms'],emitted=ref(e)))
   callproof[phase]=dict(session_ids=sids,coverage=coverage,whole_call=whole,derived_full_call_equal=whole==existing[arm][phase],gaps=gaps,unknown_callbacks=[f for f,e in joined if e is None],injections=browser['injections'],recording_origin_ms=origin,problems=problems)
  owned=[];natural=[];ordinary=[];inventories=[]
  plans,planerrors=parse_plans(step/'private-diagnostics/liveact.log')
  for sid,session_rows in bysession.items():
   for i,r in enumerate(session_rows):
    e=r['event'];stage=e.get('stage');run=e.get('run');gen=e.get('generation')
    if stage=='fyp_owned_release_complete':
     cmd=str(e.get('command_id'));end=e['end_index'];earlier=session_rows[:i+1]
     gates=[x for x in earlier if x['event'].get('stage')=='fyp_owned_presented_gate_start' and x['event'].get('run')==run and str(x['event'].get('command_id'))==cmd]
     adopts=[x for x in earlier if x['event'].get('stage')=='fyp_owned_release_adopted' and x['event'].get('run')==run and str(x['event'].get('release_id'))==cmd]
     start=min((x['byte_offset'] for x in gates),default=r['byte_offset'])
     emits=[x for x in earlier if x['event'].get('stage')=='emitted' and x['event'].get('run')==run and x['event'].get('generation')==gen and x['event'].get('index')==end-1 and x['byte_offset']>=start]
     native=[x for x in earlier if emits and x['event'].get('stage')=='video_presented' and x['event'].get('run')==run and x['event'].get('index')==end-1 and x['byte_offset']>=emits[0]['byte_offset']]
     selectedplans=[x for x in plans if x['run']==run and str(x['event'].get('command_id'))==cmd]
     browsers=[]
     for phase,c in calls[arm].items():
      b=read(Path(c['metrics_file']));jn,_=align(b['frames'],trace)
      browsers += [dict(phase=phase,browser=f,emitted=ref(z)) for f,z in jn if z is not None and refs[id(z)]['session']==sid and z.get('run')==run and z.get('generation')==gen and z.get('index')==end-1 and refs[id(z)]['byte_offset']>=start]
     owned.append(dict(session=sid,complete=r,gates=gates,adopts=adopts,exact_native_end_minus_one=native,exact_emitted_end_minus_one=emits,exact_browser_end_minus_one=browsers,worker_plans=selectedplans,exact_native_observed=bool(native),scope='The original >= end-1 completion gate and exact end-1 native feedback are separate. Missing exact feedback stays unverified. Native receipt is not physical display.'))
    elif stage=='fyp_natural_tail_start':
     later=session_rows[i+1:];finish=next((x for x in later if x['event'].get('stage') in ('fyp_natural_tail_start','fyp_natural_tail_drained','fyp_natural_tail_failure','fyp_natural_tail_cancel')),None)
     last=e['last_index'];end=finish['byte_offset'] if finish else float('inf')
     sends=[x for x in later if x['byte_offset']<end and x['event'].get('stage')=='emitted' and x['event'].get('run')==run and x['event'].get('generation')==gen]
     source=[x for x in session_rows if x['byte_offset']<end and x['event'].get('stage')=='source' and x['event'].get('run')==run and x['event'].get('generation')==gen and e['first_index']<=x['event'].get('index',-1)<=last]
     terminal=[x for x in sends if x['event'].get('index')==last]
     invalidation=next((x for x in later if terminal and x['byte_offset']>terminal[0]['byte_offset'] and (x['event'].get('stage') in ('handoff_begin_turn','fyp_natural_tail_start') or (x['event'].get('stage') in ('source','emitted') and x['event'].get('run')==run and x['event'].get('generation')!=gen))),None)
     native=[x for x in later if terminal and x['byte_offset']>=terminal[0]['byte_offset'] and (invalidation is None or x['byte_offset']<invalidation['byte_offset']) and x['event'].get('stage')=='video_presented' and x['event'].get('run')==run and x['event'].get('index')==last]
     natural.append(dict(session=sid,start=r,finish=finish,emitted=sends,source=source,exact_native_terminal=native,native_search_stop=invalidation,drained_is_sending_only=True))
    elif stage=='fyp_ordinary_pcm_wait':
     j=next((k for k in range(i+1,len(session_rows)) if session_rows[k]['event'].get('stage')=='fyp_ordinary_pcm_wait'),len(session_rows));chunk=session_rows[i+1:j]
     admits=[x for x in chunk if x['event'].get('stage')=='fyp_ordinary_pcm_admit' and x['event'].get('run')==run and x['event'].get('generation')==gen];admit=admits[0] if len(admits)==1 else None
     before=[x for x in chunk if admit is None or x['byte_offset']<admit['byte_offset']]
     ready=[x for x in before if x['event'].get('stage')=='handoff_idle_ready']
     native=[x for x in before if x['event'].get('stage')=='video_presented' and x['event'].get('run')==run]
     begin=[x for x in chunk if admit and x['byte_offset']>admit['byte_offset'] and x['event'].get('stage')=='handoff_begin_turn' and x['event'].get('run')==run]
     snapshots=[x for x in before if x['event'].get('stage')=='handoff_reserve_state']
     ordinary.append(dict(session=sid,start=r,admits=admits,original_reserve_ready=ready,original_begin=begin[:1],wait_snapshots=snapshots,pre_admit_emitted=[x for x in before if x['event'].get('stage')=='emitted' and x['event'].get('run')==run and x['event'].get('generation')==gen],pre_admit_native=native,byte_counts_agree=bool(admit and begin and admit['event']['buffered_pcm_bytes']==begin[0]['event']['pcm_bytes']),below_minimum=None if not admit else admit['event']['buffered_pcm_bytes']<e['min_pcm_bytes'],PCM_content_dump_present=False))
    elif stage=='fyp_idle_ready_inventory':inventories.append(r)
  result[arm]=dict(raw_log_sha256=sha(path),raw_LF_only=True,raw_event_count=len(rows),derived_event_count=len(derived),derived_equals_raw_in_order=same,parse_errors=errors,plans_parse_errors=planerrors,calls=callproof,owned=owned,natural_tail=natural,ordinary=ordinary,idle_inventory=inventories,scope='Original byte LF and per-line occurrence/byte offset. Sessions reset at actual run_switch. Worker generation and source generation are independent. Unknown and nonunique identities remain unresolved.')
 put('raw-session-correspondence.json',result)
 print(json.dumps({a:dict(raw_events=x['raw_event_count'],derived_equal=x['derived_equals_raw_in_order'],parse_errors=len(x['parse_errors']),gaps=sum(len(c['gaps']) for c in x['calls'].values()),owned=len(x['owned']),owned_exact_native=sum(z['exact_native_observed'] for z in x['owned']),tails=len(x['natural_tail']),ordinary=len(x['ordinary'])) for a,x in result.items()}))
if __name__=='__main__':main()
