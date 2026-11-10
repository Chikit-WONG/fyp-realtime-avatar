import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Record actual visual scope and supplemental original-LF evidence; no payload mutation."""
import collections,datetime,hashlib,importlib.util,json,shutil
from pathlib import Path
W=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('raw',W/'raw_session_review.py');raw=importlib.util.module_from_spec(s);s.loader.exec_module(raw)
P=raw.P;J=raw.J;V=raw.V;H=P/'deployment/r13-colour-observe-20261110-r1';R=P/'deployment/r13-colour-observe-review-20261110-r1'
read=lambda n:json.loads((V/n).read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(n,x):
 p=V/n
 if p.exists():
  old=json.loads(p.read_text('utf8'));assert {k:v for k,v in old.items() if k!='recorded_utc'}=={k:v for k,v in x.items() if k!='recorded_utc'},str(p);return
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def lines(p,indices):
 ls=p.read_bytes().split(b'\n');return dict(path=str(p),sha256=sha(p),original_byte_LF=True,lines=[dict(raw_LF=i,text=ls[i-1].decode('utf8','replace')) for i in indices])
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
links={};branch={};eventloop={}
for step in capture_steps(J,'raw_link_supplement'):
 a=step.name.rsplit('-',1)[-1];p=step/'private-diagnostics/engine.log';rows,errs=raw.parse_engine(p);assert not errs
 byevent=collections.defaultdict(list)
 for r in rows:byevent[raw.canonical(r['event'])].append({k:v for k,v in r.items() if k!='event'})
 linked=[];unknown=[]
 def walk(x,ptr):
  if isinstance(x,dict):
   if 'stage' in x:
    e={k:v for k,v in x.items() if k!='trace_LF'};refs=byevent.get(raw.canonical(e),[])
    if 'trace_LF' in x:
     expected=rows[x['trace_LF']-1];assert expected['event']==e,(ptr,x['trace_LF']);refs=[{k:v for k,v in expected.items() if k!='event'}]
    if refs:linked.append(dict(pointer=ptr,derived_trace_LF=x.get('trace_LF'),raw_candidates=refs,unique=len(refs)==1))
    else:unknown.append(ptr)
   for k,v in x.items():walk(v,ptr+'/'+k)
  elif isinstance(x,list):
   for i,v in enumerate(x):walk(v,ptr+'/'+str(i))
 for n in ['idle-inventory-proof.json','ordinary-pcm-proof.json','presented-terminal-proof.json','natural-tail-proof.json']:
  walk(read(n)[a],n+'/'+a)
 links[a]=dict(raw_sha256=sha(p),linked=linked,unmatched=unknown,scope='Original raw byte LF and occurrence are explicit. Derived trace ordinals are never relabelled as original LF. Multiple candidates stay ambiguous.')
 ordinary=[]
 for i,r in enumerate(rows):
  if r['event']['stage']!='ordinary_user_opening':continue
  end=next((k for k in range(i+1,len(rows)) if rows[k]['session']!=r['session'] or rows[k]['event']['stage']=='ordinary_user_opening'),len(rows))
  window=rows[i:end]; stages=('fyp_ordinary_pcm_wait','fyp_ordinary_pcm_admit','handoff_begin_turn','playback_open','spec_prefeed','pcm_first_received','pcm_release','opening_picture_ready')
  ordinary.append(dict(opening=r,records=[z for z in window if z['event']['stage'] in stages],has_wait=any(z['event']['stage']=='fyp_ordinary_pcm_wait' for z in window)))
 branch[a]=dict(ordinary_openings=ordinary,missing_wait=[x for x in ordinary if not x['has_wait']])
 ls=p.read_bytes().split(b'\n');lag=[dict(raw_LF=i,text=l.decode('utf8','replace')) for i,l in enumerate(ls,1) if any(marker in l for marker in (b'loop_lag', b'loop_stack', b'fanout_drop'))]
 eventloop[a]=dict(raw_sha256=sha(p),lag_lines=lag,scope='Instantaneous stack samples and loop lag are retained observations, not a unique causal explanation of multi-second holds.')

critical=read('recorded-counterexamples.json')['arms']
fourth={}
for a,o in critical.items():
 fourth[a]={}
 for phase,x in o['fourth_ordinary'].items():
  begin=x['injection']['scheduled_start_t_ms']-x['origin_ms'];fourth[a][phase]=dict(start_ms=begin,events_after_input=[g for g in x['all_events'] if g['end_ms']>=begin])
put('raw-linked-runtime-proofs.json',links)
put('review-supplement.json',dict(job=J.name.removeprefix('job-'),recorded_utc=stamp,ordinary=branch,fourth_ordinary=fourth,scope='Current raw byte-LF occurrences and sessions, no inherited events. Missing deferred marker is not automatically success; speculative/preopen path requires exact source and original log evidence.'))
put('event-loop-raw-lines.json',eventloop)
print(json.dumps(dict(raw_links={a:len(x['linked']) for a,x in links.items()},unmatched={a:len(x['unmatched']) for a,x in links.items()},ordinary={a:dict(openings=len(x['ordinary_openings']),without_wait=len(x['missing_wait'])) for a,x in branch.items()})))
