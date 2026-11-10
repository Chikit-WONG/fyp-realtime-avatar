import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Correlate immutable full-call gaps, owner ACKs and source waits; never join unknowns."""
import gzip,json,sys,hashlib,re
from pathlib import Path
J=Path(sys.argv[1]).resolve(); R=J/'review';assert (R/'blind-observations.json').exists()
W=Path(__file__).resolve().parents[2];sys.path.insert(0,str(W/'fyp-realtime-avatar'))
from benchmark.r13_handoff import align,frame_time
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
D=json.JSONDecoder();calls=read(R/'calls.json');metrics=read(R/'metrics.json');audit=read(R/'full-call-audit.json');branches=read(R/'branch-activation.json')
report={}
for step in capture_steps(J,'runtime_correlation'):
 arm=step.name.rsplit('-',1)[-1];trace=[json.loads(s) for s in gzip.open(step/'trace.jsonl.gz','rt',encoding='utf8')]
 raw=(step/'private-diagnostics/liveact.log').read_bytes(); lines=raw.split(b'\n')
 parsed=[];run=None;generation=0
 for n,line in enumerate(lines,1):
  text=line.decode('utf8',errors='replace')
  for label in ['FypCadence','FypProducerPhase','FypJournalCapture','FypResidentUndo','FypPromptStateMemory']:
   marker='['+label+'] '
   start=0
   while (i:=text.find(marker,start))>=0:
    e,_=D.raw_decode(text[i+len(marker):]);parsed.append(dict(kind=label,line=n,event=e));start=i+len(marker)
  m=re.search(r'\[PlaybackRewind\]\[([^]]+)\]\s*(\{.*)',text)
  if m:
   e,_=D.raw_decode(m[2]);parsed.append(dict(kind='PlaybackRewind',line=n,run=m[1],event=e))
 acks=[];previous=0
 for item in parsed:
  if item['kind']!='PlaybackRewind' or not item['event'].get('accepted'):continue
  prior=[p for p in parsed if previous<p['line']<item['line'] and p['kind']=='FypResidentUndo']
  owners=[p['event'].get('last_capture',{}).get('owner_device') for p in prior]
  acks.append(dict(ack=item,restore_records=prior,two_owners_before_ack=sorted(owners)==['cuda:0','cuda:1']))
  previous=item['line']
 assert all(x['two_owners_before_ack'] for x in acks)
 priming=[]
 for phase,info in branches[arm].items():
  for ack in info['accepted_interrupts']:
   v=ack['data']; start=ack['estimated_mono_ms']; first=v['first_frame']; gen=v['generation']
   ws=[e for e in trace if e.get('stage')=='listen_window' and e.get('generation')==gen and e.get('first')==first and e['mono_ns']/1e6>=start-20]
   nr=[e for e in ws if e.get('ready') is False]; rd=[e for e in ws if e.get('ready') is True]
   src=[e for e in trace if e.get('stage')=='source' and e.get('index')==first and e['mono_ns']/1e6>=start-20]
   prime=v.get('restart_prime'); valid=None
   if prime:
    valid=(prime['keep_samples']+prime['appended_samples']==prime['total_samples']
     and prime['keep_samples']==round(first/20*prime['sample_rate'])
     and prime['total_samples']==round(prime['required_audio_sec']*prime['sample_rate'])
     and prime['required_frame']/20==prime['required_audio_sec']
     and prime['end_frame']-prime['first_frame']==8)
    assert valid
   priming.append(dict(phase=phase,ack=v,estimated_ack_mono_ms=start,clock_residual_range_ms=ack['clock_residual_range_ms'],
    prime_sample_arithmetic_exact=valid,first_window=ws,
    not_ready_to_ready_ms=(rd[0]['mono_ns']-nr[0]['mono_ns'])/1e6 if nr and rd else 0 if rd else None,
    first_source=src[0] if src else None,ack_to_source_ms=src[0]['mono_ns']/1e6-start if src else None))
 gaps={};unknown=[]
 for phase,call in calls[arm].items():
  data=read(Path(call['metrics_file']));origin=metrics[arm][phase]['recording_origin_ms'];joined,cov=align(data['frames'],trace)
  bypts={}
  for e in trace:
   if e.get('stage')=='emitted':bypts.setdefault(e.get('rtp_pts'),[]).append(e)
  for f,e in joined:
   if e:continue
   candidates=bypts.get((f['rtpTimestamp']-cov['offset_votes'][0][0])&0xffffffff,[]) if cov['offset_votes'] else []
   unknown.append(dict(phase=phase,frame=f,rtp_candidates=candidates,identity_remains_unknown=True))
  rows=[]
  for g in audit[arm][phase]['events']:
   boundaries=[]
   adjacent=[(x,y) for x,y in zip(joined,joined[1:]) if abs(frame_time(x[0])-origin-g['start_ms'])<.01 and abs(frame_time(y[0])-origin-g['end_ms'])<.01]
   assert len(adjacent)==1,(arm,phase,g)
   for f,e in adjacent[0]:
    sources=[]
    if e:
     sources=[s for s in trace if s.get('stage')=='source' and s.get('run')==e.get('run') and s.get('index')==e.get('index') and s.get('generation')==e.get('generation') and s['mono_ns']<=e['mono_ns']]
     sources=sorted(sources,key=lambda s:s['mono_ns'])
    boundaries.append(dict(frame=f,emitted=e,source=sources[-1] if sources else None))
   rtc=[dict(s,recording_ms=s['t_ms']-origin) for s in data['rtc_stats_samples'] if g['start_ms']-1100<=s['t_ms']-origin<=g['end_ms']+1100]
   rows.append(dict(event=g,boundaries=boundaries,rtc=rtc))
  gaps[phase]=rows
 captures=[p for p in parsed if p['kind']=='FypJournalCapture']
 largest=sorted(captures,key=lambda p:p['event']['storage_allocate_ms'],reverse=True)[:4]
 waits=[];pending={}
 for e in trace:
  if e.get('stage')!='listen_window':continue
  key=(e.get('run'),e.get('generation'),e.get('index'),e.get('first'))
  if e.get('ready') is False:pending.setdefault(key,[]).append(e)
  elif key in pending:
   es=pending.pop(key)+[e]
   run,gen,index,first=key
   cadence=[p for p in parsed if p['kind']=='FypCadence' and p['event']['first_frame']==first and p['event']['stage']==index]
   candidates=[]
   for cad in cadence:
    phases=[p for p in parsed if p['kind']=='FypProducerPhase' and p['event']['index']==index and abs(p['line']-cad['line'])<15]
    candidates.append(dict(cadence=cad,producer_candidates=phases))
   waits.append(dict(run=run,worker_generation=gen,index=index,first=first,events=es,
    first_false_to_last_true_ms=(es[-1]['mono_ns']-es[0]['mono_ns'])/1e6,
    log_occurrences=candidates,scope='Ordered ready transition for exact run/worker generation/stage/first. Log candidates may contain repeated occurrences; inspect original LF order before causal attribution. Worker generation differs from trace source/emitted generation.'))
 for key,es in pending.items():
  run,gen,index,first=key
  waits.append(dict(run=run,worker_generation=gen,index=index,first=first,events=es,first_false_to_last_true_ms=None,unresolved_at_trace_end=True))
 report[arm]=dict(ACKs=acks,interrupt_restart=priming,gaps=gaps,unknowns=unknown,largest_allocations=largest,wait_cases=waits,
  log_sha256=hashlib.sha256(raw).hexdigest(),log_line_convention='Raw LF-delimited line numbers, matching rg; not Python universal-newline splitlines.')
write(R/'runtime-correlation.json',report)
print(json.dumps({a:dict(accepted_ACKs=len(v['ACKs']),two_owner_ACKs=sum(x['two_owners_before_ack'] for x in v['ACKs']),unknowns=len(v['unknowns']),restart=[dict(phase=x['phase'],wait_ms=x['not_ready_to_ready_ms'],prime_exact=x['prime_sample_arithmetic_exact']) for x in v['interrupt_restart']]) for a,v in report.items()}))

