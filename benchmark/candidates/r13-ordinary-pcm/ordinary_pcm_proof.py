"""Audit actual ordinary-PCM deferral by trace order; no untriggered-pass claims."""
import argparse,gzip,json
from pathlib import Path

def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists();result={}
 for step in sorted(job.glob('step-*')):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AT','AU')
  rows=[json.loads(raw) for raw in gzip.decompress((step/'trace.jsonl.gz').read_bytes()).split(b'\n') if raw.strip()]
  cfg=json.loads((job/'revisions'/arm/'feature.json').read_text());enabled=cfg['gateway'].get('DH_ORDINARY_PCM_DEFER','0')=='1';starts=[i for i,e in enumerate(rows) if e.get('stage')=='fyp_ordinary_pcm_wait'];records=[]
  for number,i in enumerate(starts,1):
   start=rows[i];run=start['run'];gen=start['generation'];end=next((j for j in starts if j>i),len(rows));chunk=list(enumerate(rows[i+1:end],i+1))
   admits=[(j,e) for j,e in chunk if e.get('stage')=='fyp_ordinary_pcm_admit' and e.get('run')==run and e.get('generation')==gen]
   admit=admits[0] if admits else None
   before=chunk if admit is None else [(j,e) for j,e in chunk if j<admit[0]]
   opens_before=[dict(trace_LF=j+1,**e) for j,e in before if e.get('stage')=='playback_open' and e.get('run')==run]
   begin=next(((j,e) for j,e in chunk if admit and j>admit[0] and e.get('stage')=='handoff_begin_turn' and e.get('run')==run),None)
   playback=next(((j,e) for j,e in chunk if admit and j>admit[0] and (begin is None or j<begin[0]) and e.get('stage')=='playback_open' and e.get('run')==run),None)
   reserve=next(((j,e) for j,e in reversed(before) if e.get('stage')=='handoff_idle_ready'),None)
   emitted=[dict(trace_LF=j+1,**e) for j,e in before if e.get('stage')=='emitted' and e.get('run')==run and e.get('generation')==gen]
   failures=[]
   if not enabled:failures.append('branch while disabled')
   if len(admits)>1:failures.append('multiple admits in one wait interval')
   if opens_before:failures.append('playback opened before matching ordinary PCM admission')
   if admit and begin and admit[1]['buffered_pcm_bytes']!=begin[1]['pcm_bytes']:failures.append('admitted vs original deferred PCM byte count differs')
   records.append(dict(occurrence=number,start_trace_LF=i+1,start=start,admit=None if admit is None else dict(trace_LF=admit[0]+1,**admit[1]),original_begin=None if begin is None else dict(trace_LF=begin[0]+1,**begin[1]),playback_open=None if playback is None else dict(trace_LF=playback[0]+1,**playback[1]),preceding_original_reserve_ready=None if reserve is None else dict(trace_LF=reserve[0]+1,**reserve[1]),pre_admit_emitted=emitted,pre_admit_openings=opens_before,wait_to_admit_ms=None if admit is None else (admit[1]['mono_ns']-start['mono_ns'])/1e6,below_minimum_admission=None if admit is None else admit[1]['buffered_pcm_bytes']<start['min_pcm_bytes'],actual_branch_complete=bool(admit and begin and playback and reserve and not failures),problems=failures))
  result[arm]=dict(enabled=enabled,triggered=bool(starts),occurrences=records,complete_count=sum(x['actual_branch_complete'] for x in records),scope='By actual byte-LF trace order/run/source generation. No wait means unverified. Missing admit/begin remains unverified or failure requiring context, never silently passed. A below-threshold short reply may legitimately flush only at original end_turn; trace does not directly record force/end_turn, so inspect source and logs before attributing. Reserve-ready has no run field and is only adjacent-order supporting evidence. Exact byte count is not direct PCM content observation. Emitted is not browser presentation; use full-call RTP/browser analysis and all waits for continuity.')
 (out/'ordinary-pcm-proof.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return {a:dict(triggered=d['triggered'],occurrences=len(d['occurrences']),complete_count=d['complete_count']) for a,d in result.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
