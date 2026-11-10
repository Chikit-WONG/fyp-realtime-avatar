import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Audit actual ordinary-PCM deferral by trace order; no untriggered-pass claims."""
import argparse,gzip,json
from pathlib import Path

def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists();result={}
 for step in capture_steps(job,'ordinary_pcm_proof'):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
  rows=[dict(trace_LF=lf,**json.loads(raw)) for lf,raw in enumerate(gzip.decompress((step/'trace.jsonl.gz').read_bytes()).split(b'\n'),1) if raw.strip()]
  cfg=json.loads((job/'revisions'/arm/'feature.json').read_text());enabled=cfg['gateway'].get('DH_ORDINARY_PCM_DEFER','0')=='1';starts=[i for i,e in enumerate(rows) if e.get('stage')=='fyp_ordinary_pcm_wait'];records=[]
  for number,i in enumerate(starts,1):
   start=rows[i];run=start['run'];gen=start['generation'];next_wait=next((j for j in starts if j>i),len(rows));next_session=next((j for j in range(i+1,len(rows)) if rows[j].get('stage')=='run_switch'),len(rows));end=min(next_wait,next_session);chunk=list(enumerate(rows[i+1:end],i+1))
   admits=[(j,e) for j,e in chunk if e.get('stage')=='fyp_ordinary_pcm_admit' and e.get('run')==run and e.get('generation')==gen]
   admit=admits[0] if admits else None
   before=chunk if admit is None else [(j,e) for j,e in chunk if j<admit[0]]
   opens_before=[dict(e) for j,e in before if e.get('stage')=='playback_open' and e.get('run')==run]
   begin=next(((j,e) for j,e in chunk if admit and j>admit[0] and e.get('stage')=='handoff_begin_turn' and e.get('run')==run),None)
   playback=next(((j,e) for j,e in chunk if admit and j>admit[0] and (begin is None or j<begin[0]) and e.get('stage')=='playback_open' and e.get('run')==run),None)
   reserve=next(((j,e) for j,e in reversed(before) if e.get('stage')=='handoff_idle_ready'),None)
   emitted=[dict(e) for j,e in before if e.get('stage')=='emitted' and e.get('run')==run and e.get('generation')==gen]
   failures=[]
   if not enabled:failures.append('branch while disabled')
   if len(admits)>1:failures.append('multiple admits in one wait interval')
   if opens_before:failures.append('playback opened before matching ordinary PCM admission')
   if admit and begin and admit[1]['buffered_pcm_bytes']!=begin[1]['pcm_bytes']:failures.append('admitted vs original deferred PCM byte count differs')
   records.append(dict(occurrence=number,session_end=None if next_session==len(rows) else rows[next_session],interval_ends_at_next_session=next_session<=next_wait,start_trace_LF=start['trace_LF'],start=start,admit=None if admit is None else dict(admit[1]),original_begin=None if begin is None else dict(begin[1]),playback_open=None if playback is None else dict(playback[1]),preceding_original_reserve_ready=None if reserve is None else dict(reserve[1]),pre_admit_emitted=emitted,pre_admit_openings=opens_before,wait_to_admit_ms=None if admit is None else (admit[1]['mono_ns']-start['mono_ns'])/1e6,below_minimum_admission=None if admit is None else admit[1]['buffered_pcm_bytes']<start['min_pcm_bytes'],actual_branch_complete=bool(admit and begin and playback and reserve and not failures),problems=failures))
  result[arm]=dict(enabled=enabled,triggered=bool(starts),occurrences=records,complete_count=sum(x['actual_branch_complete'] for x in records),scope='By actual raw byte-LF trace order, bounded by next actual run_switch or ordinary wait. Run/source generation may be reused across sessions; never count following-session frames as failed-session progress. No wait means unverified. Missing admit/begin remains unverified or failure requiring context, never silently passed. A below-threshold short reply may legitimately flush only at original end_turn; trace does not directly record force/end_turn, so inspect source and logs before attributing. Reserve-ready has no run field and is only adjacent-order supporting evidence. Exact byte count is not direct PCM content observation. Emitted is not browser presentation; use full-call RTP/browser analysis and all waits for continuity.')
 (out/'ordinary-pcm-proof.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8');return {a:dict(triggered=d['triggered'],occurrences=len(d['occurrences']),complete_count=d['complete_count']) for a,d in result.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
