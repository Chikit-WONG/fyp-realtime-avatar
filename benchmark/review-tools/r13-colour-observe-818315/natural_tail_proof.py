import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Exact natural-tail occurrences, source emissions and native feedback.
Sent completion is not presentation or audiovisual continuity acceptance.
"""
import argparse,gzip,json,sys
from pathlib import Path

def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists()
 W=Path(__file__).resolve().parents[2];sys.path.insert(0,str(W/'fyp-realtime-avatar'))
 from benchmark.r13_handoff import align,frame_time
 calls=json.loads((out/'calls.json').read_text(encoding='utf-8'))
 result={}
 for step in capture_steps(job,'natural_tail_proof'):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
  rows=[json.loads(x) for x in gzip.open(step/'trace.jsonl.gz','rt',encoding='utf-8')]
  feature=json.loads((job/'revisions'/arm/'feature.json').read_text());enabled=feature['gateway'].get('DH_NATURAL_TAIL_DRAIN','0')=='1'
  browser=[]
  for phase,c in calls[arm].items():
   raw=json.loads(Path(c['metrics_file']).read_text(encoding='utf-8'));joined,_=align(raw['frames'],rows)
   browser.extend(dict(phase=phase,browser_ms=frame_time(f),event=e) for f,e in joined if e is not None)
  starts=[i for i,e in enumerate(rows) if e.get('stage')=='fyp_natural_tail_start'];records=[]
  for occurrence,i in enumerate(starts,1):
   start=rows[i];run=start['run'];gen=start['generation'];first=start['first_index'];last=start['last_index'];problems=[]
   next_marker=next((k for k in range(i+1,len(rows)) if rows[k].get('stage') in ('fyp_natural_tail_start','fyp_natural_tail_drained','fyp_natural_tail_failure','fyp_natural_tail_cancel')),None)
   finish=rows[next_marker] if next_marker is not None else None
   end_position=next_marker if next_marker is not None else len(rows)
   emitted=[e for e in rows[i+1:end_position] if e.get('stage')=='emitted' and e.get('run')==run and e.get('generation')==gen]
   expected=list(range(first,last+1));got=[e['index'] for e in emitted]
   prior=next((e for e in reversed(rows[:i]) if e.get('stage')=='emitted' and e.get('run')==run and e.get('generation')==gen),None)
   complete=bool(finish and finish.get('stage')=='fyp_natural_tail_drained')
   if not enabled:problems.append('tail branch occurred while feature disabled')
   if last<first or last-first+1>start['max_frames']:problems.append('invalid or excessive existing-capacity range')
   if prior is None or prior.get('index')!=first-1:problems.append('start source does not follow last exact emitted source')
   if got!=expected[:len(got)]:problems.append('emitted sequence is not exact consecutive prefix')
   if complete:
    if any(finish.get(k)!=start.get(k) for k in ('run','generation','first_index','last_index')):problems.append('completion identity boundary changed')
    if got!=expected or finish.get('frames')!=len(expected):problems.append('not every tail source emitted exactly once before completion')
   terminal_emitted=next((e for e in emitted if e.get('index')==last),None)
   native=[]
   if terminal_emitted:
    native=[e for e in rows if e.get('stage')=='video_presented' and e.get('run')==run and e.get('index')==last and e['mono_ns']>=terminal_emitted['mono_ns']]
   mapped=[b for b in browser if b['event'].get('run')==run and b['event'].get('generation')==gen and first<=b['event'].get('index',-1)<=last and start['mono_ns']<=b['event']['mono_ns'] and (finish is None or b['event']['mono_ns']<=finish['mono_ns'])]
   arrivals=[e for e in rows if e.get('stage')=='source' and e.get('run')==run and e.get('generation')==gen and first<=e.get('index',-1)<=last and (finish is None or e['mono_ns']<=finish['mono_ns'])]
   records.append(dict(occurrence=occurrence,start_trace_LF=i+1,finish_trace_LF=(next_marker+1 if next_marker is not None else None),start=start,finish=finish,prior_emitted=prior,source_arrivals=arrivals,emitted=emitted,expected_indices=expected,exact_completed_emission=complete and not problems,terminal_native_feedback=native[:1],browser_exactly_mapped=mapped,browser_tail_indices_observed=sorted({b['event']['index'] for b in mapped}),problems=problems))
  result[arm]=dict(enabled=enabled,branch_triggered=bool(starts),occurrences=records,completed_exact_sequences=sum(x['exact_completed_emission'] for x in records),missing_or_failed_completions=sum(not x['exact_completed_emission'] for x in records),scope='Sequence audit by trace occurrence/run/source generation and exact indices. No near-RTP joining, no unknown-frame interpolation. Drained proves sends only; exact native terminal feedback is reported separately. Browser mapping may sample fewer frames. Delays, silent-mouth tail, action duration, full-call gaps, and all failures require audiovisual review; absent branch is unverified.')
 (out/'natural-tail-proof.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return {a:dict(enabled=d['enabled'],occurrences=len(d['occurrences']),exact_completed=d['completed_exact_sequences']) for a,d in result.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))