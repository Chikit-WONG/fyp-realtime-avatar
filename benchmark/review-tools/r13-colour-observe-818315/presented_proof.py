import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Audit owned completion against exact run/command native feedback and emission.
Requires prior blinded observations. No interpolation of unknown browser frames.
"""
import argparse,gzip,json
from pathlib import Path

def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists()
 result={}
 for step in capture_steps(job,'presented_proof'):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
  trace=[json.loads(s) for s in gzip.open(step/'trace.jsonl.gz','rt',encoding='utf-8')]
  starts=[e for e in trace if e.get('stage')=='fyp_owned_presented_gate_start']
  completions=[e for e in trace if e.get('stage')=='fyp_owned_release_complete']
  records=[]
  for complete in completions:
   run=complete['run'];command=str(complete['command_id']);end=complete['end_index'];when=complete['mono_ns']
   gates=[e for e in starts if e.get('run')==run and str(e.get('command_id'))==command and e['mono_ns']<=when]
   prior=[e for e in trace if e.get('stage')=='video_presented' and e.get('run')==run and e['mono_ns']<=when]
   later=[e for e in trace if e.get('stage')=='video_presented' and e.get('run')==run and e['mono_ns']>when and e.get('index',-1)>=end-1]
   problems=[];matched=[];emits=[]
   if arm in ('AY','AZ'):
    if len(gates)!=1:problems.append('missing or ambiguous exact command presentation gate')
    if complete.get('gate')!='native-presented-v1':problems.append('strict branch completion missing')
    idx=complete.get('presented_index',-1)
    if type(idx) is not int or idx<end-1 or complete.get('terminal_last_frame')!=end-1:problems.append('exclusive terminal endpoint not evidenced')
    if gates:
     gate=gates[0]
     if gate.get('generation')!=complete.get('generation'):problems.append('generation changed')
     matched=[e for e in prior if e.get('index')==idx and e['mono_ns']>=gate['mono_ns'] and abs(e['mono_ns']-complete.get('presented_observed_mono',0)*1e9)<10_000_000]
     if not matched:problems.append('native video_presented event not matched before completion')
     emits=[e for e in trace if e.get('stage')=='emitted' and e.get('run')==run and e.get('index')==idx and e.get('generation')==complete.get('generation') and gate['mono_ns']<=e['mono_ns']<=when]
     if not emits:problems.append('same generation emission not found')
   records.append(dict(complete=complete,gate_starts=gates,last_feedback_before_complete=prior[-1:] or [],first_terminal_feedback_after_complete=later[:1],strict_feedback_matches=matched,emission_matches=emits,problems=problems,strictly_observed=not problems))
  result[arm]=dict(gate_starts=starts,completion_records=records,branch_triggered=bool(starts),all_strict_completions_observed=bool(records) and all(x['strictly_observed'] for x in records),uncompleted_gates=[g for g in starts if not any(x['complete'].get('run')==g.get('run') and str(x['complete'].get('command_id'))==str(g.get('command_id')) for x in records)],scope='Feedback timestamps are server receipt times, not physical display timing. Correlate worker ActionPlan and memory-state proof separately; GET response metadata is not directly persisted. Both AY and AZ retain the strict presentation gate. Missing branch/complete is unverified. Any legacy completion in these revisions fails the strict proof.')
 (out/'presented-terminal-proof.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 return {a:dict(starts=len(v['gate_starts']),completions=len(v['completion_records']),strict_verified=v['all_strict_completions_observed']) for a,v in result.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
