"""Inspect actual frame-clock admissions and cadence after visual blind review."""
import argparse,json,re
from pathlib import Path

def main(job):
 out=job/'review';assert (out/'blind-observations.json').exists()
 report={};decoder=json.JSONDecoder()
 for step in sorted(job.glob('step-*')):
  arm=step.name.rsplit('-',1)[-1];path=step/'private-diagnostics/liveact.log';plans=[];cadence=[]
  for n,line in enumerate(path.read_bytes().decode('utf8',errors='replace').split('\n'),1):
   if '[ActionPlan][' in line or '[FypCadence]' in line:
    start=line.find('{')
    if start<0:continue
    try:d,_=decoder.raw_decode(line[start:])
    except ValueError:continue
    if '[FypCadence]' in line:cadence.append(dict(line=n,**d));continue
    if 'frame_budget' not in d:continue
    budget=d['frame_budget'];assert budget['remaining']>=0 and budget['overshoot']>=0
    plans.append(dict(line=n,run=line.split('[ActionPlan][',1)[1].split(']',1)[0],**d))
  finished=[p for p in plans if p['frame_budget']['remaining']==0]
  report[arm]=dict(action_budget_events=plans,cadence_events=cadence,completed_phase_records=len(finished),
   maximum_observed_overrun_frames=max((p['frame_budget']['overshoot'] for p in finished),default=None),
   warning='Records can include repeated rollback admissions. Match run/command/phase and displayed source path before claiming action duration or successful gesture. No effect conclusion from branch presence alone.')
 (out/'frame-budget-proof.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({a:{'budget_events':len(d['action_budget_events']),'cadence_events':len(d['cadence_events']),'max_overrun_frames':d['maximum_observed_overrun_frames']} for a,d in report.items()}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);main(p.parse_args().job.resolve())
