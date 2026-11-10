"""Partial-job review inventory. Missing arms remain explicit failures, never pairs."""
import json
from pathlib import Path
def capture_steps(job,consumer):
 job=Path(job);complete=[];rows=[]
 for step in sorted(job.glob('step-*')):
  required=('step-complete.json','service-ready.json','trace.jsonl.gz')
  missing=[n for n in required if not (step/n).is_file()]
  captures=[p.name for p in sorted((step/'captures').glob('*')) if p.is_dir()]
  rows.append(dict(step=step.name,arm=step.name.rsplit('-',1)[-1],required_missing=missing,captured_phases=captures,capture_review_available=not missing,passed=False if missing else None,reason='Startup failed; no synthetic call or trace supplied.' if missing else 'Available captures require individual review.'))
  if not missing:complete.append(step)
 out=job/'review'/'partial-scope';out.mkdir(exist_ok=True)
 (out/(consumer+'.json')).write_text(json.dumps(dict(expected_arms=['AY','AZ'],steps=rows,paired_eligible=False if any(r['required_missing'] for r in rows) else None),indent=2)+'\n','utf8')
 return complete
