import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
import gzip,json
W=Path(__file__).resolve().parents[2];sys.path.insert(0,str(W/'fyp-realtime-avatar'))
from benchmark.r13_full_call import audit,observation_end
from benchmark.r13_handoff import align
job=Path(sys.argv[1]).resolve();R=job/'review'
calls=json.loads((R/'calls.json').read_text('utf8'));metrics=json.loads((R/'metrics.json').read_text('utf8'));data={}
for step in capture_steps(job,'full_call'):
 arm=step.name.rsplit('-',1)[-1];trace=[json.loads(x) for x in gzip.open(step/'trace.jsonl.gz','rt',encoding='utf8')];data[arm]={}
 for tag,call in calls[arm].items():
  browser=json.loads(Path(call['metrics_file']).read_text('utf8'));joined,_=align(browser['frames'],trace);origin=metrics[arm][tag]['recording_origin_ms']
  bounds={name:origin+seconds*1000 for name,seconds in call['anchors'].items() if isinstance(seconds,(int,float))}
  data[arm][tag]=audit(joined,origin,bounds,observation_end(browser))
(R/'full-call-audit.json').write_text(json.dumps(data,indent=2)+'\n','utf8')
print(json.dumps({'calls':sum(len(v) for v in data.values()),'AZ':'No capture, no synthesized callback path'}))
