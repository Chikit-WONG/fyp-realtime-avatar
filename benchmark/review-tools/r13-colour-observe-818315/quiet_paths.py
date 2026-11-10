import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
from pathlib import Path
import gzip,json,sys
W=Path(__file__).resolve().parents[2];sys.path.insert(0,str(W/'fyp-realtime-avatar'))
from benchmark.r13_handoff import align
from benchmark.r13_display_path import window

def main(job):
    out=job/'review';calls=json.loads((out/'calls.json').read_text());metrics=json.loads((out/'metrics.json').read_text());result={}
    for step in capture_steps(job,'quiet_paths'):
        arm=step.name.rsplit('-',1)[-1];trace=[json.loads(s) for s in gzip.open(step/'trace.jsonl.gz','rt',encoding='utf8')]
        result[arm]={}
        for tag,c in calls[arm].items():
            if tag=='warmup':continue
            d=json.loads(Path(c['metrics_file']).read_text());joined,_=align(d['frames'],trace);origin=metrics[arm][tag]['recording_origin_ms']
            result[arm][tag]={name:window(joined,origin+lo*1000,origin+hi*1000) for name,(lo,hi) in c['quiet_observations_s'].items()}
    path=out/'quiet-display-paths.json'
    if path.exists():
        assert json.loads(path.read_text())==result, 'Existing quiet-path audit differs; save independent evidence before replacing.'
    else:
        path.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'quiet_tail_windows':sum(len(v) for p in result.values() for v in p.values()),'clock':'recording_origin_ms + relative seconds','path':str(path)}))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())