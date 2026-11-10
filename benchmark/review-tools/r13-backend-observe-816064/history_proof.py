"""Read actual bounded source-frame history events after blinded picture review."""
import argparse,json
from pathlib import Path

def main(job):
 out=job/'review';assert (out/'blind-observations.json').exists();decoder=json.JSONDecoder();result={}
 for step in sorted(job.glob('step-*')):
  arm=step.name.rsplit('-',1)[-1];history=[];restore=[]
  for n,line in enumerate((step/'private-diagnostics/liveact.log').read_bytes().decode('utf8',errors='replace').split('\n'),1):
   for marker,rows in (('[FypFrameHistory] ',history),('[FypResidentUndo] ',restore)):
    start=line.find(marker)
    if start<0:continue
    data,end=decoder.raw_decode(line[start+len(marker):]);rows.append(dict(line=n,**data))
  result[arm]=dict(events=history,restores=restore,missing_restores=sum(e.get('event')=='missing_restore' for e in history),
   interpretation='Correlate offers with gateway ACKs and complete browser source paths; memory fallback and shortened history are not passes. Source horizon is capped, not a guarantee under exhausted bytes/entries.')
 (out/'history-span-proof.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({a:dict(events=len(v['events']),missing=v['missing_restores'],restores=len(v['restores'])) for a,v in result.items()}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);main(p.parse_args().job.resolve())
