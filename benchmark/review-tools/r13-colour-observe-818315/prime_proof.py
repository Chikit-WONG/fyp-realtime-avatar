import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Inspect actual priming ACK and identical producer phase clocks; no pass inference."""
import gzip,json,sys
from pathlib import Path
job=Path(sys.argv[1]).resolve();out=job/'review';assert (out/'blind-observations.json').exists()
result={};decoder=json.JSONDecoder()
for step in capture_steps(job,'prime_proof'):
 arm=step.name.rsplit('-',1)[-1];phases=[];acks=[]
 for n,line in enumerate((step/'private-diagnostics/liveact.log').read_bytes().decode('utf8',errors='replace').split('\n'),1):
  marker='[FypProducerPhase] ';i=line.find(marker)
  if i>=0:
   event,_=decoder.raw_decode(line[i+len(marker):]);phases.append(dict(line=n,**event))
 with gzip.open(step/'trace.jsonl.gz','rt',encoding='utf8') as stream:
  for line in stream:
   event=json.loads(line)
   if event.get('stage')=='playback_rewind_ack':acks.append(event)
 primed=[e for e in acks if (e.get('detail') or {}).get('restart_prime') is not None]
 result[arm]=dict(producer_phases=phases,ACKs=acks,primed_ACKs=primed,
   phases_over_500_ms=[e for e in phases if e['total_ms']>=500],
   interpretation='Correlate phase line/index with run, generation and exact browser callbacks before attribution. model_and_existing_sync_ms includes queued work; this is not pure GPU kernel time. Verify priming exact samples, first output readiness, prefix and owner ACKs; no continuity pass from branch activation alone.')
(out/'restart-prime-proof.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps({a:{'phase_records':len(v['producer_phases']),'primed_ACKs':len(v['primed_ACKs'])} for a,v in result.items()}))
