"""Collect actual capture/reuse events after visual review; retain log context."""
import json,sys
from pathlib import Path

def main(job):
 out=job/'review';assert (out/'blind-observations.json').exists()
 result={};decoder=json.JSONDecoder()
 for step in sorted(job.glob('step-*')):
  logfile=step/'private-diagnostics/liveact.log'
  if not logfile.exists():continue
  lines=logfile.read_bytes().decode('utf8',errors='replace').split('\n');captures=[];phases=[];restores=[]
  for n,line in enumerate(lines,1):
   for marker,rows in (('[FypJournalCapture] ',captures),('[FypProducerPhase] ',phases),('[FypResidentUndo] ',restores)):
    start=line.find(marker)
    if start<0:continue
    data,_=decoder.raw_decode(line[start+len(marker):])
    rows.append(dict(line=n,**data,context=[dict(line=i+1,text=lines[i]) for i in range(max(0,n-9),min(len(lines),n+8))]))
  violations=[e['line'] for e in captures if e.get('host_pool_bytes',0)>e.get('host_pool_cap',0) or e.get('combined_bytes',0)>e.get('combined_cap',float('inf'))]
  result[step.name]=dict(captures=captures,producer_phases=phases,restores=restores,
   positive_reuse_events=sum(e.get('pool_reused_bytes',0)>0 for e in captures),
   pool_bytes_reported=sum(e.get('pool_reused_bytes',0) for e in captures),
   new_host_bytes_reported=sum(e.get('new_host_bytes',0) for e in captures),
   capture_events_over_500_ms=[e['line'] for e in captures if e.get('capture_ms',0)>=500],
   phases_over_500_ms=[e['line'] for e in phases if e.get('total_ms',0)>=500],
   reported_limit_violations=violations, combined_retained_bytes_observed=any("combined_bytes" in e for e in captures),
   interpretation='No GPU or continuity success follows from event presence. Stage numbers repeat after rewind: correlate local log occurrences with run, generation, source boundaries, both owner ACKs and complete callback paths. Missing capture events do not establish zero latency. Both AW/AX retain identical 2-latent fallback segmentation, allocator true/8 and owner memory prompt state. Both retain the identical bounded single-owner raw VAD path. Both AW and AX require fresh native mapped presentation before completing an owned release. Verify actual segmentation and both owner events separately. Check allocation, asynchronous copy completion and full-call effects. Storage allocation, copy enqueue and capture timers are wall clocks, not pure GPU kernel time.')
 (out/'host-pool-proof.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({a:{k:v[k] for k in ('positive_reuse_events','pool_bytes_reported','new_host_bytes_reported','reported_limit_violations')} for a,v in result.items()}))
if __name__=='__main__':main(Path(sys.argv[1]).resolve())
