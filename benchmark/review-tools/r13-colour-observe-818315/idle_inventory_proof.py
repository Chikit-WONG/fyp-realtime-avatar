import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Audit real inventory admission occurrences; never infer untriggered success."""
import argparse,gzip,json
from pathlib import Path

def audit(job):
 out=job/'review';assert (out/'blind-observations.json').exists();result={}
 for step in capture_steps(job,'idle_inventory_proof'):
  arm=step.name.rsplit('-',1)[-1];assert arm in ('AY','AZ')
  rows=[dict(trace_LF=lf,**json.loads(raw)) for lf,raw in enumerate(gzip.decompress((step/'trace.jsonl.gz').read_bytes()).split(b'\n'),1) if raw.strip()]
  enabled=json.loads((job/'revisions'/arm/'feature.json').read_text())['gateway'].get('DH_IDLE_READY_INVENTORY','0')=='1';records=[]
  for i,e in enumerate(rows):
   if e.get('stage')!='fyp_idle_ready_inventory':continue
   left=max([j for j in range(i) if rows[j].get('stage')=='run_switch']+[-1])+1
   right=next((j for j in range(i+1,len(rows)) if rows[j].get('stage')=='run_switch'),len(rows))
   before=rows[left:i];after=rows[i+1:right];run=e['run'];source_gen=e['source_generation'];worker_gen=e['generation']
   ordinary=next((x for x in reversed(before) if x.get('stage')=='fyp_ordinary_pcm_wait' and x.get('run')==run and x.get('generation')==source_gen),None)
   selected=next((x for x in reversed(before) if x.get('stage')=='selected' and x.get('run')==run and x.get('generation')==source_gen and x.get('index')==e['drawn']),None)
   native=next((x for x in reversed(before) if x.get('stage')=='video_presented' and x.get('run')==run),None)
   window=next((x for x in reversed(before) if x.get('stage')=='listen_window' and x.get('run')==run and x.get('generation')==worker_gen and abs(x.get('required',-1)*1000-e['target_ms'])<.001),None)
   admission=next((x for x in after if x.get('stage')=='idle_admission' and x.get('run')==run),None)
   next_boundary=next((j for j in range(i+1,right) if rows[j].get('stage') in ('fyp_ordinary_pcm_wait','fyp_ordinary_pcm_admit')),right)
   emissions=[x for x in rows[i+1:next_boundary] if x.get('stage')=='emitted' and x.get('run')==run and x.get('generation')==source_gen]
   problems=[]
   if not enabled:problems.append('inventory branch while flag disabled')
   if not 0<=e['ready_inventory_ms']<e['cursor_span_ms']:problems.append('inventory did not tighten the cursor span')
   if not e['target_ms']>e['fed_ms']:problems.append('no additional exact window admitted')
   if window is None:problems.append('no exact same-worker-generation announced window observed')
   if selected is None:problems.append('no exact same-source-generation drawn frame observed')
   if admission is None or abs(admission.get('target_ms',-1)-e['target_ms'])>.51:problems.append('next actual admission target not matched')
   records.append(dict(occurrence=len(records)+1,marker=e,session_start_LF=left+1,session_end_LF=right+1 if right<len(rows) else None,ordinary_wait=ordinary,selected=selected,latest_native_feedback=native,announced_window=window,actual_admission=admission,emissions_before_next_ordinary_boundary=emissions,expected_silence_samples=(e['target_ms']-e['fed_ms'])*24,correspondence_verified=not problems,problems=problems))
  result[arm]=dict(enabled=enabled,branch_triggered=bool(records),occurrences=records,verified=sum(x['correspondence_verified'] for x in records),scope='Raw LF and occurrence/session order; worker window generation and source generation are separate. Trace records inventory decision and target, not PCM content or physical presentation. Same-owner checks are enforced by exact bound source, not directly logged owner pointers. Counted inventory is admission-only and does not replace native feedback or the unchanged original reserve gate. No trigger remains unverified; failures and whole-call waits must be retained. This patch does not establish a complete fix for the prior reserve fatal.')
 (out/'idle-inventory-proof.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');return {a:dict(triggered=d['branch_triggered'],occurrences=len(d['occurrences']),verified=d['verified']) for a,d in result.items()}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);print(json.dumps(audit(p.parse_args().job.resolve())))
