import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from partial_scope import capture_steps
"""Match the actual owned-action ACK with worker release phases and gateway completion."""
from pathlib import Path
import argparse,json

def main(job):
 out=job/'review';assert (out/'blind-observations.json').exists()
 branches=json.loads((out/'branch-activation.json').read_text());proof={};decoder=json.JSONDecoder()
 for step in capture_steps(job,'owned_proof'):
  arm=step.name.rsplit('-',1)[-1];path=step/'private-diagnostics/liveact.log';plans=[]
  for n,line in enumerate(path.read_bytes().decode('utf8',errors='replace').split('\n'),1):
   if '[ActionPlan][' not in line:continue
   at=line.find('{',line.index('[ActionPlan]['))
   if at<0:continue
   try:record,_=decoder.raw_decode(line[at:])
   except ValueError:continue
   plans.append(dict(line=n,**record))
  calls=proof[arm]={}
  for tag,row in branches[arm].items():
   records=[]
   for ack in row['accepted_interrupts']:
    owned=ack['data'].get('owned_action')
    if owned is None:continue
    selected=[v for v in plans if str(v.get('command_id'))==owned['release_id']]
    events=row.get('owned_action_events',[])
    records.append(dict(ack=owned,generation_observed=ack['ack_generation_observed_in_browser'],
        worker_phases=selected,worker_terminal_seen=any(v.get('terminal') for v in selected),
        adopted=any(v.get('stage')=='fyp_owned_release_adopted' and v.get('release_id')==owned['release_id'] for v in events),
        completion_seen=any(v.get('stage')=='fyp_owned_release_complete' and v.get('command_id')==owned['release_id'] for v in events)))
   calls[tag]=dict(records=records,requested=[e for e in row.get('owned_action_events',[]) if e.get('stage')=='fyp_owned_action_offer'],guards=row['blocked_interrupt_guards'])
 (out/'owned-action-proof.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 print(json.dumps({a:{t:len(v['records']) for t,v in rows.items()} for a,rows in proof.items()}))
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('job',type=Path);main(ap.parse_args().job.resolve())
