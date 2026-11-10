"""Audit actual owner publications without treating missing logs as success."""
import argparse,json,re
from pathlib import Path
D=json.JSONDecoder()
KEYS=('command_id','stage_index','first_index','end_index','terminal')
def scan(text):
 pubs=[];plans=[];errors=[];bound={};last={};http409=[]
 for n,raw in enumerate(text.split('\n'),1):
  line=re.sub(r'\x1b\[[0-9;]*m','',raw)
  if 'prompt-plan HTTP/' in line and re.search(r'\b409\b',line):http409.append(dict(line=n,text=line))
  marker='[FypPromptStateMemory] '
  if marker in line:
   try:e,_=D.raw_decode(line.split(marker,1)[1])
   except ValueError:errors.append(dict(line=n,error='malformed memory publication'));continue
   e=dict(e,line=n);run=e.get('run')
   if e.get('event')=='bound':
    if run in bound:errors.append(dict(line=n,error='duplicate run binding'))
    bound[run]=e
   elif e.get('event')=='published':
    if run not in bound or bound[run]['owner_thread']!=e.get('owner_thread'):errors.append(dict(line=n,error='unbound or wrong generation owner'))
    if e.get('sequence')!=last.get(run,0)+1:errors.append(dict(line=n,error='publication sequence gap or reuse'))
    last[run]=e.get('sequence');pubs.append(e)
  m=re.search(r'\[ActionPlan\]\[([^]]+)\]\s*(\{.*)',line)
  if m:
   try:e,_=D.raw_decode(m[2])
   except ValueError:continue
   plans.append(dict(e,run=m[1],line=n))
 matched=[]
 for e in pubs:
  candidates=[p for p in plans if p['line']>e['line'] and p['run']==e['run'] and all(p.get(k)==e.get(k) for k in KEYS)]
  p=min(candidates,key=lambda p:p['line']) if candidates else None
  if not p:errors.append(dict(line=e['line'],error='no subsequent matching ActionPlan',run=e['run'],command=e['command_id']))
  matched.append(dict(publication=e,action_plan=p))
 return dict(bindings=list(bound.values()),publications=matched,publication_count=len(pubs),terminal_count=sum(bool(p.get('terminal')) for p in pubs),errors=errors,http409=http409,actual_branch_seen=bool(pubs) and not errors)
def main(job):
 out=job/'review';assert (out/'blind-observations.json').exists();owned=json.loads((out/'owned-action-proof.json').read_text());report={}
 for step in sorted(job.glob('step-*')):
  arm=step.name.rsplit('-',1)[-1];d=scan((step/'private-diagnostics/liveact.log').read_bytes().decode('utf8',errors='replace'))
  releases=[]
  for phase,value in owned.get(arm,{}).items():
   for r in value['records']:
    release=r['ack']['release_id'];pubs=[p for p in d['publications'] if p['publication']['command_id']==release]
    releases.append(dict(phase=phase,release_id=release,published=pubs,gateway_adopted=r['adopted'],gateway_complete=r['completion_seen'],worker_terminal=r['worker_terminal_seen']))
  d.update(owned_releases=releases,expected_memory=arm in ('AW','AX'),scope='Publication logs establish owner/run/sequence and exact ActionPlan boundary. GET response metadata is not recorded, so do not claim it was directly observed. Gateway completion, HTTP status, source playback, restore ACKs and full-call gaps remain independent requirements. Missing owned-release trigger is untested, not passed.')
  report[arm]=d
 (out/'prompt-state-proof.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({a:{k:d[k] for k in ('publication_count','terminal_count','actual_branch_seen','errors')} for a,d in report.items()}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('job',type=Path);main(p.parse_args().job.resolve())
