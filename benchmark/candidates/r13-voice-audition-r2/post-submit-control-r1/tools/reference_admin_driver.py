from pathlib import Path
import importlib.util,json,sys,time,hashlib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-audition-20261110-r2';D=H/'post-submit-control-r1'
def save(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
sp=importlib.util.spec_from_file_location('admin',D/'operator_adapter.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding();action=sys.argv[1]
assert json.loads((D/'tests.json').read_bytes())['passed']
if action=='verify':
 assert not (H/'release.json').exists()
 source=op.c.sources(H);op.c.qualification(H,source,b)
 pre=op.preflight();s=op.remote('status',b);r=op.budget()
 assert s['scheduler']['JobState']=='PENDING' and s['scheduler']['Reason']=='JobHeldUser'
 assert s['scheduler']['NumNodes']=='1-1' and s['accounting'][2]=='0'
 entry=next(e for e in r['entries'] if e['reservation_id']==b['reservation']);assert entry['job_id']==b['job'] and entry['state']=='bound'
 proof=dict(passed=True,binding=b,preflight=pre,status=s,budget={k:r[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit')},entry=entry,source_files=len(source['files']),frozen_sources_unchanged=True,tests=37,epoch=time.time())
 save(D/'actual-readonly-verification.json',proof)
 print(json.dumps(dict(passed=True,job=b['job'],state=s['scheduler']['JobState'],reason=s['scheduler']['Reason'],NumNodes=s['scheduler']['NumNodes'],source_files=len(source['files']),budget=proof['budget'])))
elif action=='release':
 assert json.loads((D/'actual-readonly-verification.json').read_bytes())['passed']
 save(D/'release-request.json',dict(binding=b,epoch=time.time(),repeat_forbidden=True))
 result=op.release()
 save(D/'release-complete.json',result)
 print(json.dumps(result))
elif action=='post-release':
 s=op.remote('status',b);r=op.budget()
 budget={k:r[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit','committed_total_including_buffer','budget_exceeded')}
 budget['current_entry']=next(e for e in r['entries'] if e.get('job_id')==b['job'])
 budget['other_pending_entries']=[e for e in r['entries'] if e['state']!='settled' and e.get('job_id')!=b['job']]
 budget['epoch']=time.time()
 save(H/'post-release-status.json',s);save(H/'post-release-budget.json',budget)
 code='ROOT='+repr(op.c.ROOT.as_posix())+'\nJOB='+repr(b['job'])+'\n'+'''from pathlib import Path
import base64,json
r=Path(ROOT);names=['submission-result.json','release-intent.json','release-result.json','logs/submitted-'+JOB+'.sbatch']
print(json.dumps({n:base64.b64encode((r/n).read_bytes()).decode() for n in names}))
'''
 import base64
 raw=json.loads(op.stage.transport().run(code,30));hashes={}
 for n,encoded in raw.items():
  target=D/'actual-remote'/n;target.parent.mkdir(parents=True,exist_ok=True);v=base64.b64decode(encoded)
  with target.open('xb') as f:f.write(v)
  hashes[n]=hashlib.sha256(v).hexdigest()
 assert (D/'actual-remote/logs'/('submitted-'+b['job']+'.sbatch')).read_bytes()==(H/'payload/reference.sbatch').read_bytes()
 save(D/'submitted-script-proof.json',dict(passed=True,binding=b,files=hashes,epoch=time.time()))
 print(json.dumps(dict(job=b['job'],state=(s['scheduler'] or {}).get('JobState'),reason=(s['scheduler'] or {}).get('Reason'),submitted_script_verified=True,budget={k:budget[k] for k in budget if k not in ('current_entry','other_pending_entries')})))
else:raise ValueError(action)
