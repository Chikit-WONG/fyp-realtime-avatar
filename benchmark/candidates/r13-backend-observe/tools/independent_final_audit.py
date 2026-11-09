"""Independent evidence/source audit after qualification; no GPU control."""
import ast,hashlib,importlib.util,json,time
from decimal import Decimal
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-backend-observe-20261109-r1'
S=P/'deployment/r13-reserve-exchange-study-20261109-r1'
R=P/'deployment/r13-backend-observe-review-20261109-r1'
read=lambda p:json.loads(p.read_text('utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
q=read(H/'semantic-qualification.json');cpu=read(H/'cpu-validation-complete.json');pre=read(H/'submission-preflight.json')
assert q['qualifies_for_GPU'] and cpu['passed'] and pre['gate_passed']
assert q['prior_eight_frozen_packages_unchanged'] and q['cpu_processes_reaped']
assert pre['remote_source_check']['required_model_files']==95 and pre['cpu_reaped']
process=read(H/'cpu-process-check.json')
assert not process['experiment_processes'] and all(x['all_reaped'] for x in process['cpu_end_receipts'])
assert set(x.split('|')[0] for x in process['account_queue'].splitlines())=={'773549','765656'}
assert all('(JobHeldUser)' in x for x in process['account_queue'].splitlines())
rows=read(H/'payload/payload-manifest.json')
digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
assert digest==q['payload_sha256']==cpu['payload_sha256']==pre['payload_sha256']
assert digest=='f6c0d10d8641a124d522c083e769af0e3939fa120f7c50b2a732784185550ad7'
for row in rows:
 prefix='../fyp-'+H.name+'/payload/'
 if row['path'].startswith(prefix):assert sha(H/'payload'/row['path'][len(prefix):])==row['sha256']
for arm in ('AW','AX'):
 m=read(H/'revisions'/arm/'manifest.json')
 assert len(m['files'])==15
 for n,d in m['files'].items():assert sha(H/'revisions'/arm/n)==d
 assert hashlib.sha256(json.dumps(m,sort_keys=True,separators=(',',':')).encode()).hexdigest()==q['cpu'][arm]['digest']
 assert q['cpu'][arm]['worker_cpu_passed']==439 and q['cpu'][arm]['gateway_passed']==162
patches=read(S/'patches-r2.json');restored=[]
for key,name in [('worker','worker-demo-V.py'),('backend','pipeline_vae_worker.py'),('gateway','spec_open.py')]:
 original=(H/'revisions/AW'/name).read_bytes();new=(H/'revisions/AX'/name).read_bytes()
 text=new.decode().replace('\r\n','\n')
 for before,after in reversed(patches[key]):
  assert text.count(after)==1,(name,after[:80])
  text=text.replace(after,before,1)
 if b'\r\n' in original:text=text.replace('\n','\r\n')
 assert text.encode()==original,name
 trees=[ast.parse(x) for x in (original.decode(),new.decode())]
 def cuda_calls(tree):
  return [ast.dump(n,include_attributes=False) for n in ast.walk(tree) if isinstance(n,ast.Call) and 'cuda.' in ast.unparse(n.func)]
 assert cuda_calls(trees[0])==cuda_calls(trees[1]),name
 restored.append(dict(file=name,original_sha256=hashlib.sha256(original).hexdigest(),candidate_sha256=hashlib.sha256(new).hexdigest(),exact_reverse=True,original_CUDA_calls_unchanged=True))
helper=load('bound_audit_helper',H/'revisions/AX/boundary_trace.py');assert helper.LIMIT==48
cfg=read(H/'revisions/AX/feature.json');assert cfg['worker'].pop('LIVEACT_BACKEND_PHASE_TRACE')=='1' and cfg['gateway'].pop('DH_RESERVE_PHASE_TRACE')=='1'
assert cfg==read(H/'revisions/AW/feature.json')
sbatch=(H/'payload/interactive.sbatch').read_text()
for flag in ('--gres=gpu:3','--time=02:00:00','--no-requeue','--partition=acd_u','ACD1-56'):
 assert flag in sbatch
controller=(H/'payload/window_controller.py').read_text();assert "self.deadline=datetime.fromisoformat(f['StartTime']).timestamp()+7140" in controller
assert "'reserve-diagnostic-launch.json'" in controller and 'pipeline_vae_worker.py' in controller
assert 'reserve-diagnostic-launch.json' in (H/'export.py').read_text()
for f in R.glob('*.py'):ast.parse(f.read_text('utf-8-sig'))
review=load('bound_audit_review',R/'backend_phase_proof.py')
class Raw:
 def read_bytes(self):return b'x\r\navtrace {"stage":"handoff_reserve_state","x":"\xe2\x80\xa8"} interleave avtrace {"stage":"handoff_reserve_state"}\r\navtrace {invalid}\n'
 def __str__(self):return 'synthetic-raw-LF-adversary'
events,errors=review.raw_reserves(Raw())
assert [x['ref']['raw_LF'] for x in events]==[2,2] and [x['ref']['occurrence'] for x in events]==[1,2]
assert len(errors)==1 and errors[0]['ref']['raw_LF']==3
op=load('bound_audit_operator',H/'operator.py');gate=op.scope['fresh_browser_gate']();assert gate['payload_sha256']==digest
budget=op.scope['budget']();settled=Decimal(budget['settled_compute_cost']);reserved=Decimal(budget['pending_reserved_cost'])
worst=settled+reserved+Decimal('14.40');assert settled==Decimal('382.916675') and reserved==Decimal('39.60') and worst<=Decimal('500')
names=['semantic-qualification.json','cpu-validation-complete.json','cpu-process-check.json','submission-preflight.json','budget-authorization.json','boundary-probe-binding.json','operator.py','export.py']
result=dict(passed=True,audit_kind='Independent source reversal, CPU receipts, bindings, raw LF parser, queue and budget audit; no repeated CPU experiment',payload_sha256=digest,manifest_rows=len(rows),revision_digests={k:v['digest'] for k,v in q['cpu'].items()},source_reversal=restored,maximum_marks=48,new_GPU_reservations=0,models=95,old_frozen_packages=8,raw_LF_adversarial_parser=True,full_CPU_gate=True,cpu_processes_all_reaped=True,settled_cny=str(settled),other_reserved_cny=str(reserved),new_max_reservation_cny='14.40',worst_case_cny=str(worst),evidence_sha256={n:sha(H/n) for n in names},limitations=['CPU source/body evidence does not prove actual H100 correctness or overhead.','Host timestamps include transfer, scheduling and original synchronization, not pure kernel time.','Original reserve, gate, actions and output are unchanged. PreSTP and pixel optimization are not qualified.'],epoch=time.time())
(H/'independent-final-audit.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf8')
print(json.dumps(result))
