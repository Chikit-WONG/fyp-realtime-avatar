import copy,hashlib,importlib.util,json,time
from pathlib import Path
from types import SimpleNamespace as NS
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-colour-observe-20261110-r1';A=H/'budget-rejection-before-authorization'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_text('utf-8-sig'))
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
prior=read(A/'independent-final-audit.json');assert prior['passed']
for n,d in prior['evidence_sha256'].items():assert sha(A/n if (A/n).exists() else H/n)==d,(n,d)
auth=read(H/'single-job-buffer-authorization.json');tests=read(H/'budget-adapter-tests.json');assert tests['passed'] and tests['tests']==24
assert tests['adapter_sha256']==sha(H/'authorized_budget_guard.py')
assert tests['test_sha256']==sha(H/'test_authorized_budget_guard.py')
oldguard=P/'deployment/dh-engine-hpc3-live041-fp8-candidate-20261026-r1/mixed_budget_guard.py'
assert sha(oldguard)==auth['original_guard_sha256']==sha(A/'original-shared-budget-guard.py')
before=(A/'operator.py').read_text('utf8');after=(H/'operator.py').read_text('utf8')
addition='\n# Explicit user approval: one 0.892675 CNY transfer; historical guard unchanged.\nreplace("H.parent/\'dh-engine-hpc3-live041-fp8-candidate-20261026-r1/mixed_budget_guard.py\'", "H/\'authorized_budget_guard.py\'")\n'
assert after.count(addition)==1 and after.replace(addition,'',1)==before
rows=read(H/'payload/payload-manifest.json');digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest();assert digest==auth['payload_sha256']==prior['payload_sha256']
for row in rows:
 prefix='../fyp-'+H.name+'/payload/'
 if row['path'].startswith(prefix):assert sha(H/'payload'/row['path'][len(prefix):])==row['sha256']
sp=importlib.util.spec_from_file_location('scoped_operator_budget_audit',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
assert Path(op.scope['guard'].__file__).resolve()==(H/'authorized_budget_guard.py').resolve()
assert op.scope['fresh_browser_gate']()['payload_sha256']==digest
ledger=op.scope['LEDGER'];assert sha(ledger)==sha(A/'original-budget-ledger.json')
report=op.scope['budget']();assert report['settled_compute_cost']=='396.892675' and report['pending_reserved_cost']=='39.600000'
sample=read(ledger);out,changed=op.scope['guard'].apply(sample,NS(command='reserve',label=H.name,gpus='3',minutes='120',partition='acd_u'))
assert changed and not out['budget']['budget_exceeded'] and out['budget']['committed_total_including_buffer']=='500.000000'
assert out['budget']['noncompute_buffer']=='49.107325' and sample['entries'][:-1]==read(ledger)['entries']
assert sha(ledger)==sha(A/'original-budget-ledger.json')
proof=dict(passed=True,prior_full_source_audit='budget-rejection-before-authorization/independent-final-audit.json',prior_audit_scope_correction='The initial total500 audit did not establish reserve admissibility under historical compute450/buffer50. Its real rejection occurred before reservation or sbatch; explicit user permission now authorizes only 0.892675 buffer transfer for this one deployment.',operator_change_only_scoped_guard_loader=True,adapter_tests=24,authorization_sha256=sha(H/'single-job-buffer-authorization.json'),adapter_sha256=sha(H/'authorized_budget_guard.py'),original_guard_unchanged=True,real_ledger_unchanged=True,qualified_payload_unchanged=True,original_qualification_not_rerun=True,expected_compute_commitment_cny='450.892675',remaining_noncompute_buffer_cny='49.107325',total_including_remaining_buffer_cny='500.000000',real_reservations_so_far=0,real_GPU_submissions_so_far=0,epoch=time.time())
assert not (H/'authorized-budget-final-audit.json').exists();write(H/'authorized-budget-final-audit.json',proof)
budget=read(H/'budget-authorization.json');budget.update(single_job_buffer_authorization='single-job-buffer-authorization.json',buffer_transfer_cny='0.892675',effective_compute_ceiling_cny='450.892675',remaining_noncompute_buffer_cny='49.107325',adapter_audit='authorized-budget-final-audit.json',historical_policy_and_guard_unchanged=True);write(H/'budget-authorization.json',budget)
pre=read(H/'submission-preflight.json');pre.update(budget=budget,actual_budget_adapter_verified=True,prior_reserve_rejected_before_submission=True,authorization_audit='authorized-budget-final-audit.json');write(H/'submission-preflight.json',pre)
new=copy.deepcopy(prior);new.update(audit_kind='Original independent full source/qualification audit plus actual single-job buffer-authorization audit',budget_guard_reserve_admissibility_verified=True,budget_amendment=proof,authorization='single-job-buffer-authorization.json',audit_updated_epoch=time.time())
new['evidence_sha256'].update({n:sha(H/n) for n in ('operator.py','budget-authorization.json','submission-preflight.json','authorized_budget_guard.py','test_authorized_budget_guard.py','budget-adapter-tests.json','single-job-buffer-authorization.json','authorized-budget-final-audit.json')})
write(H/'independent-final-audit.json',new)
print(json.dumps(proof))
