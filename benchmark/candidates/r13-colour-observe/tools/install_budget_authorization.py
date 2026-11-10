import hashlib,importlib.util,json,shutil,time
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-colour-observe-20261110-r1';W=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')
spec=importlib.util.spec_from_file_location('before_authorized_budget',H/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
ledger=op.scope['LEDGER'];oldguard=P/'deployment/dh-engine-hpc3-live041-fp8-candidate-20261026-r1/mixed_budget_guard.py'
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
report=op.scope['budget']();assert report['available_compute_budget']=='13.507325'
assert not [e for e in report['entries'] if e['label']==H.name]
remote=op.scope['remote']('''import json,subprocess
from pathlib import Path
r=Path(ROOT)
print(json.dumps(dict(binding_exists=(r/'payload/job-binding.json').exists(),queue=subprocess.run(['squeue','-h','-u','ckwong627','-o','%i|%j|%T|%R|%b'],capture_output=True,text=True,check=True).stdout.strip(),command_files=[str(p.relative_to(r)) for p in (r/'commands').glob('**/*.command.json')])))
''')
assert not remote['binding_exists'] and not remote['command_files']
assert {s.split('|')[0] for s in remote['queue'].splitlines()}=={'773549','765656'}
archive=H/'budget-rejection-before-authorization';archive.mkdir()
names=['operator.py','independent_final_audit.py','independent-final-audit.json','independent-final-audit.stdout.log','independent-final-audit.stderr.log','budget-authorization.json','submission-preflight.json','submit-attempted.json','submit-exit.json','submit-held.stdout.log','submit-held.stderr.log']
files=[]
for name in names:
 src=H/name;dest=archive/name;dest.write_bytes(src.read_bytes());assert sha(src)==sha(dest);files.append(dict(path=name,sha256=sha(src)))
for name,src in [('original-shared-budget-guard.py',oldguard),('original-budget-ledger.json',ledger)]:
 dest=archive/name;dest.write_bytes(src.read_bytes());files.append(dict(path=name,source=str(src),sha256=sha(src)))
write(archive/'manifest.json',dict(files=files,epoch=time.time()))
write(H/'submission-budget-rejection.json',dict(state='REJECTED_BEFORE_RESERVATION_OR_SBATCH',local_job_exists=False,local_reservation_exists=False,new_ledger_entries=0,remote=remote,budget=report,archive=str(archive),reason='Historical compute limit450 plus fixed noncompute buffer50; first audit checked total500 only and did not establish reserve admissibility.',CPU_qualification_remains_passed=True,payload_unchanged=True,epoch=time.time()))
a=dict(user_approved=True,user_exact_answer='允许本次占用0.892675元缓冲，结算加全部预留仍≤500元',user_question_reply_id='request_user_input_async/call_fab37ea5ce6b42ba918a78c81a64ed25/0',label=H.name,payload_sha256='4e0a1a192e14f79b422ea6bafec55069c8f52462f629fa4957136cd302e7deca',buffer_transfer_cny='0.892675',new_job_max_cny='14.400000',total_cap_cny='500.000000',max_gpus=3,max_seconds=7200,partition='acd_u',applies_to_one_reservation_only=True,original_compute_limit_cny='450.000000',original_noncompute_buffer_cny='50.000000',effective_compute_ceiling_for_this_job_cny='450.892675',minimum_remaining_noncompute_buffer_cny='49.107325',restore_buffer_after_settlement=True,other_entries_untouched=True,original_guard_sha256=sha(oldguard),epoch=time.time())
write(H/'single-job-buffer-authorization.json',a)
(H/'authorized_budget_guard.py').write_bytes((W/'authorized_budget_guard.py').read_bytes())
text=(H/'operator.py').read_text('utf8')
anchor='source=source[:source.index("if __name__==\'__main__\':")]'
assert text.count(anchor)==1
addition='\n# Explicit user approval: one 0.892675 CNY transfer; historical guard unchanged.\nreplace("H.parent/\'dh-engine-hpc3-live041-fp8-candidate-20261026-r1/mixed_budget_guard.py\'", "H/\'authorized_budget_guard.py\'")\n'
(H/'operator.py').write_text(text.replace(anchor,anchor+addition),'utf8')
assert sha(ledger)==sha(archive/'original-budget-ledger.json') and sha(oldguard)==a['original_guard_sha256']
write(H/'budget-authorization-install.json',dict(passed=True,ledger_unchanged=True,original_guard_unchanged=True,archive='budget-rejection-before-authorization/manifest.json',authorization_sha256=sha(H/'single-job-buffer-authorization.json'),adapter_sha256=sha(H/'authorized_budget_guard.py'),operator_sha256=sha(H/'operator.py'),payload_changed=False,CPU_requalified=False,epoch=time.time()))
print(json.dumps(dict(installed=True,submitted=False,reserved=False,previous_rejection_preserved=True)))
