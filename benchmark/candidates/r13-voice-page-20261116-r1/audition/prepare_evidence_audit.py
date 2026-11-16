"""Adapt the independent evidence reviewer to this single fresh CPU generation."""
from pathlib import Path
import hashlib
H=Path(__file__).resolve().parent;A=H.parent/'r13-voice-registered-audition-20261112-r2'
s=(A/'audit_cpu_qualification.py').read_text(encoding='utf8')
start=s.index('repair=read(');end=s.index("old=H.parent/'r13-host-step",start)
s=s[:start]+'''run=H/'qualification-run-r1'
steps=ast.literal_eval(next(n.value for n in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in n.targets)))
assert len(steps)==20
for name,driver,*_ in steps:
 row=read(run/(name+'.json'));assert row['exit']==0 and row['source_manifest_sha256']==snapshot,name
 assert row['driver_sha256']==c.sha(H/driver) and row['stdout_sha256']==c.sha(run/(name+'.stdout')) and row['stderr_sha256']==c.sha(run/(name+'.stderr')),name
staged=read(H/'qualification-source-staged.json');assert staged['remote']['passed'] and staged['files']==236
assert staged['payload_sha256']==whole and staged['remote']['files']=={**source['files'],'voice-source-manifest.json':snapshot}
local_schema=read(H/'local-schema-r2/receipt.json');assert local_schema['exit']==0
assert local_schema['source_sha256']==c.sha(H/'payload/reference_contract.py')
assert local_schema['stdout_sha256']==c.sha(H/'local-schema-r2/stdout.raw') and local_schema['stderr_sha256']==c.sha(H/'local-schema-r2/stderr.raw')
assert 'Ran 11 tests' in (H/'local-schema-r2/stderr.raw').read_text(encoding='utf8')
''' +s[end:]
s=s.replace('7d1a419cbd74f3b1d440b65f92429a5d58992a6cc00f33b4904c8bc1c7c516a2','42f36aa8f63b9c5097793f9e09326fbf23695ffd6ca6f9bd74457b0f7eb4fc4c').replace('7681327f6202e1d82e5e1bbf7e58a0935e7958c112d94699139efb1236f53a90','39bd7cfbf1e0c8a4bf6ee79ffa9915c97b340209d12ae501d6712d4dd20987e9')
s=s.replace("len(source['files'])==233","len(source['files'])==235").replace('==oldwhole','==whole')
s=s.replace("('preflight-chain-'+mode+('-r2' if mode=='good' else '')+'.json')","('preflight-chain-'+mode+'.json')")
s=s.replace("'FAIL: test_local_missing_freeze_blocks_any_remote_call'","'FAIL: test_buffer_not_available_to_reserve'")
s=s.replace('lifecycle-test-correction-r1','lifecycle-budget-correction-r1')
s=s.replace("correction['prior_failure_preserved'] and not correction['production_source_changed']","correction['original_failure_retained'] and correction['actual_ledger_mutations']==0 and correction['guard_sha256']==c.sha(H/'mixed_budget_guard.py')")
s=s.replace("assert functions(old_contract)==functions(new_contract)","assert {k:v for k,v in functions(old_contract).items() if k!='qualification'}=={k:v for k,v in functions(new_contract).items() if k not in ('qualification','qualification_document')}")
s=s.replace('state/999922/','state/999932/')
s=s.replace("'r13-voice-registered-audition-20261112-r1'):","'r13-voice-registered-audition-20261112-r1','r13-voice-registered-audition-20261112-r2'):")
s=s.replace('worst<=450','worst<=550').replace('worst+50<=500','worst+50<=600').replace("compute_limit='450'","compute_limit='550'").replace("hard_total_cap='500'","hard_total_cap='600'")
s=s.replace("initial_chain_fixture_failure_retained=True,retained_passed_steps=repair['retained_passed_steps'],original_source_manifest_sha256=repair['old_source_manifest_sha256'],","one_fresh_source_snapshot=True,all_twenty_steps_fresh=True,qualification_schema_cases=11,qualification_schema_subcases=85,")
s=s.replace('first_five_original_snapshot_results_preserved=True,CPU_fixture_only_delta_independently_audited=True,actual_CPU_entry_gap_covered=True,','one_fresh_CPU_input_snapshot_verified=True,qualification_document_schema_checked=True,actual_final_qualification_entry_consumption_still_required=True,')
s=s.replace('budget_guard_unchanged=True','budget_policy_user_authorized_600=True')
s=s.replace("'lifecycle-budget-correction-r1/original-test.py'","'lifecycle-budget-correction-r1/unittest.log'")
s=s.replace("for d in ('qualification-run-r1','qualification-run-r2')","for d in ('qualification-run-r1',)")
start=s.index("names += [p.relative_to(H).as_posix() for p in (H/'cpu-fixture-repair-r1')")
end=s.index("names += [p.relative_to(H).as_posix() for p in (H/'qualification-byte-alignment-r1')",start)
s=s[:start]+'''names += ['mixed_budget_guard.py','provenance/source-files.json','provenance/local-schema-first-failure.json']
names += [p.relative_to(H).as_posix() for d in ('local-schema-r2','local-controller-run-r1','local-controller-run-r2','lifecycle-budget-correction-r1') for p in (H/d).rglob('*') if p.is_file()]
schema=next(row for row in ref['checks'] if row['name']=='qualification-schema-11')
assert 'Ran 11 tests' in schema['stderr'] and 'OK' in schema['stderr']
assert c.sha(H/'payload/qualification-schema-reference.json')=='7e06c7e42c8e2c8d458bc45510b30878e7ab523a460b8b547797037905c442bb'
assert c.sha(H/'mixed_budget_guard.py')=='05b8fb05b912aeacf0c765daac24478ec088d91ff0e60dc44386cd4f768b6659'
''' +s[end:]
assert 'repair[' not in s and 'oldwhole' not in s and 'run-r2' not in s.replace('local-schema-r2','').replace('local-controller-run-r2','')
compile(s,'audit_cpu_qualification.py','exec')
with (H/'audit_cpu_qualification.py').open('x',encoding='utf8',newline='\n') as f:f.write(s)
print('Prepared independent reviewer; not executed')
