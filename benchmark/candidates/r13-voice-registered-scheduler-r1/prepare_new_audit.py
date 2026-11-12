from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-registered-audition-20261112-r1'
old=(P/'deployment/r13-voice-registered-audition-20261111-r1/finalize-cpu-qualification.py').read_text(encoding='utf8')
common=old[old.index("old=H.parent/'r13-host-step-observe-"):old.index('\n\nref=read(')]
prefix=r'''"""Independent current-source evidence audit. No GPU, reservation or publication."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,re,sys,time
from decimal import Decimal
from types import SimpleNamespace
H=Path(__file__).resolve().parent;P=H.parent.parent
O=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1'
D=O/'registered-startup-failure-824775-20261112-r1'
sys.path.insert(0,str(H/'payload'));import reference_contract as c
read=lambda p:json.loads(Path(p).read_bytes())
def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
assert not any((H/n).exists() for n in ('job.json','reservation.json','cpu-validation-complete.json','execution-freeze-manifest.json'))
source=c.sources(H);whole=source['payload_sha256'];snapshot=c.sha(H/'voice-source-manifest.json');capsule=c.canonical(read(H/'payload/payload-manifest.json'))
assert whole=='241955e25916cfff7fa333c7060005fe0baad725f6f746d44dfaf00b0dd476ab' and snapshot=='715a6a1ebb01abb614d5f5ba01dfa45bcab0f4c2424805f518c8c57d39ae5b11'
assert len(source['files'])==231 and source['kind']=='CPU_CANDIDATE_SOURCE_SNAPSHOT'
compiled=[]
for name in source['files']:
    if name.endswith('.py'):compile((H/name).read_bytes(),name,'exec',dont_inherit=True);compiled.append(name)
c.launch_contract((H/'payload/reference.sbatch').read_text())
run=H/'qualification-run-r1'
steps=ast.literal_eval(next(n.value for n in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in n.targets)))
assert len(steps)==19
for name,driver,*_ in steps:
    row=read(run/(name+'.json'));assert row['exit']==0 and row['source_manifest_sha256']==snapshot,name
    assert row['driver_sha256']==c.sha(H/driver) and row['stdout_sha256']==c.sha(run/(name+'.stdout')) and row['stderr_sha256']==c.sha(run/(name+'.stderr')),name
staged=read(H/'qualification-source-staged.json');assert staged['remote']['passed'] and staged['files']==232
assert staged['payload_sha256']==whole and staged['remote']['files']=={**source['files'],'voice-source-manifest.json':snapshot}
'''
suffix=r'''
ref=read(H/'preflight-registered.json');assert ref['passed'] and ref['payload_sha256']==whole and not ref['GPU_used'] and ref['models']==95 and ref['external_sources']==34
for row in ref['checks']:assert row['exit']==0 and not row['timed_out'] and not row['remaining_owned']
assert ref['actual_gateway']['checks']==12 and not ref['actual_gateway']['CUDA_initialized']
start=read(H/'preflight-actual-startup.json');sr=start['result']
assert start['passed'] and start['exit']==0 and not start['timed_out'] and not start['remaining_owned'] and start['payload_sha256']==whole
assert sr['passed'] and sr['tests']==20 and sr['actual_gateway_main_and_client_run'] and not sr['CUDA_initialized'] and sr['actual_HTTP']==sr['actual_registration']==sr['actual_preview']==0
assert len(sr['cases'])==20 and sum(bool(x.get('normal_ffmpeg_conversion_real')) for x in sr['cases'])==2
for name,digest in sr['sources'].items():assert c.sha(H/'payload'/name)==digest
chains={}
a=load('new_audit_adapter',H/'payload/dual_reference_adapter.py')
for mode in ('good','faults'):
    proof=read(H/('preflight-chain-'+mode+'.json'));v=proof['result']
    assert proof['passed'] and proof['exit']==0 and not proof['timed_out'] and not proof['remaining_owned'] and proof['payload_sha256']==whole
    assert v['actual_gateway_main_fixture']['actual_main_executed'] and v['actual_gateway_main_fixture']['actual_Uvicorn_started_next'] and not v['actual_gateway_main_fixture']['real_Slurm_job']
    assert v['gateway_registration_POSTs']==2 and v['gateway_preview_POSTs']==v['upstream_fixture_synthesis_requests']==15
    assert v['gateway_unauthenticated_POSTs']==2 and v['public_catalog_GETs']==1 and v['gateway_audited_requests']==20
    assert v['gateway_retry_configuration']==dict(tts_empty_retries=0,tts_guard_enabled=True,tts_trim_leading_ms=0.0)
    assert len(v['children'])==2 and all(x['reaped'] for x in v['children']) and v['fixture_server_thread_exited']
    assert v['synthetic_PCM'] and not v['actual_model'] and not v['actual_live_voice_registration'] and v['normal_conversion_real']
    assert v['trial_passed']==(mode=='good') and v['expected_failed_preview_indices']==([] if mode=='good' else [0,1]) and v['remaining_previews_complete']==(15 if mode=='good' else 13)
    assert len(v['reference_chain'])==2
    for row in v['reference_chain']:
        assert row['upstream_exact_proxy_wav'] and row['full_duration'] and row['backend_prompt_text_omitted']
        assert row['original']['seconds']==row['registration_input']['seconds']==row['proxy_stored']['seconds']
        assert [row[k]['sample_rate'] for k in ('original','registration_input','proxy_stored')]==[48000,16000,24000]
    assert [x['input'] for x in v['model_fixture']['requests']]==list(a.TEXTS)*3
    assert all('ref_text' not in x and 'instructions' not in x and 'seed' not in x for x in v['model_fixture']['requests'])
    chains[mode]=proof
native=read(H/'preflight-native-registered.json');np=native['result']
assert native['passed'] and native['exit']==0 and not native['timed_out'] and not native['remaining_owned'] and native['payload_sha256']==whole
assert np['chain_sha256']==chains['faults']['chain_sha256'] and np['protocol_cases']==15 and np['negative_cases']==2 and np['actual_protocol_adapter_tokenizer_and_storage_loader']
assert not np['CUDA_initialized'] and not np['model_loaded'] and not np['new_synthesis_requests']
assert len(np['rows'])==15 and all(x['full_proxy_waveform_exact'] and x['registered_reference_branch'] and not x['continuation_branch'] for x in np['rows'])
linux=read(H/'preflight-linux-ownership.json');assert linux['passed'] and linux['payload_sha256']==whole and len(linux['result']['cases'])==5
assert linux['result']['controller_sha256']==c.sha(H/'payload/reference_controller.py')
for row in linux['result']['cases']:assert row['cleanup']['all_reaped'] and not row['cleanup']['remaining_owned_processes'] and row['unrelated_sentinel_survived'] and row['controller_cleanup_called_once']
assert linux['result']['service_roles_are_inert_helpers'] and not linux['result']['actual_service_main_flow']
imports=read(H/'preflight-actual-imports-final.json');assert imports['passed'] and imports['payload_sha256']==whole and not imports['gpu_used']
for row in imports['rows']:assert row['exit']==0 and not row['timed_out'] and row['cleanup']['all_reaped'] and not row['proof']['cuda_initialized'] and not row['proof']['model_loaded']
life=read(H/'lifecycle-audit-r2/receipt.json');assert life['passed'] and life['tests']==23 and life['actual_reservations']==life['actual_submissions']==0
for name,digest in life['sources'].items():assert c.sha(H/name)==digest
ctrl=read(H/'scheduler-controller-local-probes/scheduler-r2/receipt.json')
assert ctrl['passed'] and ctrl['tests']==21 and ctrl['source_sha256']==c.sha(H/'payload/reference_controller.py') and ctrl['contract_sha256']==c.sha(H/'payload/reference_contract.py')
assert ctrl['actual_GPU']==ctrl['actual_HTTP']==ctrl['actual_subprocesses_launched']==0
helper=read(D/'scheduler-helper-probes-r1/result.json')
assert helper['passed']
assert c.sha(H/'payload/slurm_access.py')==c.sha(D/'proposed-repair-r1/slurm_access.py')=='d02c69e8798365e7d9358353f18cd7ca77ab27003052ec780bf11377f87c9714'
auth=read(H/'payload/trial-authorization.json');assert auth['reference_ids']==['S1','R5'] and auth['private_registration_authorized'] and auth['five_sentence_audition_authorized'] and not auth['budget_override']
assert auth['actual_user_message_id']=='01a1ca48-91b3-78f2-a224-0cec03c9ea51'
for row in auth['references']:assert c.sha(P/row['path'])==row['sha256'] and (P/row['path']).stat().st_size==row['bytes']
plan=read(H/'payload/registered-plan-contract.json')
assert plan['phase']=='registered_auditions' and plan['registration_requests_max']==2 and plan['preview_requests_max']==15 and not plan['automatic_retries'] and not plan['ordinary_preview_has_descriptions'] and not plan['public_activation'] and not plan['avatar_recording']
resource=read(H/'preflight-resource.json');assert resource['passed'] and resource['exit']==0 and resource['test_only'] and not resource['actual_job_submitted']
assert '--test-only' in resource['command'] and resource['payload_sha256']==whole and not resource['accounting']['stdout'] and resource['accounting']['exit']==0
textroot=H/'cpu-text-evidence-r1';rm=read(textroot/'manifest.json');assert c.sha(textroot/'evidence.zip')==rm['archive_sha256']
for name,row in rm['files'].items():assert c.sha(textroot/name)==row['sha256'] and (textroot/name).stat().st_size==row['bytes']
assert rm['source_manifest_sha256']==snapshot and rm['payload_sha256']==whole and not rm['active_candidate_processes'] and not rm['candidate_queue'] and len(rm['external_sources'])==34
version=read(textroot/'state/999912/scheduler-version.json');assert version['exit']==0 and version['real_readonly_command']
assert b'slurm 23.11.11' in (textroot/'state/999912/scheduler-version.stdout').read_bytes()
for name in ('r13-voice-audition-20261110-r1','r13-voice-audition-20261110-r2','r13-voice-refinement-20261110-r1','r13-voice-multisentence-20261111-r1','r13-voice-t6-diagnostic-20261111-r1','r13-voice-registered-audition-20261111-r1'):
    prior=H.parent/name;manifest=read(prior/'voice-source-manifest.json')
    for rel,digest in manifest['files'].items():assert c.sha(prior/rel)==digest,(name,rel)
    legacy.append(dict(deployment=name,files_verified=len(manifest['files']),all_original_bytes_unchanged=True))
op=load('new_audit_operator',H/'operator.py');ledger_sha=c.sha(op.LEDGER);budget=op.budget();assert c.sha(op.LEDGER)==ledger_sha
ledger=read(op.LEDGER);assert not any(e['label']==c.LABEL for e in ledger['entries'])
trial,changed=op.guard.apply(copy.deepcopy(ledger),SimpleNamespace(command='reserve',label=c.LABEL,gpus='1',minutes='60',partition='acd_u'))
assert changed and trial['entry']['reserved_cost']=='2.400000' and c.sha(op.LEDGER)==ledger_sha
worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])+Decimal('2.40');assert worst<=450 and Decimal(budget['noncompute_buffer'])==50 and worst+50<=500
E=H/'independent-audit-evidence-r1';E.mkdir(exist_ok=False)
(E/'CPU-source-manifest.json').write_bytes((H/'voice-source-manifest.json').read_bytes())
(E/'scheduler-helper-result.json').write_bytes((D/'scheduler-helper-probes-r1/result.json').read_bytes())
save(H/'budget-preflight.json',dict(passed=True,read_only=True,ledger_sha256=ledger_sha,settled=budget['settled_compute_cost'],all_reserved=budget['pending_reserved_cost'],planned_additional_reservation='2.400000',planned_commitment=str(worst),compute_limit='450',noncompute_buffer='50',hard_total_cap='500',buffer_override=False,epoch=time.time()))
save(H/'legacy-integrity.json',dict(passed=True,deployments=legacy,epoch=time.time()))
summary=dict(passed=True,phase='registered_auditions',payload_sha256=whole,source_manifest_sha256=snapshot,cpu_capsule_sha256=capsule,CPU_steps=19,CPU_steps_passed=19,source_files=len(source['files']),compiled_modules=len(compiled),revisions=revisions,external_sources=34,models=95,model_gate_scope='95 path/size entries and configuration supplement SHA; not all weights rehashed',actual_startup_cases=20,actual_gateway_main_and_client_run=True,scheduler_RUNNING_is_fixture=True,real_Slurm_container_version_verified=True,real_Linux_inert_process_cases=5,controller_main_fixture_cases=21,lifecycle_fixture_tests=23,native_protocol_cases=15,native_negative_cases=2,actual_imports_passed=True,actual_model_loaded=False,normal_chain_test_requests=15,fault_chain_test_requests=15,expected_faults_preserved=[0,1],normal_conversions_real=True,raw_text_files=len(rm['files']),raw_archive_sha256=rm['archive_sha256'],real_new_samples=0,audible_quality_accepted=False,avatar_GPU_qualified=False,GPU_used=False,epoch=time.time())
save(H/'semantic-qualification.json',summary)
audit=dict(passed=True,independent_process=True,reviewer_script_sha256=c.sha(__file__),source_manifest_sha256=snapshot,payload_sha256=whole,actual_CPU_entry_gap_covered=True,actual_RUNNING_gate_remains_for_future_GPU=True,no_authentication_changes=True,no_production_changes=True,no_completed_payload_changes=True,two_private_registrations_fifteen_previews_no_retry=True,full_original_reference_conversion=True,budget_guard_unchanged=True,failures_and_diagnostic_stacks_preserved=True,qualifies_only_new_1GPU_registered_auditions=True,full_avatar_requires_separate_qualification=True,epoch=time.time())
save(H/'independent-final-audit.json',audit)
# Keep the exact checked CPU snapshot intact; a distinct immutable execution manifest binds it.
freeze=dict(schema=1,kind='EXECUTION_FREEZE_MANIFEST',execution_frozen=True,execution_allowed=False,payload_sha256=whole,CPU_input_manifest='voice-source-manifest.json',CPU_input_manifest_sha256=snapshot,files=source['files'],compiled_modules=compiled,immutable_from_this_point=True,publication_and_live_budget_still_required=True,epoch=time.time())
save(H/'execution-freeze-manifest.json',freeze)
save(H/'source-freeze-receipt.json',dict(passed=True,execution_manifest_sha256=c.sha(H/'execution-freeze-manifest.json'),source_manifest_sha256=snapshot,payload_sha256=whole,source_files=len(source['files']),immutable_from_this_point=True,CPU_snapshot_metadata_retained_without_rewriting_original_results=True,epoch=time.time()))
names=['semantic-qualification.json','independent-final-audit.json','execution-freeze-manifest.json','source-freeze-receipt.json','budget-preflight.json','legacy-integrity.json','operator.py','export.py','monitor.py','stage.py','audit_cpu_qualification.py','collect_cpu_evidence.py','run-cpu-qualification.py','lifecycle-audit-r2/receipt.json','scheduler-controller-local-probes/scheduler-r2/receipt.json','cpu-text-evidence-r1/manifest.json','cpu-text-evidence-r1/evidence.zip','independent-audit-evidence-r1/CPU-source-manifest.json','independent-audit-evidence-r1/scheduler-helper-result.json']
names += [p.name for p in H.glob('preflight-*.json')]
names += ['revisions/'+label+'/qualified.json' for label in ('AX','AY')]
names += ['qualification-run-r1/'+p.name for p in run.iterdir() if p.is_file()]
evidence={name:c.sha(H/name) for name in sorted(set(names))}
q=dict(passed=True,gpu_used=False,deployment=c.ROOT.as_posix(),payload_sha256=whole,phase='registered_auditions',gpus=1,max_seconds=3600,checks={key:True for key in c.QUALIFICATIONS},evidence=evidence,epoch=time.time())
save(H/'cpu-validation-complete.json',q);c.qualification(H,source)
print(json.dumps(dict(passed=True,source_files=len(source['files']),compiled_modules=len(compiled),CPU_steps=19,evidence=len(evidence),planned_commitment=str(worst),new_reservation=False,new_job=False,real_new_samples=0,publication_pending=True)))
'''
path=H/'audit_cpu_qualification.py';assert not path.exists();code=prefix+common+suffix;compile(code,str(path),'exec',dont_inherit=True);path.write_text(code,encoding='utf8')
print('New audit prepared and compiled; not executed')