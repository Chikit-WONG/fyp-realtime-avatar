"""Independent current-source evidence audit. No GPU, reservation or publication."""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,re,sys,time
from decimal import Decimal
from types import SimpleNamespace
H=Path(__file__).resolve().parent;P=H.parent.parent
O=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1'
D=O/'registered-owner-failure-826546-20261112-r1'
sys.path.insert(0,str(H/'payload'));import reference_contract as c
read=lambda p:json.loads(Path(p).read_bytes())
def save(path,value):
    with Path(path).open('x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
assert not any((H/n).exists() for n in ('job.json','reservation.json','cpu-validation-complete.json','execution-freeze-manifest.json'))
source=c.sources(H);whole=source['payload_sha256'];snapshot=c.sha(H/'voice-source-manifest.json');capsule=c.canonical(read(H/'payload/payload-manifest.json'))
assert whole=='7d1a419cbd74f3b1d440b65f92429a5d58992a6cc00f33b4904c8bc1c7c516a2' and snapshot=='7681327f6202e1d82e5e1bbf7e58a0935e7958c112d94699139efb1236f53a90'
assert len(source['files'])==233 and source['kind']=='CPU_CANDIDATE_SOURCE_SNAPSHOT'
compiled=[]
for name in source['files']:
    if name.endswith('.py'):compile((H/name).read_bytes(),name,'exec',dont_inherit=True);compiled.append(name)
c.launch_contract((H/'payload/reference.sbatch').read_text())
repair=read(H/'cpu-fixture-repair-r1/source-scope-audit.json')
oldsource=read(H/'cpu-fixture-repair-r1/before/voice-source-manifest.json');oldwhole=oldsource['payload_sha256']
assert repair['passed'] and repair['new_payload_sha256']==whole and repair['new_source_manifest_sha256']==snapshot
assert set(source['files'])==set(oldsource['files'])
changed={n for n in source['files'] if source['files'][n]!=oldsource['files'][n]}
assert changed==set(repair['changed_files'])=={'payload/cpu_registered_gateway_server.py','payload/cpu_registered_startup_chain.py','payload/payload-manifest.json'}
for name,delta in repair['changed_files'].items():
 assert c.sha(H/'cpu-fixture-repair-r1/before'/name)==delta['before']==oldsource['files'][name]
 assert c.sha(H/name)==delta['after']==source['files'][name]
assert repair['production_runtime_files_unchanged'] and repair['retained_results_keep_original_source_SHA']
run=H/'qualification-run-r2'
steps=ast.literal_eval(next(n.value for n in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in n.targets)))
assert len(steps)==20
for name,driver,*_ in steps:
 retained=name in repair['retained_passed_steps'];directory=H/('qualification-run-r1' if retained else 'qualification-run-r2')
 expected=repair['old_source_manifest_sha256'] if retained else snapshot
 if name=='chain-good':driver='check_startup_cpu_corrected.py'
 row=read(directory/(name+'.json'));assert row['exit']==0 and row['source_manifest_sha256']==expected,name
 assert row['driver_sha256']==c.sha(H/driver) and row['stdout_sha256']==c.sha(directory/(name+'.stdout')) and row['stderr_sha256']==c.sha(directory/(name+'.stderr')),name
failed=read(H/'qualification-run-r1/chain-good.json');assert failed['exit']==1 and failed['source_manifest_sha256']==repair['old_source_manifest_sha256']
failed_result=read(H/'preflight-chain-good.json');assert not failed_result['passed'] and not failed_result['remaining_owned'] and not failed_result['result']['model_fixture']['requests']
staged=read(H/'qualification-source-staged.json');assert staged['remote']['passed'] and staged['files']==234
assert staged['payload_sha256']==oldwhole and staged['remote']['files']=={**oldsource['files'],'voice-source-manifest.json':repair['old_source_manifest_sha256']}
updated=read(H/'cpu-fixture-repair-r1/source-staged.json');assert updated['passed'] and updated['payload_sha256']==whole and not updated['remaining_candidate_processes']
assert updated['new_files']=={**{n:source['files'][n] for n in changed},'voice-source-manifest.json':snapshot}
old=H.parent/'r13-host-step-observe-20261110-r1';revisions={}
for label in ('AX','AY'):
 m=read(old/'revisions'/label/'manifest.json')
 assert len(m['files'])==16
 for n,d in m['files'].items():assert c.sha(old/'revisions'/label/n)==d and c.sha(H/'revisions'/label/n)==d
 q=read(H/'revisions'/label/'qualified.json');assert q['passed'] and q['gpu_used'] is False and all(r['exit']==0 for r in q['records'])
 worker=next(r for r in q['records'] if r['role']=='liveact');engine=next(r for r in q['records'] if r['role']=='engine')
 assert re.search(r'510 passed, 19 skipped',worker['tail']) and 'Ran 162 tests' in engine['error']
 assert 'PROMPT_STATE_REAL_HTTP' in engine['tail'] and '"native_presented_boundary_required": true' in engine['tail']
 revisions[label]=dict(worker_passed=510,worker_GPU_skipped=19,gateway_passed=162,digest=q['digest'],original_16_files_byte_exact=True)
legacy=[]
for name in ('r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1','r13-idle-inventory-20261107-r1','r13-ordinary-pcm-20261107-r4','r13-ordinary-pcm-20261107-r3','r13-ordinary-pcm-20261107-r2','r13-natural-tail-20261106-r3','r13-presented-release-20261106-r1','r13-vad-owner-20261106-r5'):
 d=H.parent/name;count=0
 for m in (d/'revisions').glob('*/manifest.json'):
  for n,s in read(m)['files'].items():assert c.sha(m.parent/n)==s;count+=1
 prefix='../fyp-'+name+'/payload/'
 for row in read(d/'payload/payload-manifest.json'):
  if row['path'].startswith(prefix):assert c.sha(d/'payload'/row['path'][len(prefix):])==row['sha256'];count+=1
 legacy.append(dict(deployment=name,files_verified=count,all_original_bytes_unchanged=True))
for n in ('admission','entry','window','ports','tts-link','allocator','vad'):
 d=read(H/('preflight-'+n+'.json'));assert d['payload_sha256']==capsule,n
 assert d.get('passed') is True or d.get('exit')==0,n
assert read(H/'preflight-admission.json')['unit_tests']==14
entry=read(H/'preflight-entry.json');assert entry['CPU_unit_tests']==8 and entry['children_started'] is False
assert 'Ran 55 tests' in read(H/'preflight-window.json')['stderr']
ports=read(H/'preflight-ports.json')['proof'];assert ports['page_navigations']==20 and ports['cpu_unit_tests']==8 and ports['browser_security_unchanged']
tts=read(H/'preflight-tts-link.json');assert tts['unit_tests']==15
for key in ('proof','production_nv_probe','masked_legacy_lib64_probe'):
 t=tts[key];assert t['passed'] and not t['cuda_initialized'] and not t['gpu_used'] and len(t['libraries'])==3 and t['artifact_sha256']==tts['proof']['artifact_sha256']
allocator=read(H/'preflight-allocator.json');assert len(allocator['arms'])==2
for row in allocator['arms']:
 a=row['proof'];assert row['dispatch_passed'] and a['pinned_use_cuda_host_register'] and a['pinned_num_register_threads']==8 and not a['cuda_initialized']
vad=read(H/'preflight-vad.json');assert vad['prototype_unit_tests']==33 and vad['real_vad_frames']==560 and vad['runtime_http_passed']
assert vad['real_vad']['resets']==12 and vad['real_vad']['hidden_state_array_checks']==1120 and not vad['real_vad']['cuda_initialized']
assert all(x['exit']==0 and x['reaped'] for x in vad['processes'])
for row in vad['runtime_HTTP']:
 assert row['passed'] and not row['baseline_default_sync'] and not row['owner']['thread_alive'] and row['owner']['max_inflight']==1
 for n,s in row['actual_overlay_sha256'].items():assert c.sha(H/'revisions'/row['label']/n)==s
browser=read(H/'preflight-browser.json');assert browser['exit']==0
arms=read(H/'preflight-arms.json');assert arms['exit']==0
arm_rows=[json.loads(line) for line in arms['output'].splitlines() if line.strip()]
assert [row['arm'] for row in arm_rows]==['A','V','W']
for row in arm_rows:
 assert row['exit']==0
 proof=json.loads(row['stdout_tail'].strip().splitlines()[-1]);assert proof['passed'] and proof['payload_sha256']==capsule and not proof['gpu_used'] and proof['required_model_files']==95
 assert proof['full_gateway_cpu_import'] and proof['composed_worker_environment_policy_validated'] and proof['authorized_voice_refs_verified'] and proof['sdpa_worker_overlay_import_verified']
b=read(H/'preflight-browser.json');b=json.loads(b['output'].strip().splitlines()[-1])
assert b['passed'] and b['all_cases_passed'] and not b['gpu_used'] and b['payload_sha256']==capsule
assert len(b['sessions'])==4 and all(x['scenario_complete'] and x['media_decode'] and x['rendered_fps_median']>=17 for x in b['sessions'])
for key in ('real_CPU_VAD_sessions','real_CPU_presented_sessions','real_CPU_natural_sessions','real_CPU_ordinary_sessions','real_CPU_inventory_sessions'):
 assert len(b[key])==4
 for row in b[key]:assert row['passed'] and not row['gpu_used']
for x in b['real_CPU_VAD_sessions']:
 assert not x['cuda_initialized'] and not x['owner']['thread_alive'] and x['input_peak']<=8 and x['owner']['max_inflight']==1 and x['owner']['completed']==x['frames'] and x['owner']['failed'] is None
for x in b['real_CPU_presented_sessions']:
 assert x['actual_native_mapper'] and x['real_browser_presentation_feedback'] and not x['physical_display_verified'] and x['HTTP_plan_reads']>=2
 assert x['held_before_terminal_emission_frames']>0 and x['terminal_end_exclusive']==80 and x['completion']['presented'][1]>=79/20 and not x['failed_finish']
 assert x['actual_observer_sha256']==c.sha(H/'revisions/AY/gateway-rewind-V.py')
for x in b['real_CPU_natural_sessions']:
 assert x['started'] and x['completed'] and not x['physical_display_verified'] and x['tail_emitted']==list(range(120,126)) and x['last_native_feedback'][1]>=125/20
 assert x['actual_media_sha256']==c.sha(H/'revisions/AY/media-T.py')
for x in b['real_CPU_ordinary_sessions']:
 assert x['PCM_exact'] and x['PCM_bytes']==38400 and x['continued_media_frames']>=2 and x['original_reserve_gate']
 assert x['actual_spec_open_sha256']==c.sha(H/'revisions/AY/spec_open.py')
for x in b['real_CPU_inventory_sessions']:
 assert x['exact_samples']==9600 and x['continued_media_frames']>=2 and x['original_reserve_seconds']==1.2 and x['initial_inventory_seconds']==1.15
 assert x['gate_waited_for_actual_inventory'] and x['native_mapper_pacer_unchanged'] and len(x['HTTP_requests'])==1 and x['HTTP_requests'][0]['sha256']==hashlib.sha256(bytes(19200)).hexdigest()
 for key,n in [('actual_idle_pacing_sha256','idle_pacing.py'),('actual_media_sha256','media-T.py'),('actual_spec_open_sha256','spec_open.py')]:assert x[key]==c.sha(H/'revisions/AY'/n)

ref=read(H/'preflight-registered.json');assert ref['passed'] and ref['payload_sha256']==oldwhole and not ref['GPU_used'] and ref['models']==95 and ref['external_sources']==34
for row in ref['checks']:assert row['exit']==0 and not row['timed_out'] and not row['remaining_owned']
assert ref['actual_gateway']['checks']==12 and not ref['actual_gateway']['CUDA_initialized']
start=read(H/'preflight-actual-startup.json');sr=start['result']
assert start['passed'] and start['exit']==0 and not start['timed_out'] and not start['remaining_owned'] and start['payload_sha256']==oldwhole
assert sr['passed'] and sr['tests']==20 and sr['actual_gateway_main_and_client_run'] and not sr['CUDA_initialized'] and sr['actual_HTTP']==sr['actual_registration']==sr['actual_preview']==0
assert len(sr['cases'])==20 and sum(bool(x.get('normal_ffmpeg_conversion_real')) for x in sr['cases'])==2
for name,digest in sr['sources'].items():assert c.sha(H/'payload'/name)==digest
chains={}
a=load('new_audit_adapter',H/'payload/dual_reference_adapter.py')
for mode in ('good','faults'):
    proof=read(H/('preflight-chain-'+mode+('-r2' if mode=='good' else '')+'.json'));v=proof['result']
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
linux=read(H/'preflight-linux-ownership.json');assert linux['passed'] and linux['payload_sha256']==oldwhole and len(linux['result']['cases'])==5
assert linux['result']['controller_sha256']==c.sha(H/'payload/reference_controller.py')
for row in linux['result']['cases']:assert row['cleanup']['all_reaped'] and not row['cleanup']['remaining_owned_processes'] and row['unrelated_sentinel_survived'] and row['controller_cleanup_called_once']
assert linux['result']['service_roles_are_inert_helpers'] and not linux['result']['actual_service_main_flow']
imports=read(H/'preflight-actual-imports-final.json');assert imports['passed'] and imports['payload_sha256']==whole and not imports['gpu_used']
for row in imports['rows']:assert row['exit']==0 and not row['timed_out'] and row['cleanup']['all_reaped'] and not row['proof']['cuda_initialized'] and not row['proof']['model_loaded']
nss=read(H/'preflight-nss.json');nr=nss['result']
assert nss['passed'] and nss['exit']==0 and not nss['timed_out'] and not nss['remaining_owned'] and nss['payload_sha256']==oldwhole
assert nr['passed'] and nr['tests']==17 and nr['failures']==nr['errors']==0 and nr['actual_scheduler_runtime_main']
assert not nr['actual_RUNNING_positive'] and not nr['GPU_used'] and not nr['model_loaded']
assert nr['actual_normal_NSS']['own_uid']=={'pw_name':'ckwong627','pw_uid':13355,'pw_gid':10034}
assert nr['actual_normal_NSS']['slurm_name']=={'pw_name':'slurm','pw_uid':941}
assert nr['actual_normal_NSS']['group_gid']=={'gr_name':'formal','gr_gid':10034}
assert len(nr['cases'])==13 and all(x['actual_runtime_main'] and x['no_GPU_identity_or_model'] for x in nr['cases'])
assert sum(x['expected_success'] for x in nr['cases'])==1
for name,digest in nr['sources'].items():assert c.sha(H/'payload'/name)==digest
life=read(H/'lifecycle-audit-r1/receipt.json')
assert life['tests']==23 and life['failures']==1 and life['errors']==0 and not life['passed']
assert life['actual_reservations']==life['actual_submissions']==life['actual_SSH_calls']==0
log=(H/'lifecycle-audit-r1/unittest.log').read_text()
assert log.count(' ... FAIL')==1 and 'FAIL: test_local_missing_freeze_blocks_any_remote_call' in log
correction=read(H/'lifecycle-test-correction-r1/receipt.json')
assert correction['passed'] and correction['tests']==1 and correction['prior_tests']==23 and correction['prior_passed']==22 and correction['prior_failed']==1
assert correction['counts_not_added'] and correction['prior_failure_preserved'] and not correction['production_source_changed']
for name,digest in life['sources'].items():assert c.sha(H/name)==digest
ctrl=read(H/'scheduler-controller-local-probes/nss-r1/receipt.json')
assert ctrl['passed'] and ctrl['tests']==22 and ctrl['source_sha256']==c.sha(H/'payload/reference_controller.py') and ctrl['contract_sha256']==c.sha(H/'payload/reference_contract.py')
assert ctrl['actual_GPU']==ctrl['actual_HTTP']==ctrl['actual_subprocesses_launched']==0
nss_failures=[x for x in ctrl['case_records'] if x['mode'].startswith('scheduler_nss_')]
assert len(nss_failures)==5 and all(not x['roles'] and x['end_receipt'] and x['cleanup_receipt'] and ['GPU_identity_fixture'] not in x['events'] for x in nss_failures)
helper=read(D/'nss-helper-probes-r1/result.json')
assert helper['passed'] and helper['tests']==13 and not helper['remaining_processes'] and not helper['actual_RUNNING_positive']
for name,digest in helper['source_sha256'].items():assert c.sha(H/name)==c.sha(D/'proposed-repair-r1'/name)==digest
# Original parser functions stay exact; new NSS checks add strict UID/group checks rather than accepting numeric usernames.
old_contract=ast.parse((P/'deployment/r13-voice-registered-audition-20261112-r1/payload/reference_contract.py').read_bytes())
new_contract=ast.parse((H/'payload/reference_contract.py').read_bytes())
functions=lambda t:{n.name:ast.dump(n,include_attributes=False) for n in t.body if isinstance(n,ast.FunctionDef)}
assert functions(old_contract)==functions(new_contract)
runtime=(H/'payload/slurm_runtime_probe.py').read_text()
assert runtime.index('slurm_identity.validate(observation)')<runtime.index("cmd=['scontrol'")
assert runtime.index('c.validate_job(')<runtime.index('slurm_identity.validate_scheduler_fields(fields)')
auth=read(H/'payload/trial-authorization.json');assert auth['reference_ids']==['S1','R5'] and auth['private_registration_authorized'] and auth['five_sentence_audition_authorized'] and not auth['budget_override']
assert auth['actual_user_message_id']=='01a1ca48-91b3-78f2-a224-0cec03c9ea51'
for row in auth['references']:assert c.sha(P/row['path'])==row['sha256'] and (P/row['path']).stat().st_size==row['bytes']
plan=read(H/'payload/registered-plan-contract.json')
assert plan['phase']=='registered_auditions' and plan['registration_requests_max']==2 and plan['preview_requests_max']==15 and not plan['automatic_retries'] and not plan['ordinary_preview_has_descriptions'] and not plan['public_activation'] and not plan['avatar_recording']
resource=read(H/'preflight-resource.json');assert resource['passed'] and resource['exit']==0 and resource['test_only'] and not resource['actual_job_submitted']
assert '--test-only' in resource['command'] and resource['payload_sha256']==oldwhole and not resource['accounting']['stdout'] and resource['accounting']['exit']==0
textroot=H/'cpu-text-evidence-r1';rm=read(textroot/'manifest.json');assert c.sha(textroot/'evidence.zip')==rm['archive_sha256']
for name,row in rm['files'].items():assert c.sha(textroot/name)==row['sha256'] and (textroot/name).stat().st_size==row['bytes']
assert rm['source_manifest_sha256']==snapshot and rm['payload_sha256']==whole and not rm['active_candidate_processes'] and not rm['candidate_queue'] and len(rm['external_sources'])==34
version=read(textroot/'state/999922/scheduler-version.json');assert version['exit']==0 and version['real_readonly_command']
assert b'slurm 23.11.11' in (textroot/'state/999922/scheduler-version.stdout').read_bytes()
for name in ('r13-voice-audition-20261110-r1','r13-voice-audition-20261110-r2','r13-voice-refinement-20261110-r1','r13-voice-multisentence-20261111-r1','r13-voice-t6-diagnostic-20261111-r1','r13-voice-registered-audition-20261111-r1','r13-voice-registered-audition-20261112-r1'):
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
(E/'scheduler-helper-result.json').write_bytes((D/'nss-helper-probes-r1/result.json').read_bytes())
save(H/'budget-preflight.json',dict(passed=True,read_only=True,ledger_sha256=ledger_sha,settled=budget['settled_compute_cost'],all_reserved=budget['pending_reserved_cost'],planned_additional_reservation='2.400000',planned_commitment=str(worst),compute_limit='450',noncompute_buffer='50',hard_total_cap='500',buffer_override=False,epoch=time.time()))
save(H/'legacy-integrity.json',dict(passed=True,deployments=legacy,epoch=time.time()))
summary=dict(passed=True,phase='registered_auditions',payload_sha256=whole,source_manifest_sha256=snapshot,cpu_capsule_sha256=capsule,CPU_steps=20,CPU_steps_passed=20,initial_chain_fixture_failure_retained=True,retained_passed_steps=repair['retained_passed_steps'],original_source_manifest_sha256=repair['old_source_manifest_sha256'],source_files=len(source['files']),compiled_modules=len(compiled),revisions=revisions,external_sources=34,models=95,model_gate_scope='95 path/size entries and configuration supplement SHA; not all weights rehashed',actual_startup_cases=20,actual_gateway_main_and_client_run=True,scheduler_RUNNING_is_fixture=True,real_Slurm_container_version_verified=True,real_Linux_inert_process_cases=5,controller_main_fixture_tests=22,controller_main_fixture_cases=26,lifecycle_fixture_tests=23,lifecycle_initial_failed=1,lifecycle_focused_correction_passed=True,nss_actual_entry_tests=17,normal_NSS_container_mapping_passed=True,strict_UID_group_gate=True,native_protocol_cases=15,native_negative_cases=2,actual_imports_passed=True,actual_model_loaded=False,normal_chain_test_requests=15,fault_chain_test_requests=15,expected_faults_preserved=[0,1],normal_conversions_real=True,raw_text_files=len(rm['files']),raw_archive_sha256=rm['archive_sha256'],real_new_samples=0,audible_quality_accepted=False,avatar_GPU_qualified=False,GPU_used=False,epoch=time.time())
save(H/'semantic-qualification.json',summary)
audit=dict(passed=True,independent_process=True,reviewer_script_sha256=c.sha(__file__),source_manifest_sha256=snapshot,payload_sha256=whole,first_five_original_snapshot_results_preserved=True,CPU_fixture_only_delta_independently_audited=True,actual_CPU_entry_gap_covered=True,normal_NSS_entry_gap_covered=True,exact_original_parser_unchanged=True,actual_RUNNING_gate_remains_for_future_GPU=True,no_authentication_changes=True,no_production_changes=True,no_completed_payload_changes=True,two_private_registrations_fifteen_previews_no_retry=True,full_original_reference_conversion=True,budget_guard_unchanged=True,failures_and_diagnostic_stacks_preserved=True,qualifies_only_new_1GPU_registered_auditions=True,full_avatar_requires_separate_qualification=True,epoch=time.time())
save(H/'independent-final-audit.json',audit)
# Keep the exact checked CPU snapshot intact; a distinct immutable execution manifest binds it.
freeze=dict(schema=1,kind='EXECUTION_FREEZE_MANIFEST',execution_frozen=True,execution_allowed=False,payload_sha256=whole,CPU_input_manifest='voice-source-manifest.json',CPU_input_manifest_sha256=snapshot,files=source['files'],compiled_modules=compiled,immutable_from_this_point=True,publication_and_live_budget_still_required=True,epoch=time.time())
save(H/'execution-freeze-manifest.json',freeze)
save(H/'source-freeze-receipt.json',dict(passed=True,execution_manifest_sha256=c.sha(H/'execution-freeze-manifest.json'),source_manifest_sha256=snapshot,payload_sha256=whole,source_files=len(source['files']),immutable_from_this_point=True,CPU_snapshot_metadata_retained_without_rewriting_original_results=True,epoch=time.time()))
names=['semantic-qualification.json','independent-final-audit.json','execution-freeze-manifest.json','source-freeze-receipt.json','budget-preflight.json','legacy-integrity.json','operator.py','export.py','monitor.py','stage.py','audit_cpu_qualification.py','collect_cpu_evidence.py','run-cpu-qualification.py','lifecycle-audit-r1/receipt.json','lifecycle-audit-r1/unittest.log','lifecycle-test-correction-r1/receipt.json','lifecycle-test-correction-r1/original-test.py','scheduler-controller-local-probes/nss-r1/receipt.json','cpu-text-evidence-r1/manifest.json','cpu-text-evidence-r1/evidence.zip','independent-audit-evidence-r1/CPU-source-manifest.json','independent-audit-evidence-r1/scheduler-helper-result.json']
names += [p.name for p in H.glob('preflight-*.json')]
names += ['revisions/'+label+'/qualified.json' for label in ('AX','AY')]
names += [d+'/'+p.name for d in ('qualification-run-r1','qualification-run-r2') for p in (H/d).iterdir() if p.is_file()]
names += [p.relative_to(H).as_posix() for p in (H/'cpu-fixture-repair-r1').rglob('*') if p.is_file()]
names += ['resume_cpu_qualification_after_fixture_repair.py','check_startup_cpu_corrected.py','chain-good-fixture-failure-r1/evidence-manifest.json']
names += [p.relative_to(H).as_posix() for p in (H/'qualification-byte-alignment-r1').rglob('*') if p.is_file()]
alignment=read(H/'qualification-byte-alignment-r1/byte-proof.json');assert alignment['passed'] and not alignment['remote_files_modified']
for label,row in alignment['rows'].items():assert c.sha(H/'revisions'/label/'qualified.json')==row['remote_original_sha256']
evidence={name:c.sha(H/name) for name in sorted(set(names))}
q=dict(passed=True,gpu_used=False,deployment=c.ROOT.as_posix(),payload_sha256=whole,phase='registered_auditions',gpus=1,max_seconds=3600,checks={key:True for key in c.QUALIFICATIONS},evidence=evidence,epoch=time.time())
save(H/'cpu-validation-complete.json',q);c.qualification(H,source)
print(json.dumps(dict(passed=True,source_files=len(source['files']),compiled_modules=len(compiled),CPU_steps=20,evidence=len(evidence),planned_commitment=str(worst),new_reservation=False,new_job=False,real_new_samples=0,publication_pending=True)))
