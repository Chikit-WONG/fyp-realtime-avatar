"""Independent evidence audit for private S1/R5 registration and fifteen previews.
No reserve/submit/export, no GPU/model launch; preserves original and repaired scopes.
"""
from pathlib import Path
import ast,copy,hashlib,importlib.util,json,re,sys,time,traceback
from decimal import Decimal
from types import SimpleNamespace
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-registered-audition-20261111-r1'
D=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1/full-qualification-local-20261111-r1'
R=D/'empty-retry-repair-r1'
sys.path.insert(0,str(H/'payload'))
import reference_contract as c
def read(p):return json.loads(Path(p).read_bytes())
def save(p,d):
 with Path(p).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
op=load('registered_audit_operator',H/'operator.py')
assert not any((H/x).exists() for x in ('job.json','reservation.json','cpu-validation-complete.json'))
frozen=c.sources(H);whole=frozen['payload_sha256'];oldsource=read(R/'candidate-before-apply/voice-source-manifest.json')
oldwhole=oldsource['payload_sha256'];oldsha=c.sha(R/'candidate-before-apply/voice-source-manifest.json')
capsule=c.canonical(read(R/'candidate-before-apply/payload/payload-manifest.json'))
current_capsule=c.canonical(read(H/'payload/payload-manifest.json'))
assert len(frozen['files'])==224 and len(oldsource['files'])==223
assert oldsha=='b625846fbcc32280bedc7036296bd4b8c151106e25e88c57d894acf533d224a9'
assert c.sha(H/'voice-source-manifest.json')=='315fec65dd2e774a2cdac8e77c58d4413b1f11ba3f7c3bdf7e1825057072b501'
assert whole=='3fedf64451641dc76136346c45efffb42637958349590d4abb7aa2441d1499b8'
c.launch_contract((H/'payload/reference.sbatch').read_text())
changed={n for n,s in oldsource['files'].items() if frozen['files'].get(n)!=s}
added=set(frozen['files'])-set(oldsource['files'])
assert changed=={'payload/reference_controller.py','payload/registered_gateway.py','payload/registered_trial_client.py','payload/payload-manifest.json'}
assert added=={'payload/cpu_registered_fault_chain_r2.py'}
assert not set(oldsource['files'])-set(frozen['files'])
for n in set(oldsource['files'])-changed:assert c.sha(H/n)==oldsource['files'][n]
for row in read(R/'transfer-manifest.json')['files']:assert c.sha(H/row['source'])==row['sha256']
compiled=[]
for n in frozen['files']:
 if n.endswith('.py'):compile((H/n).read_bytes(),n,'exec',dont_inherit=True);compiled.append(n)
# Original receipts retain the original source snapshot. No original result is rewritten.
run=H/'qualification-run-r1';steps=ast.literal_eval(next(x.value for x in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in x.targets)))
assert len(steps)==17
for n,*_ in steps:
 row=read(run/(n+'.json'));assert row['exit']==(1 if n=='registered-faults' else 0) and row['source_manifest_sha256']==oldsha,n
 assert c.sha(run/(n+'.stdout'))==row['stdout_sha256'] and c.sha(run/(n+'.stderr'))==row['stderr_sha256']
def defs(path):
 return {x.name:ast.dump(x,include_attributes=False) for x in ast.parse(Path(path).read_bytes()).body if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))}
olddefs=defs(R/'candidate-before-apply/payload/reference_controller.py');newdefs=defs(H/'payload/reference_controller.py')
assert set(olddefs)==set(newdefs)
changed_functions=[n for n in olddefs if olddefs[n]!=newdefs[n]]
assert set(changed_functions)=={'private_role_environment','main'}
assert all(olddefs[n]==newdefs[n] for n in ('cleanup','group_members','command','identity'))
oldclient=(R/'candidate-before-apply/payload/registered_trial_client.py').read_text()
newclient=(H/'payload/registered_trial_client.py').read_text()
assert newclient==oldclient.replace('no_retries=True,','client_HTTP_retries=False,upstream_retry_behavior_verified_by_client=False,')
local=read(R/'local-validation/receipt.json');flow=read(R/'controller-readiness-validation/receipt.json')
assert local['passed'] and local['tests']==6 and local['HTTP_requests']==0
assert flow['passed'] and flow['tests']==3 and flow['source_sha256']==c.sha(H/'payload/reference_controller.py')
for n,s in local['new_sources'].items():assert c.sha(H/'payload'/n)==s
assert [x['mode'] for x in flow['case_records']]==['good','retry_enabled','guard_disabled']
assert flow['case_records'][0]['roles']==['voxcpm-omni','voxcpm-proxy','registered-gateway','registered-client']
assert all('registered-client' not in x['roles'] and x['end_receipt'] and x['cleanup_receipt'] for x in flow['case_records'][1:])
for n in ('main','health'):assert defs(R/'candidate-before-apply/payload/registered_gateway.py')[n]==defs(H/'payload/registered_gateway.py')[n]
scope_bridge=dict(original_snapshot_sha256=oldsha,original_payload_sha256=oldwhole,current_snapshot_sha256=c.sha(H/'voice-source-manifest.json'),current_payload_sha256=whole,unchanged_files=len(oldsource['files'])-len(changed),changed=sorted(changed),added=sorted(added),controller_changed_functions=changed_functions,cleanup_launch_and_identity_functions_AST_unchanged=True,client_only_metadata_changed=True,gateway_auth_routes_unchanged=True,old_result_scopes_preserved=True,repair_validated_by_original_chain_and_local_readiness=True)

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
counts={'registered-contract-27':27,'pending-36':36,'scope-37':37,'test_public_voices':27,'test_voice_wire':6,'test_catalog_package':7,'actual-gateway-auth-busy-12':12}
for row in ref['checks']:
 assert row['exit']==0 and not row['timed_out'] and not row['remaining_owned']
 if row['name'] in counts and row['name']!='actual-gateway-auth-busy-12':assert 'Ran '+str(counts[row['name']])+' tests' in row['stderr'],row['name']
assert ref['actual_gateway']['checks']==12 and not ref['actual_gateway']['CUDA_initialized']
native=read(H/'preflight-native-registered.json');np=native['result']
assert native['passed'] and native['exit']==0 and not native['timed_out'] and not native['remaining_owned'] and native['payload_sha256']==oldwhole
assert np['protocol_cases']==15 and np['negative_cases']==2 and np['actual_protocol_adapter_tokenizer_and_storage_loader']
assert not np['CUDA_initialized'] and not np['model_loaded'] and not np['new_synthesis_requests']
assert len(np['rows'])==15 and all(x['full_proxy_waveform_exact'] and x['registered_reference_branch'] and not x['continuation_branch'] for x in np['rows'])
linux=read(H/'preflight-linux-ownership.json');assert linux['passed'] and linux['payload_sha256']==oldwhole and len(linux['result']['cases'])==5
assert linux['result']['controller_sha256']==c.sha(R/'candidate-before-apply/payload/reference_controller.py')
for row in linux['result']['cases']:assert row['cleanup']['all_reaped'] and not row['cleanup']['remaining_owned_processes'] and row['unrelated_sentinel_survived'] and row['controller_cleanup_called_once']
assert linux['result']['service_roles_are_inert_helpers'] and not linux['result']['actual_service_main_flow']
imports=read(H/'preflight-actual-imports-final.json');assert imports['passed'] and imports['payload_sha256']==oldwhole and not imports['gpu_used']
for row in imports['rows']:assert row['exit']==0 and not row['timed_out'] and row['cleanup']['all_reaped'] and not row['proof']['cuda_initialized'] and not row['proof']['model_loaded']
life=read(H/'lifecycle-audit-r1/receipt.json');assert life['passed'] and life['tests']==23 and life['actual_reservations']==life['actual_submissions']==0
for n,s in life['sources'].items():assert c.sha(H/n)==s
ctrl=read(H/'controller-lifecycle-probes-r1/after-fix/receipt.json');assert ctrl['passed'] and ctrl['tests']==16 and ctrl['source_sha256']==c.sha(R/'candidate-before-apply/payload/reference_controller.py')
# Actual post-repair original gateway/proxy HTTP fault chain: all failures and replies retained.
fault=read(H/'preflight-registered-faults-r2.json');v=fault['result']
assert fault['passed'] and fault['payload_sha256']==whole and fault['exit']==0 and not fault['timed_out'] and not fault['remaining_owned']
assert v['passed'] and v['trial_passed'] is False and v['expected_failed_preview_indices']==[0,1] and v['remaining_previews_complete']==13
assert v['gateway_registration_POSTs']==2 and v['gateway_preview_POSTs']==v['upstream_fixture_synthesis_requests']==15
assert v['gateway_unauthenticated_POSTs']==2 and v['public_catalog_GETs']==1 and v['gateway_audited_requests']==20
assert v['gateway_retry_configuration']==dict(tts_empty_retries=0,tts_guard_enabled=True,tts_trim_leading_ms=0.0)
assert len(v['children'])==2 and all(x['reaped'] for x in v['children']) and v['fixture_server_thread_exited']
assert v['synthetic_PCM'] and not v['actual_model'] and not v['actual_live_voice_registration'] and v['normal_conversion_real']
assert len(v['reference_chain'])==2
for r in v['reference_chain']:
 assert r['upstream_exact_proxy_wav'] and r['full_duration'] and r['backend_prompt_text_omitted']
 assert r['original']['seconds']==r['registration_input']['seconds']==r['proxy_stored']['seconds']
 assert [r[k]['sample_rate'] for k in ('original','registration_input','proxy_stored')]==[48000,16000,24000]
auth=read(H/'payload/trial-authorization.json');assert auth['reference_ids']==['S1','R5'] and auth['private_registration_authorized'] and auth['five_sentence_audition_authorized'] and not auth['budget_override']
assert auth['actual_user_message_id']=='01a1ca48-91b3-78f2-a224-0cec03c9ea51'
for row in auth['references']:assert c.sha(P/row['path'])==row['sha256'] and (P/row['path']).stat().st_size==row['bytes']
plan=read(H/'payload/registered-plan-contract.json')
assert plan['phase']=='registered_auditions' and plan['registration_requests_max']==2 and plan['preview_requests_max']==15
assert not plan['automatic_retries'] and not plan['ordinary_preview_has_descriptions'] and not plan['public_activation'] and not plan['avatar_recording']
a=load('registered_audit_adapter',H/'payload/dual_reference_adapter.py')
assert [x['input'] for x in v['model_fixture']['requests']]==list(a.TEXTS)*3
assert all('ref_text' not in x and 'instructions' not in x and 'seed' not in x for x in v['model_fixture']['requests'])
resource=read(H/'preflight-resource.json');assert resource['passed'] and resource['exit']==0 and resource['test_only'] and not resource['actual_job_submitted']
assert '--test-only' in resource['command'] and resource['payload_sha256']==oldwhole and not resource['accounting']['stdout']
assert resource['accounting']['exit']==0 and b'\r' not in (H/'payload/reference.sbatch').read_bytes()
assert c.sha(H/'payload/reference.sbatch')==oldsource['files']['payload/reference.sbatch']
# Every raw downloaded proof is byte checked, including the failed first fault chain.
raw_proofs=[]
textroot=D/'cpu-text-evidence-r1';rm=read(textroot/'manifest.json');assert c.sha(textroot/'evidence.zip')==rm['archive_sha256']
for n,s in rm['files'].items():assert c.sha(textroot/n)==s['sha256'] and (textroot/n).stat().st_size==s['bytes']
raw_proofs.append(dict(name='CPU other',files=len(rm['files']),manifest_sha256=c.sha(textroot/'manifest.json')))
for dirname,expected_count in [('registered-fault-raw-r1',104),('registered-fault-raw-r2',103)]:
 root=D/dirname;m=read(root/'manifest.json');assert len(m['files'])==expected_count
 for row in m['files']:assert c.sha(root/'state'/row['relative'])==row['sha256']
 raw_proofs.append(dict(name=dirname,files=len(m['files']),manifest_sha256=c.sha(root/'manifest.json')))
failed=read(H/'preflight-registered-faults.json');assert not failed['passed'] and failed['exit']==1 and not failed['remaining_owned']
# Recheck original completed packages without rerunning their qualification or lifecycle.
for name in ('r13-voice-audition-20261110-r1','r13-voice-audition-20261110-r2','r13-voice-refinement-20261110-r1','r13-voice-multisentence-20261111-r1','r13-voice-t6-diagnostic-20261111-r1'):
 d=H.parent/name;prior=read(d/'voice-source-manifest.json')
 for n,s in prior['files'].items():assert c.sha(d/n)==s,(name,n)
 legacy.append(dict(deployment=name,files_verified=len(prior['files']),all_original_bytes_unchanged=True))
process=json.loads(op.stage.transport().run('ROOT='+repr(c.ROOT.as_posix())+r'''
from pathlib import Path
import os,json,subprocess,sys,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
sources=c.sources(r);external=c.external_sources(r)
assert not (r/'payload/job-binding.json').exists() and not list((r/'logs').glob('slurm-*'))
raw=subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True)
active=[line for line in raw.splitlines() if ROOT in line];assert not active,active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R|%b'],text=True);assert not queue.strip()
fault=c.read(r/'state/999907/driver-result.json');assert fault['passed'] and not fault['remaining_owned']
ends=[]
for p in (r/'state').glob('qualification-*/A/cpu-end.json'):
 d=c.read(p);assert d['all_reaped'] and not d['gpu_used'];ends.append(dict(path=str(p.relative_to(r)),receipt=d))
assert ends
print(json.dumps(dict(passed=True,epoch=time.time(),source_manifest_sha256=c.sha(r/'voice-source-manifest.json'),source_files=len(sources['files']),payload_sha256=sources['payload_sha256'],active_processes=active,candidate_queue=queue,external_bound_sources=external,cpu_end=ends,no_job_binding=True)))
''',120))
assert process['payload_sha256']==whole and process['source_manifest_sha256']==c.sha(H/'voice-source-manifest.json') and len(process['external_bound_sources'])==34
ledger_sha=c.sha(op.LEDGER);budget=op.budget();assert c.sha(op.LEDGER)==ledger_sha
data=read(op.LEDGER);assert not any(e['label']==c.LABEL for e in data['entries'])
trial,changed=op.guard.apply(copy.deepcopy(data),SimpleNamespace(command='reserve',label=c.LABEL,gpus='1',minutes='60',partition='acd_u'))
assert changed and trial['entry']['reserved_cost']=='2.400000' and c.sha(op.LEDGER)==ledger_sha
worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])+Decimal('2.40')
assert worst<=Decimal('450') and Decimal(budget['noncompute_buffer'])==50 and worst+50<=500
# Qualification evidence is copied locally with its historical bytes and source scopes.
E=H/'final-audit-evidence-r1';E.mkdir(exist_ok=False)
copies={}
for prefix,root in [('fault-r1',D/'registered-fault-raw-r1'),('fault-r2',D/'registered-fault-raw-r2'),('CPU-text',D/'cpu-text-evidence-r1'),('repair',R)]:
 names=['manifest.json'] if prefix.startswith('fault-') else ['manifest.json','evidence.zip'] if prefix=='CPU-text' else ['transfer-manifest.json','specific-authorization/authorization.json','local-validation/receipt.json','controller-readiness-validation/receipt.json','staging-result.json']
 for name in names:
  dst=E/prefix/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((root/name).read_bytes());copies[dst.relative_to(H).as_posix()]=c.sha(dst)
for n in ('source-manifest-before.json','payload-manifest-before.json'):
 src=R/'candidate-before-apply'/('voice-source-manifest.json' if n.startswith('source') else 'payload/payload-manifest.json')
 dst=E/n;dst.write_bytes(src.read_bytes());copies[dst.relative_to(H).as_posix()]=c.sha(dst)
save(H/'source-scope-bridge.json',scope_bridge)
save(H/'cpu-process-check.json',process)
save(H/'budget-preflight.json',dict(passed=True,read_only=True,ledger_sha256=ledger_sha,settled=budget['settled_compute_cost'],all_reserved=budget['pending_reserved_cost'],planned_additional_reservation='2.400000',planned_max_cost='2.400000',planned_gpus=1,planned_seconds=3600,compute_limit='450',noncompute_buffer='50',planned_commitment=str(worst),hard_total_cap='500',buffer_override=False,epoch=time.time()))
save(H/'legacy-integrity.json',dict(passed=True,deployments=legacy,failed_AZ_payload_preserved=True,epoch=time.time()))
summary=dict(passed=True,phase='registered_auditions',payload_sha256=whole,cpu_capsule_sha256=current_capsule,original_CPU_snapshot_sha256=oldsha,original_CPU_steps=17,original_passed=16,original_failed=['registered-faults'],revised_fault_check_passed=True,source_scope_bridge='source-scope-bridge.json',revisions=revisions,source_files=len(frozen['files']),compiled_modules=len(compiled),external_sources=34,models=95,model_gate_scope='95 path/size entries and configured supplement SHA; not all weights rehashed',actual_imports_passed=True,native_protocol_cases=15,native_negative_cases=2,real_Linux_inert_process_cases=5,controller_main_fixture_cases=16,changed_readiness_fixture_cases=3,extracted_retry_function_cases=6,lifecycle_tests=23,real_CPU_WebRTC_calls=4,registration_max=2,preview_max=15,default_plus_S1_plus_R5=True,original_preview_preempt=True,automatic_empty_retries=0,original_guard_enabled=True,trim_leading_ms=0,raw_proofs=raw_proofs,real_new_samples=0,real_model_voice_registration=False,audible_quality_accepted=False,avatar_GPU_qualified=False,GPU_used=False,epoch=time.time())
save(H/'semantic-qualification.json',summary)
audit=dict(passed=True,independent_process=True,reviewer_script_sha256=c.sha(__file__),source_manifest_sha256=c.sha(H/'voice-source-manifest.json'),source_scope_bridge_preserves_original_checks=True,no_authentication_changes=True,no_production_changes=True,no_completed_payload_changes=True,two_registrations_fifteen_previews_no_retry=True,full_original_reference_conversion=True,private_S1_R5_explicit_authorization=True,budget_guard_unchanged=True,resource_test_only_passed=True,failures_and_diagnostic_stacks_preserved=True,qualifies_only_new_1GPU_registered_auditions=True,full_avatar_still_requires_separate_qualification=True,epoch=time.time())
save(H/'independent-final-audit.json',audit)
save(H/'source-freeze-receipt.json',dict(passed=True,source_manifest_sha256=c.sha(H/'voice-source-manifest.json'),payload_sha256=whole,files=frozen['files'],compiled_modules=compiled,immutable_from_this_point=True,epoch=time.time()))
names=['semantic-qualification.json','independent-final-audit.json','source-scope-bridge.json','source-freeze-receipt.json','cpu-process-check.json','budget-preflight.json','legacy-integrity.json','operator.py','export.py','monitor.py','stage.py','finalize-cpu-qualification.py','lifecycle-audit-r1/receipt.json','controller-lifecycle-probes-r1/after-fix/receipt.json']
names += [p.name for p in H.glob('preflight-*.json')]
names += ['revisions/'+label+'/qualified.json' for label in ('AX','AY')]
names += ['qualification-run-r1/'+p.name for p in (H/'qualification-run-r1').iterdir() if p.is_file()]
evidence={n:c.sha(H/n) for n in sorted(set(names))};evidence.update(copies)
q=dict(passed=True,gpu_used=False,deployment=c.ROOT.as_posix(),payload_sha256=whole,phase='registered_auditions',gpus=1,max_seconds=3600,checks={k:True for k in c.QUALIFICATIONS},evidence=evidence,epoch=time.time())
save(H/'cpu-validation-complete.json',q);c.qualification(H,frozen)
print(json.dumps(dict(passed=True,whole_payload=whole,source_files=len(frozen['files']),compiled_modules=len(compiled),evidence=len(evidence),planned_commitment=str(worst),new_reservation=False,new_job=False,real_new_samples=0)))
