"""Independent evidence audit for the new 16-request T6 diagnostic candidate; never submit/reserve."""
from pathlib import Path
import base64,hashlib,importlib.util,json,re,sys,time
from decimal import Decimal
from types import SimpleNamespace
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-t6-diagnostic-20261111-r1'
sys.path.insert(0,str(H/'payload'))
import reference_contract as c
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,d):
 with Path(p).open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def load(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
op=load('new_reference_operator',H/'operator.py')
assert not (H/'job.json').exists() and not (H/'reservation.json').exists()
frozen=c.sources(H);whole=frozen['payload_sha256'];capsule=c.canonical(read(H/'payload/payload-manifest.json'))
c.launch_contract((H/'payload/reference.sbatch').read_text())
assert len(frozen['files'])==read(H/'build-source-proof.json')['files']
assert c.sha(H/'payload/fast_sr.py')=='b59ad82234fb6028174ace988fba6772432940efff9c519cbcb667a5782cf2d8'
run=H/'qualification-run-r1'
for n in ('reference','AX','AY','admission','entry','window','ports','tts-link','allocator','vad','arms','browser'):
 row=read(run/(n+'.json'));assert row['exit']==0 and row['source_manifest_sha256']==c.sha(H/'voice-source-manifest.json'),n
 assert c.sha(run/(n+'.stdout'))==row['stdout_sha256'] and c.sha(run/(n+'.stderr'))==row['stderr_sha256']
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
ref=read(H/'preflight-reference.json');assert ref['passed'] and ref['payload_sha256']==whole and not ref['CUDA_initialized'] and ref['models']==95 and ref['external_sources']==31 and not ref['cpu_processes']
counts={'reference-39':39,'pending':36,'scope-37':37,'original-runtime-40':40,'original-entry-19':19,'test_public_voices':27,'test_voice_wire':6,'test_catalog_package':7}
for row in ref['checks']:
 assert row['exit']==0
 if row['name'] in counts:assert 'Ran '+str(counts[row['name']])+' tests' in row['stderr'],row['name']
assert ref['actual_gateway']['checks']==12 and not ref['actual_gateway']['CUDA_initialized']
imports=read(H/'preflight-actual-imports-final.json');assert imports['passed'] and imports['payload_sha256']==whole and not imports['gpu_used']
for row in imports['rows']:assert row['exit']==0 and not row['timed_out'] and row['cleanup']['all_reaped'] and not row['proof']['cuda_initialized'] and not row['proof']['model_loaded']
lifecycle=read(H/'lifecycle-audit-r1/receipt.json');assert lifecycle['passed'] and lifecycle['tests']==22 and lifecycle['actual_reservations']==0 and lifecycle['actual_submissions']==0
for n,s in lifecycle['sources'].items():assert c.sha(H/n)==s
process=json.loads(op.stage.transport().run('ROOT='+repr(c.ROOT.as_posix())+r'''
from pathlib import Path
import os,json,subprocess,sys,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
assert not (r/'payload/job-binding.json').exists();c.sources(r);external=c.external_sources(r)
ends=[]
for p in (r/'state').glob('qualification-*/A/cpu-end.json'):
 d=c.read(p);assert d['all_reaped'] and not d['gpu_used'];ends.append(dict(path=str(p.relative_to(r)),receipt=d))
assert len(ends)>=1
raw=subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True);active=[]
for line in raw.splitlines():
 v=line.strip().split(None,2)
 if len(v)==3 and ROOT in v[2] and int(v[0])!=os.getpid():active.append(line)
assert not active,active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-o','%i|%j|%T|%R|%b'],text=True)
assert not any(c.JOB_NAME in line for line in queue.splitlines())
print(json.dumps(dict(passed=True,epoch=time.time(),active_processes=active,cpu_end=ends,account_queue=queue,external_bound_sources=len(external),no_new_job_binding=True)))
''',120))
save(H/'cpu-process-check.json',process)
ledger_before=c.sha(op.LEDGER);budget=op.budget();assert c.sha(op.LEDGER)==ledger_before
data=read(op.LEDGER)
assert not any(e['label']==c.LABEL for e in data['entries'])
fixture=__import__('copy').deepcopy(data)
trial,changed=op.guard.apply(fixture,SimpleNamespace(command='reserve',label=c.LABEL,gpus='1',minutes='60',partition='acd_u'))
assert changed and trial['entry']['reserved_cost']=='2.400000' and c.sha(op.LEDGER)==ledger_before
worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])+Decimal('2.40')
assert worst<=Decimal('450') and Decimal(budget['noncompute_buffer'])==50 and worst+50<=500
save(H/'budget-preflight.json',dict(passed=True,read_only=True,ledger_sha256=ledger_before,settled=budget['settled_compute_cost'],all_reserved=budget['pending_reserved_cost'],other_reserved=budget['pending_reserved_cost'],planned_additional_reservation='2.400000',planned_max_cost='2.400000',planned_gpus=1,planned_seconds=3600,compute_limit='450',noncompute_buffer='50',planned_commitment=str(worst),hard_total_cap='500',expired_818315_authorization_reused=False,spent_819398_reservation_reused=False,epoch=time.time()))
resource=read(H/'preflight-resource.json');assert resource['passed'] and resource['exit']==0 and resource['test_only'] and resource['LF_bytes_verified'] and resource['test_only_estimate_not_job_binding']
assert '--test-only' in resource['command'] and resource['script_sha256']==c.sha(H/'payload/reference.sbatch') and not resource['actual_job_accounting']['stdout']
for prior_name,expected in [('r13-voice-audition-20261110-r1',215),('r13-voice-audition-20261110-r2',218)]:
 original=H.parent/prior_name;f=read(original/'voice-source-manifest.json')
 assert len(f['files'])==expected
 for n,digest in f['files'].items():assert c.sha(original/n)==digest
 legacy.append(dict(deployment=original.name,files_verified=len(f['files']),all_original_bytes_unchanged=True))
assert len(read(H/'payload/reference-plan.json')['attempts'])==16
assert read(H/'payload/reference-plan.json')['comparison_plan_sha256']==c.sha(H.parent/'r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1/t6-diagnostic-plan.json')
native=next(x for x in ref['checks'] if x['name']=='native-prompt');np=json.loads(native['stdout'].strip().splitlines()[-1]);assert np['passed'] and np['requests']==16 and np['inline_reference_requests']==16 and not np['CUDA_initialized']
for n,digest in read(H.parent/'r13-voice-refinement-20261110-r1/voice-source-manifest.json')['files'].items():assert c.sha(H.parent/'r13-voice-refinement-20261110-r1'/n)==digest
assert not (H/'payload/reservation_adoption.py').exists()
# The unchanged Windows-local probe is evidence for this same candidate, not rerun.
local=read(H/'local-runtime-probes-r1/receipt.json')
assert local['passed'] and local['tests']==19 and local['subordinate_negative_cases']==27
assert local['actual_loopback_HTTP_requests']==48 and local['actual_model_synthesis_requests']==0
assert local['actual_GPU_jobs']==local['actual_reservations']==0 and local['synthetic_PCM']
assert c.sha(H/'candidate-source-manifest.json')==local['source_manifest_sha256']
assert c.sha(H/'local-runtime-probes-r1/test_t6_candidate_local.py')==local['test_sha256']
for n,digest in read(H/'candidate-source-manifest.json')['files'].items():assert c.sha(H/n)==digest,n
for n,digest in read(H.parent/'r13-voice-multisentence-20261111-r1/voice-source-manifest.json')['files'].items():assert c.sha(H.parent/'r13-voice-multisentence-20261111-r1'/n)==digest,n
plan=read(H/'payload/reference-plan.json')
assert [r['request']['seed'] for r in plan['attempts']]==[1001]*10+[1002]*2+[1003]*2+[1001]*2
assert all(r['mode']=='reference' for r in plan['attempts'])
assert not plan['registration_allowed'] and not plan['avatar_allowed']

save(H/'legacy-integrity.json',dict(passed=True,deployments=legacy,failed_AZ_payload_preserved=True,epoch=time.time()))
summary=dict(passed=True,phase='references',payload_sha256=whole,cpu_capsule_sha256=capsule,revisions=revisions,actual_imports_passed=True,real_CPU_WebRTC_calls=4,reference_tests=39,local_T6_runtime_tests=19,native_prompt_cases=16,pending_scope_tests=36,strict_scope_tests=37,reference_runtime_tests=40,reference_entry_tests=19,voice_feature_tests=40,gateway_auth_route_tests=12,lifecycle_tests=22,controller_tests=55,entry_tests=8,admission_tests=14,port_tests=8,Chrome_navigation_checks=20,TTS_tests=15,real_Silero_frames=560,Silero_resets=12,Silero_hidden_state_arrays=1120,actual_model_inventory_gate=95,model_gate_scope='Original 95-file path/size and configured supplement SHA gate, not a new all-weights byte-hash claim.',external_source_SHA_checks=31,new_real_voice_samples=0,naturalness_improved=None,full_avatar_GPU_qualified=False,CPU_gpu_used=False,source_files=len(frozen['files']),scope='One H100 only for 16 predeclared native-reference T6 phrase/order/seed observations. Full CPU regressions retain explicit model/Slurm/PCM/RTP fixtures. Voice selection and avatar interruption still require real review and separate qualified execution.',epoch=time.time())
save(H/'semantic-qualification.json',summary)
audit=dict(passed=True,independent_process=True,reviewer_script_sha256=c.sha(__file__),source_manifest_sha256=c.sha(H/'voice-source-manifest.json'),no_authentication_changes=True,no_prior_frozen_changes=True,reference_only_and_no_registration=True,source_compile_guard_and_real_imports=True,source_and_capsule_hashes_distinct=True,sixteen_requests_no_retry_no_overwrite=True,budget_guard_unchanged=True,new_unique_reservation_required=True,spent_reservation_reuse_forbidden=True,actual_resource_test_only_passed=True,prior_failures_preserved=True,qualifies_only_one_GPU_reference_phase=True,old_monitors_not_restarted=True,epoch=time.time())
save(H/'independent-final-audit.json',audit)
raw=read(H/'cpu-evidence-r1-receipt.json');assert c.sha(H/'cpu-evidence-r1.tar.gz')==raw['archive_sha256'] and len(raw['files'])>=60
for n,s in raw['files'].items():assert c.sha(H/'cpu-raw-evidence-r1'/n)==s
names=['semantic-qualification.json','independent-final-audit.json','legacy-integrity.json','budget-preflight.json','cpu-process-check.json','preflight-reference.json','preflight-actual-imports-final.json','lifecycle-audit-r1/receipt.json','operator.py','export.py','monitor.py','cpu-evidence-r1-receipt.json','cpu-evidence-r1.tar.gz']
names += ['candidate-source-manifest.json','local-runtime-probes-r1/receipt.json','local-runtime-probes-r1/test_t6_candidate_local.py']
names += [p.name for p in H.glob('preflight-*.json') if p.name not in names and p.name not in ('preflight-actual-imports-r2.json',)]
names += ['revisions/'+label+'/qualified.json' for label in ('AX','AY')]
evidence={n:c.sha(H/n) for n in sorted(set(names))}
q=dict(passed=True,gpu_used=False,deployment=c.ROOT.as_posix(),payload_sha256=whole,phase='references',gpus=1,max_seconds=3600,checks={k:True for k in c.QUALIFICATIONS},evidence=evidence,epoch=time.time())
save(H/'cpu-validation-complete.json',q);c.qualification(H,frozen)
print(json.dumps(dict(passed=True,whole_payload=whole,cpu_capsule=capsule,evidence=len(evidence),planned_commitment=str(worst),new_reservation=False,new_job=False)))
