"""Independent evidence/source audit in a separate process; no probes or GPU lifecycle rerun."""
from pathlib import Path
import ast,hashlib,json,sys,tarfile,time
F=Path(__file__).resolve().parent;OLD=F.parent/'r13-avatar-complete-20261116-r1'
sys.path.insert(0,str(F/'payload'));import reference_contract as c
checked={}
def original(name):
 p=F/name;checked[name]=c.sha(p);return p.read_bytes()
def doc(name):return json.loads(original(name))
def last_json(text):return json.loads([s for s in text.splitlines() if s.startswith('{')][-1])
def row(directory,name,want=0):
 data=doc('validation/'+directory+'/receipt.json');assert data['passed']
 record=next(x for x in data['records'] if x.get('name',x.get('role'))==name)
 assert record['exit']==want and not record.get('timed_out',False),(directory,name)
 if 'cleanup' in record:assert record['cleanup']['all_reaped'] and not record['cleanup']['remaining_owned_processes']
 for channel in ('stdout','stderr'):
  path='validation/'+directory+'/'+name+'.'+channel+'.raw'
  if (F/path).exists():assert original(path).decode('utf-8')==record[channel]
 return record
source=c.sources(F);source_raw=original('full-source-manifest.json')
assert source['kind']=='CPU_CANDIDATE_SOURCE_SNAPSHOT' and source['execution_frozen'] is False and len(source['files'])==904
snapshot=doc('source-snapshot-complete.json');assert snapshot['source_manifest_sha256']==hashlib.sha256(source_raw).hexdigest() and snapshot['Python_modules']==718
stage=doc('qualification-source-stage-r1/receipt.json');assert stage['passed'] and stage['verified_files']==905
assert stage['source_manifest_sha256']==snapshot['source_manifest_sha256']
composition=doc('source-composition.json')['files'];assert len(composition)==786
assert all(source['files'][name]==x['sha256'] for name,x in composition.items())
support=doc('full-support-current.json')
assert all(source['files'][name]==x['sha256'] for name,x in support.items())
for group in ('core','imports','protocol','native','endpoints','admission'):
 inputs=doc('validation/full-'+group+'-cpu-r1/input-manifest.json')
 assert inputs==support,group
worker=row('composed-cpu-r1','liveact');gateway=row('composed-cpu-r1','engine')
assert b'510 passed, 19 skipped' in original('validation/composed-cpu-r1/liveact.stdout.raw')
assert b'109 passed, 3 deselected' in original('validation/composed-cpu-r1/engine.stdout.raw')
core='full-core-cpu-r1'
for name in ('linux-ownership','link-contracts','normal-nss-runtime','normal-scontrol-version','resource-input-parameters'):row(core,name)
resources=last_json(row(core,'resource-input-parameters')['stdout'])
assert resources['external_sources']==34 and resources['model_paths']==95 and resources['private_inputs']==16
phase=doc('validation/phase-contract-complete-r2/receipt.json')
assert phase['passed'] and phase['original_failure_reproduced'] and phase['actual_controller_main_tests']==23 and phase['actual_helper_tests']==15
assert phase['completed_red_and_controller_not_rerun'] and phase['production_query_predicate_not_relaxed'] and phase['all_four_renderer_busy_positions_reject_before_model']
phase_inputs=doc('validation/phase-contract-complete-r2/input-manifest.json')
initial_inputs=doc('validation/phase-contract-linux-r2/input-manifest.json')
for name in ('payload/full_controller.py','payload/gpu_admission.py','payload/test_full_controller.py'):
 assert phase_inputs[name]==initial_inputs[name]==source['files'][name],name
assert phase_inputs['payload/test_gpu_admission.py']==source['files']['payload/test_gpu_admission.py']
assert initial_inputs['payload/test_gpu_admission.py']==c.sha(F/'phase-helper-test-scope-repair-r1/test_gpu_admission.py')
for item in phase['retained']:
 proof=item['receipt'];assert proof['cleanup']['all_reaped'] and not proof['cleanup']['remaining_owned_processes']
 if item['label']=='actual-full-main-with-real-helper':assert proof['exit']==0 and 'Ran 23 tests' in proof['stderr'] and '\nOK\n' in proof['stderr']
 if item['label']=='actual-helper-contract-fixed-scope':assert proof['exit']==0 and 'Ran 15 tests' in proof['stderr'] and '\nOK\n' in proof['stderr']
for name,meta in doc('validation/phase-contract-complete-r2/original-byte-manifest.json').items():
 raw=original('validation/phase-contract-complete-r2/originals/'+name)
 assert len(raw)==meta['bytes'] and hashlib.sha256(raw).hexdigest()==meta['sha256']
for name in ('actual-import-engine','actual-import-liveact','actual-import-voxcpm-omni','allocator','tts-link-build'):row('full-imports-cpu-r1',name)
link=doc('tts-link-qualified.json');assert link==last_json(row('full-imports-cpu-r1','tts-link-build')['stdout'])
assert not link['cuda_initialized'] and len(link['libraries'])==3 and link['negative_control_failed'] and link['positive_link_passed']
native=last_json(row('full-native-cpu-r1','native-carryover')['stdout'])
assert native['actual_persisted_speaker_restore'] and native['protocol_cases']==15 and native['negative_cases']==2
assert len(native['rows'])==15 and len(native['references'])==3 and native['registration_requests']==native['preview_requests']==native['HTTP_requests']==0
assert native['persisted_inputs_unchanged'] and not native['model_loaded'] and not native['CUDA_initialized']
for x in native['references']:
 if x['speaker']!='spk_bcec238c7c9543fe':assert x['original_24k_WAV_compared']
endpoint=row('full-endpoints-cpu-r1','gateway-worker-HTTP-and-endpoints')
assert 'Ran 162 tests' in endpoint['stderr'] and '\nOK\n' in endpoint['stderr'] and last_json(endpoint['stdout'])['real_HTTP_two_actual_conda_prefixes']
row('full-protocol-cpu-r1','actual-HTTP-WebRTC-VAD')
proto=doc('validation/cpu-text-originals-r1/originals/state/cpu-full-webrtc-r3/full/cpu-protocol-result.json')
assert proto['passed'] and not proto['GPU_used'] and proto['CPU_VAD_model_loaded'] and proto['cleanup']['all_reaped']
assert len(proto['browser']['sessions'])==4 and all(x['media_decode'] and x['passed'] for x in proto['browser']['sessions'])
assert all(len(rows)==4 and all(x['passed'] for x in rows) for rows in proto['protocol_proofs'].values())
archive=doc('validation/cpu-text-originals-r1/receipt.json');archive_path='validation/cpu-text-originals-r1/raw-cpu-texts.tar.gz';raw=original(archive_path)
assert hashlib.sha256(raw).hexdigest()==archive['archive_sha256'] and len(archive['files'])==archive['file_count']
with tarfile.open(F/archive_path) as tar:
 members=tar.getmembers();assert len(members)==len(archive['files']) and len({m.name for m in members})==len(members)
 for member in members:
  assert member.isfile() and member.name in archive['files'];data=tar.extractfile(member).read();meta=archive['files'][member.name]
  assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256'];data.decode('utf-8')
  assert (F/'validation/cpu-text-originals-r1/originals'/member.name).read_bytes()==data
for name,want in [('batch-no-allocation',2),('controller-no-allocation',1),('owned-network-sockets',0),('scheduler-resource-test-only',0)]:row('full-admission-cpu-r1',name,want)
allocator=last_json(row('full-admission-cpu-r1','allocator-wrapper-dispatch')['stdout'])
assert allocator['actual_installed_allocator_settings'] and allocator['worker_entry_dispatch_is_fixture']
for directory in ('full-lifecycle-r1','recording-browser-r1','page-measurement-r1','local-page-routes-r1','local-recording-decode-r1','local-contracts-r1','completion-expression-r1'):
 assert doc('validation/'+directory+'/receipt.json')['passed'],directory
publication_test=doc('validation/publication-preservation-r1/receipt.json')
assert publication_test['passed'] and all(publication_test['checks'].values()) and publication_test['production_Git_touched'] is False
assert publication_test['source_sha256']==c.sha(F/'publish_private_candidate.py')
assert publication_test['test_sha256']==c.sha(F/'tests/check_publication_preservation.py')
lifecycle=doc('validation/full-lifecycle-r1/receipt.json');assert lifecycle['tests']==30 and lifecycle['actual_submissions']==lifecycle['actual_reservations']==0
for name,digest in lifecycle['sources'].items():assert c.sha(F/name)==digest,name
for name,count in [('full-browser-dispatch',17),('qualification-consumer',9)]:
 assert ('Ran '+str(count)+' tests').encode() in original('validation/local-contracts-r1/'+name+'.stderr.raw')
assert len(doc('validation/completion-expression-r1/receipt.json')['cases'])==8
recording=doc('validation/recording-browser-r1/receipt.json');assert recording['actual_Edge_RTC_and_recorder'] and recording['pure_gate_cases']==16
page=doc('validation/page-measurement-r1/receipt.json');assert len(page['cases'])==2 and all(x['passed'] for x in page['cases'])
assert page['actual_HTTP_auth_image_upload'] and page['actual_RTC_and_duplex_recording']
review=doc('listening-review-844592-r1/review.json');reply=doc('listening-review-844592-r1/actual-user-reply.json')
assert review['audition_reviewed'] and review['both_voices_retained'] and reply['answer']=='都挺好的，我感觉发音挺完整，没啥杂音，自然度也不错。' and not reply['assistant_listened']
# Confirm the production repair's exact scope, independently of the testing driver.
parent=c.read(OLD/'full-source-manifest.json')
for name,digest in parent['files'].items():assert c.sha(OLD/name)==digest,name
changed=[]
for name,row0 in doc('source-origin.json')['files'].items():
 before=(OLD/name).read_bytes().replace(OLD.name.encode(),F.name.encode()).replace(b'fyp-r13-avatar-s1r5',b'fyp-r13-avatar-s1r5-r2')
 if (F/name).read_bytes()!=before:changed.append(name)
assert set(changed)=={'payload/gpu_admission.py','payload/test_full_controller.py','payload/test_gpu_admission.py'}
def without_phases(raw):
 return [ast.dump(n) for n in ast.parse(raw).body if not(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='PHASES' for t in n.targets))]
assert without_phases((OLD/'payload/gpu_admission.py').read_bytes())==without_phases((F/'payload/gpu_admission.py').read_bytes())
text=(F/'payload/full_controller.py').read_text();tree=ast.parse(text);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FullRun')
method={n.name:ast.get_source_segment(text,n) for n in cls.body if isinstance(n,ast.FunctionDef)}
order=['c.sources(', 'c.qualification(', 'c.execution_freeze(', 'slurm_identity.validate(observation)', 'c.validate_job(', 'slurm_identity.validate_scheduler_fields(', "self.task('scheduler-access-check'", 'self.base.identity(']
positions=[method['admit'].index(x) for x in order];assert positions==sorted(positions)
assert 'start_new_session=True' in method['launch'] and 'process_owner.cleanup(self.children, self.root)' in method['run']
assert "self.task('full-browser', command, env, 2400)" in method['record']
c.launch_contract((F/'payload/full.sbatch').read_text());assert c.MAX_SECONDS==7200 and c.SOFT_SECONDS==7140
plan=doc('demo-scenario-plan.json');assert plan['voices']==['S1','R5'] and len(plan['cases'])==5 and plan['speed']==1 and plan['retain_all_waits_stalls_failures']
assert plan['reference_image']['sha256']=='7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550'
scopes={
 'source':'904 SHA-bound files; all718 Python whole modules compile; exact new ROOT and remote bytes. No ended-job qualification reused.',
 'model':'95 existing paths/sizes/config SHA and34 external actual source SHA; no full model weight rehash or avatar/LLM/TTS model loading.',
 'worker':'Fresh composed AY worker510 CPU pass/19 GPU skips; no new AX deployment claimed.',
 'gateway':'Fresh composed gateway109 pass/3 explicit private-topology/Hindi-media exclusions; actual162 endpoint tests.',
 'HTTP':'Real HTTP across actual engine/worker environments; model generation and some session objects remain fixtures.',
 'WebRTC':'Real Linux four-session WebRTC and Edge RTC/duplex recording; synthetic peer frames/signals, not real avatar output.',
 'entry':'Actual batch/main missing-allocation refusals;23 full main cases using the real GPU helper plus15 helper contracts and9 qualification-consumer tests.',
 'imports':'Actual engine/liveact/voxcpm imports with CUDA uninitialized; all diagnostic stacks/warnings retained.',
 'allocator':'Actual installed allocator settings and wrapper dispatch; worker entry mocked. Actual GPU transfers remain runtime checks.',
 'TTS':'Three actual linker libraries, negative/positive linker controls and newly observed sampling artifact; unchanged reviewed sampling parameters.',
 'VAD':'Actual CPU Silero ONNX with owner/thread/PCM/natural-tail/presented-boundary/inventory probes; physical microphone not tested.',
 'reference_carryover':'Actual three persisted speaker files restored; native protocol/tokenizer15+2 negatives; full24k reference bytes unchanged; zero POST.',
 'process_cleanup':'Six real Linux process-group cases.23 actual-controller CPU cases still use process/model service fixtures; all cleanup/end paths verified.',
 'scheduler_access':'Actual CPU container scontrol/NSS. RUNNING job/node/batch are fixtures here; actual compute-node checks remain mandatory.',
 'nss_identity':'Normal read-only nscd socket, strict name+UID/GID and pre-GPU failure ordering retained.',
 'actual_startup':'Exact parent failure reproduced on Linux.23 repaired full main tests call the real GPU helper; all four renderer busy positions and missing-SMI paths refuse before launch.',
 'image_voice_page':'17 route tests; actual Edge upload/selection/revisions/RTC two flows; synthetic model responses. Actual image render pending.',
 'five_scenario_capture':'17 actual dispatcher tests,8 actual JS completion cases,16 gate cases and actual Edge recorder; ten GPU scenes not yet recorded.',
 'independent_audit':'Separate process verifies original bytes, all input bindings and production AST; no additional GPU test or separate human reviewer.'}
assert set(scopes)==set(c.QUALIFICATIONS)
limits=[
 'Parent845710 failed at an unsupported GPU-check phase after backend readiness; settled/exported and never restarted.',
 'Windows grp import failure and first Linux launcher missing-state failure occurred before target tests; both originals retained.',
 'One Linux parent-failure reproduction and23 repaired full-main cases were not rerun after helper-test-only fixes.',
 'Helper test import failure, then15 tests with12 passes/3 legacy-scope errors, retained; only final15 passes count.',
 'CPU scheduler, health/model process and nvidia-smi outputs are fixtures. Real helper validation/query predicate remains unchanged.',
 'CPU Silero VAD loaded; avatar, TTS and LLM models did not. No CUDA initialized.',
 'WebRTC teardown warnings and slow actual-import diagnostic stacks retained; no inferred audiovisual acceptance.'
]
result=dict(passed=True,payload_sha256=source['payload_sha256'],source_manifest_sha256=hashlib.sha256(source_raw).hexdigest(),checks=dict.fromkeys(c.QUALIFICATIONS,True),scope=scopes,preserved_failures_and_limits=limits,evidence=checked,audit_program_sha256=c.sha(Path(__file__)),GPU_used=False,execution_allowed=False,requires_new_private_publication=True,perceptual_full_avatar_acceptance=False,epoch=time.time())
c.save(F/'independent-final-audit.json',result)
c.save(F/'semantic-qualification.json',dict(state='FULL_AVATAR_PHASE_REPAIR_CPU_QUALIFIED_NOT_GPU_ACCEPTED',payload_sha256=source['payload_sha256'],scope=scopes,preserved_failures_and_limits=limits,execution_allowed=False))
print(json.dumps(dict(passed=True,source_files=len(source['files']),qualification_scopes=len(scopes),evidence_files=len(checked),GPU_used=False)))
