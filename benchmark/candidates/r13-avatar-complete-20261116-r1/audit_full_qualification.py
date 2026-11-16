"""Separate CPU evidence/source audit; no test rerun, GPU or lifecycle action."""
from pathlib import Path
import ast,hashlib,json,re,sys,tarfile,time
F=Path(__file__).resolve().parent;sys.path.insert(0,str(F/'payload'));import reference_contract as c
read=lambda n:c.read(F/n)
checked={}
def original(name):
 p=F/name;checked[name]=c.sha(p);return p.read_bytes()
def doc(name):original(name);return read(name)
def row(directory,name):
 data=doc('validation/'+directory+'/receipt.json');record=next(x for x in data['records'] if x.get('name',x.get('role'))==name)
 assert record['exit']==0 and not record.get('timed_out',False),(directory,name)
 if 'cleanup' in record:assert record['cleanup']['all_reaped'] and not record['cleanup']['remaining_owned_processes']
 return record
def last_json(text):return json.loads([s for s in text.splitlines() if s.startswith('{')][-1])
source=c.sources(F);source_bytes=original('full-source-manifest.json')
assert source['kind']=='CPU_CANDIDATE_SOURCE_SNAPSHOT' and source['execution_frozen'] is False and len(source['files'])==904
snapshot=doc('source-snapshot-complete.json');assert snapshot['source_manifest_sha256']==hashlib.sha256(source_bytes).hexdigest() and snapshot['Python_modules']==718
stage=doc('qualification-source-stage-r1/receipt.json');assert stage['passed'] and stage['verified_files']==905 and stage['source_manifest_sha256']==snapshot['source_manifest_sha256']
composition=doc('source-composition-r5.json')['files']
assert len(composition)==786 and all(source['files'][name]==x['sha256'] for name,x in composition.items())
worker=row('composed-cpu-r2','liveact');assert b'510 passed, 19 skipped' in original('validation/composed-cpu-r2/liveact.stdout.raw')
gateway=row('composed-cpu-r5','engine');assert b'109 passed, 3 deselected' in original('validation/composed-cpu-r5/engine.stdout.raw')
core='full-core-cpu-r1'
for name in ['linux-ownership','link-contracts','normal-nss-runtime','normal-scontrol-version','resource-input-parameters']:row(core,name)
resources=last_json(row(core,'resource-input-parameters')['stdout']);assert resources['external_sources']==34 and resources['model_paths']==95 and resources['private_inputs']==16
controller=row('full-controller-r3-cpu-r1','actual-full-main');assert 'Ran 17 tests' in controller['stderr'] and '\nOK\n' in controller['stderr']
controller_input=doc('validation/full-controller-r3-cpu-r1/input-manifest.json')
for name in ('payload/full_controller.py','payload/reference_contract.py','payload/slurm_identity.py','payload/process_owner.py'):
 assert controller_input[name]['sha256']==source['files'][name],name
imports=doc('validation/full-imports-cpu-r1/receipt.json');assert imports['passed']
for name in ['actual-import-engine','actual-import-liveact','actual-import-voxcpm-omni','allocator','tts-link-build']:row('full-imports-cpu-r1',name)
link=doc('tts-link-qualified.json');assert link==last_json(row('full-imports-cpu-r1','tts-link-build')['stdout']) and not link['cuda_initialized']
assert len(link['libraries'])==3 and link['negative_control_failed'] and link['positive_link_passed']
native=last_json(row('full-native-r2-cpu-r1','native-carryover-r2')['stdout'])
assert native['actual_persisted_speaker_restore'] and native['protocol_cases']==15 and native['negative_cases']==2
assert len(native['rows'])==15 and len(native['references'])==3 and native['registration_requests']==native['preview_requests']==native['HTTP_requests']==0
assert native['persisted_inputs_unchanged'] and not native['model_loaded'] and not native['CUDA_initialized']
for x in native['references']:
 if x['speaker']!='spk_bcec238c7c9543fe':assert x['original_24k_WAV_compared']
endpoint=row('full-endpoints-r2-cpu-r1','gateway-worker-HTTP-and-endpoints');assert 'Ran 162 tests' in endpoint['stderr'] and '\nOK\n' in endpoint['stderr']
assert last_json(endpoint['stdout'])['real_HTTP_two_actual_conda_prefixes']
proto=doc('validation/full-protocol-r4-cpu-r1/child-originals/cpu-protocol-result.json')
assert proto['passed'] and not proto['GPU_used'] and proto['CPU_VAD_model_loaded'] and proto['cleanup']['all_reaped']
assert len(proto['browser']['sessions'])==4 and all(x['media_decode'] and x['passed'] for x in proto['browser']['sessions'])
assert all(len(rows)==4 and all(x['passed'] for x in rows) for rows in proto['protocol_proofs'].values())
archive=doc('validation/cpu-text-originals-r1/receipt.json');path='validation/cpu-text-originals-r1/raw-cpu-texts.tar.gz';raw=original(path)
assert hashlib.sha256(raw).hexdigest()==archive['archive_sha256'] and len(archive['files'])==312
with tarfile.open(F/path) as tar:
 members=tar.getmembers();assert len(members)==len(archive['files'])
 for member in members:
  assert member.isfile() and member.name in archive['files'];data=tar.extractfile(member).read();meta=archive['files'][member.name]
  assert len(data)==meta['bytes'] and hashlib.sha256(data).hexdigest()==meta['sha256'];data.decode('utf-8')
entry_base='validation/entry-and-link-originals-r1/originals/state/cpu-full-admission-r1/'
for name,expected in [('batch-no-allocation',2),('controller-no-allocation',1),('owned-network-sockets',0)]:
 proof=doc(entry_base+name+'/receipt.json');assert proof['exit']==expected and not proof['timed_out'] and proof['cleanup']['all_reaped']
row('full-admission-r2-cpu-r1','scheduler-resource-test-only');allocator=last_json(row('full-admission-r2-cpu-r1','allocator-wrapper-dispatch')['stdout']);assert allocator['actual_installed_allocator_settings'] and allocator['worker_entry_dispatch_is_fixture']
for directory in ['full-lifecycle-r1','recording-browser-r1','page-measurement-r1','local-page-routes-r1','local-recording-decode-r1','capture-dispatch-r2','completion-expression-r1','qualification-consumer-r1']:
 assert doc('validation/'+directory+'/receipt.json')['passed'],directory
lifecycle=read('validation/full-lifecycle-r1/receipt.json');assert lifecycle['tests']==30 and lifecycle['actual_submissions']==lifecycle['actual_reservations']==0
for name,digest in lifecycle['sources'].items():assert c.sha(F/name)==digest,name
dispatch=read('validation/capture-dispatch-r2/receipt.json')
for name,digest in dispatch['inputs'].items():assert c.sha(F/name)==digest,name
assert b'Ran 17 tests' in original('validation/capture-dispatch-r2/stderr.raw')
assert b'Ran 9 tests' in original('validation/qualification-consumer-r1/stderr.raw')
assert len(read('validation/completion-expression-r1/receipt.json')['cases'])==8
assert read('validation/recording-browser-r1/receipt.json')['actual_Edge_RTC_and_recorder']
page=read('validation/page-measurement-r1/receipt.json');assert len(page['cases'])==2 and all(x['passed'] for x in page['cases']) and page['actual_HTTP_auth_image_upload'] and page['actual_RTC_and_duplex_recording']
review=doc('listening-review-844592-r1/review.json');reply=doc('listening-review-844592-r1/actual-user-reply.json')
assert review['audition_reviewed'] and review['both_voices_retained'] and reply['answer']=='都挺好的，我感觉发音挺完整，没啥杂音，自然度也不错。' and not reply['assistant_listened']
# Independent structural audit of the actual sources, not a source-string-only qualification.
tree=ast.parse((F/'payload/full_controller.py').read_bytes());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='FullRun')
method={n.name:ast.get_source_segment((F/'payload/full_controller.py').read_text(),n) for n in cls.body if isinstance(n,ast.FunctionDef)}
admit=method['admit'];order=['c.sources(', 'c.qualification(', 'c.execution_freeze(', 'slurm_identity.validate(observation)', 'c.validate_job(', 'slurm_identity.validate_scheduler_fields(', "self.task('scheduler-access-check'", 'self.base.identity(']
positions=[admit.index(x) for x in order];assert positions==sorted(positions)
assert 'start_new_session=True' in method['launch'] and 'process_owner.cleanup(self.children, self.root)' in method['run']
assert "self.task('full-browser', command, env, 2400)" in method['record']
assert method['backends'].index("'/v1/audio/voices'")<method['backends'].index("self.service('voxcpm-tts'")
c.launch_contract((F/'payload/full.sbatch').read_bytes().decode());assert c.MAX_SECONDS==7200 and c.SOFT_SECONDS==7140
plan=doc('demo-scenario-plan.json');assert plan['voices']==['S1','R5'] and len(plan['cases'])==5 and plan['speed']==1 and plan['retain_all_waits_stalls_failures']
assert plan['reference_image']['sha256']=='7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550'
failures=[
 'Composed r1/r2/r3/r4 gateway fixture failures retained; only r5 109 pass and r2 worker510/19skip count.',
 'Original full controller duplicate epoch failures retained; corrected actual main r3 17 tests count.',
 'Protocol r1 directory collision, r2 cache bind race, r3 wrapper working-directory refusal retained; r4 real four-session run passed.',
 'Native r1 CPU classmethod double binding failed without model/requests; r2 actual restore/protocol passed.',
 'Endpoint r1 150 pass plus import failure retained; r2 full162 pass after actual engine initialization.',
 'Capture-dispatch r1 rejected invalid fixture port before main; r2 17 tests use permitted port.',
 'Admission r1 three completed probes retained; omitted help option caused local driver assertion before test-only; r2 only remaining two probes.',
 'CPU archive metadata models_loaded=false refers to avatar/TTS/LLM models; actual CPU Silero VAD was loaded. No CUDA initialized.',
 'CPU peer WebSocketDisconnect1005 teardown traces and import diagnostic stacks/warnings remain raw; not GPU acceptance.'
]
scopes={
 'source':'904 SHA-bound files; all718 Python whole modules compile; local and remote exact bytes.',
 'model':'95 existing paths/sizes/config SHA plus34 actual external source SHA; no full model weight rehash or GPU model loading.',
 'worker':'Current composed AY worker510 CPU pass/19 GPU skips; no new AX deployment claimed.',
 'gateway':'Current composed gateway109 pass/3 explicit missing private-topology/Hindi-media exclusions;162 endpoint tests.',
 'HTTP':'Real HTTP across actual engine/worker environments; model generation and some session objects are fixtures.',
 'WebRTC':'Real Linux four-session WebRTC and Edge RTC/media; synthetic peer frames/signals; not real avatar output.',
 'entry':'Actual batch/main refuse missing allocation; actual full main17 CPU fixtures and consumer9 tests with subordinate negatives.',
 'imports':'Actual engine/liveact/voxcpm modules imported with CUDA uninitialized; original diagnostics retained.',
 'allocator':'Actual installed settings and wrapper dispatch; worker entry mocked in CPU. Actual pinned GPU transfers remain runtime tests.',
 'TTS':'Three exact linker libraries, real negative/positive linker and sampling artifact build; original TTS parameters compared.',
 'VAD':'Actual CPU Silero ONNX with owner/thread/PCM/natural-tail/presented-boundary/inventory probes; no physical microphone acceptance.',
 'reference_carryover':'Actual three persisted speaker files restored and native protocol/tokenizer15+2 negatives. S1/R5 exact full24k samples; no POST.',
 'process_cleanup':'Six real Linux owned-process cases; full-controller process/model services are fixtures. New GPU services remain untested.',
 'scheduler_access':'Actual CPU container normal scontrol/NSS; RUNNING job/node/batch reply is fixture. Real compute-node checks remain mandatory.',
 'nss_identity':'Normal read-only nscd socket and strict name+UID/GID; failure before GPU/model via actual main fixtures.',
 'actual_startup':'Actual full_controller.main17 tests plus source/deadline/ready/restore gates; scheduler, process and health replies explicitly fixtures.',
 'image_voice_page':'17 actual route tests; actual Edge upload/selection/revisions/RTC duplex two flows; synthetic models. Actual image rendering pending.',
 'five_scenario_capture':'Actual main/capture/page dispatcher17 tests, eight actual JS completion-expression cases,16 gate cases, actual Edge recorder. Ten GPU scenes not yet recorded.',
 'independent_audit':'This separate audit process verifies original evidence, archive bytes, input snapshots and current source/AST. It is not a second GPU test or a separate human reviewer.'}
result=dict(passed=True,payload_sha256=source['payload_sha256'],source_manifest_sha256=hashlib.sha256(source_bytes).hexdigest(),checks=dict.fromkeys(c.QUALIFICATIONS,True),scope=scopes,preserved_failures_and_limits=failures,evidence=checked,audit_program_sha256=c.sha(Path(__file__)),GPU_used=False,execution_allowed=False,requires_new_private_publication=True,perceptual_full_avatar_acceptance=False,epoch=time.time())
c.save(F/'independent-final-audit.json',result)
semantic=dict(state='FULL_AVATAR_CPU_QUALIFIED_NOT_GPU_ACCEPTED',payload_sha256=source['payload_sha256'],scope=scopes,preserved_failures_and_limits=failures,execution_allowed=False)
c.save(F/'semantic-qualification.json',semantic)
print(json.dumps(dict(passed=True,source_files=len(source['files']),qualification_scopes=len(scopes),evidence_files=len(checked),GPU_used=False)))
