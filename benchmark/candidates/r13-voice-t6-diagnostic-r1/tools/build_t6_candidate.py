"""Create independent, unqualified T6 candidate; no freeze, staging or lifecycle action."""
from pathlib import Path
import hashlib
import json
import time

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project').resolve(strict=True)
W=Path(__file__).resolve().parent
OLD='r13-voice-multisentence-20261111-r1'
NEW='r13-voice-t6-diagnostic-20261111-r1'
A=P/'deployment'/OLD
H=P/'deployment'/NEW
F=P/'deployment/r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1'
L=F/'local-adapter-r1'


def read(path):return json.loads(path.read_bytes().decode('utf-8-sig'))
def sha(raw):return hashlib.sha256(raw).hexdigest()
def save(path, value):
    with path.open('x',encoding='utf8',newline='\n') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2);stream.write('\n')
def put(path, raw):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write(raw)
def rename(text):
    return text.replace(OLD,NEW).replace('fyp-r13-voice-multisent','fyp-r13-voice-t6diag')

assert not H.exists()
assert H.resolve().is_relative_to(P)
baseline=read(A/'voice-source-manifest.json')
assert len(baseline['files'])==221
for name,digest in baseline['files'].items():assert sha((A/name).read_bytes())==digest,name
study_raw=(F/'t6-diagnostic-plan.json').read_bytes()
assert sha(study_raw)=='78d3fa8372ba919079d8d7e476a6f22d1387d7e6409b08b6276397692c0947a4'
study=json.loads(study_raw)
assert study['execution_allowed'] is False and study['request_count']==16
assert read(L/'validation/validation.json')['passed']
H.mkdir()
skipped={'payload/payload-manifest.json','revisions/AX/manifest.json','revisions/AY/manifest.json',
         'payload/test_reference_multisentence.py','payload/native_multisentence_probe.py',
         'payload/test_reference_deployment.py','payload/reference-plan.json','payload/reference_client.py'}
provenance={}
for name,digest in baseline['files'].items():
    raw=(A/name).read_bytes()
    provenance[name]=dict(original_sha256=digest, copied=name not in skipped)
    if name in skipped:continue
    if Path(name).suffix in ('.py','.json','.sh','.sbatch','.js','.html','.css'):
        raw=rename(raw.decode('utf8')).encode('utf8')
    put(H/name,raw)
    provenance[name]['candidate_sha256']=sha(raw)
admin={}
for name in ('operator.py','export.py','monitor.py','stage.py','revision_operator.py','freeze.py'):
    raw=(A/name).read_bytes()
    new=rename(raw.decode('utf8')).encode('utf8')
    put(H/name,new)
    admin[name]=dict(original_sha256=sha(raw),candidate_sha256=sha(new))
put(H/'payload/t6_plan_adapter.py',(L/'t6_plan_adapter.py').read_bytes())
put(H/'payload/t6-study-plan.json',study_raw)
references={}
for direction,ref in study['references'].items():
    raw=(P/ref['path']).read_bytes()
    assert sha(raw)==ref['sha256'] and len(raw)==ref['bytes']
    dest=H/'payload/reference-inputs'/(direction+'.wav')
    assert dest.read_bytes()==raw
    references[direction]=dict(path='reference-inputs/'+direction+'.wav',sha256=ref['sha256'],
        original_path=ref['path'],transformed=False,registration_approved=False)
attempts=[]
for row in study['requests']:
    attempts.append(dict(id=row['id'],text_id=row['condition'],direction=row['direction'],mode='reference',
        request=dict(model='voxcpm2',input=row['text'],voice='default',response_format='wav',stream=False,seed=row['seed'])))
plan=dict(schema=1,phase='references',attempts=attempts,
    sentences={r['condition']:r['text'] for r in study['requests']},references=references,
    old_S1_sha256=references['S1']['sha256'],feedback_sha256=sha((F/'user-feedback.json').read_bytes()),
    comparison_plan_sha256=sha(study_raw),registration_allowed=False,public_catalog_allowed=False,
    avatar_allowed=False,no_automatic_retries=True,no_audio_transforms=True,
    scope='Sixteen private T6 observations only; no final voice or registration approval.')
put(H/'payload/reference-plan.json',(json.dumps(plan,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
client_prefix=(W/'t6_reference_client_prefix.py').read_text(encoding='utf8')
client_prefix=client_prefix.replace('PLAN_SHA_PLACEHOLDER',sha((H/'payload/reference-plan.json').read_bytes()))
old_client=(A/'payload/reference_client.py').read_text(encoding='utf8')
class_code=old_client[old_client.index('class ReferenceClient('):]
class_code=class_code.replace("        plan=load_plan();prepared=requests(plan)",
    "        contract.validate_binding(binding)\n"
    "        contract.need(type(synthetic_fixture) is bool,'fixture flag must be explicit boolean')\n"
    "        contract.need(type(deadline_epoch) in (int,float) and 0<deadline_epoch-time.time()<=contract.SOFT_SECONDS,'invalid one-hour T6 deadline')\n"
    "        plan=load_plan();prepared=requests(plan)")
class_code=class_code.replace('Private six-text design/reference diagnostic; no final voice approval.',
    'Private 16-request T6 phrase/order/seed diagnostic; no final voice approval.')
class_code=class_code.replace("    def _capture(self,attempt,url,", 
    "    def _remaining(self):\n"
    "        left=self.deadline-time.time()\n"
    "        if not 0<left<=contract.SOFT_SECONDS:raise TimeoutError('expired or invalid T6 job deadline')\n"
    "        return min(left,180)\n\n"
    "    def _capture(self,attempt,url,")
put(H/'payload/reference_client.py',(client_prefix+'\n'+class_code).encode('utf8'))
for name,old,new in (
    ('reference_controller.py','24 predeclared utterances','16 predeclared T6 utterances'),
    ('reference_entry.py','24 predeclared multi-sentence requests','16 predeclared T6 requests')):
    path=H/'payload'/name
    raw=path.read_bytes()
    updated=raw.decode('utf8').replace(old,new)
    assert updated!=raw.decode('utf8')
    path.write_bytes(updated.encode('utf8'))
# All candidate modules compile, but no new complete qualification is fabricated.
compiled={}
for path in H.rglob('*.py'):
    raw=path.read_bytes();compile(raw,str(path),'exec',dont_inherit=True)
    compiled[path.relative_to(H).as_posix()]=sha(raw)
for name,digest in baseline['files'].items():assert sha((A/name).read_bytes())==digest,name
for ref in study['references'].values():assert sha((P/ref['path']).read_bytes())==ref['sha256']
assert not any((H/name).exists() for name in ('job.json','reservation.json','cpu-validation-complete.json',
    'voice-source-manifest.json','uploaded.json','payload/job-binding.json'))
source={p.relative_to(H).as_posix():sha(p.read_bytes()) for p in H.rglob('*') if p.is_file()}
save(H/'candidate-source-manifest.json',dict(files=source,whole_modules_compiled=compiled,freeze=False,
    execution_allowed=False,full_qualification=False,epoch=time.time()))
save(H/'predecessor-integrity.json',dict(completed_job='822300',files=221,all_original_SHA_unchanged=True,
    original_manifest_sha256=sha((A/'voice-source-manifest.json').read_bytes()),old_qualification_reused=False,
    provenance=provenance,admin=admin,skipped=sorted(skipped),epoch=time.time()))
save(H/'reference-execution-plan.json',dict(state='DRAFT_RUNTIME_REQUIRES_NEW_FULL_QUALIFICATION',deployment=NEW,
    source_study=F.relative_to(P).as_posix(),runtime_plan_sha256=sha((H/'payload/reference-plan.json').read_bytes()),
    request_count=16,resources=dict(gpus=1,gpu_type='H100',cpus=12,memory='240G',soft_seconds=3540,hard_seconds=3600,
    maximum_reservation_cny='2.400000',renewal=False),source_manifest_draft=True,
    controller_implemented=True,operator_implemented=True,monitor_implemented=True,export_implemented=True,
    full_qualification=False,frozen=False,staged=False,execution_allowed=False,new_reservations=0,new_GPU_jobs=0,
    registration_performed=False,authentication_changed=False,public_catalog_changed=False,production_changed=False,
    missing=['New CPU HTTP/entry/runtime/lifecycle checks and actual import',
             'New complete AX/AY, HTTP/WebRTC, entry, source/model, allocator, TTS/VAD qualification',
             'New native installed protocol/adapter/tokenizer probe for all 16 requests',
             'Independent final audit, final source manifest/freeze, private source publication and live budget gate'],
    historical_qualifications_do_not_apply=True))
save(H/'continuation.json',dict(state='T6_CONTROLLER_DRAFT_LOCAL_QUALIFICATION_INCOMPLETE',
    active_work=dict(deployment=H.relative_to(P).as_posix(),phase='local_draft_qualification',job=None,binding=None),
    execution_allowed=False,new_reservations=0,GPU_submitted=False,staged=False,frozen=False,
    full_qualification=False,source_study=F.relative_to(P).as_posix(),
    next='Run only new local scoped runtime and lifecycle probes; no staging/reserve/submit until complete independent qualification/freeze/live-budget gates.'))
put(H/'build_t6_candidate.py',Path(__file__).read_bytes())
save(H/'build-receipt.json',dict(passed=True,compiled_modules=len(compiled),candidate_source_files=len(source),
    actual_new_generated_audio=0,unchanged_reference_assets=2,predecessor_files_verified=221,
    full_qualification=False,execution_allowed=False,new_reservations=0,new_GPU_jobs=0,epoch=time.time()))
print(json.dumps(dict(candidate=str(H),compiled_modules=len(compiled),source_files=len(source),
    controller_draft=True,full_qualification=False,frozen=False,staged=False,new_GPU_jobs=0,new_reservations=0)))

