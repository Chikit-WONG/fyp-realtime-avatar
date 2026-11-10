from pathlib import Path
import hashlib,json,re,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path(__file__).resolve().parent
OLD='r13-voice-audition-20261110-r2';NEW='r13-voice-refinement-20261110-r1'
A=P/'deployment'/OLD;H=P/'deployment'/NEW
T=P/'deployment/r13-voice-selection-study-20261110-r1/s1-feedback-study-20261110-r1'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def put(p,s):p.write_bytes(s.encode('utf8'))
assert not H.exists(),'new independent directory must not already exist'
prior=read(A/'voice-source-manifest.json')
assert prior['payload_sha256']=='c24d4cbc7d02955dc118fe92309d0c673c9369e8b4481b4e85508c3aba255ad6'
for n,s in prior['files'].items():assert sha(A/n)==s,n
verdict=read(P/'output'/OLD/'job-819398/review/verdict.json')
assert verdict['technical_review_complete'] and not verdict['accepted']
plan=read(T/'next-reference-comparison-plan.json');assert len(plan['attempts'])==6
assert plan['old_comparison']['sha256']=='d448a8f7fc3006d7f404f53ae9df511ae26671340d7d92b8822fc0aec3838978'
H.mkdir()
excluded={'payload/reservation_adoption.py','payload/test_reservation_adoption.py','payload/reservation-adoption-proof.json'}
for n in prior['files']:
 if n in excluded:continue
 src=A/n;dst=H/n;dst.parent.mkdir(parents=True,exist_ok=True);raw=src.read_bytes()
 if src.suffix in ('.py','.json','.sh','.sbatch','.js','.html','.css'):
  raw=raw.decode('utf8').replace(OLD,NEW).replace('fyp-r13-voice-reference','fyp-r13-voice-refine').encode('utf8')
 dst.write_bytes(raw)
admin=['operator.py','export.py','monitor.py','stage.py','freeze.py','revision_operator.py','check_reference.py','check_reference_imports.py','check_admission.py','check_allocator.py','check_entry.py','check_ports.py','check_tts_link.py','check_vad.py','check_window.py','run-cpu-qualification.py','check-actual-imports.py','collect-cpu-evidence.py','audit-lifecycle.py','stage-qualification.py','finalize-cpu-qualification.py']
for n in admin:put(H/n,(A/n).read_text('utf8').replace(OLD,NEW).replace('fyp-r13-voice-reference','fyp-r13-voice-refine'))
contract=H/'payload/reference_contract.py';s=contract.read_text('utf8')
s=s.replace("LABEL='r13-voice-audition-20261110-r1'  # Same unbound 2.40 reservation; the rejected attempt created no job.","LABEL='"+NEW+"'")
s=s.replace('def validate_job(raw,binding,hostname=None,running=False,now=None):','def _validate_single_job(raw,binding,hostname=None,running=False,now=None):',1)
wrapper='''def validate_job(raw,binding,hostname=None,running=False,now=None):
    # Slurm 23.11.11 actually emits 1-1 for an unallocated single-node request.
    # Accept only this exact pending case; preserve raw scheduler fields.
    validate_binding(binding);f=fields(raw)
    if f.get('NumNodes')!='1-1':return _validate_single_job(raw,binding,hostname,running,now)
    need(not running and f.get('JobState')=='PENDING','range allowed only for unallocated pending metadata')
    need(f.get('NodeList')=='' and f.get('AllocTRES')=='(null)','pending allocation conflict')
    need(f.get('NumTasks')=='1' and f.get('NumCPUs')=='12','task/CPU conflict')
    pairs={}
    for item in f.get('ReqTRES','').split(','):
        need(item.count('=')==1,'malformed pending TRES');k,v=item.split('=')
        need(k not in pairs,'duplicate pending TRES');pairs[k]=v
    need(pairs=={'cpu':'12','mem':'240G','node':'1','billing':'12','gres/gpu':'1'},'pending resource request differs')
    normalized,count=re.subn(r'(?<!\\S)NumNodes=1-1(?=\\s|$)','NumNodes=1',raw)
    need(count==1,'range field count differs')
    _validate_single_job(normalized,binding,hostname,False,now)
    return f

'''
s=s.replace('def sources(root,executing=()):',wrapper+'def sources(root,executing=()):',1);put(contract,s)
op=H/'operator.py';s=op.read_text('utf8').replace('import reservation_adoption as adoption\n','')
start=s.index('    # The previous sbatch was definitively rejected')
end=s.index("    c.save(H/'reservation.json'",start)
s=s[:start]+"    reservation=budget('reserve',label=c.LABEL,gpus='1',minutes='60',partition='acd_u')['entry']['reservation_id']\n"+s[end:];put(op,s)
runtime_plan=dict(schema=1,phase='references',attempts=plan['attempts'],old_S1_sha256=plan['old_comparison']['sha256'],feedback_sha256=sha(T/'user-feedback.json'),comparison_plan_sha256=sha(T/'next-reference-comparison-plan.json'),registration_allowed=False,avatar_allowed=False,no_automatic_retries=True,no_audio_transforms=True)
save(H/'payload/reference-plan.json',runtime_plan)
client=(W/'refinement_reference_client.py').read_text('utf8').replace('PLAN_SHA_PLACEHOLDER',sha(H/'payload/reference-plan.json'))
put(H/'payload/reference_client.py',client)
for n in ['test_reference_refinement.py','test_reference_pending.py']:put(H/'payload'/n,(W/n).read_text('utf8'))
test=H/'payload/test_reference_deployment.py';s=test.read_text('utf8')
assert '[1001,1002,1003]*2' in s
s=s.replace('[1001,1002,1003]*2','[1001,1001,1001,1002,1001,1002]');put(test,s)
check=H/'check_reference.py';s=check.read_text('utf8')
s=s.replace("run('adoption-12',[python,'-I','-B',str(P/'test_reservation_adoption.py')])","run('refinement',[python,'-I','-B',str(P/'test_reference_refinement.py')])\nrun('pending',[python,'-I','-B',str(P/'test_reference_pending.py')])")
put(check,s)
run=H/'run-cpu-qualification.py';s=run.read_text('utf8')
s=s.replace("args=['sbatch','--test-only'","assert b'\\r' not in (r/'payload/reference.sbatch').read_bytes();c.launch_contract((r/'payload/reference.sbatch').read_bytes().decode('utf8'))\nargs=['sbatch','--test-only'",1)
s=s.replace('test_only=True,test_only_estimate_not_job_binding=True','test_only=True,LF_bytes_verified=True,test_only_estimate_not_job_binding=True',1);put(run,s)
save(H/'reference-execution-plan.json',dict(schema=1,phase='references',state='IMPLEMENTED_REQUIRES_FULL_QUALIFICATION',deployment=NEW,resources=dict(gpus=1,cpus=12,memory='240G',soft_seconds=3540,hard_seconds=3600,max_cost_cny='2.400000'),comparison=plan,model_and_sampling_unchanged=True,model_loaded=False,registration_performed=False,public_voice_catalog_changed=False,avatar_run=False,reservation_policy='New unique reservation from unchanged shared 450/50 guard; no reuse of 819398 or expired 818315 buffer.',repetitions_scope=plan['repetitions_scope']))
save(H/'predecessor-integrity.json',dict(deployment=OLD,manifest_sha256=sha(A/'voice-source-manifest.json'),files=len(prior['files']),all_original_SHA_verified=True,completed_job='819398',previous_result_not_repeated=True,excluded_spent_reservation_adoption_files=sorted(excluded),epoch=time.time()))
save(H/'continuation.json',dict(state='NEW_FEMALE_REFINEMENT_IMPLEMENTED_FULL_QUALIFICATION_REQUIRED',active_work=dict(deployment='deployment/'+NEW,kind='female_voice_reference_refinement',phase='independent_candidate_preparation',state='IMPLEMENTED_NOT_QUALIFIED',job=None,reservation=None),job=None,reservation=None,source_payload_sha256=None,actual_new_samples=0,full_qualification=False,GPU_submitted=False,new_reservations=0,feedback=str(T.relative_to(P))+'/user-feedback.json',next='Run whole-module compile and complete new independent CPU qualification, actual imports and isolated final audit; then freeze and original current budget guard. No new GPU before these gates.'))
for p in H.rglob('*.py'):compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
(H/'build_voice_refinement.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(created=str(H),old_files_preserved=len(prior['files']),new_GPU=0,new_reservation=0)))
