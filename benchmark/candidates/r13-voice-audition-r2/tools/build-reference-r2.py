"""Preserve rejected r1; make an independent 12-CPU/240G candidate."""
from pathlib import Path
import hashlib,json,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
A=P/'deployment/r13-voice-audition-20261110-r1';H=P/'deployment/r13-voice-audition-20261110-r2'
W=Path(__file__).resolve().parent
OLD='r13-voice-audition-20261110-r1';NEW='r13-voice-audition-20261110-r2'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
reject=read(A/'submission-rejection-readback.json');resource=read(A/'resource-test-only-12cpu-240G.json')
assert reject['submission-result.json']['exit']==1 and not reject['submission-result.json']['stdout'] and reject['payload/job-binding.json'] is None
assert resource['exit']==0 and resource['test_only'] and not resource['accounting_by_exact_name']['stdout']
assert not (A/'job.json').exists() and not H.exists()
previous=read(A/'voice-source-manifest.json')
for n,s in previous['files'].items():assert sha(A/n)==s
H.mkdir()
for n in previous['files']:
 src=A/n;dst=H/n;dst.parent.mkdir(parents=True,exist_ok=True);raw=src.read_bytes()
 if src.suffix in ('.py','.json','.sh','.sbatch','.js','.html','.css'):raw=raw.decode('utf8').replace(OLD,NEW).encode('utf8')
 dst.write_bytes(raw)
for n in ('operator.py','export.py','monitor.py','stage.py','freeze.py','revision_operator.py','check_reference.py','check_reference_imports.py','check_admission.py','check_allocator.py','check_entry.py','check_ports.py','check_tts_link.py','check_vad.py','check_window.py'):
 (H/n).write_text((A/n).read_text('utf8').replace(OLD,NEW),'utf8')
contract=H/'payload/reference_contract.py';text=contract.read_text('utf8')
assert text.count("'NumCPUs':'24'")==1 and text.count("'cpus-per-task':'24'")==1
text=text.replace("'NumCPUs':'24'","'NumCPUs':'12'").replace("'cpus-per-task':'24'","'cpus-per-task':'12'").replace("'MinMemoryNode':'256G'","'MinMemoryNode':'240G'").replace("'mem':'256G'","'mem':'240G'")
text=text.replace("LABEL='"+NEW+"'","LABEL='"+OLD+"'  # Same unbound 2.40 reservation; the rejected attempt created no job.")
contract.write_text(text,'utf8')
sbatch=H/'payload/reference.sbatch';text=sbatch.read_text('utf8').replace('--cpus-per-task=24','--cpus-per-task=12').replace('--mem=256G','--mem=240G');sbatch.write_text(text,'utf8')
test=H/'payload/test_reference_deployment.py';text=test.read_text('utf8')
# Fixture literals are independent of the implementation's expected fields.
text=text.replace("NumCPUs='24',MinMemoryNode='256G'","NumCPUs='12',MinMemoryNode='240G'")
text=text.replace('cpu=24,mem=256G,node=1,gres/gpu=1','cpu=12,mem=240G,node=1,gres/gpu=1')
text=text.replace("NumNodes='2',NumCPUs='12',MinMemoryNode='128G'","NumNodes='2',NumCPUs='24',MinMemoryNode='256G'")
test.write_text(text,'utf8')
for n in ('reservation_adoption.py','test_reservation_adoption.py'):(H/'payload'/n).write_bytes((W/n).read_bytes())
proof=dict(schema=1,previous_deployment=OLD,previous_source_manifest_sha256=sha(A/'voice-source-manifest.json'),previous_qualification_sha256=sha(A/'cpu-validation-complete.json'),rejection=reject,resource_validation=resource,reservation=read(A/'reservation.json')['reservation'],purpose='Reuse only the existing unbound 1 GPU/3600 second/2.40 CNY reservation after a definitive zero-job scheduler rejection; no second reserve, no fake settlement, no shared policy change.',epoch=time.time())
save(H/'payload/reservation-adoption-proof.json',proof)
op=H/'operator.py';text=op.read_text('utf8');text=text.replace('import reference_contract as c','import reference_contract as c\nimport reservation_adoption as adoption',1)
needle="    reservation=budget('reserve',label=c.LABEL,gpus='1',minutes='60',partition='acd_u')['entry']['reservation_id']"
assert text.count(needle)==1
replacement="""    # The previous sbatch was definitively rejected before any job was created.
    # Reconcile its immutable proof against the current locked ledger; do not reserve twice.
    proof=c.read(H/'payload/reservation-adoption-proof.json')
    code='ROOT='+repr(adoption.PREVIOUS_ROOT)+'\\n'+adoption.READBACK_CODE
    actual=json.loads(stage.transport().run(code,90))
    with guard.locked(LEDGER):
        data=json.loads(LEDGER.read_text(encoding='utf-8-sig'));guard.validate(data)
        reservation=adoption.validate(proof,guard.report(data),actual)
    c.save(H/'reservation-adoption.json',dict(reservation=reservation,proof_sha256=c.sha(H/'payload/reservation-adoption-proof.json'),actual=actual,new_reservation=False,epoch=time.time()))"""
text=text.replace(needle,replacement);op.write_text(text,'utf8')
check=H/'check_reference.py';text=check.read_text('utf8').replace("run('scope-37'","run('adoption-12',[python,'-I','-B',str(P/'test_reservation_adoption.py')])\nrun('scope-37'",1);check.write_text(text,'utf8')
subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'freeze.py')],check=True)
files={}
for directory in ('payload','revisions'):
 for p in sorted((H/directory).rglob('*')):
  if p.is_file():files[p.relative_to(H).as_posix()]=sha(p)
digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
save(H/'voice-source-manifest.json',dict(schema=1,files=files,payload_sha256=digest))
for p in H.rglob('*.py'):compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
plan=read(A/'reference-execution-plan.json');plan['resources'].update(cpus=12,memory='240G');plan['reservation_policy']='Reuse the exact r1 unbound reservation only after definitive rejection, zero matching jobs and current original-ledger validation.'
save(H/'reference-execution-plan.json',plan)
for n in ('historical-read.json','reference-runtime-source.json','initial-readonly-state.json'):(H/n).write_bytes((A/n).read_bytes())
save(H/'predecessor-rejection.json',dict(previous_deployment=OLD,immutable_frozen_source_manifest_sha256=sha(A/'voice-source-manifest.json'),qualification_sha256=sha(A/'cpu-validation-complete.json'),rejection_receipt_sha256=sha(A/'submission-rejection-readback.json'),accepted_job_count=0,GPU_cost='0',unbound_reservation=proof['reservation'],new_deployment=NEW,unchanged_TTS_parameters_threads=True,changed_allocation=dict(cpus_before=24,cpus_after=12,memory_before='256G',memory_after='240G'),epoch=time.time()))
save(H/'continuation.json',dict(state='NEW_INDEPENDENT_RESOURCE_CORRECTION_REQUIRES_FULL_QUALIFICATION',job=None,reservation=None,source_payload_sha256=digest,predecessor=OLD,existing_unbound_reservation=proof['reservation'],new_reservations=0,real_new_voice_samples=0))
save(H/'build-source-proof.json',dict(source_files=len(files),payload_sha256=digest,predecessor_source_bytes_unchanged=all(sha(A/n)==s for n,s in previous['files'].items()),epoch=time.time()))
print(json.dumps(dict(deployment=str(H),source_files=len(files),payload_sha256=digest,new_reservations=0,accepted_jobs=0)))
