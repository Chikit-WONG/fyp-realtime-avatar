"""Prepare only fresh T6 CPU qualification files and source snapshots. No remote action."""
from pathlib import Path
import hashlib, importlib.util, json, subprocess, sys, time

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path(__file__).resolve().parent
OLD='r13-voice-multisentence-20261111-r1'
NEW='r13-voice-t6-diagnostic-20261111-r1'
A=P/'deployment'/OLD
H=P/'deployment'/NEW
F=P/'deployment/r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1'
D=H/'qualification-preparation-r1'

def read(p): return json.loads(p.read_bytes().decode('utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
def rename(s):return s.replace(OLD,NEW).replace('fyp-r13-voice-multisent','fyp-r13-voice-t6diag')
def put(p,s):
    assert not p.exists(),p
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(s.encode('utf8'))

assert not D.exists()
for filename in ('job.json','reservation.json','voice-source-manifest.json','payload/job-binding.json','uploaded.json'):
    assert not (H/filename).exists(),filename
original=read(A/'voice-source-manifest.json')
for n,d in original['files'].items():assert sha(A/n)==d,n
candidate=read(H/'candidate-source-manifest.json')
for n,d in candidate['files'].items():assert sha(H/n)==d,n
assert sha(F/'t6-diagnostic-plan.json')=='78d3fa8372ba919079d8d7e476a6f22d1387d7e6409b08b6276397692c0947a4'
D.mkdir()
templates={}
def source(n):
    raw=(A/n).read_bytes()
    templates[n]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
    p=D/'original-templates'/n;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(raw)
    return rename(raw.decode('utf8'))

admin=['check_admission.py','check_allocator.py','check_entry.py','check_ports.py','check_tts_link.py','check_vad.py','check_window.py']
for n in admin:put(H/n,source(n))
s=source('payload/test_reference_deployment.py').replace('test_24_actual_HTTP','test_16_actual_HTTP').replace('len(self.seen),24','len(self.seen),16').replace('[1001]*24','[1001]*10+[1002]*2+[1003]*2+[1001]*2')
put(H/'payload/test_reference_deployment.py',s)

s=source('payload/native_multisentence_probe.py').replace("len(rows)==24","len(rows)==16").replace("for x in rows)==12","for x in rows)==16")
s=s.replace('requests=24,inline_reference_requests=12','requests=16,inline_reference_requests=16').replace('native-multisentence-probe.json','native-t6-probe.json')
s=s.replace("assert len(samples)>0", """raw=base64.b64decode(req.ref_audio.split(',',1)[1],validate=True)
        expected_sha=rc.load_plan()['references'][row['direction']]['sha256']
        assert hashlib.sha256(raw).hexdigest()==expected_sha
        with wave.open(io.BytesIO(raw)) as original:
            expected=np.frombuffer(original.readframes(original.getnframes()),'<i2').astype(np.float32)/32768
        assert np.array_equal(np.asarray(samples,dtype=np.float32),expected)
        assert req.input==row['request']['input'] and req.seed==row['request']['seed']""")
s=s.replace("rows.append(dict(id=row['id'],mode=row['mode'],", "rows.append(dict(id=row['id'],mode=row['mode'],seed=req.seed,request_sha256=hashlib.sha256(serialized.encode()).hexdigest(),original_reference_sha256=expected_sha,full_reference_waveform_exact=True,")
put(H/'payload/native_t6_probe.py',s)

s=source('check_reference.py')
s=s.replace("run('multisentence',[python,'-I','-B',str(P/'test_reference_multisentence.py')])\n","")
s=s.replace('native_multisentence_probe.py','native_t6_probe.py')
s=s.replace('run_auditions,audition_runtime;', 'run_auditions,audition_runtime,t6_plan_adapter;')
put(H/'check_reference.py',s)

s=source('run-cpu-qualification.py').replace('qualification-run-r3','qualification-run-r1')
s=s.replace("2026-11-10T00:00:00","2026-11-11T00:00:00")
put(H/'run-cpu-qualification.py',s)
s=source('check-actual-imports.py').replace('whole-import-current-r4','whole-import-current-r1').replace('cpu-whole-import-r4-','cpu-whole-import-r1-').replace('preflight-actual-imports-r4.json','preflight-actual-imports-final.json').replace('r2-driver-error.txt','driver-error.txt')
put(H/'check-actual-imports.py',s)
s=source('audit-lifecycle.py').replace('lifecycle-audit-r2','lifecycle-audit-r1')
put(H/'audit-lifecycle.py',s)
s=source('collect-cpu-evidence.py').replace('cpu-evidence-r3','cpu-evidence-r1').replace('cpu-raw-evidence-r3','cpu-raw-evidence-r1').replace('native-multisentence-probe.json','native-t6-probe.json')
put(H/'collect-cpu-evidence.py',s)
s=source('stage-qualification.py').replace('qualification-stage-before-r3','qualification-stage-before-r1')
put(H/'stage-qualification.py',s)
s=source('finalize-cpu-qualification.py').replace('six-reference job','new 16-request T6 diagnostic candidate')
s=s.replace('qualification-run-r3','qualification-run-r1').replace('lifecycle-audit-r2','lifecycle-audit-r1').replace('cpu-evidence-r3','cpu-evidence-r1').replace('cpu-raw-evidence-r3','cpu-raw-evidence-r1')
s=s.replace("'multisentence':22,","")
s=s.replace("len(read(H/'payload/reference-plan.json')['attempts'])==24","len(read(H/'payload/reference-plan.json')['attempts'])==16")
s=s.replace("H.parent/'r13-voice-multisentence-study-20261111-r1/multisentence-plan.json'","H.parent/'r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1/t6-diagnostic-plan.json'")
s=s.replace("np['requests']==24 and np['inline_reference_requests']==12","np['requests']==16 and np['inline_reference_requests']==16")
s=s.replace("multisentence_tests=22,native_prompt_cases=24","local_T6_runtime_tests=19,native_prompt_cases=16")
s=s.replace("24 predeclared six-text private design/reference observations","16 predeclared native-reference T6 phrase/order/seed observations")
s=s.replace('twentyfour_requests_no_retry_no_overwrite=True','sixteen_requests_no_retry_no_overwrite=True')
s=s.replace("assert not (H/'payload/reservation_adoption.py').exists()", """assert not (H/'payload/reservation_adoption.py').exists()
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
""")
s=s.replace("names += [p.name for p in H.glob", "names += ['candidate-source-manifest.json','local-runtime-probes-r1/receipt.json','local-runtime-probes-r1/test_t6_candidate_local.py']\nnames += [p.name for p in H.glob")
put(H/'finalize-cpu-qualification.py',s)

# Materialize immutable revision manifests without contacting HPC.
sp=importlib.util.spec_from_file_location('new_window_protocol',H/'payload/window_protocol.py')
protocol=importlib.util.module_from_spec(sp);sp.loader.exec_module(protocol)
for label in ('AX','AY'):
    root=H/'revisions'/label
    save(root/'manifest.json',dict(label=label,files={n:sha(root/n) for n in protocol.FILES}))
# Create the CPU source snapshot; this is not a complete execution qualification.
p=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'freeze.py')],capture_output=True)
(D/'freeze.stdout').write_bytes(p.stdout);(D/'freeze.stderr').write_bytes(p.stderr)
assert p.returncode==0,p.stderr
files={p.relative_to(H).as_posix():sha(p) for name in ('payload','revisions') for p in sorted((H/name).rglob('*')) if p.is_file()}
digest=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
save(H/'voice-source-manifest.json',dict(schema=1,files=files,payload_sha256=digest))
compiled={}
for p in [*sorted((H/'payload').rglob('*.py')),*sorted((H/'revisions').rglob('*.py')),*sorted(H.glob('*.py'))]:
    compile(p.read_bytes(),str(p),'exec',dont_inherit=True)
    compiled[p.relative_to(H).as_posix()]=sha(p)
save(H/'build-source-proof.json',dict(files=len(files),payload_sha256=digest,whole_module_compile=True,modules=len(compiled),old_frozen_SHA_verified=221,real_new_audio=0,full_qualification=False,execution_freeze_complete=False,epoch=time.time()))
for n,d in candidate['files'].items():assert sha(H/n)==d,n
for n,d in original['files'].items():assert sha(A/n)==d,n
(H/'prepare_full_qualification.py').write_bytes(Path(__file__).read_bytes())
save(D/'receipt.json',dict(passed=True,template_sources=templates,new_source_files=len(files),payload_sha256=digest,compiled_modules=compiled,prior_local_19_not_rerun=True,prior_data_15_not_rerun=True,candidate_runtime_unchanged=True,old_221_unchanged=True,staged=False,full_qualification=False,execution_allowed=False,new_reservation=0,new_GPU=0,epoch=time.time()))
print(json.dumps(dict(passed=True,files=len(files),whole_modules=len(compiled),payload_sha256=digest,prior_19_not_rerun=True,staged=False,new_GPU=0)))

