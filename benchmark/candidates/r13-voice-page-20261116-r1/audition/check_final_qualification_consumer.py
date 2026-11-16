"""One bounded CPU final-document consumer check; final qualification immutable."""
from pathlib import Path
import base64,hashlib,importlib.util,json,time
H=Path(__file__).resolve().parent;D=H/'final-consumer-run-r1'
assert (H/'qualification-uploaded.json').exists() and not D.exists()
D.mkdir();program=(H/'final_qualification_consumer.py').read_bytes()
qsha=hashlib.sha256((H/'cpu-validation-complete.json').read_bytes()).hexdigest()
sp=importlib.util.spec_from_file_location('final_consumer_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
remote='ROOT='+repr(stage.ROOT)+'\nDATA='+repr(base64.b64encode(program).decode())+'\nPROGRAM_SHA='+repr(hashlib.sha256(program).hexdigest())+'\nQSHA='+repr(qsha)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json,os,signal,subprocess,sys,time
os.umask(0o077);r=Path(ROOT);sys.path.insert(0,str(r/'payload'))
import reference_controller as ctrl,reference_contract as c
assert not (r/'payload/job-binding.json').exists() and c.sha(r/'cpu-validation-complete.json')==QSHA
source=c.sources(r);c.qualification(r,source);c.external_sources(r)
d=r/'cpu-final-consumer-r1';d.mkdir(exist_ok=False)
script=d/'final_qualification_consumer.py';raw=base64.b64decode(DATA,validate=True);assert hashlib.sha256(raw).hexdigest()==PROGRAM_SHA;script.write_bytes(raw)
state=d/'launch';state.mkdir()
for name in ('cache','model-cache','runtime-cache','home'):(state/name).mkdir()
b=ctrl.shared();binding=dict(job='999936',reservation='r-'+'6'*32,payload_sha256=source['payload_sha256'],qualification_sha256=QSHA)
env=ctrl.private_role_environment(b,state,'engine',{},binding,'CPU-final-consumer-only')
env.update(R13_CPU_FIXTURE='1',R13_CPU_NO_REAL_SLURM='1',DH_SCHEDULER_ACCESS='0')
command,host=ctrl.command(b,state,env,False);command+=[str(c.OLD/'conda/engine/bin/python'),'-I','-B',str(script)]
assert '--nv' not in command and env['CUDA_VISIBLE_DEVICES']==''
p=subprocess.Popen(command,env=host,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timed_out=False
try:out,err=p.communicate(timeout=180)
except subprocess.TimeoutExpired:
    timed_out=True;os.killpg(p.pid,signal.SIGTERM)
    try:out,err=p.communicate(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=10)
(d/'stdout.raw').write_bytes(out);(d/'stderr.raw').write_bytes(err)
remaining=ctrl.group_members({p.pid});assert not remaining
proof_path=r/'state/999936/final-qualification-consumer.json'
result=dict(exit=p.returncode,timed_out=timed_out,remaining_owned=remaining,program_sha256=PROGRAM_SHA,qualification_sha256=QSHA,payload_sha256=source['payload_sha256'],command=command,stdout_b64=base64.b64encode(out).decode(),stderr_b64=base64.b64encode(err).decode(),proof=json.loads(proof_path.read_bytes()) if proof_path.exists() else None,epoch=time.time())
c.save(d/'receipt.json',result)
assert c.sha(r/'cpu-validation-complete.json')==QSHA and c.sources(r)==source
print(json.dumps(result))
'''
(D/'intent.json').write_text(json.dumps(dict(qualification_sha256=qsha,program_sha256=hashlib.sha256(program).hexdigest(),CPU_only=True,epoch=time.time()),indent=2)+'\n')
raw=stage.transport().run(remote,230);(D/'remote.raw').write_text(raw,encoding='utf8');r=json.loads(raw)
for key,name in [('stdout_b64','stdout.raw'),('stderr_b64','stderr.raw')]:
    b=base64.b64decode(r.pop(key),validate=True);(D/name).write_bytes(b);r[name.replace('.','_')+'_sha256']=hashlib.sha256(b).hexdigest()
(D/'receipt.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')
assert r['exit']==0 and not r['timed_out'] and not r['remaining_owned'],r
proof=r['proof'];assert proof['passed'] and proof['qualification_sha256']==qsha and proof['script_sha256']==r['program_sha256']
(H/'final-qualification-consumer.json').write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps(dict(passed=True,qualification_sha256=qsha,actual_gateway_and_entry=True,source_and_qualification_unpatched=True,full_ffmpeg_conversion_real=True,model_HTTP_GPU=0)))
