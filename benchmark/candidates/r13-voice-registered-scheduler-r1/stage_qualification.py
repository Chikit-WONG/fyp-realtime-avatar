"""Prepare or transfer new candidate qualification evidence once. No GPU/lifecycle."""
from pathlib import Path
import argparse,base64,hashlib,importlib.util,json,sys,time
H=Path(__file__).resolve().parent;P=H.parent.parent;ROOT='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r1'
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(path,data):
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(data,f,ensure_ascii=False,indent=2);f.write('\n')
ap=argparse.ArgumentParser();ap.add_argument('--upload',action='store_true');args=ap.parse_args()
auth_path=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1/hpc-upload-authorization-20261111-r1/authorization.json';auth=json.loads(auth_path.read_bytes())
assert auth['authorized'] and auth['continuing_HPC3_task_file_upload_authorization'] and auth['actual_user_message_id']=='01a1caf5-59d0-7de1-80c8-1c6af894edb8'
assert not (H/'job.json').exists() and not (H/'payload/job-binding.json').exists()
sys.path.insert(0,str(H/'payload'));import reference_contract as c
source=c.sources(H);q=c.qualification(H,source);assert json.loads((H/'independent-audit-run-r1/receipt.json').read_bytes())['exit']==0
freeze=json.loads((H/'execution-freeze-manifest.json').read_bytes());assert freeze['execution_frozen'] and freeze['files']==source['files']
files={}
for name,digest in q['evidence'].items():
    b=(H/name).read_bytes();assert sha(b)==digest;files[name]=b
for name in ('cpu-validation-complete.json','independent-audit-run-r1/receipt.json','independent-audit-run-r1/stdout.log','independent-audit-run-r1/stderr.log'):
    files[name]=(H/name).read_bytes()
manifest=dict(schema=1,destination=ROOT,files={n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(files.items())},file_count=len(files),bytes=sum(map(len,files.values())),qualification_sha256=c.sha(H/'cpu-validation-complete.json'),payload_sha256=source['payload_sha256'],source_snapshot_sha256=c.sha(H/'voice-source-manifest.json'),execution_freeze_sha256=c.sha(H/'execution-freeze-manifest.json'),authorization_sha256=sha(auth_path.read_bytes()),media_files=0,GPU_actions=False)
path=H/'qualification-transfer-manifest.json'
if path.exists():assert json.loads(path.read_bytes())==manifest,'Preserve exact prepared package'
else:save(path,manifest)
if not args.upload:
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'}));raise SystemExit(0)
assert not (H/'qualification-transfer-intent.json').exists() and not (H/'qualification-uploaded.json').exists()
save(H/'qualification-transfer-intent.json',dict(manifest_sha256=sha(path.read_bytes()),epoch=time.time(),automatic_retry=False))
program='ROOT='+repr(ROOT)+'\nSOURCE_SHA='+repr(manifest['source_snapshot_sha256'])+'\nQUAL_SHA='+repr(manifest['qualification_sha256'])+'\nEXPECTED='+repr({n:sha(b) for n,b in files.items()})+'\nPAY='+repr({n:base64.b64encode(b).decode() for n,b in files.items()})+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
os.umask(0o077);r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c,slurm_access
assert c.sha(r/'voice-source-manifest.json')==SOURCE_SHA and not (r/'payload/job-binding.json').exists() and not (r/'cpu-validation-complete.json').exists()
source=c.sources(r);c.external_sources(r);slurm_access.verify(r)
active=[line for line in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True).splitlines() if ROOT in line];assert not active,active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R'],text=True);assert not queue.strip()
created=[];existing=[];actual={}
order=sorted(set(PAY)-{'cpu-validation-complete.json'})+['cpu-validation-complete.json']
for name in order:
    rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
    p=r/rel;assert p.resolve().is_relative_to(r) and not p.is_symlink()
    b=base64.b64decode(PAY[name],validate=True);assert hashlib.sha256(b).hexdigest()==EXPECTED[name]
    if p.exists():assert p.read_bytes()==b,name;existing.append(name)
    else:
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(b)
        created.append(name)
    actual[name]=c.sha(p)
q=c.qualification(r,source);assert c.sha(r/'cpu-validation-complete.json')==QUAL_SHA and actual==EXPECTED
print(json.dumps(dict(passed=True,qualification_sha256=QUAL_SHA,payload_sha256=source['payload_sha256'],files=actual,created=created,existing_exact=existing,active_processes=active,candidate_queue=queue,GPU_actions=False,epoch=time.time())))
'''
sp=importlib.util.spec_from_file_location('qualified_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
try:
    raw=stage.transport().run(program,180)
    with (H/'qualification-uploaded.raw').open('x',encoding='utf8') as f:f.write(raw)
    remote=json.loads(raw);assert remote['passed'] and remote['qualification_sha256']==manifest['qualification_sha256']
    save(H/'qualification-uploaded.json',dict(passed=True,manifest_sha256=sha(path.read_bytes()),remote=remote,epoch=time.time()))
    print(json.dumps(dict(passed=True,files=len(files),bytes=manifest['bytes'],qualification_sha256=manifest['qualification_sha256'],GPU_actions=False)))
except BaseException as e:
    save(H/'qualification-transfer-error.json',dict(error=repr(e),remote_state_requires_readonly_inspection=True,automatic_retry=False,epoch=time.time()));raise