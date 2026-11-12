"""Inspect or stage the exact new CPU package once; never submit or run a model."""
from pathlib import Path
import argparse,base64,hashlib,importlib.util,json,os,stat,time
H=Path(__file__).resolve().parent
P=H.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r1'
EXPECTED_PAYLOAD='241955e25916cfff7fa333c7060005fe0baad725f6f746d44dfaf00b0dd476ab'
AUTH=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1/hpc-upload-authorization-20261111-r1/authorization.json'
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(value):return sha(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode())
def save(path,value):
    with path.open('x',encoding='utf8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
def inspect(expected):
    raw=(H/'cpu-transfer-manifest.json').read_bytes();assert sha(raw)==expected,'reviewed manifest SHA differs'
    plan=json.loads(raw);auth=json.loads(AUTH.read_bytes())
    assert auth['authorized'] is True and auth['continuing_HPC3_task_file_upload_authorization'] is True
    assert auth['actual_user_message_id']=='01a1caf5-59d0-7de1-80c8-1c6af894edb8'
    assert plan['destination']==ROOT=='/data/user/ckwong627/workdir/fyp-'+H.name
    assert plan['execution_allowed'] is False and plan['GPU_submission'] is False
    assert not any((H/name).exists() for name in ('job.json','payload/job-binding.json','cpu-validation-complete.json','reservation.json','qualification-source-staged.json'))
    assert H.resolve()==H and not H.is_symlink()
    data={}
    for name,row in plan['files'].items():
        rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts and ':' not in name and '\\' not in name
        assert name=='voice-source-manifest.json' or name.startswith(('payload/','revisions/'))
        target=H/rel;assert target.resolve().is_relative_to(H)
        for part in (target,*target.parents):
            st=part.lstat();assert not stat.S_ISLNK(st.st_mode) and not getattr(st,'st_file_attributes',0)&0x400
        value=target.read_bytes();assert len(value)==row['bytes'] and sha(value)==row['sha256'],name
        data[name]=value
    assert len(data)==plan['file_count']==232 and sum(map(len,data.values()))==plan['bytes']==9460575
    manifest=json.loads(data['voice-source-manifest.json'])
    assert manifest['execution_frozen'] is False and manifest['execution_allowed'] is False
    assert manifest['payload_sha256']==canonical(manifest['files'])==EXPECTED_PAYLOAD
    assert set(data)==set(manifest['files'])|{'voice-source-manifest.json'}
    assert all(sha(data[n])==digest for n,digest in manifest['files'].items())
    return plan,data,dict(manifest_sha256=expected,payload_sha256=EXPECTED_PAYLOAD,authorization_sha256=sha(AUTH.read_bytes()),
        destination=ROOT,files=len(data),bytes=sum(map(len,data.values())),full_qualification=False,execution_allowed=False)

def upload(expected):
    plan,data,proof=inspect(expected)
    assert not (H/'cpu-stage-intent.json').exists(),'Prior transfer intent exists; inspect actual remote state before any recovery'
    save(H/'cpu-stage-intent.json',dict(proof,epoch=time.time(),scope='single new-root CPU source transfer; no GPU or qualification execution'))
    program='ROOT='+repr(ROOT)+'\nEXPECTED='+repr({n:sha(b) for n,b in data.items()})+'\nPAY='+repr({n:base64.b64encode(b).decode('ascii') for n,b in data.items()})+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
os.umask(0o077)
r=Path(ROOT);assert r.resolve()==r and r.parent.is_dir() and not r.exists(),'New independent root must be absent'
q=subprocess.run(['squeue','-h','-u','ckwong627','--name=fyp-r13-voice-reg-sched','-o','%i %j'],capture_output=True,text=True,timeout=20)
assert q.returncode==0 and not q.stdout.strip(),'Independent candidate line is not empty'
r.mkdir()
for name in ('payload','state','logs','private-home','private-cache','private-model-cache','private-voice-cache','private-runtime-cache'):(r/name).mkdir()
actual={}
for name,encoded in PAY.items():
    rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
    target=r/rel;assert target.resolve().is_relative_to(r) and not target.is_symlink()
    target.parent.mkdir(parents=True,exist_ok=True)
    raw=base64.b64decode(encoded,validate=True);assert hashlib.sha256(raw).hexdigest()==EXPECTED[name]
    with target.open('xb') as f:f.write(raw)
    actual[name]=hashlib.sha256(target.read_bytes()).hexdigest()
assert actual==EXPECTED
(r/'payload/slurm-client/scontrol').chmod(0o700)
sys.path.insert(0,str(r/'payload'))
import reference_contract as c,slurm_access,window_protocol
assert c.ROOT==r and not (r/'payload/job-binding.json').exists() and not (r/'cpu-validation-complete.json').exists()
source=c.sources(r);external=c.external_sources(r);mounts=slurm_access.verify(r)
revisions={label:window_protocol.revision(r/'revisions',label,False)[1] for label in ('AX','AY')}
proof=dict(passed=True,files=actual,payload_sha256=source['payload_sha256'],external_source_count=len(external),
    scheduler_readonly_mounts=mounts,revision_digests=revisions,queue_query=dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr),
    new_GPU_job=False,CPU_checks_executed=False,full_qualification=False,execution_frozen=False,epoch=time.time())
with (r/'cpu-source-upload.json').open('x',encoding='utf8') as f:json.dump(proof,f,indent=2);f.write('\n')
print(json.dumps(proof))
'''
    spec=importlib.util.spec_from_file_location('authorized_hpc_transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py')
    transport=importlib.util.module_from_spec(spec);spec.loader.exec_module(transport)
    try:
        raw=transport.run(program,150)
        with (H/'cpu-stage.raw').open('x',encoding='utf8') as f:f.write(raw)
        remote=json.loads(raw)
        assert remote['passed'] and remote['files']=={n:sha(b) for n,b in data.items()}
        assert remote['payload_sha256']==EXPECTED_PAYLOAD
        save(H/'qualification-source-staged.json',dict(proof,remote=remote,epoch=time.time()))
        return dict(proof,staged=True,CPU_checks_executed=False)
    except BaseException as exc:
        save(H/'cpu-stage-error.json',dict(error_type=type(exc).__name__,error=str(exc),intent_preserved=True,
            automatic_retry=False,remote_state_unknown_requires_readonly_inspection=True,epoch=time.time()))
        raise

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--expected-manifest-sha256',required=True);ap.add_argument('--upload',action='store_true');args=ap.parse_args()
    if args.upload:result=upload(args.expected_manifest_sha256)
    else:result=dict(inspect(args.expected_manifest_sha256)[2],inspection_only=True,remote_calls=0)
    print(json.dumps(result))
if __name__=='__main__':main()