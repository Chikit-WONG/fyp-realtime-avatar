"""Recover only missing qualification files; preserve original remote LF evidence."""
from pathlib import Path
import argparse,base64,copy,hashlib,importlib.util,json,sys,time
H=Path(__file__).resolve().parent;D=H/'qualification-transfer-recovery-r1';ROOT='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r1'
sha=lambda b:hashlib.sha256(b).hexdigest()
def save(p,v):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
ap=argparse.ArgumentParser();ap.add_argument('--upload',action='store_true');args=ap.parse_args()
sys.path.insert(0,str(H/'payload'));import reference_contract as c
proofdir=H/'qualification-transport-proof-r1'
if not args.upload:
    assert not proofdir.exists();oldqraw=(H/'cpu-validation-complete.json').read_bytes();oldq=json.loads(oldqraw)
    assert oldqraw==(D/'originals/cpu-validation-complete.json').read_bytes() and sha(oldqraw)=='e296673287db678fe7aa89ba4ee6a7e994350c8fcdfdbff5a237a700acf91b19'
    c.qualification(H,c.sources(H));inspect=json.loads((D/'inspection.json').read_bytes());assert not inspect['qualification_exists'] and not inspect['active_processes'] and not inspect['queue']
    rows=json.loads((D/'comparisons.json').read_bytes());assert {x['path'] for x in rows}=={'revisions/AX/qualified.json','revisions/AY/qualified.json'}
    for x in rows:
        assert x['JSON_equal'] and x['LF_normalization_only'];p=H/x['path'];remote=(D/'originals/remote'/x['path']).read_bytes();local=p.read_bytes()
        assert sha(remote)==x['remote_sha256'] and sha(local)==x['local_sha256'] and oldq['evidence'][x['path']]==sha(local)
        assert json.loads(remote)==json.loads(local) and remote.replace(b'\r\n',b'\n')==local.replace(b'\r\n',b'\n')
    proofdir.mkdir();(proofdir/'qualification-before.json').write_bytes(oldqraw);q=copy.deepcopy(oldq)
    for x in rows:
        label=x['path'].split('/')[1];remote=(D/'originals/remote'/x['path']).read_bytes();local=(H/x['path']).read_bytes()
        (proofdir/(label+'-original-LF.json')).write_bytes(remote);(proofdir/(label+'-local-derived-CRLF.json')).write_bytes(local)
        (H/x['path']).write_bytes(remote);q['evidence'][x['path']]=sha(remote)
    bridge=dict(passed=True,original_qualification_sha256=sha(oldqraw),scope='Only two local platform-derived qualification JSON line endings rebound to the already-existing remote LF originals; no remote original overwritten.',rows=rows,JSON_values_unchanged=True,all_19_CPU_results_unchanged=True,runtime_payload_sha256=c.sources(H)['payload_sha256'],execution_freeze_sha256=c.sha(H/'execution-freeze-manifest.json'),old_audit_receipt_sha256=c.sha(H/'independent-final-audit.json'),full_CPU_checks_repeated=False,new_GPU_jobs=0,epoch=time.time())
    save(proofdir/'byte-proof.json',bridge)
    for p in proofdir.iterdir():q['evidence'][p.relative_to(H).as_posix()]=c.sha(p)
    q['qualification_text_transport_proof']='qualification-transport-proof-r1/byte-proof.json'
    with (H/'cpu-validation-complete.json').open('w',encoding='utf8',newline='\n') as f:json.dump(q,f,ensure_ascii=False,indent=2);f.write('\n')
    c.qualification(H,c.sources(H))
    data={n:(H/n).read_bytes() for n in q['evidence']}
    for n in ('cpu-validation-complete.json','independent-audit-run-r1/receipt.json','independent-audit-run-r1/stdout.log','independent-audit-run-r1/stderr.log'):data[n]=(H/n).read_bytes()
    manifest=dict(destination=ROOT,files={n:dict(bytes=len(b),sha256=sha(b)) for n,b in sorted(data.items())},file_count=len(data),bytes=sum(map(len,data.values())),qualification_sha256=c.sha(H/'cpu-validation-complete.json'),original_qualification_sha256=sha(oldqraw),source_manifest_sha256=c.sha(H/'voice-source-manifest.json'),payload_sha256=c.sources(H)['payload_sha256'],remote_originals_to_overwrite=0,new_GPU_jobs=0)
    save(D/'recovery-manifest.json',manifest);print(json.dumps({k:v for k,v in manifest.items() if k!='files'}));raise SystemExit(0)
manifest=json.loads((D/'recovery-manifest.json').read_bytes());assert manifest['destination']==ROOT and not (D/'recovery-intent.json').exists();c.qualification(H,c.sources(H))
data={n:(H/n).read_bytes() for n in manifest['files']}
assert all(sha(b)==manifest['files'][n]['sha256'] and len(b)==manifest['files'][n]['bytes'] for n,b in data.items())
save(D/'recovery-intent.json',dict(manifest_sha256=c.sha(D/'recovery-manifest.json'),epoch=time.time(),automatic_retry=False))
program='ROOT='+repr(ROOT)+'\nSOURCE_SHA='+repr(manifest['source_manifest_sha256'])+'\nQUAL_SHA='+repr(manifest['qualification_sha256'])+'\nEXPECTED='+repr({n:sha(b) for n,b in data.items()})+'\nPAY='+repr({n:base64.b64encode(b).decode() for n,b in data.items()})+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
os.umask(0o077);r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
assert c.sha(r/'voice-source-manifest.json')==SOURCE_SHA and not (r/'payload/job-binding.json').exists() and not (r/'cpu-validation-complete.json').exists()
source=c.sources(r);c.external_sources(r)
active=[s for s in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True).splitlines() if ROOT in s];assert not active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R'],text=True);assert not queue.strip()
# Inspect the complete recovery set before creating a single file.
for name,digest in EXPECTED.items():
    p=r/name;assert not Path(name).is_absolute() and '..' not in Path(name).parts and p.resolve().is_relative_to(r) and not p.is_symlink()
    if p.exists():assert c.sha(p)==digest,name
created=[];preserved=[]
for name in sorted(set(PAY)-{'cpu-validation-complete.json'})+['cpu-validation-complete.json']:
    p=r/name;b=base64.b64decode(PAY[name],validate=True);assert hashlib.sha256(b).hexdigest()==EXPECTED[name]
    if p.exists():preserved.append(name);continue
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:f.write(b)
    created.append(name)
q=c.qualification(r,source);assert c.sha(r/'cpu-validation-complete.json')==QUAL_SHA
print(json.dumps(dict(passed=True,qualification_sha256=QUAL_SHA,payload_sha256=source['payload_sha256'],created=created,preserved_exact=preserved,files={n:c.sha(r/n) for n in EXPECTED},remote_existing_files_overwritten=0,active_processes=active,queue=queue,epoch=time.time())))
'''
sp=importlib.util.spec_from_file_location('recovery_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
try:
    raw=stage.transport().run(program,180);(D/'recovery.raw').write_text(raw,encoding='utf8');result=json.loads(raw);assert result['passed'] and result['qualification_sha256']==manifest['qualification_sha256'];save(D/'complete.json',result);save(H/'qualification-uploaded.json',dict(passed=True,remote=result,recovery='qualification-transfer-recovery-r1/complete.json',manifest_sha256=c.sha(D/'recovery-manifest.json'),epoch=time.time()));print(json.dumps(dict(passed=True,created=len(result['created']),preserved=len(result['preserved_exact']),qualification_sha256=result['qualification_sha256'],remote_files_overwritten=0,new_GPU_jobs=0)))
except BaseException as e:save(D/'recovery-error.json',dict(error=repr(e),no_automatic_retry=True,epoch=time.time()));raise