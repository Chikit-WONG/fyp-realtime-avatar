from pathlib import Path
import base64,hashlib,importlib.util,json,time
H=Path(__file__).resolve().parent;D=H/'qualification-transfer-recovery-r1';D.mkdir(exist_ok=False);B=D/'originals';B.mkdir()
sha=lambda b:hashlib.sha256(b).hexdigest()
for name in ('stage_qualification.py','qualification-transfer-manifest.json','qualification-transfer-intent.json','qualification-transfer-error.json','cpu-validation-complete.json'):
    (B/name).write_bytes((H/name).read_bytes())
(D/'initial-tool-failure.txt').write_text('Tool chunk5fbf5a, exit1. remote_transport raised RuntimeError from remote <stdin> line19: AssertionError: revisions/AX/qualified.json. No automatic retry.\n',encoding='utf8')
manifest=json.loads((H/'qualification-transfer-manifest.json').read_bytes());sp=importlib.util.spec_from_file_location('recovery_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
program='ROOT='+repr(stage.ROOT)+'\nEXPECTED='+repr(manifest['files'])+'\n'+r'''
from pathlib import Path
import base64,hashlib,json,os,subprocess,sys,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
source=c.sources(r);assert not (r/'payload/job-binding.json').exists()
active=[s for s in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True).splitlines() if ROOT in s];assert not active,active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R'],text=True);assert not queue.strip()
rows={}
for name,row in EXPECTED.items():
    p=r/name
    if not p.exists():rows[name]=dict(exists=False);continue
    assert not p.is_symlink();b=p.read_bytes();digest=hashlib.sha256(b).hexdigest();same=digest==row['sha256']
    rows[name]=dict(exists=True,sha256=digest,bytes=len(b),expected_sha256=row['sha256'],same=same)
    if not same:rows[name]['original_base64']=base64.b64encode(b).decode()
print(json.dumps(dict(rows=rows,source_payload_sha256=source['payload_sha256'],source_manifest_sha256=c.sha(r/'voice-source-manifest.json'),qualification_exists=(r/'cpu-validation-complete.json').exists(),active_processes=active,queue=queue,remote_changes=False,epoch=time.time())))
'''
raw=stage.transport().run(program,90);(D/'inspection.raw').write_text(raw,encoding='utf8');result=json.loads(raw);comparisons=[]
for name,row in result['rows'].items():
    if row.get('exists') and not row['same']:
        b=base64.b64decode(row.pop('original_base64'),validate=True);assert sha(b)==row['sha256'];dst=B/'remote'/name;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(b);local=(H/name).read_bytes();localdst=B/'local'/name;localdst.parent.mkdir(parents=True,exist_ok=True);localdst.write_bytes(local)
        comparisons.append(dict(path=name,remote_sha256=sha(b),local_sha256=sha(local),remote_bytes=len(b),local_bytes=len(local),JSON_equal=json.loads(b)==json.loads(local),LF_normalization_only=b.replace(b'\r\n',b'\n')==local.replace(b'\r\n',b'\n')))
(D/'inspection.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8');(D/'comparisons.json').write_text(json.dumps(comparisons,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(existing_exact=sum(r.get('same',False) for r in result['rows'].values()),missing=sum(not r['exists'] for r in result['rows'].values()),different=comparisons,qualification_exists=result['qualification_exists'],active_processes=result['active_processes'],remote_changes=False)))