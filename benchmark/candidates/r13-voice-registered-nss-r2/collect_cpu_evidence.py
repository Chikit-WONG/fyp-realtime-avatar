"""Collect this candidate's completed CPU text evidence only; no job export."""
from pathlib import Path
import ast,base64,hashlib,importlib.util,io,json,time,zipfile
H=Path(__file__).resolve().parent
source=hashlib.sha256((H/'voice-source-manifest.json').read_bytes()).hexdigest()
steps=ast.literal_eval(next(n.value for n in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in n.targets)))
assert len(steps)==20
repair=json.loads((H/'cpu-fixture-repair-r1/source-scope-audit.json').read_bytes())
for name,*_ in steps:
 retained=name in repair['retained_passed_steps'];directory='qualification-run-r1' if retained else 'qualification-run-r2'
 r=json.loads((H/directory/f'{name}.json').read_bytes())
 assert r['exit']==0 and r['source_manifest_sha256']==(repair['old_source_manifest_sha256'] if retained else source),name
out=H/'cpu-text-evidence-r1';assert not out.exists()
s=importlib.util.spec_from_file_location('candidate_evidence_stage',H/'stage.py');stage=importlib.util.module_from_spec(s);s.loader.exec_module(stage)
assert stage.ROOT=='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261112-r2'
program='ROOT='+repr(stage.ROOT)+'\nEXPECTED='+repr(source)+'\n'+r'''
from pathlib import Path
import base64,hashlib,io,json,os,subprocess,sys,time,zipfile
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
assert not (r/'payload/job-binding.json').exists() and c.sha(r/'voice-source-manifest.json')==EXPECTED
source=c.sources(r);external=c.external_sources(r)
processes=subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,pgid=,args='],text=True)
active=[line for line in processes.splitlines() if ROOT in line];assert not active,active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R|%b'],text=True);assert not queue.strip(),queue
files=[]
for p in sorted((r/'state').rglob('*')):
    if not p.is_file() or p.is_symlink():continue
    rel=p.relative_to(r)
    if any(part in ('cache','runtime-cache','model-cache','home','private-home','.cache') for part in rel.parts):continue
    if p.suffix not in ('.json','.log','.stdout','.stderr','.txt') and p.name not in ('stdout','stderr'):continue
    b=p.read_bytes();assert len(b)<8000000,(str(rel),len(b));files.append((rel.as_posix(),b))
assert files
buf=io.BytesIO()
with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name,b in files:z.writestr(name,b)
archive=buf.getvalue();assert len(archive)<30000000
manifest={name:dict(bytes=len(b),sha256=hashlib.sha256(b).hexdigest()) for name,b in files}
print(json.dumps(dict(files=manifest,archive_sha256=hashlib.sha256(archive).hexdigest(),archive_bytes=len(archive),data=base64.b64encode(archive).decode(),remote_files_modified=False,source_manifest_sha256=EXPECTED,payload_sha256=source['payload_sha256'],external_sources=external,active_candidate_processes=active,candidate_queue=queue,epoch=time.time())))
'''
result=json.loads(stage.transport().run(program,150));blob=base64.b64decode(result.pop('data'),validate=True)
assert hashlib.sha256(blob).hexdigest()==result['archive_sha256'] and len(blob)==result['archive_bytes']
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    assert len(z.namelist())==len(set(z.namelist())) and set(z.namelist())==set(result['files'])
    for name,row in result['files'].items():
        rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts and ':' not in name
        b=z.read(name);assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']
    out.mkdir()
    (out/'evidence.zip').write_bytes(blob)
    for name in result['files']:
        target=out/name;assert target.resolve().is_relative_to(out.resolve());target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
(out/'manifest.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(passed=True,files=len(result['files']),archive_bytes=len(blob),archive_sha256=result['archive_sha256'],active_processes=0,remote_files_modified=False)))