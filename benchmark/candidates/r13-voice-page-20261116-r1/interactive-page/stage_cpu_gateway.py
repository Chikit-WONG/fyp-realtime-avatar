"""Fresh independent CPU gateway snapshot; no GPU, model service or Slurm job."""
from pathlib import Path
import ast,base64,hashlib,importlib.util,io,json,sys,time,zipfile
N=Path(__file__).resolve().parent;P=N.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-voice-interactive-20261116-r1/cpu-gateway-r1'
R='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261116-r3'
D=N/'validation/gateway-r1';D.mkdir(exist_ok=False)
def sha(b):return hashlib.sha256(b).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
# The public protocol now announces preparation before hello. Busy responses
# still arrive first; internal platform hello ordering remains unchanged.
test=N/'app/engine/tests/test_gateway.py';raw=test.read_bytes();(D/'test_gateway.before.py').write_bytes(raw)
text=raw.decode('utf8');lines=text.splitlines(keepends=True);insertions=[]
for node in ast.walk(ast.parse(text)):
    if not isinstance(node,ast.With):continue
    for item in node.items:
        call=item.context_expr
        if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Attribute) and call.func.attr=='websocket_connect' and call.args and isinstance(call.args[0],ast.Constant) and str(call.args[0].value).startswith('/ws') and isinstance(item.optional_vars,ast.Name)):continue
        first=node.body[0];segment=ast.get_source_segment(text,first)
        if 'busy' in segment:continue
        line=lines[first.lineno-1];indent=line[:len(line)-len(line.lstrip())]
        insertions.append((first.lineno-1,indent+"assert "+item.optional_vars.id+".receive_json()['type'] == 'preparing'\n"))
assert len(insertions)==11,len(insertions)
for index,line in sorted(insertions,reverse=True):lines.insert(index,line)
test.write_bytes(''.join(lines).encode('utf8'))
save(D/'test-protocol-update.json',dict(before_sha256=sha(raw),after_sha256=sha(test.read_bytes()),public_preparing_assertions=len(insertions),internal_protocol_unchanged=True))
files={}
for f in sorted((N/'app').rglob('*')):
    if not f.is_file() or any(part in ('__pycache__','.pytest_cache','node_modules') for part in f.parts) or f.suffix=='.pyc':continue
    assert not f.is_symlink();files[f.relative_to(N/'app').as_posix()]=f.read_bytes()
manifest={n:dict(bytes=len(b),sha256=sha(b)) for n,b in files.items()}
save(D/'source-manifest.json',dict(scope='CPU integration snapshot only',files=manifest,GPU_used=False))
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
    for n,v in files.items():z.writestr(n,v)
archive=b.getvalue();(D/'source.zip').write_bytes(archive)
program='ROOT='+repr(ROOT)+'\nARCHIVE='+repr(base64.b64encode(archive).decode())+'\nEXPECTED='+repr(manifest)+'\n'+r'''
from pathlib import Path
import base64,hashlib,io,json,os,zipfile
os.umask(0o077);r=Path(ROOT)
assert r.resolve()==r and r.is_relative_to(Path('/data/user/ckwong627/workdir')) and not r.exists()
r.mkdir(parents=True);(r/'app').mkdir();(r/'state').mkdir()
for name in ('cache','runtime-cache','model-cache','home','assets','images','voices'):(r/'state'/name).mkdir()
with zipfile.ZipFile(io.BytesIO(base64.b64decode(ARCHIVE))) as z:
    assert set(z.namelist())==set(EXPECTED) and len(z.namelist())==len(EXPECTED)
    for name,row in EXPECTED.items():
        p=r/'app'/name;assert p.resolve().is_relative_to(r/'app')
        raw=z.read(name);assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
        p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as f:f.write(raw)
    actual={n:dict(bytes=(r/'app'/n).stat().st_size,sha256=hashlib.sha256((r/'app'/n).read_bytes()).hexdigest()) for n in EXPECTED}
assert actual==EXPECTED
print(json.dumps(dict(passed=True,files=actual,GPU_used=False,models_loaded=False)))
'''
auth=json.loads((P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1/hpc-upload-authorization-20261111-r1/authorization.json').read_bytes())
assert auth['authorized'] and auth['continuing_HPC3_task_file_upload_authorization']
sp=importlib.util.spec_from_file_location('cpu_gateway_upload',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
save(D/'intent.json',dict(destination=ROOT,files=len(files),bytes=sum(map(len,files.values())),archive_sha256=sha(archive),authorization=auth['actual_user_message_id'],no_GPU=True,epoch=time.time()))
remote=m.run(program,180);(D/'upload.raw').write_text(remote,encoding='utf8');proof=json.loads(remote);assert proof['passed'] and proof['files']==manifest
save(D/'uploaded.json',dict(passed=True,destination=ROOT,files=len(files),bytes=sum(map(len,files.values())),manifest_sha256=sha((D/'source-manifest.json').read_bytes()),epoch=time.time()))
print(json.dumps(dict(staged=True,files=len(files),CPU_only=True)))
