"""Prepare source inventory and exact once-only CPU upload; no old qualification reused."""
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys,time
H=Path(__file__).resolve().parent;P=H.parent.parent;A=P/'deployment/r13-voice-registered-audition-20261112-r2'
sha=lambda b:hashlib.sha256(b).hexdigest()
canonical=lambda x:sha(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode())
def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as f:json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n')
# Keep source preparation checks and failures separate from full Linux qualification.
D=H/'local-schema-r2';D.mkdir(exist_ok=False)
run=subprocess.run([sys.executable,'-X','utf8','-I','-B',str(H/'payload/qualification_schema_probe.py')],capture_output=True)
(D/'stdout.raw').write_bytes(run.stdout);(D/'stderr.raw').write_bytes(run.stderr)
save(D/'receipt.json',dict(exit=run.returncode,source_sha256=sha((H/'payload/reference_contract.py').read_bytes()),stdout_sha256=sha(run.stdout),stderr_sha256=sha(run.stderr),not_full_qualification=True))
assert run.returncode==0,run.stderr.decode(errors='replace')
# The initial repaired-driver suffix is historical; this candidate has one fresh run.
p=H/'check_startup_cpu.py';text=p.read_text(encoding='utf-8').replace("args.case+'-r2.json'","args.case+'.json'")
p.write_text(text,encoding='utf-8',newline='\n')
# Add a real CPU-container schema check to the registered checks, using existing bounded cleanup.
p=H/'check_registered.py';tree=ast.parse(p.read_bytes())
assignment=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='code' for t in n.targets))
# The existing code expression is a prefix plus a literal. Extend only the literal command program.
text=p.read_text(encoding='utf-8');needle="run(\\'registered-contract-27\\',[python,\\'-I\\',\\'-B\\',str(P/\\'test_registered_contract.py\\')])"
assert text.count(needle)==1
text=text.replace(needle,needle+"\\nrun(\\'qualification-schema-11\\',[python,\\'-I\\',\\'-B\\',str(P/\\'qualification_schema_probe.py\\')])")
p.write_text(text,encoding='utf-8',newline='\n')
# Fresh local controller/lifecycle tests happen before a source snapshot exists.
for name,args in [('controller',['tests/test_scheduler_controller_local.py','--case','nss-r1']),('lifecycle',['tests/test_lifecycle_local.py'])]:
    out=H/('local-'+name+'-run-r1');out.mkdir(exist_ok=False)
    cmd=[sys.executable,'-X','utf8','-I','-B',str(H/args[0]),*args[1:]]
    r=subprocess.run(cmd,capture_output=True)
    (out/'stdout.raw').write_bytes(r.stdout);(out/'stderr.raw').write_bytes(r.stderr)
    save(out/'receipt.json',dict(command=cmd,exit=r.returncode,stdout_sha256=sha(r.stdout),stderr_sha256=sha(r.stderr)))
    assert r.returncode==0,(name,r.stderr.decode(errors='replace'),r.stdout.decode(errors='replace'))
# Derived payload inventory binds changed local source bytes; external/model entries unchanged.
mp=H/'payload/payload-manifest.json';rows=json.loads(mp.read_bytes());prefix='../fyp-'+H.name+'/payload/'
existing=set()
for row in rows:
    if row['path'].startswith(prefix):
        name=row['path'][len(prefix):];f=H/'payload'/name;row.update(bytes=f.stat().st_size,sha256=sha(f.read_bytes()));existing.add(name)
for name in ('qualification_schema_probe.py','qualification-schema-reference.json'):
    assert name not in existing;f=H/'payload'/name;rows.append(dict(path=prefix+name,bytes=f.stat().st_size,sha256=sha(f.read_bytes())))
mp.write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
source={p.relative_to(H).as_posix():sha(p.read_bytes()) for d in ('payload','revisions') for p in sorted((H/d).rglob('*')) if p.is_file()}
for name in source:
    if name.endswith('.py'):compile((H/name).read_bytes(),name,'exec',dont_inherit=True)
manifest=dict(schema=1,kind='CPU_CANDIDATE_SOURCE_SNAPSHOT',execution_frozen=False,execution_allowed=False,files=source,payload_sha256=canonical(source))
save(H/'voice-source-manifest.json',manifest)
files={name:dict(bytes=(H/name).stat().st_size,sha256=d) for name,d in source.items()}
files['voice-source-manifest.json']=dict(bytes=(H/'voice-source-manifest.json').stat().st_size,sha256=sha((H/'voice-source-manifest.json').read_bytes()))
steps=ast.literal_eval(next(n.value for n in ast.parse((H/'run-cpu-qualification.py').read_bytes()).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='steps' for t in n.targets)))
plan=dict(schema=1,kind='NEW_INDEPENDENT_CPU_SOURCE_PACKAGE',destination='/data/user/ckwong627/workdir/fyp-'+H.name,
    authorization='deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1/hpc-upload-authorization-20261111-r1/authorization.json',
    continuing_authorization_message='01a1caf5-59d0-7de1-80c8-1c6af894edb8',files=files,file_count=len(files),bytes=sum(r['bytes'] for r in files.values()),
    original_reference_and_fixture_assets_preserved=True,credentials_included=False,execution_allowed=False,GPU_submission=False,CPU_steps=steps,full_qualification=False,epoch=time.time())
save(H/'cpu-transfer-manifest.json',plan)
u=(A/'stage_cpu_source_package.py').read_text(encoding='utf-8').replace(A.name,H.name).replace('fyp-r13-voice-reg-nss','fyp-r13-voice-reg-q3')
u=re.sub(r"EXPECTED_PAYLOAD='[a-f0-9]{64}'",'EXPECTED_PAYLOAD='+repr(manifest['payload_sha256']),u)
u=u.replace("==234 and sum(map(len,data.values()))==plan['bytes']==9470481","=="+str(len(files))+" and sum(map(len,data.values()))==plan['bytes']=="+str(plan['bytes']))
assert '9470481' not in u
(H/'stage_cpu_source_package.py').write_text(u,encoding='utf-8',newline='\n');compile(u,str(H/'stage_cpu_source_package.py'),'exec')
print(json.dumps(dict(source_files=len(source),bytes=plan['bytes'],payload_sha256=manifest['payload_sha256'],transfer_manifest_sha256=sha((H/'cpu-transfer-manifest.json').read_bytes()),CPU_steps=len(steps),schema_check_added_to_registered_step=True)))
