from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,sys,time
F=Path(__file__).resolve().parent;P=F.parent.parent
sys.path.insert(0,str(F/'payload'));import reference_contract as c
source=c.sources(F);audit=c.read(F/'independent-final-audit.json');assert audit['passed'] and audit['payload_sha256']==source['payload_sha256']
evidence=dict(audit['evidence'])
for name in ['independent-final-audit.json','audit_full_qualification.py','semantic-qualification.json']:
 evidence[name]=c.sha(F/name)
for name,digest in evidence.items():assert c.sha(F/name)==digest
q=dict(schema=1,passed=True,gpu_used=False,phase='full_avatar',gpus=3,max_seconds=7200,deployment=c.ROOT.as_posix(),payload_sha256=source['payload_sha256'],checks=audit['checks'],evidence=evidence,actual_compute_node_and_model_checks_pending=True,execution_allowed=False)
c.save(F/'cpu-validation-complete.json',q);c.qualification(F,source)
freeze=dict(schema=1,kind='EXECUTION_FREEZE_MANIFEST',execution_frozen=True,execution_allowed=False,CPU_input_manifest='full-source-manifest.json',CPU_input_manifest_sha256=c.sha(F/'full-source-manifest.json'),payload_sha256=source['payload_sha256'],files=source['files'],qualification_sha256=c.sha(F/'cpu-validation-complete.json'),independent_audit_sha256=c.sha(F/'independent-final-audit.json'),epoch=time.time())
c.save(F/'execution-freeze-manifest.json',freeze);c.execution_freeze(F,source)
out=F/'qualification-transfer-r1';out.mkdir()
names=set(evidence)|{'cpu-validation-complete.json','execution-freeze-manifest.json'}
files={name:dict(bytes=(F/name).stat().st_size,sha256=c.sha(F/name),base64=base64.b64encode((F/name).read_bytes()).decode()) for name in sorted(names)}
program='ROOT='+repr(c.ROOT.as_posix())+'\nFILES='+repr(files)+'\n'+r'''
from pathlib import Path
import base64,hashlib,json,os,sys,time
r=Path(ROOT);assert not (r/'payload/job-binding.json').exists() and not (r/'execution-freeze-manifest.json').exists() and not (r/'cpu-validation-complete.json').exists()
for d in Path('/proc').iterdir():
 if not d.name.isdecimal() or int(d.name) in (os.getpid(),os.getppid()):continue
 try:
  if d.stat().st_uid==os.getuid():assert ROOT.encode() not in (d/'cmdline').read_bytes(),d.name
 except (OSError,PermissionError):pass
for name,row in FILES.items():
 p=r/name;assert not p.is_symlink() and p.resolve().is_relative_to(r)
 if p.exists():assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],name
added=[]
for name,row in FILES.items():
 p=r/name
 if not p.exists():
  raw=base64.b64decode(row['base64']);assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb') as f:f.write(raw)
  added.append(name)
sys.path.insert(0,str(r/'payload'));import reference_contract as c,demo_assets,reference_ops
source=c.sources(r);q=c.qualification(r,source);c.execution_freeze(r,source);assets=demo_assets.verify(r)
idle=reference_ops.idle()
account=subprocess=None
import subprocess
a=subprocess.run(['sacct','-n','-P','-X','-u','ckwong627','-S','2026-11-16T00:00:00','--name='+c.JOB_NAME,'--format=JobIDRaw,JobName%100,State%40'],capture_output=True,timeout=30)
assert a.returncode==0 and not a.stdout.strip()
print(json.dumps(dict(passed=True,verified_files=len(FILES),added_files=len(added),unchanged_files=len(FILES)-len(added),bytes=sum(x['bytes'] for x in FILES.values()),payload_sha256=source['payload_sha256'],qualification_sha256=c.sha(r/'cpu-validation-complete.json'),execution_freeze_sha256=c.sha(r/'execution-freeze-manifest.json'),source_files=len(source['files']),private_inputs_verified=len(assets['copy_files']),idle=idle,accounting=dict(command=a.args,exit=a.returncode,stdout=a.stdout.decode(),stderr=a.stderr.decode()),actual_job_submitted=False,epoch=time.time())))
'''
compile(program,'qualification-transfer.py','exec');(out/'remote-program.py').write_bytes(program.encode())
spec=importlib.util.spec_from_file_location('transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
run=subprocess.run([*m.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=180)
(out/'stdout.raw').write_bytes(run.stdout);(out/'stderr.raw').write_bytes(run.stderr);assert run.returncode==0,run.stderr.decode(errors='replace')[-2000:]
result=json.loads(run.stdout);assert result['qualification_sha256']==c.sha(F/'cpu-validation-complete.json') and result['execution_freeze_sha256']==c.sha(F/'execution-freeze-manifest.json')
c.save(F/'qualification-uploaded.json',result)
print(json.dumps(result))
