"""Verify all source bytes and add only missing qualification-side files."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,time
F=Path(__file__).resolve().parent;P=F.parent.parent;ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-complete-20261117-r1'
out=F/'qualification-source-stage-r1';out.mkdir()
manifest=json.loads((F/'full-source-manifest.json').read_bytes())
files={n:dict(bytes=(F/n).stat().st_size,sha256=d) for n,d in manifest['files'].items()}
files['full-source-manifest.json']=dict(bytes=(F/'full-source-manifest.json').stat().st_size,sha256=hashlib.sha256((F/'full-source-manifest.json').read_bytes()).hexdigest())
spec=importlib.util.spec_from_file_location('transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
prefix='ROOT='+repr(ROOT)+'\nFILES='+repr(files)+'\n'
check=r'''
from pathlib import Path
import base64,hashlib,json,os,time
r=Path(ROOT);assert r.resolve()==r and r.stat().st_uid==os.getuid()
assert not (r/'payload/job-binding.json').exists() and not (r/'execution-freeze-manifest.json').exists()
for d in Path('/proc').iterdir():
 if not d.name.isdecimal() or int(d.name) in (os.getpid(),os.getppid()):continue
 try:
  if d.stat().st_uid==os.getuid():assert ROOT.encode() not in (d/'cmdline').read_bytes(),d.name
 except (OSError,PermissionError):pass
missing=[]
for name,row in FILES.items():
 p=r/name;assert p.resolve().is_relative_to(r) and not p.is_symlink()
 if not p.exists():missing.append(name);continue
 raw=p.read_bytes();assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],name
'''
def execute(label,program):
 (out/(label+'.py')).write_bytes(program.encode());run=subprocess.run([*m.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=120)
 (out/(label+'.stdout.raw')).write_bytes(run.stdout);(out/(label+'.stderr.raw')).write_bytes(run.stderr)
 assert run.returncode==0,run.stderr.decode(errors='replace')[-2000:];return json.loads(run.stdout)
before=execute('before',prefix+check+'print(json.dumps(dict(missing=missing,existing=len(FILES)-len(missing))))\n')
data={n:base64.b64encode((F/n).read_bytes()).decode() for n in before['missing']}
body=r'''
assert set(missing)==set(DATA)
for name,encoded in DATA.items():
 p=r/name;p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write(base64.b64decode(encoded))
for name,row in FILES.items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==row['sha256'],name
(r/'logs').mkdir(exist_ok=True)
print(json.dumps(dict(passed=True,verified_files=len(FILES),added_files=list(DATA),unchanged_existing_files=len(FILES)-len(DATA),bytes_added=sum(FILES[n]['bytes'] for n in DATA),source_manifest_sha256=FILES['full-source-manifest.json']['sha256'],execution_frozen=False,epoch=time.time())))
'''
result=execute('transfer',prefix+'DATA='+repr(data)+'\n'+check+body)
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
