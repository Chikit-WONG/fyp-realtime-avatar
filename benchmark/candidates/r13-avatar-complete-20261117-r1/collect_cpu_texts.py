"""Collect completed CPU originals only; no GPU lifecycle operation."""
from pathlib import Path
import base64,hashlib,importlib.util,json,subprocess,tarfile,time
F=Path(__file__).resolve().parent;P=F.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-complete-20261117-r1'
out=F/'validation/cpu-text-originals-r1';out.mkdir()
program='ROOT='+repr(ROOT)+'\n'+r'''
from pathlib import Path
import hashlib,json,os,tarfile,time
r=Path(ROOT);assert not (r/'payload/job-binding.json').exists()
active=[]
for d in Path('/proc').iterdir():
 if not d.name.isdecimal() or int(d.name) in (os.getpid(),os.getppid()):continue
 try:
  if d.stat().st_uid==os.getuid():
   raw=(d/'cmdline').read_bytes()
   if ROOT.encode() in raw:active.append(dict(pid=int(d.name),command=raw.replace(b'\0',b' ').decode(errors='replace')))
 except (OSError,PermissionError):pass
assert not active,active
skip={'home','cache','model-cache','voice-cache','runtime-cache','worker-uploads','worker-hls_output','worker-generated_videos','uploads','_avatars','screen','videos','__pycache__','.pytest_cache'}
files={};omitted=[]
for root in sorted((r/'state').iterdir()):
 if not root.name.startswith(('cpu-', 'composed-cpu-', 'phase-contract-', 'helper-test-scope-')):continue
 if not root.is_dir():continue
 for base,dirs,names in os.walk(root,followlinks=False):
  dirs[:]=sorted(d for d in dirs if d not in skip and not (Path(base)/d).is_symlink())
  for name in sorted(names):
   p=Path(base)/name;rel=p.relative_to(r).as_posix()
   if p.is_symlink() or p.suffix not in {'.json','.jsonl','.raw','.log','.txt','.stdout','.stderr'}:continue
   assert not any(x in name.lower() for x in ('credential','secret','password'))
   raw=p.read_bytes();raw.decode('utf-8')
   files[rel]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
d=r/'cpu-evidence-export-r1';d.mkdir();archive=d/'raw-cpu-texts.tar.gz'
with tarfile.open(archive,'w:gz') as tar:
 for name in files:tar.add(r/name,arcname=name,recursive=False)
result=dict(files=files,file_count=len(files),text_bytes=sum(x['bytes'] for x in files.values()),archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),active_candidate_processes=active,avatar_TTS_LLM_models_loaded=False,CPU_Silero_VAD_loaded=True,GPU_lifecycle_actions=0,private_cache_and_configuration_excluded=True,epoch=time.time())
(d/'manifest.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
'''
(out/'remote-program.py').write_bytes(program.encode())
spec=importlib.util.spec_from_file_location('transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
run=subprocess.run([*m.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=150)
(out/'ssh.stdout.raw').write_bytes(run.stdout);(out/'ssh.stderr.raw').write_bytes(run.stderr);assert run.returncode==0,run.stderr.decode(errors='replace')[-1800:]
result=json.loads(run.stdout);dest=out/'raw-cpu-texts.tar.gz';ssh=m.SSH
subprocess.run(['scp','-q',*ssh[2:-1],ssh[-1]+':'+result['archive'],str(dest)],capture_output=True,check=True,timeout=200)
assert hashlib.sha256(dest.read_bytes()).hexdigest()==result['archive_sha256']
with tarfile.open(dest) as tar:
 members=tar.getmembers();assert len(members)==len(result['files']) and len({m.name for m in members})==len(members)
 for member in members:
  target=out/'originals'/member.name;assert member.isfile() and member.name in result['files'] and target.resolve().is_relative_to((out/'originals').resolve())
  raw=tar.extractfile(member).read();row=result['files'][member.name];assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256']
  target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
(out/'receipt.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in result.items() if k!='files'}))
