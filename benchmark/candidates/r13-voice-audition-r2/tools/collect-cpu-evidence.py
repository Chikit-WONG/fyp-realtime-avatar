from pathlib import Path
import hashlib,importlib.util,json,subprocess,tarfile
H=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project/deployment/r13-voice-audition-20261110-r2')
s=importlib.util.spec_from_file_location('stage',H/'stage.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
code='ROOT='+repr(m.ROOT)+r'''
from pathlib import Path
import hashlib,json,tarfile,time
r=Path(ROOT);assert not (r/'payload/job-binding.json').exists()
files={}
for directory in (r/'state').iterdir():
 if not directory.is_dir() or not directory.name.startswith(('cpu-','qualification-')):continue
 for p in directory.rglob('*'):
  if not p.is_file() or p.is_symlink():continue
  rel=p.relative_to(directory)
  if len(rel.parts)>2:continue
  if p.suffix in ('.log','.stdout','.stderr') or p.name in ('cpu-end.json','gateway-voice-probe.json','complete.json','processes-reaped.json','processes-before-cleanup.json','import-result.json','tts-link-runtime.json','tts-link-paths.json') or p.name.endswith('.receipt.json'):
   files[p.relative_to(r).as_posix()]=p
for p in (r/'payload').glob('cpu-*.log'):files[p.relative_to(r).as_posix()]=p
for p in (r/'revisions').glob('*/*'):
 if p.is_file() and p.name in ('qualified.json','cpu-check.log'):files[p.relative_to(r).as_posix()]=p
files['tts-link-qualified.json']=r/'tts-link-qualified.json'
target=r/'cpu-evidence-r3.tar.gz';assert not target.exists()
hashes={n:hashlib.sha256(p.read_bytes()).hexdigest() for n,p in files.items()}
with tarfile.open(target,'x:gz') as t:
 for n,p in sorted(files.items()):t.add(p,arcname=n,recursive=False)
receipt=dict(archive=str(target),archive_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),files=hashes,epoch=time.time(),scope='Fresh independent CPU raw logs including failed attempts; no new GPU or media results.')
(r/'cpu-evidence-r3-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
'''
receipt=json.loads(m.transport().run(code,120));dest=H/'cpu-evidence-r3.tar.gz';assert not dest.exists()
ssh=m.transport().SSH
subprocess.run(['scp','-q',*ssh[2:-1],ssh[-1]+':'+receipt['archive'],str(dest)],check=True,timeout=180)
assert hashlib.sha256(dest.read_bytes()).hexdigest()==receipt['archive_sha256']
target=H/'cpu-raw-evidence-r3';target.mkdir(exist_ok=False)
with tarfile.open(dest) as t:
 members=t.getmembers();assert len(members)==len(receipt['files']) and len({x.name for x in members})==len(members)
 for member in members:
  assert member.isfile() and member.name in receipt['files'];p=target/member.name;assert p.resolve().is_relative_to(target.resolve());raw=t.extractfile(member).read();assert hashlib.sha256(raw).hexdigest()==receipt['files'][member.name]
  p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('xb') as f:f.write(raw)
(H/'cpu-evidence-r3-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(verified_files=len(receipt['files']),archive_sha256=receipt['archive_sha256'],bytes=dest.stat().st_size)))
