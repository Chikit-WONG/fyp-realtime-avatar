"""Preserve failure; download the existing archive once, without remote re-export."""
from pathlib import Path
import hashlib, importlib.util, json, msvcrt, subprocess, tarfile, time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1'
R=P/'output'/H.name/'job-822300'
E=H/'export-recovery-20261111-0530'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
assert not E.exists()
assert not (R/'receipt-final.json').exists()
b=read(H/'job.json');assert b['job']=='822300'
query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'r13-voice-multisentence-20261111-r1[\\\\/]monitor\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
x=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30)
assert x.returncode==0 and json.loads(x.stdout)==[]
with (H/'monitor.lock').open('r+b') as f:
 f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
E.mkdir();archives=[]
for name in ['job.json','monitor.py','operator.py','export.py','monitor-current.json','monitor.stdout.log','monitor.stderr.log','monitor.jsonl','monitor-launch.json','monitor-process-check.json','monitor-lock-proof.json','settlement.json']:
 source=H/name;target=E/'original'/name;target.parent.mkdir(parents=True,exist_ok=True)
 with target.open('xb') as f:f.write(source.read_bytes())
 assert sha(source)==sha(target)
 archives.append(dict(source=source.relative_to(P).as_posix(),archive=target.relative_to(P).as_posix(),sha256=sha(source),bytes=source.stat().st_size))
partial=R/'export-final.tar.gz';archived=E/'original/export-final.partial.tar.gz'
with archived.open('xb') as f:f.write(partial.read_bytes())
assert sha(partial)==sha(archived)
archives.append(dict(source=partial.relative_to(P).as_posix(),archive=archived.relative_to(P).as_posix(),sha256=sha(partial),bytes=partial.stat().st_size))
save(E/'original-manifest.json',dict(files=archives,actual_monitor_processes=[],OS_lock_free=True,query=query,epoch=time.time()))
with (E/'recovery.py').open('xb') as f:f.write(Path(__file__).read_bytes())
spec=importlib.util.spec_from_file_location('recovery_readonly_operator',H/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
terminal=op.remote('terminal',b);budget=op.budget();settlement=read(H/'settlement.json')
assert terminal['accounting'][1]=='COMPLETED' and terminal['queue']==terminal['line_queue']==''
assert settlement['binding']==b and settlement['gpu_released'] and settlement['settlement']['elapsed_seconds']==734
code="""import hashlib,json\nfrom pathlib import Path\nr=Path('/data/user/ckwong627/workdir/fyp-r13-voice-multisentence-20261111-r1/logs')\na=r/'reference-export-822300.tar.gz';f=r/'reference-export-822300.json'\nresult=dict(archive_exists=a.is_file(),receipt_exists=f.is_file())\nif a.is_file():result.update(archive_bytes=a.stat().st_size,archive_sha256=hashlib.sha256(a.read_bytes()).hexdigest())\nif f.is_file():result.update(receipt=json.loads(f.read_text()),receipt_sha256=hashlib.sha256(f.read_bytes()).hexdigest())\nprint(json.dumps(result))\n"""
remote=json.loads(op.stage.transport().run(code,90));save(E/'readback.json',dict(binding=b,terminal=terminal,budget=budget,remote=remote,readonly_program=code,epoch=time.time()))
assert remote['archive_exists'] and remote['receipt_exists'], 'Preserve evidence and reconcile; do not assume remote export is missing.'
r=remote['receipt'];assert r['binding']==b and remote['archive_sha256']==r['sha256']
assert sha(partial)!=r['sha256'], 'Existing local archive is already complete; inspect before further action.'
dest=R/'export-recovered-20261111-0530.tar.gz';assert not dest.exists()
ssh=op.stage.transport().SSH
cmd=['scp',*ssh[2:-1],ssh[-1]+':'+r['archive'],str(dest)]
started=time.time();download=subprocess.run(cmd,capture_output=True,timeout=500)
with (E/'download.stdout.log').open('xb') as f:f.write(download.stdout)
with (E/'download.stderr.log').open('xb') as f:f.write(download.stderr)
save(E/'download-receipt.json',dict(command=cmd,exit=download.returncode,start_epoch=started,end_epoch=time.time(),bytes=dest.stat().st_size if dest.exists() else None,sha256=sha(dest) if dest.exists() else None,remote_export_called=False,monitor_restarted=False,settle_called=False))
assert download.returncode==0 and sha(dest)==r['sha256'] and dest.stat().st_size==remote['archive_bytes']
with tarfile.open(dest) as tar:
 members=tar.getmembers();assert len(members)==len(r['files']) and len({m.name for m in members})==len(members)
 for m in members:
  path=R/m.name;assert m.isfile() and m.name in r['files'] and path.resolve().is_relative_to(R.resolve())
  raw=tar.extractfile(m).read();assert hashlib.sha256(raw).hexdigest()==r['files'][m.name]
  path.parent.mkdir(parents=True,exist_ok=True)
  if path.exists():assert path.read_bytes()==raw
  else:
   with path.open('xb') as f:f.write(raw)
assert sha(partial)==sha(archived)
assert partial.resolve().is_relative_to(R.resolve()) and dest.resolve().is_relative_to(R.resolve())
dest.replace(partial)
save(R/'receipt-final.json',r)
with (R/'settlement.json').open('xb') as f:f.write((H/'settlement.json').read_bytes())
for n,s in r['files'].items():assert sha(R/n)==s
save(E/'complete.json',dict(binding=b,archive_sha256=sha(partial),archive_bytes=partial.stat().st_size,files_sha_verified=len(r['files']),original_files_preserved=len(archives),failure='Original in-process export reached SCP, which returned 255 and left a partial local archive. Cause unknown; do not conflate with old 0xC000013A.',remote_export_repeated=False,settlement_repeated=False,monitor_restarted=False,download_of_existing_archive_only=True,epoch=time.time()))
print(json.dumps(dict(job=b['job'],archive_sha256=sha(partial),archive_bytes=partial.stat().st_size,files_verified=len(r['files']),preserved_originals=len(archives),download_exit=download.returncode)))
