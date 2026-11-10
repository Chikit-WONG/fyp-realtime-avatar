"""Start exactly one hidden monitor after the new job was released."""
from pathlib import Path
import hashlib,json,msvcrt,os,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');H=P/'deployment/r13-voice-audition-20261110-r2'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
 with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
query="[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $rows = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'r13-voice-audition-20261110-r2[\\\\/]monitor(?:-adapted)?\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
def processes():
 p=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30)
 assert p.returncode==0,p.stderr
 return json.loads(p.stdout)
assert not (H/'monitor-launch.json').exists() and not (H/'monitor-current.json').exists()
assert read(H/'release.json')['exit']==0 and not processes()
if (H/'monitor.lock').exists():
 with (H/'monitor.lock').open('r+b') as f:
  f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
b=read(H/'job.json');source_sha=sha(H/'monitor-adapted.py');assert read(H/'cpu-validation-complete.json')['evidence']['monitor.py']==sha(H/'monitor.py')
assert read(H/'post-submit-control-r1/source-manifest.json')['files']['monitor-adapted.py']==source_sha
assert read(H/'post-submit-control-r1/actual-readonly-verification.json')['passed']
args=[sys.executable,'-X','utf8','-I','-B',str(H/'monitor-adapted.py')]
with (H/'monitor.stdout.log').open('xb') as out,(H/'monitor.stderr.log').open('xb') as err:
 child=subprocess.Popen(args,cwd=H,stdin=subprocess.DEVNULL,stdout=out,stderr=err,close_fds=True,creationflags=subprocess.DETACHED_PROCESS|subprocess.CREATE_NEW_PROCESS_GROUP)
save(H/'monitor-launch.json',dict(binding=b,pid_at_launch=child.pid,command=args,script_sha256=source_sha,hidden=True,detached=True,epoch=time.time(),initial_PID_is_not_future_identity=True))
until=time.monotonic()+25
while time.monotonic()<until and not (H/'monitor-current.json').exists():time.sleep(.5)
current=read(H/'monitor-current.json');actual=processes()
save(H/'monitor-process-check.json',dict(binding=b,actual=actual,query=query,monitor_current=current,stderr_bytes=(H/'monitor.stderr.log').stat().st_size,epoch=time.time()))
assert len(actual)==1 and actual[0]['ProcessId']==current['pid']==child.pid
assert Path(actual[0]['ExecutablePath']).resolve()==Path(sys.executable).resolve()
assert current['binding']==b and current['stage']=='observing' and (H/'monitor.stderr.log').stat().st_size==0
assert sha(H/'monitor-adapted.py')==source_sha
with (H/'monitor.lock').open('r+b') as f:
 f.seek(0)
 try:
  msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);held=False;error=None
 except OSError as e:held=True;error=dict(errno=e.errno,winerror=e.winerror,type=type(e).__name__)
save(H/'monitor-lock-proof.json',dict(binding=b,OS_lock_held=held,locking_error=error,process_count=len(actual),script_sha256=source_sha,epoch=time.time()))
assert held
print(json.dumps(dict(job=b['job'],pid=child.pid,complete_process_count=1,OS_lock_held=True,stage=current['stage'],state=current.get('state'),stderr_bytes=0)))
