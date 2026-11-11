"""Read only completed job, ledger, exact monitor commands/locks and exported bytes."""
from pathlib import Path
from decimal import Decimal
import hashlib,importlib.util,json,msvcrt,re,subprocess,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-t6-diagnostic-20261111-r1';R=P/'output'/H.name/'job-822878';D=R/'review';O=D/'final-readonly-observation'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(exist_ok=True,parents=True)
 with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
assert not O.exists();O.mkdir();(O/'poll.py').write_bytes(Path(__file__).read_bytes())
sp=importlib.util.spec_from_file_location('final_t6_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding();assert b['job']=='822878'
code='ROOT='+repr(op.c.ROOT.as_posix())+'\nB='+repr(b)+"\nimport sys,json\nsys.path.insert(0,ROOT+'/payload')\nimport reference_ops as o\nprint(json.dumps(o.terminal(B)))\n"
cmd=[*op.stage.transport().SSH,'python3 -I -B -'];start=time.time();p=subprocess.run(cmd,input=code.encode(),capture_output=True,timeout=150,creationflags=subprocess.CREATE_NO_WINDOW)
(O/'remote.stdout').write_bytes(p.stdout);(O/'remote.stderr').write_bytes(p.stderr)
save(O/'remote.execution.json',dict(command=cmd,code=code,exit=p.returncode,started=start,ended=time.time(),stdout_sha256=sha(O/'remote.stdout'),stderr_sha256=sha(O/'remote.stderr')))
assert p.returncode==0,p.stderr.decode(errors='replace')
status=json.loads(p.stdout);budget=op.budget();entry=next(e for e in budget['entries'] if e.get('reservation_id')==b['reservation'])
names=[H.name,'r13-voice-multisentence-20261111-r1','r13-voice-refinement-20261110-r1','r13-voice-audition-20261110-r2','r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1']
pattern='|'.join(map(re.escape,names))
query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match '"+pattern+"' -and $_.CommandLine -match 'monitor(?:-adapted)?\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
p=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,timeout=30);(O/'process.stdout').write_bytes(p.stdout);(O/'process.stderr').write_bytes(p.stderr);assert p.returncode==0
processes=json.loads(p.stdout);assert processes==[]
locks=[];logs={}
for name in names:
 directory=P/'deployment'/name;held=False
 with (directory/'monitor.lock').open('r+b') as f:
  f.seek(0)
  try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
  except OSError:held=True
 locks.append(dict(deployment=name,process_count=0,actual_processes=[],held=held))
 logs[name]={}
 for n in ('monitor-current.json','monitor.stdout.log','monitor.stderr.log'):
  raw=(directory/n).read_bytes();logs[name][n]=dict(bytes=len(raw),sha256=sha(directory/n),text=raw.decode('utf-8-sig'))
assert all(not x['held'] for x in locks)
assert status['accounting'][1]=='COMPLETED' and status['accounting'][2]=='593' and status['queue']==status['line_queue']==''
assert entry['state']=='settled' and entry['actual_cost']=='0.395334' and entry['elapsed_seconds']==593
receipt=read(R/'receipt-final.json');assert receipt['binding']==b and sha(R/'export-final.tar.gz')==receipt['sha256']
for n,d in receipt['files'].items():assert sha(R/n)==d
result=dict(binding=b,status=status,budget=budget,reservation_entry=entry,monitor_current=read(H/'monitor-current.json'),OS_locks=locks,monitor_logs=logs,process_query=query,actual_processes=[],verified_export=dict(files=len(receipt['files']),archive_sha256=receipt['sha256']),no_monitor_restart_required=True,settlement_completed_once=True,remote_export_completed_once=True,recovery=(H/'export-recovery-20261111-0742/complete.json').relative_to(P).as_posix(),epoch=time.time(),mutations=dict(remote=0,reservations=0,submissions=0,settle=0,export=0,monitor_restarts=0,registrations=0))
save(O/'receipt.json',result);save(D/'final-readonly-state.json',result)
print(json.dumps(dict(job=b['job'],state='COMPLETED',monitors_absent=len(locks),locks_free=True,settled=budget['settled_compute_cost'],reserved=budget['pending_reserved_cost'],commitment=str(Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])))))
