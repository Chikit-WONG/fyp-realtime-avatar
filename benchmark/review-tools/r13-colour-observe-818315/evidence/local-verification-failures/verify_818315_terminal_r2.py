import hashlib,importlib.util,json,msvcrt,pathlib,re,subprocess,time
from decimal import Decimal
P=pathlib.Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');W=pathlib.Path(__file__).parent;H=P/'deployment/r13-colour-observe-20261110-r1';J=P/'output/r13-colour-observe-20261110-r1/job-818315'
read=lambda p:json.loads(p.read_text('utf-8-sig'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
binding=read(H/'job.json');status=read(W/'heartbeat_091353_status.json')
assert binding['job']==status['job']=='818315' and status['state']=='FAILED' and status['queue']==''
settled=read(H/'settlement.json');assert settled['job']=='818315' and settled['gpu_released'] and settled['status']['queue']==''
assert settled['status']['accounting']==status['accounting'];assert read(J/'settlement.json')==settled
spec=importlib.util.spec_from_file_location('owned_colour_budget_report',H/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
report=op.scope['budget']();entries=[e for e in report['entries'] if e.get('job_id')=='818315'];assert len(entries)==1
entry=entries[0];assert entry==settled['settlement'] and entry['state']=='settled' and entry['actual_cost']=='4.966000' and entry['elapsed_seconds']==2483
authsha=sha(H/'single-job-buffer-authorization.json');assert authsha==entry['buffer_authorization_sha256']
budget={k:report[k] for k in ['settled_compute_cost','pending_reserved_cost','ledger_compute_limit','ledger_noncompute_buffer','compute_limit','noncompute_buffer','authorized_single_job_buffer_transfer','available_compute_budget','committed_total_including_buffer','budget_exceeded']}
assert not budget['budget_exceeded'] and Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])<=500
q=subprocess.run(['powershell.exe','-NoProfile','-Command',"""Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like '*r13-*monitor.py*' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine,CreationDate | ConvertTo-Json -Depth 5 -Compress"""],capture_output=True,text=True,check=True,timeout=25)
rows=json.loads(q.stdout) if q.stdout.strip() else [];rows=[rows] if isinstance(rows,dict) else rows
names=['r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1']
pattern=re.compile(r'/deployment/('+'|'.join(names)+r')/monitor\.py"?\s*$')
rows=[r for r in rows if pattern.search((r.get('CommandLine') or '').replace(chr(92),'/'))];assert not rows
locks=[]
for name in names:
 p=P/'deployment'/name/'monitor.lock';assert p.is_file()
 with p.open('r+b') as f:
  f.seek(0)
  try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
  except OSError as exc:held=True;error=dict(errno=exc.errno,winerror=getattr(exc,'winerror',None))
  else:held=False;error=None;f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
 locks.append(dict(deployment=name,OS_lock_held=held,error=error))
assert not any(row['OS_lock_held'] for row in locks)
current=read(H/'monitor-current.json');assert current['binding']==binding and current['stage']=='export_ready_for_review'
assert (H/'monitor.stderr.log').stat().st_size==0
manifest=read(J/'receipt-final.json');files=[]
for name,expected in manifest['files'].items():
 p=(J/name).resolve();assert p.is_relative_to(J.resolve())
 actual=sha(p);assert actual==expected,name
 files.append(dict(path=name,sha256=actual,bytes=p.stat().st_size))
assert len(files)==76 and sha(J/'export-final.tar.gz')==manifest['sha256']
assert read(J/'qualification/job-binding.json')==binding
reaped=read(J/'window/processes-reaped.json');assert reaped['all_reaped']
proof=dict(epoch=time.time(),binding=binding,status=status,settlement=settled,settlement_sha256=sha(H/'settlement.json'),budget=budget,settled_entry=entry,authorization_sha256=authsha,monitor=dict(actual_full_command_processes=rows,process_count=len(rows),OS_lock_checks=locks,current=current,stdout=(H/'monitor.stdout.log').read_text('utf-8'),stderr=(H/'monitor.stderr.log').read_text('utf-8'),source_sha256=sha(H/'monitor.py')),export=dict(archive_sha256=manifest['sha256'],archive_bytes=(J/'export-final.tar.gz').stat().st_size(),receipt_sha256=sha(J/'receipt-final.json'),files=files,all_files_sha256_match=True),processes_reaped=reaped,no_operations_repeated=True)
R=J/'review';R.mkdir(exist_ok=True)
out=R/'terminal-integrity.json';assert not out.exists()
with out.open('x',encoding='utf-8') as f:f.write(json.dumps(proof,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(dict(proof=out.relative_to(P).as_posix(),status=status,settlement=entry,budget=budget,monitor_processes=0,OS_locks_held=False,verified_files=len(files),archive_sha256=manifest['sha256']),ensure_ascii=False))
