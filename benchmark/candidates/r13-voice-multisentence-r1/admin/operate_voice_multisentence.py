"""Once-only operations for the independently qualified private 24-request voice test."""
from pathlib import Path
from decimal import Decimal
import base64, hashlib, importlib.util, json, msvcrt, os, subprocess, sys, time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
sp=importlib.util.spec_from_file_location('multisentence_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
c=op.c
def cli(action):
    out=H/(action+'.stdout.log');err=H/(action+'.stderr.log')
    args=[sys.executable,'-X','utf8','-I','-B',str(H/'operator.py'),action]
    started=time.time()
    with out.open('xb') as stdout,err.open('xb') as stderr:
        p=subprocess.run(args,cwd=P,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,timeout=350)
    receipt=dict(action=action,command=args,exit=p.returncode,started_epoch=started,ended_epoch=time.time(),stdout_sha256=sha(out),stderr_sha256=sha(err))
    save(H/(action+'-execution.json'),receipt)
    assert p.returncode==0,receipt
    return read(out)
action=sys.argv[1]
if action=='submit':
    assert not any((H/n).exists() for n in ('submission-attempt.json','job.json','reservation.json','submission-intent.json','monitor-launch.json'))
    frozen=c.sources(H);c.qualification(H,frozen)
    q=read(H/'cpu-validation-complete.json');a=read(H/'independent-final-audit.json')
    assert a['passed'] and read(H/'qualification-staged.json')['passed']
    semantic=read(H/'semantic-qualification.json')
    assert semantic['multisentence_tests']==22 and semantic['native_prompt_cases']==24 and semantic['lifecycle_tests']==22
    preflight=op.preflight();budget=op.budget()
    worst=Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])+Decimal('2.40')
    assert worst<=450 and Decimal(budget['noncompute_buffer'])==50 and worst+50<=500
    assert not any(e['label']==c.LABEL for e in budget['entries'])
    lane=json.loads(op.stage.transport().run('ROOT='+repr(c.ROOT.as_posix())+r'''
import json,subprocess,sys
sys.path.insert(0,ROOT+'/payload');import reference_contract as c
q=subprocess.run(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R|%b'],capture_output=True,text=True,timeout=20)
assert q.returncode==0 and not q.stdout.strip()
print(json.dumps(dict(exit=q.returncode,stdout=q.stdout,stderr=q.stderr)))
''',80))
    save(H/'submission-preflight.json',dict(passed=True,preflight=preflight,budget=budget,planned_commitment=str(worst),line_queue=lane,epoch=time.time()))
    save(H/'source-freeze-final.json',dict(passed=True,files=frozen['files'],payload_sha256=frozen['payload_sha256'],qualification_sha256=sha(H/'cpu-validation-complete.json'),epoch=time.time()))
    save(H/'submission-attempt.json',dict(once_only=True,phase='references',new_reservation=True,expired_authorization_reused=False,planned_cost='2.400000',epoch=time.time()))
    result=cli('submit-held');b=op.binding()
    assert result['binding']==b and result['scheduler']['JobState']=='PENDING' and result['scheduler']['Reason']=='JobHeldUser'
    save(H/'submission-result-local.json',result)
    print(json.dumps(dict(job=b['job'],state=result['scheduler']['JobState'],reason=result['scheduler']['Reason'],reservation=b['reservation'],payload_sha256=b['payload_sha256'],qualification_sha256=b['qualification_sha256'])))
elif action=='release':
    b=op.binding();held=read(H/'submission-result-local.json');assert held['binding']==b
    assert not (H/'release.json').exists() and not (H/'release-execution.json').exists()
    result=cli('release');assert result['exit']==0 and result['binding']==b
    # The remote release first compares the actual scheduler batch bytes with the frozen script.
    raw=json.loads(op.stage.transport().run('ROOT='+repr(c.ROOT.as_posix())+'\nB='+repr(b)+r'''
from pathlib import Path
import base64,json,sys
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
assert c.read(r/'payload/job-binding.json')==B
script=r/'logs'/('submitted-'+B['job']+'.sbatch')
assert script.read_bytes()==(r/'payload/reference.sbatch').read_bytes()
print(json.dumps(dict(binding=B,script_b64=base64.b64encode(script.read_bytes()).decode(),script_sha256=c.sha(script),receipts={n:c.read(r/n) for n in ('submission-intent.json','submission-result.json','release-intent.json','release-result.json')})))
''',80))
    script=base64.b64decode(raw.pop('script_b64'))
    assert script==(H/'payload/reference.sbatch').read_bytes() and hashlib.sha256(script).hexdigest()==result['actual_submitted_script_sha256']
    with (H/('submitted-'+b['job']+'.sbatch')).open('xb') as f:f.write(script)
    save(H/'submission-release-proof.json',raw)
    status=op.remote('status',b);budget=op.budget()
    save(H/'post-release-status.json',status);save(H/'post-release-budget.json',budget)
    print(json.dumps(dict(job=b['job'],state=(status['scheduler'] or {}).get('JobState'),reason=(status['scheduler'] or {}).get('Reason'),script_sha256=raw['script_sha256'],commitment=str(Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])))))
elif action=='monitor':
    query="[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $rows = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'r13-voice-multisentence-20261111-r1[\\\\/]monitor\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
    def processes():
        p=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30)
        assert p.returncode==0,p.stderr
        return json.loads(p.stdout)
    assert not (H/'monitor-launch.json').exists() and not (H/'monitor-current.json').exists()
    assert read(H/'release.json')['exit']==0 and not processes()
    if (H/'monitor.lock').exists():
        with (H/'monitor.lock').open('r+b') as f:
            f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    b=op.binding();source_sha=sha(H/'monitor.py');assert read(H/'cpu-validation-complete.json')['evidence']['monitor.py']==source_sha
    args=[sys.executable,'-X','utf8','-I','-B',str(H/'monitor.py')]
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
    with (H/'monitor.lock').open('r+b') as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1);held=False;error=None
        except OSError as e:held=True;error=dict(errno=e.errno,winerror=e.winerror,type=type(e).__name__)
    save(H/'monitor-lock-proof.json',dict(binding=b,OS_lock_held=held,locking_error=error,process_count=len(actual),script_sha256=source_sha,epoch=time.time()))
    assert held and sha(H/'monitor.py')==source_sha
    print(json.dumps(dict(job=b['job'],pid=child.pid,complete_process_count=1,OS_lock_held=True,stage=current['stage'],state=current.get('state'),stderr_bytes=0)))
else:raise ValueError(action)
