from pathlib import Path
import hashlib,importlib.util,json,msvcrt,os,shutil,subprocess,time
H=Path(__file__).resolve().parent;P=H.parent.parent;D=H/'post-qualification-readonly-r1';D.mkdir(exist_ok=False)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sp=importlib.util.spec_from_file_location('qualified_readonly_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
ledger=sha(op.LEDGER);budget=op.budget();assert sha(op.LEDGER)==ledger
ps=subprocess.run(['powershell','-NoProfile','-NonInteractive','-Command',"@(Get-CimInstance Win32_Process | Where-Object {$_.Name -like 'python*'} | Select-Object ProcessId,ParentProcessId,CommandLine) | ConvertTo-Json -Compress -Depth 4"],capture_output=True,check=True)
(D/'python-processes.raw.json').write_bytes(ps.stdout);procs=json.loads(ps.stdout.decode('utf-8-sig'));procs=procs if isinstance(procs,list) else [procs]
normalize=lambda s:str(s).replace('\\','/').lower()
legacy=['r13-voice-registered-audition-20261112-r1','r13-voice-registered-audition-20261111-r1','r13-voice-t6-diagnostic-20261111-r1','r13-voice-multisentence-20261111-r1','r13-voice-refinement-20261110-r1','r13-voice-audition-20261110-r2','r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1'];monitors=[]
for name in legacy:
    root=P/'deployment'/name;needle=normalize(root/'monitor.py');found=[r for r in procs if needle in normalize(r.get('CommandLine') or '')];assert not found,found
    lock=root/'monitor.lock';before=sha(lock)
    with lock.open('r+b') as f:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    assert sha(lock)==before;monitors.append(dict(deployment=name,full_command_count=0,OS_lock_released=True,lock_content_unchanged=True))
runner=[r for r in procs if any(x in normalize(r.get('CommandLine') or '') for x in ('run-cpu-qualification.py','resume_cpu_qualification_after_fixture_repair.py')) and H.name in (r.get('CommandLine') or '')];assert not runner
program='ROOT='+repr(op.stage.ROOT)+'\n'+r'''
from pathlib import Path
import json,os,subprocess,sys,time
r=Path(ROOT);sys.path.insert(0,str(r/'payload'));import reference_contract as c
source=c.sources(r);q=c.qualification(r,source);external=c.external_sources(r)
active=[s for s in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,args='],text=True).splitlines() if ROOT in s];assert not active
queue=subprocess.check_output(['squeue','-h','-u','ckwong627','-n',c.JOB_NAME,'-o','%i|%j|%T|%R|%b'],text=True);assert not queue.strip()
sacct=subprocess.run(['sacct','-n','-P','-X','-j','826546','-o','JobIDRaw,State,ExitCode,ElapsedRaw,NodeList'],capture_output=True,text=True,timeout=25)
assert sacct.returncode==0 and any(s.startswith('826546|FAILED|') for s in sacct.stdout.splitlines())
assert not (r/'payload/job-binding.json').exists() and not list((r/'logs').glob('slurm-*'))
print(json.dumps(dict(passed=True,payload_sha256=source['payload_sha256'],qualification_sha256=c.sha(r/'cpu-validation-complete.json'),active_processes=active,queue=queue,latest_old_job=dict(command=sacct.args,stdout=sacct.stdout,stderr=sacct.stderr,exit=sacct.returncode),external_sources=len(external),source_files=len(source['files']),no_new_job_binding=True,epoch=time.time())))
'''
raw=op.stage.transport().run(program,90);(D/'remote.raw').write_text(raw,encoding='utf8');remote=json.loads(raw)
assert remote['qualification_sha256']==sha(H/'cpu-validation-complete.json')
G=P/'fyp-realtime-avatar';head=subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip();staged=subprocess.check_output(['git','-C',str(G),'diff','--cached','--name-only','-z']);(D/'staged-paths.raw').write_bytes(staged)
paths=[s.decode('utf8') for s in staged.split(b'\0') if s];assert head=='c18c6a0380f29f4f8043e366ac7e77c2a7a91ae5' and len(paths)==132
proof=dict(passed=True,remote=remote,ledger_sha256=ledger,budget=budget,completed_monitors=monitors,new_CPU_runner_count=0,Git_HEAD=head,existing_pending_staged_files=132,staged_paths_sha256=hashlib.sha256(staged).hexdigest(),C_free_bytes=shutil.disk_usage('C:/').free,D_free_bytes=shutil.disk_usage('D:/').free,new_GPU_jobs=0,new_reservations=0,epoch=time.time())
(D/'receipt.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2)+'\n',encoding='utf8');print(json.dumps(dict(passed=True,old_job='826546 FAILED',completed_monitors=10,active_candidate_processes=0,budget={k:v for k,v in budget.items() if k!='entries'},C_free_bytes=proof['C_free_bytes'],new_GPU_jobs=0,existing_pending_staged_files=132)))