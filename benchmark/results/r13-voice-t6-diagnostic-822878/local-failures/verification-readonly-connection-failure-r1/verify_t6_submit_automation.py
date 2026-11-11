from pathlib import Path
import hashlib,importlib.util,json,msvcrt,re,subprocess,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path('C:/Users/chikitwong/.codex/visualizations/2026/10/15/01a13f97-ac02-7713-8014-cdfc72af42a5')
N='deployment/r13-voice-t6-diagnostic-20261111-r1';H=P/N
F=P/'deployment/r13-voice-multisentence-study-20261111-r1/t6-feedback-study-20261111-r1'
Y=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261111-t6-submit-r1'
CONFIG=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml')
def read(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
req=read(Y/'update-request.json');before=tomllib.loads((Y/'before.toml').read_text('utf8'));raw=CONFIG.read_bytes();after=tomllib.loads(raw.decode())
tool=read(W/'t6-submit-automation-update-result.json');assert not tool.get('isError',False)
assert any(json.loads(x['text'])=={'automationId':'hpc3-r13','mode':'update','status':'ACTIVE'} for x in tool['content'] if x['type']=='text' and x['text'].startswith('{'))
assert after['prompt']==req['prompt'] and after['prompt'].endswith(before['prompt']) and after['status']=='ACTIVE'
for k in ('id','kind','name','rrule','target_thread_id','created_at','status'):assert after[k]==before[k],k
assert after.get('notification_policy')==before.get('notification_policy')
for n,r in read(Y/'raw-proof-manifest.json')['files'].items():assert sha(Y/r['archive'])==r['sha256'],n
for n,digest in read(H/'voice-source-manifest.json')['files'].items():assert sha(H/n)==digest,n
for n,digest in read(H/'candidate-source-manifest.json')['files'].items():assert sha(H/n)==digest,n
assert sha(F/'t6-diagnostic-plan.json')=='78d3fa8372ba919079d8d7e476a6f22d1387d7e6409b08b6276397692c0947a4'
sp=importlib.util.spec_from_file_location('final_T6_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding();status=op.remote('status',b);budget=op.budget();scheduler=status['scheduler'] or {};state=scheduler.get('JobState') or (status['accounting'][1] if status['accounting'] else None)
current=read(H/'monitor-current.json')
query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
cp=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30);assert cp.returncode==0
rows=json.loads(cp.stdout);checks=[]
for n in [H.name,'r13-voice-multisentence-20261111-r1','r13-voice-refinement-20261110-r1','r13-voice-audition-20261110-r2','r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1']:
    d=P/'deployment'/n;pat=re.compile(re.escape(n)+r'[\\/]monitor(?:-adapted)?\.py');found=[x for x in rows if pat.search(x.get('CommandLine') or '')]
    held=False;lock=d/'monitor.lock'
    if lock.exists():
        with lock.open('r+b') as st:
            st.seek(0)
            try:msvcrt.locking(st.fileno(),msvcrt.LK_NBLCK,1);st.seek(0);msvcrt.locking(st.fileno(),msvcrt.LK_UNLCK,1)
            except OSError:held=True
    checks.append(dict(deployment=n,actual_processes=found,OS_lock_held=held))
    if n==H.name:
        assert len(found)==1 and held and current['binding']==b and current['stage']=='observing'
    else:assert not found and not held
final=dict(binding=b,status=status,budget=budget,state=state,monitor_current=current,complete_process_checks=checks,stderr_bytes=(H/'monitor.stderr.log').stat().st_size,epoch=time.time())
save(H/'heartbeat-final-readonly-state.json',final)
assert state in ('PENDING','RUNNING','CONFIGURING'),('Terminal needs immediate follow-through',final)
assert final['stderr_bytes']==0
pub=read(H/'private-publication.json')
repo=P/'fyp-realtime-avatar'
def git(*args):
    p=subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,timeout=60);assert p.returncode==0,p.stderr;return p.stdout.strip()
assert not git('status','--porcelain') and git('rev-parse','HEAD')==pub['commit']==git('ls-remote','origin','refs/heads/main').split()[0]
(Y/'automation-update-result.json').write_bytes((W/'t6-submit-automation-update-result.json').read_bytes());(Y/'after.toml').write_bytes(raw);(Y/'verify.py').write_bytes(Path(__file__).read_bytes())
proof=dict(passed=True,automation_id='hpc3-r13',status='ACTIVE',interval_minutes=30,official_tool_updated=True,exact_request_prompt_match=True,prior_prompt_preserved=True,notification_policy_unchanged=True,before_config_sha256=sha(Y/'before.toml'),after_config_sha256=sha(CONFIG),prompt_sha256=hashlib.sha256(after['prompt'].encode()).hexdigest(),binding=b,final_readonly=N+'/heartbeat-final-readonly-state.json',source_commit=pub['commit'],remote_HEAD_verified=True,working_tree_clean=True,epoch=time.time())
save(Y/'automation-update-proof.json',proof);proofpath=(Y/'automation-update-proof.json').relative_to(P).as_posix()
updates={}
for row in read(H/'handoff-update.json')['files']:
    n=row['path'];p=P/n;rawold=p.read_bytes();d=read(p);dest=Y/'handoff-before-automation-proof'/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(rawold)
    d.update(automation_update_proof=proofpath,automation_prompt_update_pending=False,updated_epoch=time.time())
    if isinstance(d.get('pending_t6_candidate'),dict):d['pending_t6_candidate']['automation_update_proof']=proofpath
    if isinstance(d.get('active_work'),dict):d['active_work']['automation_update_proof']=proofpath
    assert p.read_bytes()==rawold;p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')
    updates[n]=dict(backup=dest.relative_to(Y).as_posix(),before_sha256=sha(dest),after_sha256=sha(p))
save(Y/'handoff-byte-proof.json',updates)
complete=dict(passed=True,state=state,binding=b,source_publication=pub,full_qualification=True,new_GPU_jobs=1,new_reservations=1,once_only_submission=True,budget=budget,automation_active=True,automation_update_proof=proofpath,final_readonly=N+'/heartbeat-final-readonly-state.json',new_voice_results_reviewed=0,registration_performed=False,overall_accepted=False,epoch=time.time())
save(H/'heartbeat-submit-complete.json',complete)
save(F/'heartbeats/20261111-070113-r1/heartbeat-complete.json',dict(passed=True,receipt=N+'/heartbeat-submit-complete.json',sha256=sha(H/'heartbeat-submit-complete.json'),new_GPU_jobs=1,new_reservations=1,binding=b,automation_active=True,epoch=time.time()))
print(json.dumps(dict(passed=True,job=b['job'],state=state,reason=scheduler.get('Reason'),automation='ACTIVE',source_commit=pub['commit'],settled=budget['settled_compute_cost'],reserved=budget['pending_reserved_cost'],available_compute=budget['available_compute_budget'],monitor=1,old_monitors=0,stderr_bytes=0)))