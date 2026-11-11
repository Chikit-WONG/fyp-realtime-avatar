from pathlib import Path
from decimal import Decimal
import hashlib,importlib.util,json,msvcrt,re,subprocess,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1'
W=Path('C:/Users/chikitwong/.codex/visualizations/2026/10/15/01a13f97-ac02-7713-8014-cdfc72af42a5')
Y=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261111-voice-multisentence-submit-r1'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d,exclusive=True):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x' if exclusive else 'w',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
result=read(W/'multisentence_submit_automation_result.json');assert not result.get('isError')
with (Y/'automation-update-result.json').open('xb') as f:f.write((W/'multisentence_submit_automation_result.json').read_bytes())
cfg_path=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml');raw=cfg_path.read_bytes();cfg=tomllib.loads(raw.decode());request=read(Y/'update-request.json');before=tomllib.loads((Y/'before.toml').read_text('utf8'))
assert cfg['prompt']==request['prompt'].rstrip('\n') or cfg['prompt']==request['prompt']
assert cfg['status']=='ACTIVE' and cfg['rrule']==before['rrule'] and cfg['target_thread_id']==before['target_thread_id']==request['targetThreadId']
(Y/'after.toml').write_bytes(raw)
proof=dict(passed=True,id='hpc3-r13',state=cfg['status'],rrule_unchanged=True,target_thread_unchanged=True,requested_prompt_sha256=hashlib.sha256(request['prompt'].encode()).hexdigest(),actual_prompt_sha256=hashlib.sha256(cfg['prompt'].encode()).hexdigest(),tool_receipt_sha256=sha(Y/'automation-update-result.json'),readback_sha256=sha(Y/'after.toml'),epoch=time.time())
save(Y/'automation-update-proof.json',proof)
handoff=read(H/'handoff-update.json');binding=read(H/'job.json');back=H/'automation-proof-continuations-before';back.mkdir();updates=[]
for row in handoff['files']:
 n=row['path'];p=P/n;raw=p.read_bytes();o=json.loads(raw)
 assert o['active_work']['binding']==binding and o['queued_voice_selection_feature']['active_multisentence_job']==binding['job']
 assert o['queued_voice_selection_feature']['new_user_reply_received'] and not o['queued_voice_selection_feature']['final_voice_approved'] and not o['queued_voice_selection_feature']['reference_registration_approved']
 assert o['budget_current']['remaining_noncompute_buffer_cny']=='50.000000' and o['budget_current']['current_job_reserved_cny']=='2.400000'
 dst=back/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
 o.update(automation_prompt_update_pending=False,automation_update_proof=(Y/'automation-update-proof.json').relative_to(P).as_posix())
 if p==H/'continuation.json':o['reference_execution_plan_scope']='Immutable prepared snapshot. Current qualification, binding, budget and state are exclusively in active_work and actual receipts.'
 save(p,o,False);updates.append(dict(path=n,before_sha256=sha(dst),after_sha256=sha(p)))
save(back/'manifest.json',dict(files=updates,epoch=time.time()))
complete=read(H/'handoff-complete.json');complete.update(automation_update_pending=False,automation_update_proof=proof);save(H/'handoff-complete.json',complete,False)
spec=importlib.util.spec_from_file_location('verified_operator',H/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
frozen=op.c.sources(H);op.c.qualification(H,frozen);assert frozen['payload_sha256']==binding['payload_sha256']
for n,row in read(Y/'raw-proof-manifest.json')['files'].items():assert sha(Y/row['archive'])==row['sha256']
pub=read(H/'private-publication.json');repo=P/'fyp-realtime-avatar'
for row in read(H/'source-publication-byte-proof.json')['files']:assert sha(repo/row['path'])==row['source_sha256']==row['index_sha256']
for args,expected in [(['status','--porcelain'],''),(['rev-parse','HEAD'],pub['commit'])]:
 r=subprocess.run(['git',*args],cwd=repo,capture_output=True,text=True,timeout=30);assert r.returncode==0 and r.stdout.strip()==expected
text=(P/'output/r13-transition-20261031-r1/对照播放.html').read_text('utf8');script=text[text.index('<script>'):]
assert hashlib.sha256(script.encode()).hexdigest()==handoff['player']['script_sha256']
data,_=json.JSONDecoder().raw_decode(text[text.index('const data=')+len('const data='):]);assert len(data)==38 and sum(len(x['chapters']) for x in data)==528
for n,digest in [('output/r13-voice-audition-20261110-r2/job-819398/review/S1.wav','d448a8f7fc3006d7f404f53ae9df511ae26671340d7d92b8822fc0aec3838978'),('output/r13-voice-refinement-20261110-r1/job-819892/review/R5.wav','72af53c4588b8203b0f41086599abba0c3e5277d40d1f6586c3989afd3966171'),('deployment/liveact-g-continuity-20261024-r6b/assets/references/official_neutral.png','7f9c1d2567ca391200b1a76b2e07442111d4472493411b59195f80872d078550')]:assert sha(P/n)==digest
demo=read(P/'deployment/r13-host-step-observe-20261110-r1/latest-demo-request.json');assert demo['selected_mp4_sha256']=='80e455a50699cdbbaecb35359e993cf8d685ac76903e0f0babbc995c7f4fe7a3'
status=op.remote('status',binding);budget=op.budget();current=read(H/'monitor-current.json')
state=(status['scheduler'] or {}).get('JobState') or (status['accounting'][1] if status['accounting'] else None)
query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'r13-voice-multisentence-20261111-r1[\\\\/]monitor\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
r=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30);assert r.returncode==0;processes=json.loads(r.stdout)
held=False;error=None
with (H/'monitor.lock').open('r+b') as f:
 f.seek(0)
 try:msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1);f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
 except OSError as e:held=True;error=dict(type=type(e).__name__,errno=e.errno,winerror=e.winerror)
receipt=dict(binding=binding,status=status,budget=budget,monitor_current=current,actual_monitor_processes=processes,OS_lock_held=held,lock_error=error,stderr_bytes=(H/'monitor.stderr.log').stat().st_size,source_payload_unchanged=True,qualification_unchanged=True,original_reference_audio_unchanged=True,original_image_unchanged=True,selected_demo_unchanged=True,old_player_script_unchanged=True,groups=38,chapters=528,canvas_file_updated=True,canvas_rendered=False,automation_verified=proof,private_commit=pub['commit'],working_tree_clean=True,epoch=time.time())
save(H/'final-check.json',receipt)
assert state in ('PENDING','RUNNING','CONFIGURING'),('Terminal requires same-turn follow-through',state)
assert current['binding']==binding and current['stage']=='observing' and len(processes)==1 and held and receipt['stderr_bytes']==0
assert Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])<=450 and Decimal(budget['noncompute_buffer'])==50
print(json.dumps(dict(job=binding['job'],state=state,reason=(status['scheduler'] or {}).get('Reason'),service_ready=status['evidence']['service-ready.json'] is not None,reference_results_present=status['evidence']['references/reference-results.json'] is not None,monitor=current['stage'],process_count=len(processes),OS_lock_held=held,source_commit=pub['commit'],commitment=str(Decimal(budget['settled_compute_cost'])+Decimal(budget['pending_reserved_cost'])),automation_active=True)))
