from pathlib import Path
from decimal import Decimal
import copy,hashlib,importlib.util,json,msvcrt,re,subprocess,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
N='deployment/r13-voice-t6-diagnostic-20261111-r1';H=P/N
SN='deployment/r13-voice-multisentence-study-20261111-r1';S=P/SN
FN=SN+'/t6-feedback-study-20261111-r1';F=P/FN
OLD='deployment/r13-voice-multisentence-20261111-r1'
V='deployment/r13-voice-selection-study-20261110-r1'
CAN=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx')
PLAYER=P/'output/r13-transition-20261031-r1/对照播放.html'
def read(p):return json.loads(p.read_bytes().decode('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d,exclusive=True):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
sp=importlib.util.spec_from_file_location('t6_operator_handoff',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding();status=op.remote('status',b);ledger=op.budget();f=status['scheduler'] or {};state=f.get('JobState') or (status['accounting'][1] if status['accounting'] else None)
assert state in ('PENDING','RUNNING','CONFIGURING'),('Terminal requires follow-through now',state)
pub=read(H/'private-publication.json');assert pub['remote_HEAD_verified'] and pub['working_tree_clean'] and pub['phase']=='qualified_source_before_submission'
q=read(H/'cpu-validation-complete.json');semantic=read(H/'semantic-qualification.json')
assert q['passed'] and semantic['passed'] and q['payload_sha256']==b['payload_sha256'] and sha(H/'cpu-validation-complete.json')==b['qualification_sha256']
query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
p=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30);assert p.returncode==0
allprocs=json.loads(p.stdout);locks=[];processes=[];logs={}
names=[H.name,'r13-voice-multisentence-20261111-r1','r13-voice-refinement-20261110-r1','r13-voice-audition-20261110-r2','r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1']
for name in names:
    d=P/'deployment'/name;pattern=re.compile(re.escape(name)+r'[\\/]monitor(?:-adapted)?\.py')
    rows=[x for x in allprocs if pattern.search(x.get('CommandLine') or '')]
    held=False;err=None;lock=d/'monitor.lock'
    if lock.exists():
        with lock.open('r+b') as stream:
            stream.seek(0)
            try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            except OSError as e:held=True;err=dict(errno=e.errno,winerror=e.winerror,type=type(e).__name__)
    locks.append(dict(deployment=name,held=held,error=err,process_count=len(rows)));logs[name]={}
    for n in ('monitor-current.json','monitor.stdout.log','monitor.stderr.log'):
        z=d/n
        if z.exists():logs[name][n]=dict(bytes=z.stat().st_size,sha256=sha(z),text=z.read_text('utf8',errors='replace'))
    if name==H.name:assert len(rows)==1 and held;processes=rows
    else:assert not rows and not held
current=read(H/'monitor-current.json');assert current['binding']==b and current['stage']=='observing' and not (H/'monitor.stderr.log').stat().st_size
assert Path(processes[0]['ExecutablePath']).resolve()==(P/'environments/liveact-validation/python.exe').resolve()
entry=next(e for e in ledger['entries'] if e['reservation_id']==b['reservation'])
assert entry['state']=='bound' and entry['job_id']==b['job'] and entry['reserved_cost']=='2.400000'
cost=Decimal(ledger['settled_compute_cost']);reserved=Decimal(ledger['pending_reserved_cost']);worst=cost+reserved
assert worst<=450 and Decimal(ledger['noncompute_buffer'])==50 and worst+50<=500
save(H/'final-readonly-state.json',dict(binding=b,status=status,budget=ledger,monitor_current=current,processes=processes,OS_locks=locks,monitor_logs=logs,source_publication=pub,epoch=time.time()))
paths=[x['path'] for x in read(S/'initial-readonly/continuation-overview.json')]+[OLD+'/continuation.json',SN+'/continuation.json',FN+'/continuation.json',N+'/continuation.json']
assert len(paths)==18 and len(set(paths))==18
extras=[N+'/reference-execution-plan.json','deployment/r13-host-step-observe-20261110-r1/latest-demo-request.json',V+'/user-request.json']
backup=H/'handoff-before';backup.mkdir();before={};arch=[]
for n in paths+extras:
    p=P/n;raw=p.read_bytes();before[n]=read(p);dst=backup/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(raw)
    arch.append(dict(path=n,archive=dst.relative_to(P).as_posix(),sha256=sha(dst)))
for p in (PLAYER,CAN):
    dst=backup/p.name;dst.write_bytes(p.read_bytes());arch.append(dict(path=str(p),archive=dst.relative_to(P).as_posix(),sha256=sha(dst)))
save(backup/'manifest.json',dict(files=arch,epoch=time.time()))
budget=dict(settled_cny=str(cost),other_reserved_cny=str(reserved-Decimal('2.40')),current_job_reserved_cny='2.400000',all_reserved_cny=str(reserved),worst_case_cny=str(worst),cap_cny='500.000000',compute_limit_cny='450.000000',available_compute_cny=ledger['available_compute_budget'],remaining_noncompute_buffer_cny='50.000000',single_job_buffer_transfer_cny='0.000000',total_including_remaining_buffer_cny=str(worst+50),latest_readonly_proof=N+'/final-readonly-state.json')
next_action='Observe only the new bound sixteen-request private T6 diagnostic. Never repeat qualification, reservation, submit-held, release or source push, and do not start another study during normal queueing. At true terminal/owned cleanup/GPU release/empty line, allow the single monitor to settle once and export in-process; verify every archive/file SHA and independently review every new full output and failure. Preserve original reference bytes, all waits and failures, with no seventeenth request or automatic retry. Current tests vary T6 position/text/seed; they do not establish voice identity or causal quality improvement. No voice registration, public list/authentication/production change. Actual final user approval is still required before separately qualified registration/ready and five-text auditions; full p11/p12 uses official_neutral with the accepted female voice. Completed jobs/monitors remain completed; no colour/PreSTP/pruning rerun or expired-buffer reuse.'
feature=copy.deepcopy(before[paths[0]]['queued_voice_selection_feature'])
feature.update(state='T6_DIAGNOSTIC_'+state,active_T6_deployment=N,active_T6_job=b['job'],active_T6_binding=b,latest_user_feedback=FN+'/user-feedback.json',latest_feedback=FN+'/user-feedback.json',new_user_reply_received=True,user_listening_reply_received=True,final_voice_approved=False,reference_registration_approved=False,T6_full_CPU_qualification=True,T6_GPU_submitted=True,new_T6_samples_verified=0,next=next_action)
follow=copy.deepcopy(before[paths[0]]['queued_followup_study']);follow.update(path=N+'/continuation.json',state=feature['state'],active_deployment=N,active_job=b['job'],local_plan=FN+'/t6-diagnostic-plan.json',execution_allowed=True,next=next_action)
prestp=copy.deepcopy(before[paths[0]]['queued_prestp_study'])
mon=dict(script=N+'/monitor.py',operator=N+'/operator.py',export=N+'/export.py',current=N+'/monitor-current.json',stdout=N+'/monitor.stdout.log',stderr=N+'/monitor.stderr.log',latest_proof=N+'/final-readonly-state.json',active=True,process_count=1,OS_lock_held=True,state=current['stage'],actual_command=processes[0]['CommandLine'],policy='Use exact full command and actual OS lock; initial PID is historical. Recovery only if command absent, lock free, required terminal receipt missing and original evidence SHA-archived.')
candidate=copy.deepcopy(before[N+'/continuation.json'].get('pending_t6_candidate',{}))
candidate.update(state=feature['state'],path=N,continuation=N+'/continuation.json',execution_plan=N+'/reference-execution-plan.json',source_manifest=N+'/voice-source-manifest.json',source_manifest_sha256=sha(H/'voice-source-manifest.json'),source_manifest_is_execution_freeze=True,source_files=semantic['source_files'],whole_modules_compiled=read(H/'build-source-proof.json')['modules'],full_qualification=True,staged=True,frozen=True,execution_allowed=True,new_source_published=True,source_publication=pub,new_GPU_jobs=1,new_reservations=1,binding=b,job=b['job'],native_prompt_cases=16,process_check=N+'/cpu-process-check.json',read_only_status=N+'/final-readonly-state.json',next=next_action)
candidate.update(limitations=['CPU model/PCM/resolver/engine/Slurm/RTP are explicit fixtures; no claim of real speech improvement.', 'Actual GPU UUID, empty processes, batch/job/node identity, source/TTS/config/sampling and service-ready still require runtime evidence.', 'User final voice/registration approval and physical listening remain outstanding.'],historical_local_candidate_file_count=223)
active=dict(kind='female_voice_T6_phrase_order_seed_diagnosis',deployment=N,study=FN,state=feature['state'],scheduler_state=state,reason=f.get('Reason'),phase='16_predeclared_private_native_reference_requests',job=b['job'],binding=b,active_gpu_job=b['job'],active_reservation=b['reservation'],new_reservations=1,GPU_submitted=True,full_qualification=True,actual_new_samples_verified=0,latest_completed_result=copy.deepcopy(before[paths[0]]['active_work']['latest_completed_result']),budget=budget,monitor=mon,latest_user_feedback=FN+'/user-feedback.json',plan=FN+'/t6-diagnostic-plan.json',runtime_plan=N+'/payload/reference-plan.json',pending_t6_candidate=candidate,queued_voice_selection_feature=feature,queued_followup_study=follow,queued_prestp_study=prestp,accepted=False,whole_r13_task_complete=False,next=next_action,updated_epoch=time.time())
updates=[]
for n in paths:
    o=copy.deepcopy(before[n]);o.update(active_work=copy.deepcopy(active),pending_t6_candidate=copy.deepcopy(candidate),queued_voice_selection_feature=copy.deepcopy(feature),queued_followup_study=copy.deepcopy(follow),queued_prestp_study=copy.deepcopy(prestp),current_job=b['job'],current_gpu_job=b['job'],active_GPU_job=b['job'],active_reservation=b['reservation'],current_phase=active['phase'],budget=copy.deepcopy(budget),budget_current=copy.deepcopy(budget),next=next_action,next_check=next_action,latest_read_only_receipt=N+'/final-readonly-state.json',latest_user_feedback=FN+'/user-feedback.json',latest_handoff_archive=(backup/'manifest.json').relative_to(P).as_posix(),last_poll_state=state,last_poll_reason=f.get('Reason'),automation_prompt_update_pending=True,monitor=copy.deepcopy(mon),source_publication=copy.deepcopy(pub),updated_epoch=time.time())
    if n.startswith('output/') or n in (N+'/continuation.json',SN+'/continuation.json',FN+'/continuation.json'):
        o.update(binding=b,state=feature['state'],job=b['job'],reservation=b['reservation'],source_payload_sha256=b['payload_sha256'],qualification_sha256=b['qualification_sha256'],full_qualification=True,frozen=True,staged=True,execution_allowed=True,GPU_submitted=True,new_reservations=1,new_GPU_jobs=1,binding_scope='Only this new 16-request T6 job is active; completed bindings remain historical.')
    elif n==V+'/continuation.json':o.update(state=feature['state'],dependency_job=b['job'],dependency_state=state,full_voice_selector_deployment_qualified=False)
    else:o['binding_scope']='Own result is completed historical evidence; only active_work identifies the new current operator/job. Never repeat completed mutations.'
    if n==N+'/continuation.json':o.update(missing=[],new_source_published=True,source_manifest_draft=False,source_manifest=N+'/voice-source-manifest.json')
    for k,val in [('settled_cny',str(cost)),('other_reserved_cny',budget['other_reserved_cny']),('reserved_cny',str(reserved)),('worst_case_cny',str(worst)),('max_job_cny','2.400000')]:
        if k in o:o[k]=val
    for k in ('latest_actual_observation','latest_runtime_progress'):
        if k in o:o[k]=dict(job=b['job'],state=state,active_gpu_job=b['job'],receipt=N+'/final-readonly-state.json')
    assert (P/n).read_bytes()==(backup/n).read_bytes();save(P/n,o,False);updates.append(dict(path=n,before_sha256=sha(backup/n),after_sha256=sha(P/n)))
for n in extras:
    o=before[n];o.update(active_work=copy.deepcopy(active),pending_t6_candidate=copy.deepcopy(candidate),queued_voice_selection_feature=copy.deepcopy(feature),latest_user_feedback=FN+'/user-feedback.json',updated_epoch=time.time())
    if n.endswith('latest-demo-request.json'):assert o['selected_mp4_sha256']=='80e455a50699cdbbaecb35359e993cf8d685ac76903e0f0babbc995c7f4fe7a3'
    if n==N+'/reference-execution-plan.json':o.update(state=feature['state'],binding=b,job=b['job'],full_qualification=True,frozen=True,staged=True,execution_allowed=True,new_GPU_jobs=1,new_reservations=1,source_manifest_draft=False,missing=[],next=next_action)
    save(P/n,o,False);updates.append(dict(path=n,before_sha256=sha(backup/n),after_sha256=sha(P/n)))
old=PLAYER.read_text('utf8');oldscript=old[old.index('<script>'):]
note=f'T6独立诊断{b["job"]}：{state} / {f.get("Reason")}。822300实际听感已记录：T1–T5两方向均无明显磁音，T6两方向均有电流杂音感，尚未最终选声。新16次完整原生参考请求检查文案、位置与seed，最多2.40元；全部原声和失败保留。结算加全部预留{worst}元，50元缓冲完整；已交付817515 demo不重发。'
new,count=re.subn(r'<p id="next-candidate">.*?</p>','<p id="next-candidate">'+note+'</p>',old,count=1);assert count==1 and new[new.index('<script>'):]==oldscript
PLAYER.write_bytes(new.encode('utf8'));data,_=json.JSONDecoder().raw_decode(new[new.index('const data=')+len('const data='):]);assert len(data)==38 and sum(len(x['chapters']) for x in data)==528
ct=CAN.read_text('utf8');anchor='<H1>r13 · 说话与聆听的切换</H1>';assert ct.count(anchor)==1
added=f'''\n<H2>{b['job']} · T6文案、顺序与seed独立诊断</H2>
<Text>实际822300试听反馈已收到：T1–T5的S1/R5共10段无明显磁音，T6两段说话时有电流杂音感。T6没有早上好，却处于末尾，文案与顺序尚混杂；12段描述对照仍未听审。尚未最终选声或批准登记。</Text>
<Text>新16请求：完整T6首尾、T5对照、前后句各自新合成、互换句序以及seed1002/1003，两方向AB/BA交替。保留完整原48k参考、纯目标文本，省略ref_text；不裁切或处理旧声，不追加、重试或重生已有设计对照。新完整CPU资格通过不等于声音改善。</Text>
<Text>实际{state} / {f.get('Reason')}，1H100最多60分钟2.40元。结算{cost}元加全部预留{reserved}元为{worst}元，50元非计算缓冲完整。此处仅更新文件，实际新结果待独立审查与用户听审。</Text>
<Link href="{(F/'t6-diagnostic-plan.json').as_posix()}">T6原文与16请求计划</Link><Divider/>
'''
CAN.write_text(ct.replace(anchor,anchor+added,1),'utf8',newline='\n')
save(H/'handoff-update.json',dict(files=updates,active_work=active,player=dict(sha256=sha(PLAYER),script_sha256=hashlib.sha256(oldscript.encode()).hexdigest(),groups=38,chapters=528,old_script_unchanged=True),canvas=dict(path=str(CAN),sha256=sha(CAN),file_updated=True,rendered=False),epoch=time.time()))
history=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261111-t6-submit-r1';history.mkdir()
config=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml');raw=config.read_bytes();cfg=tomllib.loads(raw.decode())
(history/'before.toml').write_bytes(raw);(history/'before-prompt.txt').write_bytes(cfg['prompt'].encode())
latest=f'''当前唯一实际T6绑定（2026-11-11，优先于以下全部本地准备/无GPU历史）：active_work={N}，job {b['job']}，实际{state}/{f.get('Reason')}。reservation {b['reservation']}；payloadSHA {b['payload_sha256']}；qualificationSHA {b['qualification_sha256']}。新完整资格、独立终审、冻结与私有源码发布后，仅一次2.40元reserve/submit-held/实际batch逐字节核对/release。禁止重复这些操作、已完成资格或源码push。每轮先读新候选continuation/reference-execution-plan、status/budget、monitor-current及stdout/stderr、完整实际命令与OS锁、final-readonly-state；同时读{FN}的continuation/user-feedback/user-message-source/existing-evidence-inspection/t6-diagnostic-plan及本地适配器原证明。首次接续/实测/审查/发布完整读automation-history/hpc3-r13-20261111-t6-submit-r1/before-prompt及原始证明。
只观察这一次16请求私有T6诊断，不存在AY/AZ/STOP控制队列。原S1/R5完整48k参考不变、原生inline、ref_text省略、纯目标文本。完整T6 seed1001首尾各一次、T5对照、前句/后句分别新合成、句序互换、完整T6 seed1002/1003，两方向AB/BA交替。14组请求SHA，首尾[1,16]/[2,15]是预声明同请求，不证明PCM或声线相同。无第17次、自动重试、裁切、降噪、淡入、调音量或速度，所有原始开头/结尾/响应/等待/失败保留。已有822300 T6设计对照不再生成。S1/R5未最终选定/登记，不改公开列表、认证、生产或旧冻结。
822300及819892实际回复均已到，不再催问或运行new_user_reply=false旧脚本。822300反馈仅12参考样本：T1–T5两方向10段无明显磁音，T6两方向说话有电流杂音感；12设计对照未听审。T6无早上好但处于最后四次，文案/顺序混杂，不能凭数值/HTTP/同seed判断听感、因果、同声线。助手无音频输入不得虚构听过。822300已结算导出发布，SCP255原因未知；七旧监控均完整命令0/锁释放，不重启，不混同0xC000013A。
新{semantic['source_files']}冻结文件、整模块compile、31外部实际源码SHA、95模型路径大小/配置补充SHA，实际安装协议/adapter/tokenizer16例、原参考39/pending36/scope37/运行40/入口19/选声40/原gateway12/新生命周期22以及新AX/AY、CPU HTTP/WebRTC/allocator/TTS/Silero/浏览器完整资格通过。此前新候选19本地测试/27子负例及纯数据15/61子负例不重跑或重复累计，仍绑定原源码；CPU模型/PCM/resolver/engine/Slurm/RTP替身明确，实际import CUDA未初始化/未载语音模型，不算声音改善。旧822300221冻结文件不变。见新semantic-qualification/independent-final-audit/cpu-validation-complete/cpu-process-check/legacy-integrity。实测仍须实际UUID/初始空进程、job/node/batch、31SHA、三普通TTS库/配置/sampling及service-ready；全部警告/未通过保留。实际voxcpm导入102.777秒期间45秒faulthandler诊断栈两次、pynvml/CUDA环境和vllm._C警告原文保留；最终exit0/timed_out=false/归属清理完成，不将诊断栈误当进程超时或声学因果。
普通1H100/12核/240G、3540软限/3600硬限、最多2.40、不续租。真实结算{cost}、全部预留{reserved}（本线2.40/其它{reserved-Decimal('2.40')}），最坏{worst}，450计算余{ledger['available_compute_budget']}，50非计算缓冲完整、500硬限。不得复用已结算预留或818315过期授权；完整3GPU14.40仍需后续单独预算决定，先完成准备。
新唯一隐藏监控完整命令1、OS锁持有、observing、stderr0；旧七完整命令0/锁释放，initial PID仅历史。正常排队无新结果结束当轮，不开其它研究。一旦终态继续归属清理/GPU释放/本线空后一次settle及进程内export和逐SHA下载，随后该新作业独立原始证据审查，不继承旧结果。若export下载失败，先证实完整命令无现存/锁释放/缺终态回执并逐SHA归档，再仅补缺；远端既有归档不重导出。不得依据旧observing重启。
新中英文私有main {pub['commit']}，{pub['files']}文件零媒体，一次实际push/远端HEAD/干净树和source-publication-byte-proof为据，不重推。源码发布时无作业，最新绑定以本段及本地真实job/submit/release回执为准。18处接续、新执行计划和demo/user-request逐SHA备份更新，播放器38组528章脚本数据不变，Canvas仅文件更新未声称渲染。后续生成完整试听对照；用户认可后另走原认证登记/ready与五句试听，完整p11/p12使用official_neutral黑裙双手身前原图和认可女声，动作中插话/停旧任务/完整新任务/恢复自然尾，双方声原速全部等待失败。男声暂缓，817515已交付demo不重发；整体验收未完成，继续30分钟定时。

以下保留此前准备及已完成结果原始历史，以以上唯一新绑定与实时回执为准：

'''
prompt=latest+cfg['prompt'];(history/'after-prompt.txt').write_bytes(prompt.encode())
request=dict(id='hpc3-r13',mode='update',kind='heartbeat',name=cfg['name'],prompt=prompt,rrule=cfg['rrule'],status=cfg['status'],targetThreadId=cfg['target_thread_id'])
for source,dest in [('notification_policy','notificationPolicy'),('destination','destination')]:
    if source in cfg:request[dest]=cfg[source]
save(history/'update-request.json',request)
proofs=[N+'/'+n for n in ('continuation.json','reference-execution-plan.json','voice-source-manifest.json','cpu-validation-complete.json','semantic-qualification.json','independent-final-audit.json','cpu-process-check.json','legacy-integrity.json','budget-preflight.json','source-freeze-final.json','submission-preflight.json','submission-attempt.json','submission-result-local.json','submission-release-proof.json','job.json','reservation.json','release.json','monitor-launch.json','monitor-process-check.json','monitor-lock-proof.json','final-readonly-state.json','private-publication.json','source-publication-byte-proof.json','handoff-update.json','qualification-preparation-r1/receipt.json','qualification-handoff-r1.json','local-runtime-probes-r1/receipt.json')]+[FN+'/user-feedback.json',FN+'/user-message-source.json',FN+'/t6-diagnostic-plan.json',FN+'/existing-evidence-inspection.json',FN+'/heartbeats/20261111-070113-r1/receipt.json',extras[1]]
for n in proofs:
    dst=history/'original-proof'/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((P/n).read_bytes())
save(history/'raw-proof-manifest.json',dict(files={n:dict(sha256=sha(P/n),archive='original-proof/'+n) for n in proofs},before_prompt_sha256=sha(history/'before-prompt.txt'),after_prompt_sha256=sha(history/'after-prompt.txt'),epoch=time.time()))
save(H/'handoff-complete.json',dict(continuations=18,additional_files=3,active_work=active,budget=budget,source_publication=pub,automation_update_pending=True,automation_request=str(history/'update-request.json'),epoch=time.time()))
print(json.dumps(dict(job=b['job'],state=state,reason=f.get('Reason'),continuations=18,budget=budget,source_commit=pub['commit'],automation_request=str(history/'update-request.json'))))