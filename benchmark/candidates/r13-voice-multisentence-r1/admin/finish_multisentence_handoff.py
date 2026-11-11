from pathlib import Path
from decimal import Decimal
import copy,hashlib,importlib.util,json,msvcrt,re,subprocess,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
N='deployment/r13-voice-multisentence-20261111-r1';H=P/N
SN='deployment/r13-voice-multisentence-study-20261111-r1';S=P/SN
V='deployment/r13-voice-selection-study-20261110-r1'
CAN=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx')
PLAYER=P/'output/r13-transition-20261031-r1/对照播放.html'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d,exclusive=True):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x' if exclusive else 'w',encoding='utf8',newline='\n') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')
spec=importlib.util.spec_from_file_location('active_operator',H/'operator.py');op=importlib.util.module_from_spec(spec);spec.loader.exec_module(op)
b=op.binding();status=op.remote('status',b);ledger=op.budget();f=status['scheduler'] or {};state=f.get('JobState') or (status['accounting'][1] if status['accounting'] else None)
assert state in ('PENDING','RUNNING','CONFIGURING'),('Terminal requires same-turn follow-through',state)
pub=read(H/'private-publication.json');assert pub['remote_HEAD_verified'] and pub['working_tree_clean'] and pub['job']==b['job']
query="[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; $rows=@(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
cp=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=30);assert cp.returncode==0
allprocs=json.loads(cp.stdout);locks=[];processes=[];logs={}
names=[H.name,'r13-voice-refinement-20261110-r1','r13-voice-audition-20261110-r2','r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1']
for name in names:
 d=P/'deployment'/name;pattern=re.compile(re.escape(name)+r'[\\/]monitor(?:-adapted)?\.py')
 rows=[x for x in allprocs if pattern.search(x.get('CommandLine') or '')];processes+=rows
 held=False;error=None;lock=d/'monitor.lock'
 if lock.exists():
  with lock.open('r+b') as stream:
   stream.seek(0)
   try:msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1);stream.seek(0);msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
   except OSError as e:held=True;error=dict(type=type(e).__name__,errno=e.errno,winerror=e.winerror)
 locks.append(dict(deployment=name,held=held,error=error,process_count=len(rows)))
 logs[name]={}
 for n in ('monitor-current.json','monitor.stdout.log','monitor.stderr.log'):
  p=d/n
  if p.exists():logs[name][n]=dict(bytes=p.stat().st_size,sha256=sha(p),text=p.read_text('utf8',errors='replace'))
 if name==H.name:assert len(rows)==1 and held
 else:assert not rows and not held
current=read(H/'monitor-current.json');assert current['binding']==b and current['stage']=='observing' and not (H/'monitor.stderr.log').stat().st_size
assert Path(processes[0]['ExecutablePath']).resolve()==Path(op.__file__).parents[2].joinpath('environments/liveact-validation/python.exe').resolve()
entry=next(x for x in ledger['entries'] if x['reservation_id']==b['reservation']);assert entry['state']=='bound' and entry['job_id']==b['job'] and entry['reserved_cost']=='2.400000'
cost=Decimal(ledger['settled_compute_cost']);reserved=Decimal(ledger['pending_reserved_cost']);worst=cost+reserved
assert worst<=450 and Decimal(ledger['noncompute_buffer'])==50 and worst+50<=500
fresh=dict(binding=b,status=status,budget=ledger,monitor_current=current,processes=processes,OS_locks=locks,monitor_logs=logs,epoch=time.time(),source_publication=pub)
save(H/'final-readonly-state.json',fresh)
paths=[x['path'] for x in read(S/'initial-readonly/continuation-overview.json')]+[SN+'/continuation.json',N+'/continuation.json']
assert len(paths)==16 and len(set(paths))==16
demo='deployment/r13-host-step-observe-20261110-r1/latest-demo-request.json';request=V+'/user-request.json'
backup=H/'handoff-before';backup.mkdir();before={};archive=[]
for n in paths+[demo,request]:
 p=P/n;raw=p.read_bytes();before[n]=json.loads(raw);t=backup/n;t.parent.mkdir(parents=True,exist_ok=True)
 with t.open('xb') as out:out.write(raw)
 archive.append(dict(path=n,backup=t.relative_to(P).as_posix(),sha256=sha(p)))
for p in (PLAYER,CAN):
 t=backup/p.name
 with t.open('xb') as out:out.write(p.read_bytes())
 archive.append(dict(path=str(p),backup=t.relative_to(P).as_posix(),sha256=sha(p)))
save(backup/'manifest.json',dict(files=archive,epoch=time.time()))
budget=dict(settled_cny=str(cost),other_reserved_cny=str(reserved-Decimal('2.40')),current_job_reserved_cny='2.400000',all_reserved_cny=str(reserved),worst_case_cny=str(worst),cap_cny='500.000000',compute_limit_cny='450.000000',available_compute_cny=ledger['available_compute_budget'],remaining_noncompute_buffer_cny='50.000000',single_job_buffer_transfer_cny='0.000000',total_including_remaining_buffer_cny=str(worst+50),latest_readonly_proof=N+'/final-readonly-state.json')
next_action='Observe only this new 24-request private six-text S1/R5 job with its exact operator, monitor and four-field binding. Never repeat qualification/reserve/submit/release or launch another study during normal queueing. After real terminal/owned cleanup/GPU release/empty line, the unique monitor settles once and exports in-process; verify every SHA, then independently review all 24 full outcomes and failures. Compare six texts, two directions, design/reference modes without claiming voice identity or causality. Actual user hearing remains required. No reference registration, public list, authentication, production/avatar voice change. Old completed jobs and monitors stay untouched. No colour/PreSTP/pruning rerun.'
feature=copy.deepcopy(before[paths[0]]['queued_voice_selection_feature'])
feature.update(state='MULTISENTENCE_'+state,active_multisentence_deployment=N,active_multisentence_job=b['job'],active_multisentence_binding=b,latest_feedback=SN+'/user-feedback.json',new_user_reply_received=True,final_voice_approved=False,reference_registration_approved=False,multisentence_full_CPU_qualification=True,multisentence_GPU_submitted=True,new_multisentence_samples_verified=0,next=next_action)
for k in ('active_refinement_job','active_refinement_binding','active_refinement_deployment'):feature.pop(k,None)
follow=copy.deepcopy(before[paths[0]]['queued_followup_study']);follow.update(path=N+'/continuation.json',state=feature['state'],active_deployment=N,active_job=b['job'],next=next_action)
prestp=copy.deepcopy(before[paths[0]]['queued_prestp_study'])
mon=dict(script=N+'/monitor.py',operator=N+'/operator.py',export=N+'/export.py',current=N+'/monitor-current.json',stdout=N+'/monitor.stdout.log',stderr=N+'/monitor.stderr.log',latest_proof=N+'/final-readonly-state.json',active=True,process_count=1,OS_lock_held=True,state=current['stage'],actual_command=processes[0]['CommandLine'],policy='Only exact active command and actual OS lock; old initial PID is historical. No restart unless exact process absent, OS lock free, required terminal receipt missing and evidence archived.')
active=dict(kind='female_voice_multisentence_diagnosis',study=SN,deployment=N,state=feature['state'],scheduler_state=state,reason=f.get('Reason'),phase='24_predeclared_six_text_private_synthesis',job=b['job'],binding=b,active_gpu_job=b['job'],active_reservation=b['reservation'],new_reservations=1,GPU_submitted=True,full_qualification=True,actual_new_samples_verified=0,budget=budget,monitor=mon,feedback=SN+'/user-feedback.json',plan=SN+'/multisentence-plan.json',queued_voice_selection_feature=feature,queued_followup_study=follow,queued_prestp_study=prestp,accepted=False,whole_r13_task_complete=False,next=next_action,updated_epoch=time.time())
updates=[]
for n in paths:
 o=copy.deepcopy(before[n]);o.update(active_work=copy.deepcopy(active),queued_voice_selection_feature=copy.deepcopy(feature),queued_followup_study=copy.deepcopy(follow),queued_prestp_study=copy.deepcopy(prestp),current_job=b['job'],current_gpu_job=b['job'],active_GPU_job=b['job'],active_reservation=b['reservation'],current_phase=active['phase'],budget=copy.deepcopy(budget),budget_current=copy.deepcopy(budget),next=next_action,next_check=next_action,latest_read_only_receipt=N+'/final-readonly-state.json',latest_user_feedback=SN+'/user-feedback.json',latest_handoff_archive=(backup/'manifest.json').relative_to(P).as_posix(),last_poll_state=state,last_poll_reason=f.get('Reason'),automation_prompt_update_pending=True,monitor=copy.deepcopy(mon),source_publication=copy.deepcopy(pub),updated_epoch=time.time())
 for k,v in [('settled_cny',str(cost)),('other_reserved_cny',budget['other_reserved_cny']),('reserved_cny',str(reserved)),('worst_case_cny',str(worst)),('max_job_cny','2.400000')]:
  if k in o:o[k]=v
 for k in ('latest_actual_observation','latest_runtime_progress'):
  if k in o:o[k]=dict(job=b['job'],state=state,active_gpu_job=b['job'],receipt=N+'/final-readonly-state.json')
 if n.startswith('output/') or n in (N+'/continuation.json',SN+'/continuation.json'):
  o.update(binding=b,state=feature['state'],job=b['job'],reservation=b['reservation'],source_payload_sha256=b['payload_sha256'],qualification_sha256=b['qualification_sha256'],full_qualification=True,GPU_submitted=True,new_reservations=1,binding_scope='New independently qualified 24-request private test; old completed bindings are historical only.')
 elif n==V+'/continuation.json':
  o.update(state=feature['state'],dependency_job=b['job'],dependency_state=state,active_GPU_job_unchanged=None,reference_only_deployment_qualified=True,full_voice_selector_deployment_qualified=False)
 else:o['binding_scope']='Own deployment outcome is historical; current binding/operator/budget exclusively in active_work. Never repeat completed operations.'
 assert (P/n).read_bytes()==(backup/n).read_bytes();save(P/n,o,False)
 updates.append(dict(path=n,before_sha256=sha(backup/n),after_sha256=sha(P/n)))
for n in (demo,request):
 o=before[n];o.update(queued_voice_selection_feature=copy.deepcopy(feature),active_work=copy.deepcopy(active),latest_user_feedback=SN+'/user-feedback.json',updated_epoch=time.time())
 if n==demo:assert o['selected_mp4_sha256']=='80e455a50699cdbbaecb35359e993cf8d685ac76903e0f0babbc995c7f4fe7a3'
 save(P/n,o,False)
old=PLAYER.read_text('utf8');oldscript=old[old.index('<script>'):]
note=f'多句开头稳定性测试{b["job"]}：{state} / {f.get("Reason")}。已记录819892实际反馈，尚未选定。六句×S1/R5×设计/原声参考共24次完整私有请求，最多2.40元；保留全部开头结尾与失败，不登记或替换数字人声音。结算加全部预留{worst}元，50元非计算缓冲保留；旧817515完整demo不重发。'
new,count=re.subn(r'<p id="next-candidate">.*?</p>','<p id="next-candidate">'+note+'</p>',old,count=1);assert count==1 and new[new.index('<script>'):]==oldscript
PLAYER.write_bytes(new.encode('utf8'));data,_=json.JSONDecoder().raw_decode(new[new.index('const data=')+len('const data='):]);assert len(data)==38 and sum(len(x['chapters']) for x in data)==528
ct=CAN.read_text('utf8');anchor='<H1>r13 · 说话与聆听的切换</H1>';assert ct.count(anchor)==1
added=f'''\n<H2>{b['job']} · S1/R5六句开头稳定性测试</H2>
<Text>819892实际反馈已收到，尚未选定：S1/R1/R2听感相似，R5也不错，但早上好不稳带磁音；R3有时拖，R4/R6急。本次按要求测试原句、换问候、无问候、早上好移至中间及两句日常表达。两方向、设计和完整原声参考两方式，共24次，全部开头结尾及失败保留。</Text>
<Text>当前{state} / {f.get('Reason')}；新独立完整CPU资格通过，最多1H100/60分钟2.40元。未登记、未公开选声或替换数字人声音。累计{cost}元加全部预留{reserved}元为{worst}元，50非计算缓冲完整。实际新声音仍待生成和听审，数值检查不代替听感。</Text>
<Link href="{(S/'multisentence-plan.json').as_posix()}">六句完整原文与比较方案</Link><Divider/>
'''
ct=ct.replace(anchor,anchor+added,1).replace('819892 · 完整女声对照已就绪，听感待确认','819892 · 原始对照与已收到的听感反馈')
ct=ct.replace('当前无活动GPU：累计402.862675元加全部预留39.600000元为442.462675元','819892结算时累计402.862675元加预留39.600000元为442.462675元；最新状态见顶部')
ct=ct.replace('开头“早上好”不稳/磁音感及播音腔仍待用户实际对照。','用户已反馈S1/R1/R2听感相似、开头仍不稳，R5也不错但同样磁音；R3偏拖、R4/R6偏急。')
CAN.write_text(ct,'utf8',newline='\n')
save(H/'handoff-update.json',dict(files=updates,active_work=active,player=dict(sha256=sha(PLAYER),script_sha256=hashlib.sha256(oldscript.encode()).hexdigest(),groups=38,chapters=528,old_script_unchanged=True),canvas=dict(path=str(CAN),sha256=sha(CAN),file_updated=True,rendered=False),epoch=time.time()))
history=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261111-voice-multisentence-submit-r1';history.mkdir()
config_path=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml');raw=config_path.read_bytes();cfg=tomllib.loads(raw.decode())
(history/'before.toml').write_bytes(raw);(history/'before-prompt.txt').write_bytes(cfg['prompt'].encode())
latest=f'''当前唯一实际绑定（2026-11-11，优先于所有历史准备/等待/无GPU段落）：active_work={N}，job {b['job']}，实际{state}/{f.get('Reason')}。reservation {b['reservation']}，payloadSHA {b['payload_sha256']}，qualificationSHA {b['qualification_sha256']}。新完整资格/终审/冻结后，仅一次2.40元新reserve、submit-held、实际batch逐字节核对、release。禁止重复这些动作、已完成资格或源码push。每轮先读新部署continuation/reference-execution-plan、status/budget、monitor-current/stdout/stderr、完整实际命令与OS锁、final-readonly-state，并读{SN}/user-feedback和multisentence-plan。首次接续/实测/审查/发布完整读automation-history/hpc3-r13-20261111-voice-multisentence-submit-r1的before-prompt与原始证明。
只观察这一次新24请求私有六句测试；不存在AY/AZ/STOP控制队列。六句×S1/R5两方向×原描述设计/原生inline ref_audio两方式，seed1001。完整原参考48k WAV不变、ref_text省略，reference方式只纯目标文本，设计描述仅离线。所有响应/失败完整保留，无第25次、重试、裁切、降噪、淡入、调音量或速度。S1/R5未最终批准/登记，不改公开列表、认证、生产声音或旧冻结。用户819892实际新回复已记录，不再催旧问题或运行断言new_user_reply=false的旧脚本。用户要求检验开头不稳/磁音是否随句子变化；不能凭数值、HTTP或同seed断言听感/因果/同声线。
新221冻结文件整模块compile，31实际HPC外部SHA、95模型路径大小/配置补充SHA，实际协议/adapter/tokenizer24例；原参考39、多句22、pending36、scope37、运行40、入口19、选声40、原gateway12、生命周期22，完整AX/AY及CPU HTTP/WebRTC/allocator/TTS/Silero/浏览器资格通过。模型/PCM/resolver/engine/Slurm/RTP替身明确，实际import CUDA未初始化/未载模型，不算声音改善；同检查跨OS不重复累计。见semantic-qualification/independent-final-audit/cpu-validation-complete/cpu-process-check/legacy-integrity。GPU实测仍须实际UUID/空进程、job/node/batch、31SHA、三TTS库/配置/sampling及service-ready；警告与未通过保留。
普通1H100、12核、240G，3540软限/3600硬限、最多2.40，不续租。真实结算{cost}、全部预留{reserved}（本线2.40/其它{reserved-Decimal('2.40')}），最坏{worst}元，450计算余{ledger['available_compute_budget']}，50缓冲完整，500硬限。不得复用819892/819398已结算预留或818315过期缓冲；完整3GPU14.40当前仍需后续单独预算决定，先完成准备。
新唯一隐藏监控实际完整命令1/OS锁持有/observing/stderr0，旧六监控命令0/锁释放；initial PID仅历史，不据旧observing重启。新monitor终态/归属进程退出/GPU释放/本线空后一次settle，在监控进程内调用export并逐SHA校验，不启动旧export子进程；旧0xC000013A原因未定，不声称修复。恢复仍须完整命令不存在/OS锁释放/缺终态回执并逐SHA归档。正常排队无新结果结束当轮；一旦有终态，继续释放/结算/导出SHA及该新作业独立原始证明审查，不继承旧结果。
源码中英文私有main {pub['commit']}，{pub['files']}文件零媒体，真实push/远端HEAD/干净树与byte-proof为据，不重推。播放器38组528章脚本数据不变，Canvas仅文件更新未声称渲染。16处接续及demo/user-request备份更新。之后生成可完整试听对照；助手无音频输入不得虚构听过，用户认可后才另走原认证登记/ready及五句试听。后续完整demo用official_neutral黑裙双手身前原图与认可女声，完整p11/p12动作中打断/停旧任务/新任务/恢复自然尾，双方声原速所有等待失败。男声暂缓，817515已交付demo不重发；整体验收未完成，继续30分钟定时。
\n以下为此前准备阶段与历史证据，当前绑定/阶段以上述实际新回执为准：\n\n'''
prompt=latest+cfg['prompt'];(history/'after-prompt.txt').write_bytes(prompt.encode())
request=dict(id='hpc3-r13',mode='update',kind='heartbeat',name=cfg['name'],prompt=prompt,rrule=cfg['rrule'],status=cfg['status'],targetThreadId=cfg['target_thread_id'])
for source,dest in [('notification_policy','notificationPolicy'),('destination','destination')]:
 if source in cfg:request[dest]=cfg[source]
save(history/'update-request.json',request)
proofs=[N+'/'+n for n in ('continuation.json','reference-execution-plan.json','voice-source-manifest.json','cpu-validation-complete.json','semantic-qualification.json','independent-final-audit.json','cpu-process-check.json','legacy-integrity.json','submission-preflight.json','submission-result-local.json','submission-release-proof.json','job.json','reservation.json','release.json','monitor-launch.json','monitor-process-check.json','monitor-lock-proof.json','final-readonly-state.json','private-publication.json','source-publication-byte-proof.json','handoff-update.json')]+[SN+'/user-feedback.json',SN+'/multisentence-plan.json',demo]
for n in proofs:
 t=history/'original-proof'/n;t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes((P/n).read_bytes())
save(history/'raw-proof-manifest.json',dict(files={n:dict(sha256=sha(P/n),archive='original-proof/'+n) for n in proofs},before_prompt_sha256=sha(history/'before-prompt.txt'),after_prompt_sha256=sha(history/'after-prompt.txt'),epoch=time.time()))
save(H/'handoff-complete.json',dict(continuations=16,active_work=active,budget=budget,source_publication=pub,automation_update_pending=True,automation_request=str(history/'update-request.json'),epoch=time.time()))
print(json.dumps(dict(job=b['job'],state=state,reason=f.get('Reason'),continuations=16,budget=budget,source_commit=pub['commit'],automation_request=str(history/'update-request.json'))))
