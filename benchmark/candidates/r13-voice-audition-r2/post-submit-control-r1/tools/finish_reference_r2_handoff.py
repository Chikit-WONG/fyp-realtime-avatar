"""Persist current facts, preserve history, prepare the existing automation update."""
from pathlib import Path
from decimal import Decimal
import copy,hashlib,importlib.util,json,msvcrt,re,subprocess,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project');N='deployment/r13-voice-audition-20261110-r2';H=P/N
V='deployment/r13-voice-selection-study-20261110-r1';OLD='deployment/r13-voice-audition-20261110-r1'
C=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx')
player=P/'output/r13-transition-20261031-r1/对照播放.html'
AUTO=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml')
history=P/'output/r13-transition-20261031-r1/automation-history/hpc3-r13-20261110-voice-reference-r2-submit-r1'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d,exclusive=True):
 p.parent.mkdir(parents=True,exist_ok=True)
 raw=(json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode()
 if exclusive:
  with p.open('xb') as f:f.write(raw)
 else:
  t=p.with_name(p.name+'.reference-update.tmp')
  with t.open('xb') as f:f.write(raw)
  t.replace(p)
sp=importlib.util.spec_from_file_location('reference_current_operator',H/'post-submit-control-r1/operator_adapter.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding();status=op.remote('status',b);ledger_before=sha(op.LEDGER);report=op.budget();assert sha(op.LEDGER)==ledger_before
f=status['scheduler'];assert f and f['JobState'] in ('PENDING','RUNNING') and f.get('Reason')!='JobHeldUser',status
state=f['JobState'];reason=f.get('Reason');now=time.time();pub=read(H/'private-publication.json');assert pub['state']=='complete' and pub['job']==b['job']
query="[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $rows = @(Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^pythonw?\\.exe$' -and $_.CommandLine -match 'r13-[^\\s]+[\\\\/]monitor(?:-adapted)?\\.py' } | Select-Object ProcessId,ParentProcessId,ExecutablePath,CommandLine); ConvertTo-Json -InputObject $rows -Depth 3 -Compress"
p=subprocess.run(['powershell','-NoProfile','-Command',query],capture_output=True,text=True,encoding='utf8',timeout=40);assert p.returncode==0,p.stderr
actual=json.loads(p.stdout);ours=[r for r in actual if H.name in r['CommandLine']];assert len(ours)==1
current=read(H/'monitor-current.json');assert current['binding']==b and current['stage']=='observing' and current['pid']==ours[0]['ProcessId']
locks=[]
for root,expected in [(H,True)]+[(P/'deployment'/name,False) for name in ('r13-colour-observe-20261110-r1','r13-host-step-observe-20261110-r1','r13-backend-observe-20261109-r1','r13-decode-observe-20261109-r1')]:
 path=root/'monitor.lock';before=path.read_bytes();error=None
 with path.open('r+b') as handle:
  handle.seek(0)
  try:msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1);handle.seek(0);msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1);held=False
  except OSError as e:held=True;error=dict(errno=e.errno,winerror=e.winerror)
 assert held==expected and before==path.read_bytes()
 if not expected:assert not any(root.name in row['CommandLine'] for row in actual)
 assert (root/'monitor.stderr.log').stat().st_size==0
 locks.append(dict(deployment=root.relative_to(P).as_posix(),OS_lock_held=held,error=error,files={n:dict(bytes=(root/n).stat().st_size,sha256=sha(root/n)) for n in (('monitor-adapted.py' if root==H else 'monitor.py'),'monitor-current.json','monitor.stdout.log','monitor.stderr.log')},current=read(root/'monitor-current.json')))
assert not (P/OLD/'job.json').exists() and not (P/OLD/'monitor-current.json').exists()
settled=Decimal(report['settled_compute_cost']);reserved=Decimal(report['pending_reserved_cost']);worst=settled+reserved
entry=next(e for e in report['entries'] if e['job_id']==b['job']);assert entry['reservation_id']==b['reservation'] and entry['reserved_cost']=='2.400000' and entry['state']=='bound'
assert worst<=450 and Decimal(report['noncompute_buffer'])==50 and worst+50<=500
budget=dict(settled_cny=str(settled),other_reserved_cny=str(reserved-Decimal('2.40')),current_job_reserved_cny='2.400000',all_reserved_cny=str(reserved),worst_case_cny=str(worst),cap_cny='500.000000',compute_limit_cny='450.000000',available_compute_cny=report['available_compute_budget'],remaining_noncompute_buffer_cny='50.000000',single_job_buffer_transfer_cny='0.000000',total_including_remaining_buffer_cny=str(worst+50),reservation_reused_after_definitive_prejob_rejection=True,no_second_reservation=True,latest_readonly_proof=N+'/final-readonly-state.json')
save(H/'final-readonly-state.json',dict(binding=b,status=status,budget=budget,ledger_sha256=ledger_before,actual_processes=actual,process_query=query,monitor=current,monitor_locks=locks,source_publication=pub,old_job_operations_repeated=False,epoch=now))
paths=['output/r13-transition-20261031-r1/continuation.json','output/r13-transition-20261031-r1/monitor-handoff.json']
paths += ['deployment/'+n+'/continuation.json' for n in ('r13-idle-inventory-20261107-r1','r13-decode-observe-20261109-r1','r13-reserve-exchange-study-20261109-r1','r13-backend-observe-20261109-r1','r13-post-backend-study-20261110-r1','r13-host-step-observe-20261110-r1','r13-post-host-step-study-20261110-r1','r13-colour-observe-20261110-r1','r13-voice-selection-study-20261110-r1','r13-voice-audition-20261110-r1','r13-voice-audition-20261110-r2')]
backup=H/'handoff-before';backup.mkdir();archive=[];before_states={}
for n in paths:
 p=P/n;raw=p.read_bytes();before_states[n]=json.loads(raw);t=backup/n;t.parent.mkdir(parents=True,exist_ok=True);t.write_bytes(raw);archive.append(dict(path=n,sha256=sha(p),backup=t.relative_to(P).as_posix()))
for src,name in ((player,'player.html'),(C,'canvas.tsx')):
 t=backup/name;t.write_bytes(src.read_bytes());archive.append(dict(path=str(src),sha256=sha(src),backup=t.relative_to(P).as_posix()))
save(backup/'manifest.json',dict(files=archive,epoch=now))
next_action='Read only this bound reference job status/budget, full actual monitor command line, OS lock and receipts. Normal PENDING without results ends the round. No repeat qualification, reservation, sbatch, release, source push, or old monitor restart. At actual terminal/owned cleanup/GPU release/empty own lane, unique monitor settles/exports/SHA once. Review every complete original reference and failure; no description readout, cutoff or clipping may be hidden. Perceived gender/naturalness are unverified until listening. Only afterward independently qualify original authenticated registration/ready and five same-text auditions; user chooses before full ongoing p11/p12 action interruption/recovery. No automatic colour/PreSTP/pruning or expired buffer reuse.'
feature=dict(path=V+'/continuation.json',user_request=V+'/user-request.json',audition_plan=V+'/audition-plan.json',reference_design_plan=V+'/audition-probe-r1/reference-design-plan.json',runtime_adapter_proof=V+'/audition-runtime-r1/runtime-adapter-complete.json',state='REFERENCE_GENERATION_'+state,requested_voice_options=['女声','男声'],listen_before_select=True,reference_deployment=N,reference_job=b['job'],reference_registration_performed=False,reviewed_new_references=0,real_same_text_auditions=0,voice_naturalness_improved=None,full_avatar_GPU_qualification=False,production_changed=False,authentication_changed=False,next=next_action)
mon=dict(script=N+'/monitor-adapted.py',operator=N+'/post-submit-control-r1/operator_adapter.py',export=N+'/export-adapted.py',supplement=N+'/post-submit-control-r1/source-manifest.json',current=N+'/monitor-current.json',stdout=N+'/monitor.stdout.log',stderr=N+'/monitor.stderr.log',launch=N+'/monitor-launch.json',latest_proof=N+'/final-readonly-state.json',active=True,process_count=1,OS_lock_held=True,initial_pid_historical_only=True,policy='Recheck full actual command and OS lock. Recover only if no actual process, lock released, terminal receipt missing and all previous monitor files archived by SHA. Completed export_ready monitors do not restart.')
follow=dict(path=V+'/continuation.json',state='WAIT_FOR_REAL_REFERENCES_THEN_SAME_TEXT_AUDITIONS',user_priority=True,full_action_interruption_required=True,next=next_action)
prestp=copy.deepcopy(before_states[paths[0]].get('queued_prestp_study',{}))
active=dict(kind='independent_voice_reference_generation',deployment=N,state=state,reason=reason,phase='awaiting_reference_GPU_allocation' if state=='PENDING' else 'reference_generation',binding=b,job=b['job'],active_gpu_job=b['job'],active_reservation=b['reservation'],payload_sha256=b['payload_sha256'],qualification_sha256=b['qualification_sha256'],CPU_qualified=True,qualification_scope='references-only; full CPU regressions, actual imports and resource test-only, not live avatar/voice quality',GPU_submitted=True,GPU_quality_accepted=False,reviewed_new_references=0,new_reservations=0,reused_unbound_reservation=True,registration_performed=False,resources=dict(gpus=1,cpus=12,memory='240G',soft_seconds=3540,hard_seconds=3600,maximum_cny='2.400000'),monitor=mon,budget=budget,source_publication=pub,CPU_proof=N+'/semantic-qualification.json',independent_final_audit=N+'/independent-final-audit.json',prior_failed_submission=OLD+'/submission-rejection-readback.json',queued_voice_selection_feature=feature,queued_followup_study=follow,queued_prestp_study=prestp,latest_demo_request='deployment/r13-host-step-observe-20261110-r1/latest-demo-request.json',accepted=False,whole_r13_task_complete=False,next=next_action,updated_epoch=now)
updates=[]
for n,old in before_states.items():
 d=copy.deepcopy(old)
 d.update(active_work=copy.deepcopy(active),queued_voice_selection_feature=copy.deepcopy(feature),queued_followup_study=copy.deepcopy(follow),current_gpu_job=b['job'],active_reservation=b['reservation'],current_phase=active['phase'],budget=copy.deepcopy(budget),budget_current=copy.deepcopy(budget),next=next_action,next_check=next_action,latest_read_only_receipt=N+'/final-readonly-state.json',latest_handoff_archive=(backup/'manifest.json').relative_to(P).as_posix(),automation_prompt_update_pending=True,updated_epoch=now)
 if n.startswith('output/'):
  d.update(binding=b,current_job=b['job'],monitor=mon,current_job_receipt=N+'/job.json',CPU_proof=N+'/semantic-qualification.json',source_publication=pub,binding_scope='Current reference-only job; older revision/outcome fields remain historical.')
 elif n==N+'/continuation.json':
  d.update(state=state,reason=reason,job=b['job'],reservation=b['reservation'],binding=b,payload_sha256=b['payload_sha256'],qualification_sha256=b['qualification_sha256'],full_CPU_qualification=True,GPU_submitted=True,new_reservations=0,reused_existing_unbound_reservation=True,monitor=mon,source_publication=pub,reference_execution_plan=N+'/reference-execution-plan.json',reference_registration_performed=False,reviewed_new_references=0)
 elif n==V+'/continuation.json':
  d.update(state=feature['state'],reference_deployment=N,reference_job=b['job'],reference_phase_CPU_qualified=True,reference_phase_submitted=True,controller_implemented=True,controller_scope='reference-generation-only',full_GPU_qualification=False,full_CPU_qualification=False,full_voice_selector_deployment_qualified=False,reference_registration_performed=False,reviewed_new_references=0,natural_voice_samples=0,real_same_text_auditions=0,production_changed=False,authentication_changed=False)
 elif n==OLD+'/continuation.json':
  d.update(state='SBATCH_REJECTED_BEFORE_JOB_RESERVATION_ADOPTED_BY_R2',job=None,sbatch_attempted=True,accepted_GPU_jobs=0,GPU_submitted=False,reservation=b['reservation'],reservation_adopted_by=N,actual_GPU_cost='0.000000',original_frozen_payload_preserved=True,rejection_proof=OLD+'/submission-rejection-readback.json')
 else:d['binding_scope']='Original completed binding is historical; active_work identifies the current independent reference-only task. Never repeat old completed operations.'
 save(P/n,d,False);updates.append(dict(path=n,before_sha256=sha(backup/n),after_sha256=sha(P/n)))
save(H/'continuation-update.json',dict(files=updates,current_job=b['job'],old_results_unchanged=True,epoch=now))
text=player.read_text('utf8');start=text.index('const data=')+len('const data=');data,end=json.JSONDecoder().raw_decode(text[start:]);raw_data=text[start:start+end]
assert len(data)==38 and sum(len(x['chapters']) for x in data)==528
note=f'男女声选择需求：{b["job"]}独立参考生成任务，当前{state} / {reason}。新资格通过，1H100、12核、240G、最多60分钟2.40元；复用明确提交拒绝后原未绑定预留，没有第二笔预留。累计结算加全部预留{worst}元，50元缓冲完整。六段参考需真实听审后再生成同文案试听，由用户选择；尚未证明自然度改善。已交付817515完整demo继续保留。'
changed,count=re.subn(r'<p id="next-candidate">.*?</p>','<p id="next-candidate">'+note+'</p>',text,count=1);assert count==1 and raw_data in changed and changed[changed.index('<script>'):]==text[text.index('<script>'):]
player.write_bytes(changed.encode('utf8'))
canvas=C.read_text('utf8');title='<H1>r13 · 说话与聆听的切换</H1>';assert canvas.count(title)==1 and b['job'] not in canvas
block=f'''\n<H2>{b['job']} · 男女声参考生成</H2>
<Text>当前{state} / {reason}。独立参考生成资格与终审通过，1张H100、12核、240G主机内存，3540秒软限、3600秒硬限，最多2.40元。原24核提交被明确拒绝，未生成作业；新资源已通过真实test-only。复用原未绑定预留，不新增第二笔。</Text>
<Text>保留六次全部原始参考与失败。完成后逐段核实实际声音、全文、描述朗读、爆音和截断，再经独立资格化原认证登记/ready路径生成五句同文案试听，交用户选择。完整动作进行中的p11/p12打断、停止旧任务、完整新任务及恢复/自然尾仍须后续实测。标签、seed和界面通过不能证明声音更自然。</Text>
<Text>新CPU回归两版各510 worker、19 GPU专用跳过、162 gateway，四通CPU WebRTC及实际模块导入通过；明确model/PCM/Slurm/RTP替身、CUDA未初始化。29实际源码SHA，95模型原路径/大小及配置的补充SHA门；不冒称全部权重重算。累计{settled}加全部预留{reserved}为{worst}元，原50元缓冲完整。</Text>
<Link href="{(H/'continuation.json').as_posix()}">当前独立绑定与接续</Link>
<Link href="{(H/'independent-final-audit.json').as_posix()}">资格与独立终审</Link>
<Text>已交付817515完整demo继续保留，本阶段没有新数字人录像。源码私有发布{pub['commit'][:12]}；Canvas仅文件更新，未声称渲染或物理验收。</Text><Divider/>
'''
C.write_bytes(canvas.replace(title,title+block).encode('utf8'))
save(H/'player-canvas-status-proof.json',dict(player_groups=38,player_chapters=528,player_data_sha256=hashlib.sha256(raw_data.encode()).hexdigest(),player_scripts_unchanged=True,old_media_unchanged=True,new_media_files=0,Canvas_render_verified=False,after={str(player):sha(player),str(C):sha(C)},epoch=time.time()))
history.mkdir();config_raw=AUTO.read_bytes();config=tomllib.loads(config_raw.decode('utf8'));(history/'before-automation.toml').write_bytes(config_raw);(history/'before-prompt.txt').write_bytes(config['prompt'].encode())
prompt=config['prompt']
prompt=prompt.replace('与user-request.json。以最新','与user-request.json，以及deployment/r13-voice-audition-20261110-r2/continuation.json与reference-execution-plan.json。以最新',1)
prompt=prompt.replace('和hpc3-r13-20261110-voice-runtime-r1各before-prompt.txt','、hpc3-r13-20261110-voice-runtime-r1和hpc3-r13-20261110-voice-reference-r2-submit-r1各before-prompt.txt',1)
prompt=prompt.replace('当前active_work为deployment/r13-voice-selection-study-20261110-r1','上一阶段active_work为deployment/r13-voice-selection-study-20261110-r1')
prompt=prompt.replace('active_work仍为deployment/r13-voice-selection-study-20261110-r1','当时active_work为deployment/r13-voice-selection-study-20261110-r1')
prompt+=f'''

声音参考生成最新绑定（2026-11-10）：当前唯一活动作业{b['job']}，active_work={N}，状态{state}/{reason}。reservation {b['reservation']}，payloadSHA {b['payload_sha256']}，qualificationSHA {b['qualification_sha256']}。每轮必须读该部署continuation、reference-execution-plan及operator status/budget、monitor-current/stdout/stderr、完整实际进程与OS锁。只用此新部署operator.py/monitor.py/export.py；禁止重复完整资格、预留、sbatch、release或源码push。该阶段没有AY/AZ/STOP排队控制命令，不启动旧监控。
原r13-voice-audition-20261110-r1的24核/256G一张GPU sbatch被明确拒绝，exit1/空stdout/无job-binding、本线squeue与sacct按确切名称为空；未生成作业、GPU消费0。原215文件冻结包、全部CPU与失败证据保留，不修改。真实test-only先确认每GPU最多12核、240GB，12核/240G组合通过；其输出中的估计Job号不是实际绑定，不能当作业。新r2独立目录保留原线程、声音参数、模型/音频流程，完整资格后仅复用该精确未绑定2.40元预留；原共享守卫没有注销接口，未删除账项、未假结算、未第二次reserve，原450/50政策不变。12预留复用负例要求原拒绝/无旧绑定/实时空队列与accounting/当前账本reserved1GPU3600秒2.40元逐项一致，不可推广到其它预留。818315单次缓冲授权仍已用完。
新r2源码218项逐SHA和整模块compile、29实际HPC源码SHA、原95模型路径/大小及配置补充SHA门通过（不是95权重全量重新逐字节）。两版AX/AY各510worker通过、19GPU跳过、162gateway；55controller、8入口、14准入、20Chromium导航、15TTS/allocator、560真实Silero/12reset/1120数组、旧A/V/W双Conda HTTP、四通CPU WebRTC库存/普通PCM/strict native/自然尾通过。39参考、37严格scope、12预留复用、原40运行/19入口、40选声、12实际gateway路由、13生命周期/真实跨系统传输检查通过；重复运行与两个OS不重复累计。实际导入原VoxCPM adapter/proxy/有效AY fast_sr，CUDA未初始化、无模型载入。model/PCM/Slurm/RTP为明确替身，不是H100质量/显存/速度或物理验收。
整模块导入超时、Windows/Linux路径错误、原拒绝、240G资源门、r2的CRLF预检与修正脚本路径/引号失败均保留。新LF字节负例和真实完整脚本test-only通过。端口测试原两随机候选耗尽StopIteration，原证据与未知确切端口/errno保留；原源码64次分配上限未改，该未通过项目复核一次后通过，不抹掉首次失败。新Windows默认沙箱测试38项中21个fixture目录写权限错误、2跳过，原工具输出截断且完整stderr未落盘已明确记录；它不是通过证据，实际HPC新39项另核。
当前只生成女/男描述各3seed，共六段同句完整声音参考，原始输出和所有失败保留。普通1H100、12核、240G、3540秒软限/3600秒硬限，最多2.40元，不续租、不自动重试/覆盖。实际GPU UUID/空计算进程/NodeList与Nodes/确切batch scope/三TTS库及实际sampling SHA/原配置和service-ready都须新回执，不继承旧成功。原描述仅设计参考阶段，不注入普通连续回复；本任务不登记、不改公开列表、不跑数字人。
真实终态/归属进程all_reaped/GPU释放/本线空后唯一监控一次settle/export/逐SHA，随后逐段真实听审所有参考和失败，核原文、是否朗读描述、截断/爆音与实际听感。标签/seed不能证明性别或自然度。通过后才新独立资格化原认证登记/ready和五句同文案现有/新女/新男试听，由用户选择，再做完整p11/p12旧回答/动作进行中打断、停旧任务、完整新任务及恢复自然尾。声音需求和r13均未完成，普通排队不另开GPU/研究，也不按预计启动操作。
实际预算{settled}已结算+{reserved}全部预留={worst}元，其中本线2.40、其它{reserved-Decimal('2.40')}；原450计算余{report['available_compute_budget']}、50非计算缓冲完整，总硬限500。唯一隐藏监控完整实际命令1/OS锁持有/observing/stderr0，首次PID只历史，见final-readonly-state。818315/817515/816064/814404监控完整实际命令0/锁释放，均不重启。源码及中英文说明私有main {pub['commit']}，{pub['files']}文件，真实push/远端HEAD/干净树及source-publication-byte-proof为据，无媒体上传，旧媒体不重传。38组528章与播放器脚本不变；Canvas只文件更新。已交付817515完整demo继续选用，不再次发送同一MP4，新日期/新声音不自动更好。13处接续及queued_voice_selection_feature已保存；以新实际绑定回执为准，所有历史无作业/旧资格状态均非当前状态。
'''
prompt+=f'''\n819398提交后状态解析失败另保留：实际sbatch成功并绑定唯一预留，未因本地exit1重复提交。Slurm23.11.11在PENDING时实际NumNodes=1-1、ReqTRES node=1、NodeList空、AllocTRES=(null)，原解析仅接受1。独立post-submit-control-r1管理层37项实际原始字段/冲突负例通过，实际只读preflight/status核实；只在精确单节点未分配PENDING格式适配，运行时/节点/GPU/owner/预算门不变，原218文件与资格SHA不变。唯一监控为monitor-adapted.py、只读status及一次释放/结算使用post-submit-control-r1/operator_adapter.py、导出为export-adapted.py；原monitor.py/operator.py/export.py原件保留未改，不再误用其PENDING解析或重复启动第二监控。实际提交batch逐SHA和release回执见post-submit-control-r1，唯一release已完成，不重复。\n'''
(history/'after-prompt.txt').write_bytes(prompt.encode())
request=dict(id='hpc3-r13',mode='update',kind='heartbeat',name=config['name'],prompt=prompt,rrule=config['rrule'],status=config['status'],targetThreadId=config['target_thread_id'])
if 'notification_policy' in config:request['notificationPolicy']=config['notification_policy']
save(history/'update-request.json',request)
save(history/'raw-proof-manifest.json',dict(files={N+'/'+name:sha(H/name) for name in ('job.json','reservation.json','reservation-adoption.json','source-freeze-final.json','submission-preflight.json','submission-result-local.json','release.json','semantic-qualification.json','independent-final-audit.json','cpu-validation-complete.json','source-publication-byte-proof.json','private-publication.json','final-readonly-state.json','player-canvas-status-proof.json','continuation-update.json')},old_failure={OLD+'/submission-rejection-readback.json':sha(P/OLD/'submission-rejection-readback.json')},before_prompt_sha256=sha(history/'before-prompt.txt'),after_prompt_sha256=sha(history/'after-prompt.txt'),epoch=time.time()))
save(H/'handoff-updated.json',dict(job=b['job'],state=state,reason=reason,source_commit=pub['commit'],budget=budget,continuations=len(paths),automation_update_pending=True,automation_request=str(history/'update-request.json'),epoch=time.time()))
print(json.dumps(dict(job=b['job'],state=state,reason=reason,commit=pub['commit'],budget=budget,continuations=len(paths),automation_request=str(history/'update-request.json'))))
