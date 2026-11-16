from pathlib import Path
from decimal import Decimal
import copy,hashlib,importlib.util,json,re,shutil,subprocess,time,tomllib
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-registered-audition-20261112-r2'
N=P/'deployment/r13-voice-registered-audition-20261112-r1'
O=P/'deployment/r13-voice-selection-study-20261110-r1/demo-resumption-20261111-r1'
S=O/'registered-owner-failure-826546-20261112-r1'
C=H/'completion'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rel=lambda p:p.relative_to(P).as_posix()
def save(p,v):
    with p.open('x',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
assert C.is_dir() and not (C/'complete.json').exists()
q=read(H/'cpu-validation-complete.json');summary=read(H/'semantic-qualification.json')
post=read(H/'post-qualification-readonly-r1/receipt.json')
plan=read(H/'publication-preparation-r1/plan.json')
question=read(H/'publication-preparation-r1/approval-request.json')
assert q['passed'] and summary['CPU_steps_passed']==20 and post['passed'] and question['pending_actual_user_reply']
assert plan['file_count']==question['file_count'] and plan['qualification_sha256']==sha(H/'cpu-validation-complete.json')
assert not (H/'job.json').exists() and not (H/'reservation.json').exists() and not (H/'private-publication.json').exists()
a=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml')
cfg=tomllib.loads(a.read_text(encoding='utf-8-sig'))
expected=(C/'automation-after-prompt.txt').read_text(encoding='utf8')
assert cfg['id']=='hpc3-r13' and cfg['kind']=='heartbeat' and cfg['status']=='ACTIVE' and cfg['rrule']=='FREQ=MINUTELY;INTERVAL=30' and cfg['target_thread_id']=='01a13f97-ac02-7713-8014-cdfc72af42a5' and cfg['prompt']==expected
(C/'automation-after.toml').write_bytes(a.read_bytes())
save(C/'automation-verification.json',dict(passed=True,tool='mcp__codex_app__automation_update',mode='update',id=cfg['id'],status=cfg['status'],rrule=cfg['rrule'],target_thread_id=cfg['target_thread_id'],prompt_sha256=hashlib.sha256(expected.encode()).hexdigest(),configuration_sha256=sha(a),epoch=time.time()))
sp=importlib.util.spec_from_file_location('nss_handoff_operator',H/'operator.py');op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
ledger=sha(op.LEDGER);report=op.budget();assert sha(op.LEDGER)==ledger==post['ledger_sha256']
budget={k:report[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit')}
budget.update(total_committed=str(Decimal(report['settled_compute_cost'])+Decimal(report['pending_reserved_cost'])),line_reserved='0.000000',hard_limit='500.00')
assert budget['total_committed']=='443.786011' and Decimal(budget['noncompute_buffer'])==50
protected={}
for root in (H,N,P/'deployment/r13-voice-registered-audition-20261111-r1'):
    source=read(root/'voice-source-manifest.json');qualified=read(root/'cpu-validation-complete.json')
    for name,digest in {**source['files'],**qualified['evidence']}.items():
        p=root/name;assert sha(p)==digest;protected[p.resolve()]=digest
    for name in ('voice-source-manifest.json','cpu-validation-complete.json','execution-freeze-manifest.json'):
        p=root/name
        if p.is_file():protected[p.resolve()]=sha(p)
G=P/'fyp-realtime-avatar'
index=subprocess.check_output(['git','-C',str(G),'diff','--cached','--raw','-z'])
assert hashlib.sha256(index).hexdigest()==plan['existing_staged_raw_sha256']
head=subprocess.check_output(['git','-C',str(G),'rev-parse','HEAD'],text=True).strip()
assert head==plan['base_HEAD']=='c18c6a0380f29f4f8043e366ac7e77c2a7a91ae5'
state='DUAL_REFERENCE_NSS_FULL_CPU_QUALIFIED_FROZEN_PUBLICATION_APPROVAL_PENDING'
next_text='Await the actual reply to the new exact private main publication package question. Do not repeat the separate132 question or publish either package without its own authorization. Once the new package is approved, verify current HEAD, package bytes and unchanged132 staged raw bytes, publish only this new candidate once, then re-read qualification/freeze/HPC source and live budget before one fresh bounded1H100 audition reservation/submission. No completed GPU job, qualification, settlement, export or monitor may be reused or repeated. BothS1/R5 remain authorized; no new real audition or demo yet.'
space=dict(C_free_bytes=shutil.disk_usage('C:/').free,D_free_bytes=shutil.disk_usage('D:/').free,observed_epoch=time.time(),current_work_blocked_by_space=False,files_deleted_by_assistant=0,SleepShutdownGuard_unchanged=True,capacity_root_cause_not_claimed=True)
active=dict(kind='dual_female_reference_registration_and_new_image_demo',study=rel(O),candidate=rel(H),local_work=rel(H),state=state,phase='full_CPU_qualified_frozen_awaiting_exact_private_publication_reply',execution_allowed=False,active_gpu_job=None,active_reservation=None,latest_completed_GPU_job='826546',latest_completed_candidate=rel(N),latest_failure_review='output/r13-voice-registered-audition-20261112-r1/job-826546/review',full_qualification=True,CPU_steps=20,source_files=233,runtime_python_modules=176,source_manifest_sha256=sha(H/'voice-source-manifest.json'),payload_sha256=q['payload_sha256'],qualification_sha256=sha(H/'cpu-validation-complete.json'),execution_freeze_sha256=sha(H/'execution-freeze-manifest.json'),remote_qualification_uploaded=True,raw_CPU_text_files=summary['raw_text_files'],raw_CPU_archive_sha256=summary['raw_archive_sha256'],CPU_fixtures_explicit=True,first_five_original_snapshot_results_preserved=True,initial_chain_fixture_failure_preserved=True,normal_NSS_CPU_checks=17,actual_RUNNING_positive=False,approved_trial_reference_ids=['S1','R5'],reference_choice_pending=False,reference_authorization=rel(O/'reference-authorization.json'),HPC3_continuing_upload_authorized=True,private_publication_plan=rel(H/'publication-preparation-r1/plan.json'),private_publication_approval_request=rel(H/'publication-preparation-r1/approval-request.json'),private_publication_approval_pending=True,private_publication_files=plan['file_count'],private_publication_bytes=plan['bytes'],pending132_staged_unchanged=True,old382_publication_complete=True,old_Git_HEAD=head,host_disk_latest=space,budget=budget,real_new_voice_samples=0,new_demo_recorded=False,production_changed=False,authentication_changed=False,next=next_text)
old=read(S/'completion/handoff-update.json')['files']
targets=[P/x['path'] for x in old if x['path'].endswith('.json')]
targets += [H/'continuation.json',H/'qualification-work-plan.json',S/'continuation.json',S/'qualification-work-plan.json']
updated=[];skipped=[]
for p in dict.fromkeys(targets):
    if p.resolve() in protected:skipped.append(rel(p));continue
    raw=p.read_bytes();j=json.loads(raw)
    backup=C/'before/files'/p.relative_to(P);backup.parent.mkdir(parents=True,exist_ok=True)
    with backup.open('xb') as f:f.write(raw)
    j.update(state=state,active_work=copy.deepcopy(active),next=next_text,latest_handoff_archive=rel(C),active_GPU=False,active_GPU_job=None,active_gpu_job=None,active_reservation=None,current_gpu_job=None,current_job=None,queued_GPU_job=None,execution_allowed=False,new_submission_allowed=False,whole_r13_task_complete=False,reference_choice_pending=False,latest_local_candidate=rel(H),latest_local_candidate_terminal=False,host_disk_blocker=None,host_space_latest=space,budget_current=budget,automation_update_proof=rel(C/'automation-verification.json'),automation_prompt_update_pending=False,updated_epoch=time.time(),CPU_running=False,latest_read_only_receipt=rel(H/'post-qualification-readonly-r1/receipt.json'))
    for key in ('active_job','current_registered_job_runtime'):
        if key in j:j[key]=None
    for key in ('budget','last_budget'):
        if key in j:j[key]=copy.deepcopy(budget)
    for key in ('current_work','current_phase','blocking_issue','current_prerequisite'):
        if key in j:j[key]=rel(H) if key=='current_work' else ('private_publication_approval_pending' if key!='blocking_issue' else 'The fresh normal-NSS candidate is fully CPU-qualified and frozen; its exact new private main publication awaits the actual user reply.')
    if 'next_check' in j:j['next_check']=next_text
    for key in ('pending_code_transfer','controller_source_staging_pending'):
        if key in j:j[key]=False
    if p==O/'task-inventory.json':
        j['not_done']=['Exact new private main publication authorization and publication','New bounded GPU trial of actual compute-node NSS identity and S1/R5 registration/five-sentence auditions','Matched full demos with specified female image and all five interruption/action scenarios','Final audible quality and whole-r13 acceptance']
        j['latest_completed_CPU_check']=dict(kind='new_independent_full_registered_audition_candidate',steps=20,full_qualification=True,result=rel(H/'cpu-validation-complete.json'),actual_RUNNING=False)
        j['latest_result_publication_pending']=rel(H/'publication-preparation-r1/approval-request.json')
    if p==H/'continuation.json':
        j.update(full_qualification=True,frozen=True,remote_staged=True,remote_qualification_uploaded=True,CPU_running=False,current_job=None,completed_job=None,latest_CPU_qualification=summary,source_snapshot='voice-source-manifest.json',execution_manifest='execution-freeze-manifest.json',CPU_fixture_scope_proof='cpu-fixture-repair-r1/source-scope-audit.json')
    if p==H/'qualification-work-plan.json':
        j.update(full_qualification=True,frozen=True,remote_staged=True,completed_CPU_steps=20,latest_qualification=rel(H/'cpu-validation-complete.json'),publication_approval_pending=True,actual_RUNNING_positive=False)
    if p==S/'qualification-work-plan.json':
        j.update(local_proposal_checks_remain=13,new_independent_candidate=rel(H),new_candidate_full_qualification=True,full_qualification_scope=rel(H/'cpu-validation-complete.json'),actual_RUNNING_positive=False)
    out=(json.dumps(j,ensure_ascii=False,indent=2)+'\n').encode()
    p.write_bytes(out)
    updated.append(dict(path=rel(p),before_sha256=hashlib.sha256(raw).hexdigest(),after_sha256=hashlib.sha256(out).hexdigest(),backup=rel(backup)))
save(H/'reference-execution-plan.json',dict(state=state,execution_allowed=False,actual_new_binding=None,candidate=rel(H),qualification=rel(H/'cpu-validation-complete.json'),execution_freeze=rel(H/'execution-freeze-manifest.json'),publication_approval=rel(H/'publication-preparation-r1/approval-request.json'),budget=budget,planned_trial=dict(gpus=1,minutes=60,reservation_max='2.400000',registration_requests=2,preview_requests=15,automatic_retries=False),approved_private_references=['S1','R5'],actual_RUNNING_and_compute_node_NSS_still_required=True,no_new_GPU_or_real_audio=True,new_demo_recorded=False,next=next_text,epoch=time.time()))
status_text=f'正常名称解析的新独立候选已完成20项CPU检查、独立终审及233文件/176运行模块冻结；{plan["file_count"]}文件零媒体源码证明包已准备，等待本批私有main发布答复。前5项输入快照、最初替身编号错误和修订范围均保留。当前没有GPU、预留、新试听或demo，结算加其它预留443.786011元。S1/R5与指定女图的五类场景继续，30分钟接续。'
player=P/'output/r13-transition-20261031-r1/对照播放.html'
before=player.read_bytes();blocks=re.findall(rb'<script\b[^>]*>.*?</script>',before,re.S|re.I);assert blocks
out,n=re.subn(rb'(<p id="next-candidate">).*?(</p>)',lambda m:m.group(1)+status_text.encode()+m.group(2),before,count=1,flags=re.S)
assert n==1 and re.findall(rb'<script\b[^>]*>.*?</script>',out,re.S|re.I)==blocks
bp=C/'before/files'/player.relative_to(P);bp.parent.mkdir(parents=True,exist_ok=True);bp.write_bytes(before);player.write_bytes(out)
updated.append(dict(path=rel(player),before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=hashlib.sha256(out).hexdigest(),backup=rel(bp)))
canvas=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx')
before=canvas.read_bytes();ct=before.decode('utf-8-sig');sections=re.search(r'const sections = .*?;\r?\n',ct,re.S).group()
ct,n=re.subn(r'<Text>新候选19步CPU、.*?</Text>','<Text>旧382文件已按授权发布，原132暂存仍保留。826546因容器仅返回数字用户/组名而在模型启动前失败，35秒单H100已结算0.023334元，原证据完整保留。新候选通过正常只读名称查询接口和严格用户名/UID、组名/GID双校验准备下一轮，未放宽原归属门。</Text>',ct,count=1,flags=re.S);assert n==1
ct,n=re.subn(r'<Text>826546已FAILED：.*?</Text>','<Text>'+status_text+' Canvas仅文件更新，未声称渲染。</Text>',ct,count=1,flags=re.S);assert n==1
ct=ct.replace(rel(S/'qualification-work-plan.json'),rel(H/'qualification-work-plan.json'),1).replace('下一独立修复计划','新候选资格与执行计划',1)
ct=ct.replace(rel(S/'completion/complete.json'),rel(C/'complete.json'),1)
assert re.search(r'const sections = .*?;\r?\n',ct,re.S).group()==sections
bp=C/'before/canvas-original.canvas.tsx';bp.write_bytes(before);canvas.write_bytes(ct.encode())
updated.append(dict(path=str(canvas),before_sha256=hashlib.sha256(before).hexdigest(),after_sha256=sha(canvas),backup=rel(bp)))
for p,digest in protected.items():assert sha(p)==digest
assert subprocess.check_output(['git','-C',str(G),'diff','--cached','--raw','-z'])==index
save(C/'local-failures-and-limits.json',dict(failures_preserved=['Initial lifecycle source-missing test assumption:22of23 passed; one isolated focused correction, no runtime change','Initial CPU good-chain wrapper retained old fixture IDs; gateway failed before any preview; original13textfiles preserved','Only two CPU fixture job literals and derived manifest changed; first5 original bindings retained and not rerun','AX/AY CRLF and remoteLF originals bound before qualification transfer'],real_GPU_jobs=0,actual_model_loaded=False,real_new_voice_samples=0,actual_compute_node_RUNNING_NSS_positive=False,old382_published_once=True,old132_still_pending=True,publication_this_candidate_pending=True))
save(C/'handoff-update.json',dict(state=state,active_work=active,budget=budget,files=updated,immutable_files_verified=len(protected),immutable_handoff_paths_skipped=skipped,player_script_bytes_unchanged=True,player_script_block_sha256=hashlib.sha256(b''.join(blocks)).hexdigest(),player_groups=38,player_chapters=528,canvas_file_updated=True,canvas_rendered=False,automation_verification=rel(C/'automation-verification.json'),old132_index_unchanged=True,Git_HEAD=head,epoch=time.time()))
save(C/'complete.json',dict(complete=True,state=state,active_work=active,full_CPU_qualification=rel(H/'cpu-validation-complete.json'),handoff=rel(C/'handoff-update.json'),automation_update_complete=True,remaining='Exact new private publication reply, later bounded GPU audition, then independent full demo preparation and budget; voices and whole-r13 not accepted.',epoch=time.time()))
print(json.dumps(dict(saved=True,updated_files=len(updated),immutable_files_verified=len(protected),skipped_immutable=skipped,state=state,budget=budget,old132_staged_unchanged=True,automation_updated=True,player_script_unchanged=True,canvas_rendered=False)))

