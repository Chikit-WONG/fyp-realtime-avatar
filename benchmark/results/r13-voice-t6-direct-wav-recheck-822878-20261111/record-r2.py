from pathlib import Path
import copy,hashlib,json,re,time,tomllib,traceback
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path(__file__).parent
S=P/'deployment/r13-voice-multisentence-study-20261111-r1'
F=S/'t6-feedback-study-20261111-r1'
E=F/'playback-feedback-822878-20261111-r1'
O=E/'direct-wav-recheck-20261111-r1'
H=P/'deployment/r13-voice-t6-diagnostic-20261111-r1'
D=P/'output/r13-voice-t6-diagnostic-20261111-r1/job-822878/review'
A=Path('C:/Users/chikitwong/.codex/automations/hpc3-r13/automation.toml')
PLAYER=P/'output/r13-transition-20261031-r1/对照播放.html'
CAN=Path('C:/Users/chikitwong/.cursor/projects/d-Users-chikitwong-Desktop-Class-AIAA4490-Final-Year-Capstone-Project/canvases/r13-turn-transitions.canvas.tsx')
EN=E.relative_to(P).as_posix();ON=O.relative_to(P).as_posix()
MID='01a1ca39-a121-7e33-9b9f-4d3df1f8a4fe'
STATE='T6_FEEDBACK_RECORDED_EDGE_PLAYBACK_DIAGNOSIS'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def enc(v):return (json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode()
def digest(b):return hashlib.sha256(b).hexdigest()
def create(p,raw):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('xb') as f:f.write(raw)
def save(p,v):create(p,enc(v))
def main():
 assert not (O/'recording-complete.json').exists()
 fresh=read(O/'readonly/complete.json')
 assert fresh['new_actual_user_message_ids']==[MID] and fresh['current_job_state']=='COMPLETED'
 src=read(W/'822878-direct-wav-recheck-source.json')
 source=src['messages'][0];assert source['message']['id']==MID
 text=source['message']['content'][0]['text']
 match=re.fullmatch(r'\s*<send_user_message_question_reply>\s*(.*?)\s*</send_user_message_question_reply>\s*',text,re.S);assert match
 reply=json.loads(match[1])[0]
 assert reply['answer']=='这次两种入口都不明显'
 question_path=E/'direct-wav-comparison-question-20261111-093315.json'
 q=read(O/'before'/question_path.relative_to(P));assert q['title']==reply['question'] and not q['actual_answer_received']
 assert json.loads(reply['questionItemId'])==['request_user_input_async','call_65ca0b8008e841ca8913bc97d31e5f5e',0]
 wav=P/q['target_original'];assert digest(wav.read_bytes())==q['target_sha256'] and wav.stat().st_size==q['target_bytes']
 src['additional_readonly_git_result']={'command':'git -C explicit repository status --short','sandbox_attempt':{'exit_code':1,'stderr':"fatal: cannot change to 'D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project/fyp-realtime-avatar': Permission denied"},'authorized_escalated_read':{'exit_code':0,'stdout':'','working_tree_clean':True},'cause_of_first_work_tree_error_known':False,'model_or_HPC_failure':False}
 assert read(O/'user-message-source.json')==src
 result=dict(kind='same_original_WAV_direct_Edge_versus_HTML_user_recheck',job='822878',sample='control_T5-R5',answer=reply['answer'],thread_id=source['thread_id'],turn_id=source['turn_id'],message_id=MID,questionItemId=reply['questionItemId'],question_record=question_path.relative_to(P).as_posix(),actual_source=ON+'/user-message-source.json',target_original=q['target_original'],target_sha256=q['target_sha256'],target_bytes=q['target_bytes'],direct_Edge_report='不明显',HTML_Edge_report='不明显',observed_by='user_report',controls_requested=q['controls_requested'],controls_individually_confirmed=False,controls_independently_verified=False,exact_physical_file_or_session_observed_by_agent=False,scope='One original control_T5-R5 on this later replay. The earlier HTML/system-player difference was not reproduced in this comparison. This does not establish stable absence of the sensation, a cause, a fix, or results for other samples.',original_16_ratings_unchanged=True,prior_three_replies_unchanged=True,all_16_rerated=False,new_question_pending=False,do_not_repeat_question=True,final_voice_approved=False,registration_approved=False,cause_identified=False,fix_verified=False,agent_heard_audio=False,execution_allowed=False,new_GPU=0,new_synthesis=0,registration=0,audio_processing=0,settings_changes=0,epoch=time.time())
 stored=read(O/'comparison-result.json');assert {k:v for k,v in stored.items() if k!='epoch'}=={k:v for k,v in result.items() if k!='epoch'};result=stored
 paths=[P/x['path'] for x in read(S/'initial-readonly/continuation-overview.json')]+[P/'deployment/r13-voice-multisentence-20261111-r1/continuation.json',S/'continuation.json',F/'continuation.json',H/'continuation.json']
 assert len(set(paths))==18
 extras=[E/(n+'.json') for n in ['user-message-source','user-feedback','assessment','diagnostic-plan','continuation','feedback-recording-complete','edge-diagnostic-summary']]
 extras += [question_path,H/'reference-execution-plan.json',P/'deployment/r13-host-step-observe-20261110-r1/latest-demo-request.json',P/'deployment/r13-voice-selection-study-20261110-r1/user-request.json',F/'t6-results-822878.json',D/'verdict.json',D/'samples.json',D/'listening-request.json']
 targets=list(dict.fromkeys(paths+extras))
 originals={p:(O/'before'/p.relative_to(P)).read_bytes() for p in targets}
 before={p:json.loads(b.decode('utf-8-sig')) for p,b in originals.items()}
 backup=O/'before';assert backup.is_dir()
 manifest={}
 for p,b in originals.items():
  rel=p.relative_to(P).as_posix();assert (backup/rel).read_bytes()==b
  manifest[rel]=dict(sha256=digest(b),bytes=len(b),backup=(backup/rel).relative_to(P).as_posix())
 for key,p in [('listen',D/'listen.html'),('player',PLAYER),('canvas',CAN)]:
  b=(backup/(key+p.suffix)).read_bytes();assert p.read_bytes()==b;manifest[str(p)]=dict(sha256=digest(b),bytes=len(b),backup=(backup/(key+p.suffix)).relative_to(P).as_posix())
 assert read(O/'before-manifest.json')==manifest
 next_action='The direct-WAV comparison is answered: the user now reports control_T5-R5 is not obvious through both direct WAV and listen.html in Edge. Preserve the earlier 15/16 ratings and the one-sample system-player report as earlier observations. All four questions are answered; do not resend them or request the same sixteen ratings. No playback-path cause or fix is proved, and the other fifteen samples are not rerated. Retain unchanged originals and resume targeted playback diagnosis only if new observable evidence appears; no unchanged UI retries or completed tests/lifecycle repeats. No new GPU, synthesis, registration, processing or browser/OS settings changes. Final voice approval remains absent; separately qualified registration/ready/five-text audition and official_neutral p11/p12 remain later gates.'
 latest=dict(path=ON+'/comparison-result.json',actual_source=ON+'/user-message-source.json',message_id=MID,answer=reply['answer'],sample='control_T5-R5',question_answered=True,question_pending=False,do_not_repeat=True,all_16_rerated=False,cause_identified=False,fix_verified=False)
 scope='Four actual replies: initial 15/16 noisy in Edge HTML, one-sample system-player replay not obvious, original entry confirmed as Edge HTML, then the same control_T5-R5 reported not obvious at both direct WAV and HTML entries. Preserve distinct observation times; no final voice or registration approval.'
 def revise(obj):
  if isinstance(obj,list):return [revise(x) for x in obj]
  if not isinstance(obj,dict):return obj
  out={}
  for k,v in obj.items():
   if k in ('next','next_check') and isinstance(v,str) and v.startswith('All three actual 822878 replies are recorded:'):v=next_action
   if k=='listening_reply_scope' and isinstance(v,str) and '822878' in v:v=scope
   if k=='pending_direct_WAV_comparison':
    v=copy.deepcopy(v);v.update(actual_answer_received=True,answer=reply['answer'],status='ANSWERED',pending=False,answer_source=ON+'/user-message-source.json',message_id=MID,do_not_repeat=True)
   out[k]=revise(v)
  return out
 updates={p:revise(copy.deepcopy(d)) for p,d in before.items()}
 for p in paths+[E/'continuation.json',H/'reference-execution-plan.json',P/'deployment/r13-host-step-observe-20261110-r1/latest-demo-request.json',P/'deployment/r13-voice-selection-study-20261110-r1/user-request.json',F/'t6-results-822878.json']:
  d=updates[p];d.update(latest_direct_WAV_recheck=latest,next=next_action,next_check=next_action,latest_read_only_receipt=ON+'/readonly/receipt.json',updated_epoch=time.time())
  if isinstance(d.get('active_work'),dict):
   active=d['active_work'];assert active.get('active_gpu_job') is None and active.get('active_reservation') is None
   active.update(latest_direct_WAV_recheck=latest,next=next_action,execution_allowed=False)
  for k in ['queued_voice_selection_feature','queued_followup_study']:
   if isinstance(d.get(k),dict):d[k].update(latest_direct_WAV_recheck=latest,next=next_action)
 old_sources=before[E/'user-message-source.json']['messages'];assert len(old_sources)==3
 updates[E/'user-message-source.json']['messages'].append(source)
 fb=updates[E/'user-feedback.json'];assert len(fb['actual_messages'])==3
 fb['actual_messages'].append(dict(message_id=MID,turn_id=source['turn_id'],**reply))
 fb.update(direct_Edge_recheck=result,all_four_questions_answered=True,pending_questions=[],original_ratings_scope='Initial sixteen-sample Edge listen.html report; later single-sample replays are recorded separately.',updated_epoch=time.time())
 assert fb['ratings']==before[E/'user-feedback.json']['ratings']
 assess=updates[E/'assessment.json'];assess.update(direct_Edge_recheck=result,all_four_questions_answered=True,playback_entry_difference_reproduced_in_latest_recheck=False,original_15_of_16_feedback_retained=True,next=next_action,updated_epoch=time.time())
 plan=updates[E/'diagnostic-plan.json'];plan.update(priority='The single-sample entry comparison currently does not reproduce the earlier difference. Keep both observations and wait for new observable playback evidence before further diagnostics.',all_four_questions_answered=True,latest_direct_WAV_recheck=latest,next=[next_action],updated_epoch=time.time())
 plan['evidence'].append('The subsequent direct Edge WAV versus listen.html user comparison of control_T5-R5 reports both entries not obvious; a single replay does not establish a stable fix.')
 q2=updates[question_path];q2.update(actual_answer_received=True,answer=reply['answer'],questionItemId=reply['questionItemId'],answer_message_id=MID,answer_turn_id=source['turn_id'],answer_source=ON+'/user-message-source.json',answered_epoch=time.time(),status='ANSWERED',pending=False,do_not_repeat=True)
 complete=updates[E/'feedback-recording-complete.json'];complete.update(actual_messages=4,all_old_feedback_retained=True,direct_WAV_recheck_recorded=True,latest_direct_WAV_recheck=latest,next=next_action,updated_epoch=time.time())
 updates[E/'edge-diagnostic-summary.json']['later_user_recheck']=latest
 ev=updates[D/'verdict.json'];ev.update(latest_direct_WAV_recheck=result,all_four_questions_answered=True,next=[next_action],playback_cause_identified=False,fix_verified=False)
 ev['limitations'].append('Later single control_T5-R5 Edge direct-WAV and HTML comparison was reported not obvious at both entries; the original 15/16 feedback remains unchanged and other samples were not rerated.')
 samples=updates[D/'samples.json']
 row=next(x for x in samples['samples'] if x['id']=='control_T5-R5');row['later_direct_Edge_user_recheck']=result
 samples['latest_direct_WAV_recheck']=latest
 updates[D/'listening-request.json']['later_direct_WAV_comparison']=dict(latest,actual_answer_received=True,question_record=question_path.relative_to(P).as_posix())
 for p,d in updates.items():
  if p.name=='latest-demo-request.json':assert d['selected_mp4_sha256']=='80e455a50699cdbbaecb35359e993cf8d685ac76903e0f0babbc995c7f4fe7a3'
  if 'accepted' in d and p!=D/'listening-request.json':assert not d['accepted']
  if p==D/'listening-request.json':assert d['accepted']==before[p]['accepted']  # Tool request accepted, not voice acceptance.
  if 'final_voice_approved' in d:assert not d['final_voice_approved']
  current=p.read_bytes()
  if current==originals[p]:
   p.write_bytes(enc(d));assert read(p)==d
  else:
   def stable(x):
    if isinstance(x,list):return [stable(v) for v in x]
    if isinstance(x,dict):return {k:stable(v) for k,v in x.items() if k!='epoch' and not k.endswith('_epoch')}
    return x
   assert stable(read(p))==stable(d),str(p)
 assert read(E/'user-message-source.json')['messages'][:3]==old_sources
 assert read(E/'assessment.json')['noisy_in_Edge']==15
 note='最新单段复查已记录：同一 control_T5-R5 原 WAV 在 Edge 直接打开与本试听页中，这次都不明显。此前 15/16 段有电流杂音感、以及该段换系统播放器后不明显的反馈仍保留。本次仅复查一段，原因和修复尚未确认，也不代表最终选声通过；四个问题均已回答，不必重复提交同一份 16 段反馈。'
 page=D/'listen.html';old=page.read_bytes();script=old[old.index(b'<script>'):]
 new,n=re.subn(rb'<p class="instructions">.*?</p>',lambda m:('<p class="instructions">'+note+'</p>').encode(),old,count=1,flags=re.S)
 assert n==1 and new[new.index(b'<script>'):]==script
 media,_=json.JSONDecoder().raw_decode(script.decode()[len('<script>const media='):]);assert len(media)==22
 for row in media:
  media_file=page.parent/row['src'];assert digest(media_file.read_bytes())==row['sha256']
 page.write_bytes(new)
 old=PLAYER.read_bytes();player_script=old[old.index(b'<script>'):]
 new,n=re.subn(rb'<p id="next-candidate">.*?</p>',lambda m:('<p id="next-candidate">'+note+' 无活动GPU；结算加预留443.347343元，50元缓冲完整。</p>').encode(),old,count=1,flags=re.S)
 assert n==1 and new[new.index(b'<script>'):]==player_script
 data,_=json.JSONDecoder().raw_decode(new.decode()[new.decode().index('const data=')+11:]);assert len(data)==38 and sum(len(x['chapters']) for x in data)==528
 PLAYER.write_bytes(new)
 old=CAN.read_bytes()
 block=f'''<H2>822878 · 单段复查两种 Edge 入口均不明显</H2>
<Text>最新实际答复：同一 control_T5-R5 原 WAV 在 Edge 直接打开与 listen.html 中，“这次两种入口都不明显”。这一次没有复现此前入口差异；仅一段、一次复查，不能据此认定原因或修复，也没有最终选声或登记批准。</Text>
<Text>保留此前反馈：原 16 段中 15 段有电流杂音感，仅 control_T5-S1 不明显；同一 control_T5-R5 换系统播放器后不明显。不同时间的观察分别记录，其余 15 段没有在本次重新评分。问题请求保持设备、音量、1倍速，但这些条件未由助手独立核实。</Text>
<Text>四个问题均已回答。原音频完整保留；无新 GPU、合成、音频处理、登记或设置改动。预算结算加预留 443.347343 元，50 元缓冲完整。原因及修复未证明，30分钟接续保留；Canvas 仅文件更新，未声称渲染。</Text>
<Link href="{(E/'user-feedback.json').as_posix()}">四条实际答复与听审范围</Link><Link href="{(D/'listen.html').as_posix()}">现有完整原声</Link><Divider/>'''
 new,n=re.subn(rb'<H2>822878 .*?<Divider/>',lambda m:block.encode(),old,count=1,flags=re.S);assert n==1
 CAN.write_bytes(new)
 assert digest(wav.read_bytes())==q['target_sha256']
 save(O/'recording-complete.json',dict(state=STATE,message_id=MID,actual_messages=4,continuations=18,JSON_files_updated=len(updates),files=[dict(path=p.relative_to(P).as_posix(),before_sha256=digest(originals[p]),after_sha256=digest(p.read_bytes())) for p in updates],original_ratings_preserved=True,old_source_messages_preserved=True,question_answered=True,pending_question=False,agent_heard_audio=False,cause_identified=False,fix_verified=False,final_voice_approved=False,registration_approved=False,unchanged_original_WAV_sha256=q['target_sha256'],listen=dict(script_sha256=digest(script),script_byte_unchanged=True,media=22,media_SHA_verified=True),player=dict(script_sha256=digest(player_script),script_byte_unchanged=True,groups=38,chapters=528),canvas=dict(file=str(CAN),sha256=digest(CAN.read_bytes()),file_updated=True,rendered=False),new_GPU=0,new_synthesis=0,registration=0,settings_changes=0,epoch=time.time()))
 raw=A.read_bytes();create(O/'automation-before.toml',raw);cfg=tomllib.loads(raw.decode('utf-8-sig'))
 assert cfg['id']=='hpc3-r13' and cfg['status']=='ACTIVE'
 prefix=f'''最新实际单段复查答复（2026-11-11，覆盖下文全部“09:33单段对照待答”状态）：用户消息 {MID} 已回答原 control_T5-R5 的同一 Edge 直接 WAV 与 listen.html 对照：“这次两种入口都不明显”。原文和问题ID在 {ON}/user-message-source.json，范围见 comparison-result.json；原问题 direct-wav-comparison-question-20261111-093315.json 已标 ANSWERED。四个问题都已回答，不再催问或保留待答状态。先读当前研究 continuation/user-feedback/user-message-source/assessment/diagnostic-plan 及该新复查目录的 recording-complete/readonly；本轮已同步18主接续、相关记录、试听说明和既有Canvas文件。
此次仅一段后续复查，未复现此前入口差异；保留初次15/16杂音听感和单段系统播放器“不明显”的先前观察，不能推广其余15段、稳定无杂音、原因已找到或修复成功。问题要求相同设备/音量/1倍速，用户未逐项另行确认，助手未独立核实；无最终选声/登记批准。原WAV SHA仍6fa3b8a6373a0ae36eccfe8ac71b1858299d87deafaee527cfe81eb52cb8b254，原件未变。
优先等待新的可观察播放证据再作针对性诊断；不重复UI初始化失败或已完成静音解码检查，不自动改Edge/OS设置，不新合成/GPU/登记或处理音频。只读822878 COMPLETED，本线空，八个已完成monitor实际完整命令0/OS锁释放，403.747343+39.600000=443.347343，450计算余6.652657，50缓冲完整。全部完成作业生命周期/资格/已发布媒体与源码不重做。r13尚未完成，保留30分钟接续；无新变化安静检查。

以下为历史原始请求与证据；所有待答表述以上述实际新答复和本地最新记录为准：

'''
 req=dict(mode='update',id=cfg['id'],kind='heartbeat',name=cfg['name'],prompt=prefix+cfg['prompt'],rrule=cfg['rrule'],status=cfg['status'],targetThreadId=cfg['target_thread_id'])
 for k,dest in [('notification_policy','notificationPolicy'),('destination','destination')]:
  if k in cfg:req[dest]=cfg[k]
 save(O/'automation-update-request.json',req)
 create(O/'record-r1.py',(W/'record_direct_wav_recheck_822878.py').read_bytes())
 create(O/'record-r2.py',Path(__file__).read_bytes())
 save(O/'recording-recovery.json',dict(first_failure='recording-failure.txt',first_script='record-r1.py',cause='A local assertion incorrectly treated listening-request accepted=true as acoustic acceptance. That field only records that the question tool accepted the request.',recovery='Resumed against exact pre-change backups; already-written JSON compared semantically and not rewritten; only missing question metadata and remaining presentation/handoff work completed.',audio_or_model_failure=False,GPU_or_lifecycle_repeated=False,first_failure_preserved=True,epoch=time.time()))
 print(json.dumps(dict(recorded_message=MID,question_answered=True,prior_ratings_unchanged=True,JSON_files_updated=len(updates),new_GPU=0,automation_request=str(O/'automation-update-request.json'))))
if __name__=='__main__':
 try:main()
 except Exception:
  if O.exists() and not (O/'recording-failure-r2.txt').exists():(O/'recording-failure-r2.txt').write_text(traceback.format_exc(),encoding='utf8')
  raise

