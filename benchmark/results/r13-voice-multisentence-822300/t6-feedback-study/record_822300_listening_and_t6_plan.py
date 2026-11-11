from pathlib import Path
import copy,hashlib,json,re,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path('C:/Users/chikitwong/.codex/visualizations/2026/10/15/01a13f97-ac02-7713-8014-cdfc72af42a5')
S=P/'deployment/r13-voice-multisentence-study-20261111-r1';F=S/'t6-feedback-study-20261111-r1'
D=P/'output/r13-voice-multisentence-20261111-r1/job-822300/review'
def read(p):return json.loads(p.read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v,exclusive=True):
 p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x' if exclusive else 'w',encoding='utf8',newline='\n') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.write('\n')
assert not F.exists();F.mkdir()
src=W/'822300-listening-user-message-source.json';source=read(src)
assert source['message']['id']=='01a1c927-2275-79e2-9d2e-9c4d78f2520e'
(F/'user-message-source.json').write_bytes(src.read_bytes())
raw=source['message']['content'][0]['text'];answer=json.loads(raw.split('<send_user_message_question_reply>',1)[1].split('</send_user_message_question_reply>',1)[0])[0]['answer']
ratings=dict(re.findall(r'(T[1-6]-(?:S1|R5)-reference)：(未听到明显磁音|仍有磁音)',answer))
assert len(ratings)==12 and sum(v=='仍有磁音' for v in ratings.values())==2
assert {k for k,v in ratings.items() if v=='仍有磁音'}=={'T6-S1-reference','T6-R5-reference'}
feedback=dict(schema=1,job='822300',source=(F/'user-message-source.json').relative_to(P).as_posix(),source_sha256=sha(F/'user-message-source.json'),verbatim=answer,ratings=ratings,reviewed_scope='12 native inline-reference samples only; subjective magnetic/electrical-buzz report',unreviewed_scope='All 12 description-design samples; transcript, gender, cutoff, pacing and overall naturalness are not newly certified.',user_perceived_regularity='User says the magnetic texture seems to have no obvious pattern.',localized_user_report='T1-T5 in both directions have no obvious magnetic texture; both T6 directions have an electrical-noise-like texture during speech.',exact_time_or_word_identified=False,background_noise_diagnosed=False,final_voice_approved=False,reference_registration_approved=False,registration_performed=False,agent_heard=False,prior_feedback=(S/'user-feedback.json').relative_to(P).as_posix(),epoch=time.time())
save(F/'user-feedback.json',feedback)
backup=D/'listening-feedback-before';backup.mkdir();manifest={}
for n in ('verdict.json','samples.json','listening-request.json','scoped-summary.json'):
 p=D/n;(backup/n).write_bytes(p.read_bytes());manifest[n]=sha(p)
save(backup/'manifest.json',dict(files=manifest,epoch=time.time()))
samples=read(D/'samples.json');order=[]
for i,row in enumerate(samples['samples']):
 assert sha(P/row['original_wav'])==sha(D/(row['id']+'.wav'))==row['sha256']
 if row['id'] in ratings:row['human_review']=dict(source=feedback['source'],feedback=(F/'user-feedback.json').relative_to(P).as_posix(),magnetic_texture=ratings[row['id']],scope='User report only, not a full content or quality acceptance',agent_heard=False)
 else:assert row['human_review'] is None
 order.append(dict(request_position=i+1,id=row['id'],text_id=row['text_id'],direction=row['direction'],mode=row['mode'],seconds=row['measurement']['seconds'],full_scale_samples=row['measurement']['full_scale_samples'],sha256=row['sha256'],user_rating=ratings.get(row['id'])))
assert [r['text_id'] for r in order[-4:]]==['T6']*4
assert order[-4]['id']=='T6-R5-reference' and order[-2]['id']=='T6-S1-reference'
save(D/'samples.json',samples,False)
inspection=dict(job='822300',source_samples_sha256=sha(backup/'samples.json'),request_order=order,user_reports=feedback['ratings'],T6_positions=[21,22,23,24],T6_reference_positions=[21,23],all_design_samples_unreviewed=True,read_only_original_audio=True,new_audio_generated=0,audio_processing=0,observations=[
 'The reported symptom is not confined to the words 早上好: T6 contains no greeting; T1 and T4 reference outputs were reported without an obvious buzz this run.',
 'T6 occupies the last four synthesis slots. Sentence content and late request position are confounded in this single run; neither lexical cause nor order/load cause is isolated.',
 'T6-S1-reference lasts 7.04 seconds, T6-R5-reference 5.44 seconds; T2-R5-reference lasts 5.92 seconds and was reported without an obvious buzz. Simple duration alone is not established as a cause.',
 'Both reference directions show the reported T6 symptom; this alone does not identify backend, reference timbre, phonemes, seeds, pacing or acoustic cause.',
 'HTTP/WAV equality and zero full-scale samples do not refute the subjective electrical-noise report. The exact affected word/time remains unspecified.'
 ],inference_scope='Qualitative observations for these exact 12 rated outputs; no prevalence, probability, causal or overall voice-quality claim.',next='Local independent T6 diagnostic design; preserve all full originals. No automatic registration or GPU execution.')
save(F/'existing-evidence-inspection.json',inspection)
ref_paths={'S1':P/'output/r13-voice-audition-20261110-r2/job-819398/state/references/female-1001/reference.wav','R5':P/'output/r13-voice-refinement-20261110-r1/job-819892/state/references/chat-b-1001/reference.wav'}
refs={k:dict(path=v.relative_to(P).as_posix(),sha256=sha(v),bytes=v.stat().st_size,original_full_48k_unchanged=True) for k,v in ref_paths.items()}
assert refs['S1']['sha256']=='d448a8f7fc3006d7f404f53ae9df511ae26671340d7d92b8822fc0aec3838978'
assert refs['R5']['sha256']=='72af53c4588b8203b0f41086599abba0c3e5277d40d1f6586c3989afd3966171'
t6=samples['sentences']['T6'];t5=samples['sentences']['T5'];first='明天下午三点半开会，记得提前十分钟到。';second='今天辛苦了，先休息一下吧。';assert first+second==t6
conditions=[('full_early',t6,1001),('control_T5',t5,1001),('schedule_only',first,1001),('closing_only',second,1001),('closing_first',second+first,1001),('full_seed1002',t6,1002),('full_seed1003',t6,1003),('full_late',t6,1001)]
requests=[]
for ci,(condition,text,seed) in enumerate(conditions):
 for direction in (['S1','R5'] if ci%2==0 else ['R5','S1']):
  requests.append(dict(index=len(requests)+1,id=f'{condition}-{direction}',condition=condition,direction=direction,text=text,seed=seed,mode='native_inline_reference',reference_sha256=refs[direction]['sha256'],ref_text_omitted=True))
assert len(requests)==16 and len({r['id'] for r in requests})==16
plan=dict(schema=1,state='LOCAL_T6_DIAGNOSTIC_PLAN_ONLY_NOT_DEPLOYED',trigger=(F/'user-feedback.json').relative_to(P).as_posix(),original_job_completed='822300',original_job_mutable=False,objective='Separate T6 phrase/context and seed sensitivity from the unresolved late-order confound; retain reported defects, not conceal them.',existing_samples_first=dict(T6_design=['T6-S1-design','T6-R5-design'],not_yet_rated=True,already_available=True,no_regeneration_needed=True,listen_page='output/r13-voice-multisentence-20261111-r1/job-822300/review/listen.html#T6'),references=refs,requests=requests,request_count=16,predeclared_repeats='full_early and full_late are declared observations, never failure retries; same-seed equality is possible and must be reported.',text_handling='schedule_only / closing_only / closing_first would be newly synthesized independent inputs. Never cut, hide or replace any old full T6 output.',ordering='Directions alternate AB/BA across conditions. Full seed1001 repeats bookend the new run. This is bounded diagnostics, not sufficient randomization or a statistical estimate.',resources_if_independently_qualified=dict(gpus=1,gpu_type='H100',maximum_seconds=3600,soft_seconds=3540,maximum_reservation_cny='2.400000',renewal=False),budget_snapshot=dict(settled_cny='403.352009',other_reserved_cny='39.600000',current_new_reserved_cny='0.000000',commitment_cny='442.952009',available_compute_cny='7.047991',hypothetical_commitment_with_2_40_cny='445.352009',buffer_transfer_cny='0.000000',reservation_created=False),required_gates=['New independent deployment/controller/operator/monitor/settlement/export binding','New complete CPU/HTTP/WebRTC/entry/source/model/allocator/TTS qualification','Whole-module compile, actual import smoke and independent final audit','Freeze exact plan and source; actual live 450/50 budget gate before any reserve/submit','Actual GPU UUID/empty process/job-node-batch/source/library/sampling/service-ready proofs','Preserve every full response, failure and warning; no retries, extra requests, audio manipulation or renewal'],execution_allowed=False,controller_implemented=False,full_qualification=False,frozen=False,new_reservations=0,new_GPU_jobs=0,registration_approved=False,production_changed=False,limitations=['One user and these utterances do not identify physical electrical noise.','Two predeclared repeats do not estimate prevalence.','Same seed across different text does not guarantee identical speaker timbre.','A fixed reference can carry defects.','Sentence, seed, order and output differences must remain separately scoped.'])
save(F/'t6-diagnostic-plan.json',plan)
v=read(D/'verdict.json');v.update(state='TECHNICAL_REVIEW_COMPLETE_USER_REFERENCE_FEEDBACK_T6_UNRESOLVED',user_listening_feedback_received=True,user_listening_feedback=(F/'user-feedback.json').relative_to(P).as_posix(),user_rated_reference_samples=12,user_rated_design_samples=0,user_reported_no_obvious_buzz_samples=10,user_reported_buzzy_samples=['T6-S1-reference','T6-R5-reference'],reference_symptom_feedback_recorded=True,listening_review_complete=False,review_complete=False,accepted=False,magnetic_opening_cause=None,next='Latest actual reply is recorded: both directions T1-T5 no obvious buzz, T6 electrical-noise-like during speech. Review remaining existing design samples only as actual feedback arrives; continue independent local T6 diagnosis preparation. No final voice/registration approval or automatic GPU.',updated_epoch=time.time());save(D/'verdict.json',v,False)
request=read(D/'listening-request.json');request.update(reply_to_this_new_comparison_received=True,reply_message_id=source['message']['id'],reply_source=feedback['source'],feedback=(F/'user-feedback.json').relative_to(P).as_posix(),do_not_repeat_answered_question=True,updated_epoch=time.time());save(D/'listening-request.json',request,False)
scope=read(D/'scoped-summary.json');scope['latest_user_feedback']=feedback;scope['causal_inspection']=(F/'existing-evidence-inspection.json').relative_to(P).as_posix();scope['next_local_plan']=(F/'t6-diagnostic-plan.json').relative_to(P).as_posix();save(D/'scoped-summary.json',scope,False)
save(D/'user-listening-feedback.json',feedback)
save(F/'preparation-complete.json',dict(local_plan_prepared=True,new_code_qualification=False,new_GPU_jobs=0,new_reservations=0,original_audio_changed=False,source=feedback['source'],plan_sha256=sha(F/'t6-diagnostic-plan.json'),evidence_sha256=sha(F/'existing-evidence-inspection.json'),epoch=time.time()))
(F/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
print(json.dumps(dict(user_reference_ratings=12,no_obvious_buzz=10,buzzy=2,unreviewed_design=12,T6_order_confound=True,new_GPU_jobs=0,new_reservations=0,local_plan_requests=16,execution_allowed=False)))
