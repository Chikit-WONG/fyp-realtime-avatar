import datetime,hashlib,json,shutil,cv2
from pathlib import Path
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
J=P/'output/r13-host-step-observe-20261110-r1/job-817515';V=J/'review';N=P/'deployment/r13-host-step-observe-20261110-r1';R=P/'deployment/r13-host-step-observe-review-20261110-r1'
read=lambda n:json.loads((V/n).read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
def put(n,x):
 p=V/n
 if p.exists():
  old=json.loads(p.read_text('utf8')); assert {k:v for k,v in old.items() if k!='recorded_utc'}=={k:v for k,v in x.items() if k!='recorded_utc'},p; return
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def lines(p,ids):
 raw=p.read_bytes();ls=raw.split(b'\n');return dict(path=str(p),sha256=sha(p),line_convention='Original bytes separated only by LF',lines=[dict(raw_LF=i,text=ls[i-1].decode('utf8','replace')) for i in ids])
dense=[
'AX warmup: similar open-eyed face3.6–4.2s, changes4.3s onward, blink4.5s.',
'AX formal1: front face stays similar31.3–32.2s, tilt32.3s and blink32.4–32.6s.',
'AX formal1: closed eyes/open mouth/chin hand38.8–39.4s, lowering39.5–39.6s.',
'AX formal1: pursed mouth/head tilt45.0–46.0s, changes46.1s onward.',
'AX early: hand rises40.1s, palm on cheek40.3–41.2s, eyes close41.3–41.4s, hand still near mouth41.7s. Palm/cheek is not a precise finger/chin compliance proof.',
'AX late: chin hand lowers38.6–38.8s; similar closed-eye/open-mouth/hand pose38.9–39.5s; mouth closes39.6s and face centers39.9–40.1s.',
'AY formal1: similar head/face45.7–46.1s and46.5–46.8s; mouth opens46.9s, blink47.0s, changes47.1–47.3s.',
'AY early: finger/hand at chin41.2–42.3s; repeated open-mouth pose41.4–42.3s. Eyes close42.4s and hand lowers42.4–42.8s. Gap preserved, not smoothed.',
'AY late: hand/chin pose repeats57.8–59.6s; lowering59.7–59.8s. Unknown RTP identities remain unknown despite similar images.',
'AY late fourth ordinary: nearly unchanged face81.6–82.0s; eyes close82.1s, mouth opens82.2s, hand rises82.5–82.6s.'
]
put('dense-observations.json',dict(recorded_utc=stamp,blind_record_sha256=sha(V/'blind-observations.json'),actual_images=[dict(file=f'counterexample-{i}.jpg',sha256=sha(V/f'counterexample-{i}.jpg'),observation=n) for i,n in enumerate(dense,1)],scope='Ten actual post-unblinding contact sheets viewed with image tool. Sampled 0.1s frames, not complete original-speed human or physical audiovisual acceptance.'))
tail=[
'AX formal1 tail2370–2371: mouth closes75.6–75.8s, head slightly shifts after76.0s; eyes blink76.5s.',
'AX formal2 tail2733–2736: lips/head gradually change12.5–13.2s; mouth closed13.3s onward, blink13.7s.',
'AX formal2 tail3985: speaking mouth75.6–75.9s, closes76.0s; blink76.7–76.8s. Exact native end absent.',
'AX early tail6025–6027: moving mouth13.9–14.1s, closes14.3s; head tilt and later lips15.0s.',
'AY early tail5508: mouth changes14.2–15.0s, closes15.1s. Exact native end absent.',
'AX formal1 after normal: mouth changes13.68–13.88s, closes13.98s, hand to hair16.18–17.68s; later lips18.48s.',
'AX early replacement: mouth changes52.22–54.62s, palm to cheek54.92–55.82s, hand down56.02–56.12s. New gesture after replacement retained as failure detail.',
'AX late replacement: mouth moves50.5–52.2s, closes52.3s; hand to hair53.2–54.8s.',
'AY early replacement: mouth shapes54.32–56.52s despite low decoded-avatar RMS; closed around56.72s onward, no raised hand in this sampled detail.',
'AY late replacement: mouth changes53.04–53.94s; hand returns to chin55.94–58.04s. Post-replacement return of pose is retained, not hidden.'
]
te=read('tail-visual-evidence.json');assert len(te['cards'])==len(tail)
put('natural-tail-visual-observations.json',dict(recorded_utc=stamp,cards=[dict(c,observation=n) for c,n in zip(te['cards'],tail)],scope='Five actual exact-tail cards and five quiet-detail cards viewed at0.1s sampling. Twenty complete15s avatar-only decoded windows below0.008RMS still show mouth motion in the previously viewed full-tail cards. Replacement intervals lack natural-tail start and are not causally attributed to that branch. Not physical playback.'))
put('comparison-title-check.json',dict(actual_first_frames=[dict(file=n,sha256=sha(V/n)) for n in ['r13-AX-vs-AY.mp4.first-frame.jpg','r13-AX-vs-AY-listen-right.mp4.first-frame.jpg']],left='AX · 原释放边界基线',right='AY · 仅主 worker 分段观察',checked=True,scope='Both title first frames actually viewed. Both versions retain backend/decode/reserve tracing; AY adds main-worker host-step observation only.'))
ax=J/'step-001-AX';ay=J/'step-002-AY'
supp=dict(job='817515',recorded_utc=stamp,
 AX_exchange=dict(worker=lines(ax/'private-diagnostics/liveact.log',[5384,5385,5386,5387,5389]),backend=lines(ax/'private-diagnostics/runs/pipeline-vae.log',[624]),bound_source=lines(N/'revisions/AX/pipeline_vae_worker.py',range(75,119)),identity=dict(run='v-20261110-123022-845ac64c',worker_generation=3,trace='3193473:590',stage=575,first_frame=4697,last_frame=4704),exchange_ms=1436.373203993,colour_host_ms=1390.652945,decode_with_original_sync_ms=37.018257,post_final_ms=13.823754154,guard_ms=1450.697240885,following_queue_ms=1158.883130,producer_gate_ms=1313.319660,interpretation='The exact backend colour/bg_lock host interval dominates this exchange. Original operations and synchronization may include queued device/host work; this is not pure colour/DiT/kernel time. Following queue and producer gate overlap and are not added. Same-source AX formal3 4696→4697 browser gap500ms, not a1.436s displayed freeze.'),
 AY_exchange=dict(worker=lines(ay/'private-diagnostics/liveact.log',[9794,9795]),backend=lines(ay/'private-diagnostics/runs/pipeline-vae.log',[1069]),identity=dict(run='v-20261110-125137-4ec45cd8',worker_generation=14,trace='4000320:1035',stage=989,first_frame=8121,last_frame=8128),exchange_ms=583.088190,decode_with_original_sync_ms=516.766821,interpretation='Distinct from the earlier8095→unknown callback gap; missing identities forbid forced linkage.'),
 AY_late_loop=dict(raw=lines(ay/'private-diagnostics/engine.log',[52109,52110,52139,52142,52383,52540]),callback_gap_ms=1849.9,unknown_callbacks=5,terminal_no_callback_ms=1138.7,rtc_flat_ms=1000,interpretation='1545ms loop_lag and nearby fanout/JPEG/logging stacks are observations, not a unique cause. Raw loop_lag underscore pattern correction and previous empty derived report are retained in raw-loop-search-before-r2.'),
 AY_speculative_ordinary=dict(raw=lines(ay/'private-diagnostics/engine.log',[20815,21385,21389,21390,21391,21392,21404,21405,21457,21624]),source=lines(N/'revisions/AY/spec_open.py',list(range(533,555))+list(range(570,580))+list(range(596,626))+list(range(651,691))),interpretation='AY formal2 fourth ordinary directly enters retained speculative live begin/promote.35220 prefed bytes are not GPU content proof and are outside _FypOrdinaryDeferred wait/admit coverage.'),
 scope='All references are original byte LF; complete raw logs and derived independent session/generation associations retained. No nested intervals summed, no missing source generation guessed.')
put('diagnostic-supplement.json',supp)
videos=read('full-video-check.json');clip=read('AX-AY/clip-check.json');assert len(videos)==7 and clip['video_frames']==3359 and clip['maximum_join_offset_ms']==0
selected=next(x for x in videos if x['arm']=='AY' and x['phase']=='stress-early')
cap=cv2.VideoCapture(selected['path']);fps=cap.get(cv2.CAP_PROP_FPS);frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));cap.release();assert fps>0 and frames>0
m=read('metrics.json')['AY']['stress-early'];sem=next(x for x in read('demo-semantic-proof.json') if x['arm']=='AY' and x['phase']=='stress-early')
put('latest-demo-selection.json',dict(job='817515',revision='AY',date_Beijing='2026-11-10',capture='20261110045804095',source_webm=selected['source'],source_sha256=sha(Path(selected['source'])),mp4=selected['path'],mp4_sha256=selected['sha256'],video_frames=frames,video_fps=fps,duration_s=frames/fps,selected_from='Four complete current-job action-interruption recordings, AX/AY early and late; other seven full counterexamples retained.',reason='AY early has one899.9ms full-call gap, no unknown callback or terminal callback absence, an ongoing old voice/action interruption, hand lowering in sampled frames, and one generated breakfast sentence. AY late has larger holds/unknowns/late callback loss; AX late offers two breakfast alternatives; AX early uses palm/cheek and re-raises hand after replacement. This is a selected take, not population best or a proven performance optimization.',barge=sem['barge'],generated_new_reply=sem['turns'][2]['generated_text'].strip(),turns=m['turns'],avatar_states=m['avatar_states'],timeline_s=dict(old_task_input=(m['turns'][1]['input_start_ms']-m['recording_origin_ms'])/1000,spoken_interrupt=(m['barge']['estimated_spoken_start_ms']-m['recording_origin_ms'])/1000,new_reply_first_voice=(m['turns'][2]['first_decoded_ms']-m['recording_origin_ms'])/1000,new_reply_first_picture=(m['turns'][2]['first_attributed_ms']-m['recording_origin_ms'])/1000,new_reply_decoded_below_threshold=54.3202,next_ordinary_input=(m['turns'][3]['input_start_ms']-m['recording_origin_ms'])/1000),visual=dict(chin_hand='Observed41.2–42.3s sampled frames',hand_lowering='Observed42.4–42.8s sampled frames',post_reply='Full15s quiet interval sampled before unblinding; five-second dense detail confirms mouth motion and lowered hands.'),full_video_check=selected,source_semantics_proof='demo-semantic-proof.json',scope='Original speed, complete recording, both injected-user and decoded-avatar voices, all waiting/stalls/tails retained. Generated reply and streaming-to-idle/decoded-audio evidence support task completion; this is not a word-by-word listening or physical microphone/speaker test. Old voice genuinely ongoing before notice; no natural-pre-notice silence cancellation credit. Exact owned end6080 native remains unverified. Not final continuity acceptance.',chat_delivery='ready_for_inline_full_mp4; delivery only occurs when final response embeds it'))
put('study-decision.json',dict(local_next='Read exact host_step_launch fallback parser against original scheduler receipt (Nodes=1) without inferring step; prepare independent scope negatives. Read bg_lock/colour source and raw AX1.390653s backend span plus AY event-loop evidence. Decide next bounded observation from measured gaps only, keeping original synchronization/gate/outputs/thresholds.',DiT_material_bottleneck_proven=False,PreSTP_gate_satisfied=False,PreSTP_GPU_captures=0,pruning_implemented=False,pixel_benefit_isolated=False,new_GPU_job=None,new_reservation=None,whole_r13_task_complete=False))
target=R/'finish_observations_817515.py';assert not target.exists();shutil.copy2(__file__,target)
print(json.dumps(dict(observed_dense=10,tail=5,quiet_detail=5,title_frames=2,demo_duration_s=frames/fps,comparison_frames=3359,comparison_seconds=3359/25)))
