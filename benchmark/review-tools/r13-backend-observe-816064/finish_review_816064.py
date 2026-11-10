"""Record actual visual scope and supplemental original-LF evidence; no payload mutation."""
import collections,datetime,hashlib,importlib.util,json,shutil
from pathlib import Path
W=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('raw',W/'raw_review_816064.py');raw=importlib.util.module_from_spec(s);s.loader.exec_module(raw)
P=raw.P;J=raw.J;V=raw.V;H=P/'deployment/r13-backend-observe-20261109-r1';R=P/'deployment/r13-backend-observe-review-20261109-r1'
read=lambda n:json.loads((V/n).read_text('utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def put(n,x):
 p=V/n
 if p.exists():
  old=json.loads(p.read_text('utf8'));assert {k:v for k,v in old.items() if k!='recorded_utc'}=={k:v for k,v in x.items() if k!='recorded_utc'},str(p);return
 p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf8')
def lines(p,indices):
 ls=p.read_bytes().split(b'\n');return dict(path=str(p),sha256=sha(p),original_byte_LF=True,lines=[dict(raw_LF=i,text=ls[i-1].decode('utf8','replace')) for i in indices])
stamp=datetime.datetime.now(datetime.timezone.utc).isoformat()
links={};branch={};eventloop={}
for step in sorted(J.glob('step-*')):
 a=step.name.rsplit('-',1)[-1];p=step/'private-diagnostics/engine.log';rows,errs=raw.parse_engine(p);assert not errs
 byevent=collections.defaultdict(list)
 for r in rows:byevent[raw.canonical(r['event'])].append({k:v for k,v in r.items() if k!='event'})
 linked=[];unknown=[]
 def walk(x,ptr):
  if isinstance(x,dict):
   if 'stage' in x:
    e={k:v for k,v in x.items() if k!='trace_LF'};refs=byevent.get(raw.canonical(e),[])
    if 'trace_LF' in x:
     expected=rows[x['trace_LF']-1];assert expected['event']==e,(ptr,x['trace_LF']);refs=[{k:v for k,v in expected.items() if k!='event'}]
    if refs:linked.append(dict(pointer=ptr,derived_trace_LF=x.get('trace_LF'),raw_candidates=refs,unique=len(refs)==1))
    else:unknown.append(ptr)
   for k,v in x.items():walk(v,ptr+'/'+k)
  elif isinstance(x,list):
   for i,v in enumerate(x):walk(v,ptr+'/'+str(i))
 for n in ['idle-inventory-proof.json','ordinary-pcm-proof.json','presented-terminal-proof.json','natural-tail-proof.json']:
  walk(read(n)[a],n+'/'+a)
 links[a]=dict(raw_sha256=sha(p),linked=linked,unmatched=unknown,scope='Original raw byte LF and occurrence are explicit. Derived trace ordinals are never relabelled as original LF. Multiple candidates stay ambiguous.')
 ordinary=[]
 for i,r in enumerate(rows):
  if r['event']['stage']!='ordinary_user_opening':continue
  end=next((k for k in range(i+1,len(rows)) if rows[k]['session']!=r['session'] or rows[k]['event']['stage']=='ordinary_user_opening'),len(rows))
  window=rows[i:end]; stages=('fyp_ordinary_pcm_wait','fyp_ordinary_pcm_admit','handoff_begin_turn','playback_open','spec_prefeed','pcm_first_received','pcm_release','opening_picture_ready')
  ordinary.append(dict(opening=r,records=[z for z in window if z['event']['stage'] in stages],has_wait=any(z['event']['stage']=='fyp_ordinary_pcm_wait' for z in window)))
 branch[a]=dict(ordinary_openings=ordinary,missing_wait=[x for x in ordinary if not x['has_wait']])
 ls=p.read_bytes().split(b'\n');lag=[dict(raw_LF=i,text=l.decode('utf8','replace')) for i,l in enumerate(ls,1) if b'loop lag' in l or b'event_loop_lag' in l]
 eventloop[a]=dict(raw_sha256=sha(p),lag_lines=lag,scope='Instantaneous stack samples and loop lag are retained observations, not a unique causal explanation of multi-second holds.')
assert len(branch['AW']['ordinary_openings'])==16 and len(branch['AX']['ordinary_openings'])==16
assert not branch['AW']['missing_wait'] and len(branch['AX']['missing_wait'])==1
assert branch['AX']['missing_wait'][0]['opening']['raw_LF']==20374
ax=J/'step-002-AX/private-diagnostics/engine.log';aw=J/'step-001-AW/private-diagnostics/liveact.log'
spec=H/'revisions/AX/spec_open.py'
supp=dict(job='816064',recorded_utc=stamp,ordinary=branch,
 speculative_opening=dict(raw=lines(ax,[20374,20572,20839,20922,20923,20924,20925,20928,20938,20939,20984,20985,20987,20996,21012,21013]),source=lines(spec,list(range(533,555))+list(range(570,580))+list(range(596,626))+list(range(651,691)))),
 interpretation='AX pair-2 fourth ordinary follows the retained speculative opening path. Raw spec_open reports 35220 prefed bytes, above 19200, but no GPU PCM content dump. It does not exercise _FypOrdinaryDeferred wait/admit and must not be counted as its sixteenth proven branch. Direct begin_turn in _maybe_open and promotion explain the alternate path; no new regression is inferred solely from marker absence.',
 slow_exchange=dict(raw=lines(aw,[2308,2309,2310,2313,2314,2315,2327,2332,2337,2339]),interpretation='4596.690001ms exchange belongs to pre-rewind worker generation 0, trace200/stage199/first1617, not new first1609. Following trace201 queues4390.585184ms; producer201 gate4563.103801ms overlaps both. ACK restores worker generation1; new trace202/stage198/first1609 exchange42.311555ms. The later LatencyProbe wan_stage_198_step_1=1607.012128ms is a host interval with original synchronization/queued work, not a pure DiT kernel measurement. ACK-to-source1881.80009ms. No additive or cross-generation attribution.'),
 fourth_ordinary={})
critical=read('recorded-counterexamples.json')['arms']
for a in ['AW','AX']:
 supp['fourth_ordinary'][a]={}
 for phase,x in critical[a]['fourth_ordinary'].items():
  begin=x['injection']['scheduled_start_t_ms']-x['origin_ms'];supp['fourth_ordinary'][a][phase]=dict(start_ms=begin,events_after_input=[g for g in x['all_events'] if g['end_ms']>=begin])
put('raw-linked-runtime-proofs.json',links);put('review-supplement.json',supp);put('event-loop-raw-lines.json',eventloop)
dense_notes=[
 'AW warmup: repeated closed/low eyelids at2.9–3.3s, change3.4s.',
 'AW pair1 startup: repeated tilted face1.1–2.0s, shifted hold2.1–3.2s, blink3.3s and changes3.5s. Expected-display clock regression remains in telemetry.',
 'AW pair1: same closed eyes/open mouth/chin hand39.8–45.7s; head lowers/hand drops45.8–46.2s.',
 'AW early: cheek-hand hold39.8–40.6s, hand lowers40.7–41.0s.',
 'AW late fourth ordinary: closed-eye head tilt82.7–83.3s; eyes reopen83.4s.',
 'AX pair1: similar upright tilted face51.0–51.5s; changes51.6s.',
 'AX pair2: sidelong chin-hand pose38.8–39.4s; center/hand down39.5–39.6s.',
 'AX early: raised hand/open mouth38.0–38.6s; head lowers38.7–39.1s.']
put('dense-observations.json',dict(recorded_utc=stamp,blind_record_sha256=sha(V/'blind-observations.json'),actual_images=[dict(file=f'counterexample-{i}.jpg',sha256=sha(V/f'counterexample-{i}.jpg'),observation=n) for i,n in enumerate(dense_notes,1)],scope='Eight actual post-unblinding contact sheets viewed with image tool. Sampled frames, not full-speed human or physical audiovisual acceptance.'))
tail_notes=[
 'AW pair2 tail2682–2683: head/hand moves before11.46s; lips close/head lifts around11.56–11.76s.',
 'AW early tail7059–7060: smile before77.6s, closed around77.81s, blink78.31s.',
 'AW late tail7447–7449: mouth closes14.45–14.65s, blink14.75s; exact native endpoint absent.',
 'AX warmup tail546–548: closes8.79–8.99s, mouth reopens9.09s.',
 'AX early tail5459–5460: closed11.38–11.68s, blink11.78s, slight lips11.88s; exact native endpoint absent.',
 'AX late tail7195–7196: closes13.58–13.98s, later head tilt; exact native endpoint absent.',
 'AW pair1 replacement: mouth shapes54.62–54.92s, closes55.02s, later lip/head changes56.22s and hand58s.',
 'AW early replacement: speaking/smile/mouth shapes50.98–53.68s; cheek hand53.78–54.98s; closes around55s.',
 'AX pair2 replacement: mouth changes48.58–50.18s, again50.58–52.58s, closes52.68s.',
 'AX early replacement: initial mouth51–51.2s, closed51.3–51.9s, reopens52.1–53.5s, closes53.6s.',
 'AX pair3 ordinary end: mouth/head/hand through11.14s, closed11.24s, later lips12.04–12.84s and hand14.34–15.24s.']
te=read('tail-visual-evidence.json');assert len(te['cards'])==11
put('natural-tail-visual-observations.json',dict(recorded_utc=stamp,cards=[dict(c,observation=n) for c,n in zip(te['cards'],tail_notes)],scope='Six exact-tail and five quiet-detail contact sheets actually viewed at0.1s sampling. Twenty complete15s incoming-avatar decoded meter windows below0.008RMS still show mouth motion. Replacement intervals lack corresponding natural-tail starts: no causal tail attribution. Generation/send/browser mapping/native receipt/physical display remain distinct.'))
put('comparison-title-check.json',dict(actual_first_frames=[dict(file=n,sha256=sha(V/n)) for n in ['r13-AW-vs-AX.mp4.first-frame.jpg','r13-AW-vs-AX-listen-right.mp4.first-frame.jpg']],left='AW · 原释放边界基线',right='AX · 仅阶段耗时观察',checked=True,scope='Two first frames actually viewed; no full-speed physical audition.'))
videos=read('full-video-check.json');audio=[q for v in videos for q in v['audio_check'] if q.get('offset_reliable')];clip=read('AW-AX/clip-check.json')
assert all(v['full_decode'] for v in videos) and len(videos)==7 and clip['maximum_join_offset_ms']==0 and clip['video_frames']==3387
decision=dict(local_next='Audit retained speculative ordinary branch and rare exchange/post-ACK delay from exact frozen source and original LF; preserve unverified content and synchronization attribution. Design a new bounded observer only if missing causal coverage is necessary; independent full qualification/freeze/budget guard before another sequential GPU job.',DiT_material_bottleneck_proven=False,PreSTP_gate_satisfied=False,PreSTP_GPU_captures=0,pruning_implemented=False,pixel_benefit_isolated=False,new_GPU_job=None,new_reservation=None,whole_r13_task_complete=False)
put('study-decision.json',decision)
verdict=dict(job='816064',review_complete=True,accepted=False,recorded_utc=stamp,optimization_implemented=False,GPU_effect_proven=False,
 terminal=dict(state='COMPLETED',node='ACD1-25',start_Beijing='2026-11-10 06:26:16',end_Beijing='2026-11-10 07:23:16',seconds=3420,settled_once_cny='6.840000',children_all_reaped=6,GPU_released=True,owned_queue_empty=True,monitor_exited=True,export_files_sha_verified=103,archive_sha256='e2b21235a0b1dd455df538b41ef8123665c329a43989686cde6b2ed90529930a'),
 budget=dict(settled_cny='389.756675',all_reserved_cny='39.600000',worst_case_cny='429.356675',hard_cap_cny='500'),
 inputs=dict(captured=12,complete=12,formal_pairs=3,holdout_pairs=2,warmups=2,summary=read('summary.json'),scope='Fixed AW-before-AX order and different generated responses; descriptive results do not establish population/causal speedup. AX formal2/3 natural pre-notice silence excluded from cancellation speed.'),
 failure_findings=dict(whole_call_union=19,AW_union=12,AX_union=7,display_or_callback_ge250ms=18,known_source_advances_ge500ms=7,unknown_callbacks=0,terminal_no_callback_ge250ms=0,AW_largest_display_gap_ms=5916.4,AW_largest_callback_gap_ms=5933.1,AW_source_indices=[1597,1609],AW_source_advance_ms=600,source_advance_includes_normal_50ms=True,AW_expected_display_clock_regression_preserved=True,quiet_mouth_motion=True,quiet_full_15s_windows=20,exact_owned_native_AW1648=False,exact_owned_native_AX6040=True,natural_tail_exact_native=3,natural_tail_total=6,ordinary_wait_admit={'AW':[16,16],'AX':[15,15]},ordinary_openings_each=16,AX_alternate_speculative_opening='pair-2 fourth ordinary; retained source path, outside _FypOrdinaryDeferred coverage',PCM_content_dump=False,short_flush_branch_exercised=False),
 decode_backend=dict(AW_decode_traces=1117,AX_decode_traces=1085,AW_backend_flag=False,AW_backend_records=0,AX_backend_flag=True,AX_backend_records=2170,AX_backend_pairs=1085,source_generation_unknown_in_all_probe_records=True,AX_backend_decode_original_sync_ms=critical['AX']['backend_stats']['backend_decode_body_start_to_decode_original_sync_end'],scope='All bounded host spans include queued work/transfers/original synchronization where applicable. No pure kernel timing; overlaps not additive. Largest AW exchange4.596690s not reproduced with backend enabled AX; no causal DiT or pixel claim.',stats={a:dict(decode=critical[a]['decode_stats'],backend=critical[a]['backend_stats'],reserve=critical[a]['reserve']) for a in ['AW','AX']}),
 runtime=dict(GPU_checks_each=374,GPU_warnings_each=5,empty_original_compute_queries=7,dual_owner_ACKs={'AW':12,'AX':13},prime_exact_19200_each=5,VAD_sessions_each=6,VAD_all_threads_exited=True,host_register=True,host_register_threads=8,segment_latents=2,pool_GiB=8,combined_limit_GiB=32,history_per_GPU_GiB=16,free_headroom_GiB=10,source_frames=128,entries=32,TTS_three_regular_libraries=True,TTS_sampling_sha256='85111034be5912cf6c5a8460f381b4cccdc1ca56e14aaa722318bdff9bcd60ae',each_step_service_ready=True,scope='Warnings and untriggered branches retained in startup/runtime proofs. Segment counts are not token endpoints; prior job successes not inherited.'),
 visual_scope=dict(blind_images=24,dense_images=8,tail_images=6,quiet_detail_images=5,title_images=2,physical_audiovisual_acceptance=False,full_speed_human_viewing=False,blind_record_sha256=sha(V/'blind-observations.json')),
 media=dict(new_videos=9,full_counterexamples=7,chapters=15,frames=3387,FPS=25,seconds=135.48,exact_PCM_join_max_offset_ms=0,full_decode_passed=True,voiced_quarter_samples=len(audio),minimum_correlation=min(q['correlation'] for q in audio),maximum_abs_offset_ms=max(abs(q['offset_ms']) for q in audio),scope='Full exports retain both injected-user and decoded-avatar audio and all waits. Silent quarters explicitly retained. Other raw captures remain in immutable export.'),study_decision=decision)
put('verdict.json',verdict)
put('proof-execution.json',dict(executions=[dict(path=str(p.relative_to(V)),sha256=sha(p),receipt=json.loads(p.read_text('utf8'))) for p in sorted((V/'execution').glob('*.json'))],scope='Actual local PDSH stages; original failures, if any, remain alongside later successful receipts.'))
for n in ['raw_review_816064.py','critical_816064.py','startup_review_816064.py','finish_review_816064.py']:
 dst=R/n;assert not dst.exists();shutil.copy2(W/n,dst);assert sha(dst)==sha(W/n)
print(json.dumps(dict(review_complete=True,accepted=False,raw_links={a:len(x['linked']) for a,x in links.items()},unmatched={a:len(x['unmatched']) for a,x in links.items()},voiced_samples=len(audio),min_correlation=verdict['media']['minimum_correlation'],backend_keys=list(critical['AX']['backend_stats']))))
