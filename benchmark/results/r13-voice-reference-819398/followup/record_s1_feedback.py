from pathlib import Path
from decimal import Decimal
import hashlib, importlib.util, json, msvcrt, subprocess, time, wave
import numpy as np

P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
W=Path(__file__).resolve().parent
H=P/'deployment/r13-voice-audition-20261110-r2'
V=P/'deployment/r13-voice-selection-study-20261110-r1'
D=P/'output/r13-voice-audition-20261110-r2/job-819398/review'
T=V/'s1-feedback-study-20261110-r1'
def read(p): return json.loads(p.read_text('utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,d):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf8') as f: json.dump(d,f,ensure_ascii=False,indent=2); f.write('\n')
def replace(p,d):
    dest=T/'before'/p.relative_to(P)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as f: f.write(p.read_bytes())
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')

assert not T.exists()
T.mkdir()
sp=importlib.util.spec_from_file_location('voice_readonly_operator',H/'post-submit-control-r1/operator_adapter.py')
op=importlib.util.module_from_spec(sp);sp.loader.exec_module(op)
b=op.binding(); status=op.remote('status',b); terminal=op.remote('terminal',b); budget=op.budget()
old=read(H/'heartbeat-check-20261110-1316/receipt.json')
cmd=old['process_query']
proc=subprocess.run(['powershell','-NoProfile','-Command',cmd],capture_output=True,timeout=40,check=True)
rows=json.loads(proc.stdout.decode('utf-8-sig') or '[]')
if isinstance(rows,dict):rows=[rows]
assert not rows, rows
locks=[]
for r in old['locks']:
    p=Path(r['path']);held=False
    with p.open('r+b') as f:
        f.seek(0)
        try: msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        except OSError: held=True
        else: f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
    locks.append(dict(path=str(p),held=held))
assert not any(x['held'] for x in locks)
assert status['accounting'][1]=='COMPLETED' and not status['queue'] and not status['line_queue']
assert Decimal(budget['settled_compute_cost'])==Decimal('402.330675')
assert Decimal(budget['pending_reserved_cost'])==Decimal('39.600000')
save(D/'final-readonly-state.json',dict(binding=b,status=status,terminal=terminal,
    budget={k:budget[k] for k in ('settled_compute_cost','pending_reserved_cost','available_compute_budget','noncompute_buffer','compute_limit')},
    processes=rows,locks=locks,process_query=cmd,monitor=read(H/'monitor-current.json'),
    monitor_files={n:dict(sha256=sha(H/n),bytes=(H/n).stat().st_size) for n in ('monitor-current.json','monitor.stdout.log','monitor.stderr.log')},
    remote_mutations=0,new_reservations=0,epoch=time.time()))

quote='我目前比较喜欢S1。之后要用那位女的图片，我感觉还是用女的声音好一些。如果后面要用男的reference image再说。不过我感觉S1有点播音腔的那个味。然后那个“早上好”，感觉有点杂音的感觉。'
feedback=dict(schema=1,user_quote=quote,source='User reply to request_user_input_async call_20d250d9e295452cb817e152fe09883f, item 0',
    sample='S1',reference_job='819398',original_path='output/r13-voice-audition-20261110-r2/job-819398/state/references/female-1001/reference.wav',
    sha256='d448a8f7fc3006d7f404f53ae9df511ae26671340d7d92b8822fc0aec3838978',
    preference='S1 direction preferred; female voice for requested female image; male voice work deferred until a male reference image is desired',
    final_voice_approved=False,reference_registration_approved=False,
    issues=[dict(kind='prosody',report='有点播音腔',status='user_reported_unresolved'),dict(kind='opening_audio',report='早上好感觉有点杂音',status='user_reported_unresolved',exact_time_range=None,cause=None)],
    all_six_complete_listening_review_confirmed=False,agent_heard_audio=False,
    full_transcript_verified=False,all_cutoff_or_prompt_readout_absent_verified=False,
    next='Preserve S1 as the original comparison. Prepare a separate qualified female reference comparison to reduce announcer-like delivery and check the complete opening. No registration or final voice selection yet.',epoch=time.time())
assert sha(P/feedback['original_path'])==feedback['sha256']==sha(D/'S1.wav')
save(T/'user-feedback.json',feedback);save(D/'user-feedback.json',feedback)

with wave.open(str(D/'S1.wav'),'rb') as f:
    sr=f.getframerate(); channels=f.getnchannels(); width=f.getsampwidth(); raw=f.readframes(f.getnframes())
assert sr==48000 and channels==1 and width==2
x=np.frombuffer(raw,dtype='<i2').astype(np.float64)/32768
diff=np.abs(np.diff(x)); indexes=np.argsort(diff)[-12:][::-1]
def metrics(a):
    return dict(frames=len(a),peak=float(np.max(np.abs(a))),rms=float(np.sqrt(np.mean(a*a))),
        dc_mean=float(np.mean(a)),full_scale_samples=int(np.sum(np.abs(a)>=32767/32768)),
        max_adjacent_delta=float(np.max(np.abs(np.diff(a)))) if len(a)>1 else None)
windows=[dict(start_seconds=i/sr,end_seconds=min(i+480,len(x))/sr,**metrics(x[i:i+480])) for i in range(0,len(x),480)]
diagnostic=dict(original_sha256=sha(D/'S1.wav'),response_bytes_identical=True,sample_rate=sr,
    whole=metrics(x),first_100ms=metrics(x[:4800]),first_2seconds=metrics(x[:96000]),
    first_sample=float(x[0]),last_sample=float(x[-1]),first_nonzero_index=int(np.flatnonzero(x)[0]),
    largest_adjacent_deltas=[dict(sample_before=int(i),time_seconds=(int(i)+1)/sr,delta=float(diff[i])) for i in indexes],
    windows_10ms=windows,
    conclusion='No digital full-scale samples in the original. This does not reject the user-reported noise or identify its cause. No word-aligned boundaries, acoustic noise classifier, ASR or human listening are inferred from these measurements.',
    transform_applied=False,source_overwritten=False,
    cold_first_request='S1 was the first measured request, with a longer HTTP duration. There is no controlled evidence that this caused the reported noise.',epoch=time.time())
assert (P/'output/r13-voice-audition-20261110-r2/job-819398/state/references/female-1001/response.bin').read_bytes()==(D/'S1.wav').read_bytes()
save(T/'s1-signal-inspection.json',diagnostic)

text='早上好。别着急，我们先把今天最重要的一件事做好，剩下的慢慢来。'
baseline='An adult woman, a warm clear voice, speaking conversational Mandarin at a relaxed everyday pace'
descriptions=[('baseline-cold',baseline,1001),('baseline-repeat',baseline,1001),
    ('chat-a-1001','An adult woman speaking Mandarin to one friend nearby, an understated everyday speaking voice, light natural pauses and relaxed conversational intonation',1001),
    ('chat-a-1002','An adult woman speaking Mandarin to one friend nearby, an understated everyday speaking voice, light natural pauses and relaxed conversational intonation',1002),
    ('chat-b-1001','An adult woman having an informal Mandarin conversation, calm and casual delivery, gentle varied intonation and ordinary speaking volume',1001),
    ('chat-b-1002','An adult woman having an informal Mandarin conversation, calm and casual delivery, gentle varied intonation and ordinary speaking volume',1002)]
plan=dict(schema=1,state='PREPARED_NOT_QUALIFIED_NOT_SUBMITTED',trigger_feedback=str((T/'user-feedback.json').relative_to(P)),
    reference_image=read(V/'reference-image-request-20261110.json')['path'],focus='female only for current female avatar; male references preserved and deferred',
    old_comparison=dict(sample='S1',sha256=feedback['sha256'],altered=False),
    attempts=[dict(id=k,request=dict(model='voxcpm2',input='('+d+')'+text,voice='default',response_format='wav',stream=False,seed=s)) for k,d,s in descriptions],
    repetitions_scope='The two predeclared baseline requests are separate controlled observations, not automatic retries. Equal seeds or byte differences do not establish timbre identity or six distinct voices.',
    controls=['Same spoken sentence, original model/configuration/sampling; preserve raw HTTP response and full WAV including opening and tail.',
      'Compare original S1, both newly generated baseline requests and four conversational-description attempts; preserve all six outcomes and failures.',
      'Do not trim, denoise, fade, adjust gain/speed or remove the reported opening to claim a repair.',
      'No registered/public voice or live avatar in reference-only phase; descriptions never enter ordinary continuous responses.',
      'Cold/warm HTTP timing is not itself a cause or a voice-quality metric. Check listening, exact text, unwanted description reading and cutoff independently.'],
    requirements=['New independent deployment/controller binding, whole-module compile and actual import smoke.',
      'Complete CPU/HTTP/WebRTC/entry/source/model/allocator/TTS qualification and independent final audit; freeze new payload.',
      'Original budget guard with current real ledger, no reused spent reservation or buffer authorization.',
      '1 H100, 12 CPUs, 240G, 3540s soft / 3600s hard at most 2.40 CNY; no renewal or automatic retry.',
      'Actual scope/GPU UUID/empty process admission/service-ready/config and sampling SHA; final cleanup/settlement/export SHA once.',
      'Real listening to complete candidates before approval; afterward qualify registration/ready and five plain same-text auditions.',
      'Full female-image p11/p12 avatar demo only after separate complete qualification and live budget gate; original sounds/waits/failures retained.'],
    budget_current=dict(settled_cny='402.330675',all_reserved_cny='39.600000',commitment_cny='441.930675',compute_available_cny='8.069325',noncompute_buffer_cny='50.000000'),
    potential_reference_reservation_cny='2.400000',potential_commitment_cny='444.330675',reservation_created=False,
    full_avatar_budget_note='A separate 3-GPU 120-minute maximum reservation is 14.40 CNY and does not currently fit the 450 compute policy. Complete reviewable preparation and re-read actual budget before any necessary user decision. The expired 818315 exception is not reusable.',
    tests_run=0,full_qualification=False,model_loaded=False,GPU_submitted=False,naturalness_improved=None,noise_fixed=None,epoch=time.time())
save(T/'next-reference-comparison-plan.json',plan)

v=read(D/'verdict.json');v.update(state='TECHNICAL_REVIEW_COMPLETE_S1_USER_PREFERRED_WITH_UNRESOLVED_ISSUES',user_feedback='user-feedback.json',
    preferred_direction='S1; female for current female image',listening_review_complete=False,review_complete=False,accepted=False,
    next='Resolve the user-reported announcer-like delivery and possible opening noise using a new independent qualified comparison; preserve S1 unchanged. Male work deferred. No voice registration or production selection yet.')
replace(D/'verdict.json',v)
u=read(V/'user-request.json');u.update(previous_preference=u['preference'],preference='当前女参考图优先女声，S1方向优先；男声留待男参考图；先改善播音腔和早上好处疑似杂音，再试听确定',
    latest_user_feedback=str((T/'user-feedback.json').relative_to(P)),latest_reference_image_request=str((V/'reference-image-request-20261110.json').relative_to(P)),
    final_voice_selected=False,active_experiment_unchanged=None,updated_epoch=time.time())
replace(V/'user-request.json',u)
ri=read(V/'reference-image-request-20261110.json');ri.update(voice_preference=u['preference'],latest_user_feedback=u['latest_user_feedback'])
replace(V/'reference-image-request-20261110.json',ri);replace(D/'reference-image-request.json',ri)
for name in ('check_reference_listening.cjs','recover_reference_download.py'):
    target=D/name
    if not target.exists():target.write_bytes((W/name).read_bytes())
save(T/'source-and-backup-manifest.json',dict(files={p.relative_to(T).as_posix():sha(p) for p in T.rglob('*') if p.is_file()},script_sha256=sha(Path(__file__)),epoch=time.time()))
print(json.dumps(dict(state=v['state'],budget=plan['budget_current'],monitor_processes=len(rows),locks_held=sum(x['held'] for x in locks),
    S1_original_sha256=sha(D/'S1.wav'),full_scale_samples=diagnostic['whole']['full_scale_samples'],feedback=str(T/'user-feedback.json'),next_plan=str(T/'next-reference-comparison-plan.json'))))
