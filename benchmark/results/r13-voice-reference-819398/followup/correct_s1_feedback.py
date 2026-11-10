from pathlib import Path
import hashlib,json,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
V=P/'deployment/r13-voice-selection-study-20261110-r1'
T=V/'s1-feedback-study-20261110-r1'
D=P/'output/r13-voice-audition-20261110-r2/job-819398/review'
backup=T/'correction-before';backup.mkdir()
rows=[]
def update(p,d):
    b=backup/p.relative_to(P);b.parent.mkdir(parents=True,exist_ok=True);b.write_bytes(p.read_bytes())
    p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n','utf8')
    rows.append(dict(path=p.relative_to(P).as_posix(),before_sha256=hashlib.sha256(b.read_bytes()).hexdigest(),after_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
def read(p):return json.loads(p.read_text('utf-8-sig'))
quote='或者说，不能说是杂音，而是声音有点不稳，有点磁音这种感觉。'
for p in (T/'user-feedback.json',D/'user-feedback.json'):
    d=read(p);d['clarification']=dict(user_quote=quote,source='Subsequent direct user correction in the same chat',epoch=time.time())
    d['issues'][1]=dict(kind='opening_timbre_stability',report='声音有点不稳，有点磁音',status='user_reported_unresolved',supersedes='Earlier 杂音 wording',exact_time_range=None,cause=None)
    d['next']='Preserve S1 as the original comparison. Prepare a separate qualified female reference comparison to reduce announcer-like delivery and improve perceived vocal steadiness/buzzy timbre in the complete opening. Do not classify this as background noise. No registration or final voice selection yet.'
    update(p,d)
for p in (V/'user-request.json',V/'reference-image-request-20261110.json',D/'reference-image-request.json'):
    d=read(p);k='preference' if p.name=='user-request.json' else 'voice_preference'
    d[k]='当前女参考图优先女声，S1方向优先；男声留待男参考图；先改善播音腔和早上好处声音不稳、磁音感，再试听确定'
    d['latest_listening_clarification']=quote
    update(p,d)
d=read(D/'verdict.json');d['next']='Resolve user-reported announcer-like delivery and unstable/buzzy vocal timbre in 早上好 using a new independent qualified comparison. This is not a confirmed background-noise problem. Preserve S1 unchanged; male work deferred. No registration or production selection yet.'
update(D/'verdict.json',d)
d=read(T/'next-reference-comparison-plan.json');d['listener_focus']=['Reduce announcer-like delivery','Improve perceived steadiness and buzzy/magnetic vocal timbre during 早上好; user clarified this is not background noise']
d['controls'].append('Use latest user clarification about vocal stability/buzzy timbre. Signal measurements do not diagnose a noise source or prove a perceptual fix.')
update(T/'next-reference-comparison-plan.json',d)
d=read(T/'s1-signal-inspection.json');d['conclusion']='No digital full-scale samples in the original. The user clarified the concern as unstable/buzzy vocal timbre rather than background noise. These numerical measurements neither reject that perception nor diagnose its cause. No word-aligned boundaries, acoustic classifier, ASR or human listening are inferred.'
d['cold_first_request']='S1 was the first measured request with a longer HTTP duration; there is no controlled evidence that this caused the reported timbre instability.'
update(T/'s1-signal-inspection.json',d)
(T/'user-clarification-archive.json').write_text(json.dumps(dict(user_quote=quote,files=rows,epoch=time.time()),ensure_ascii=False,indent=2)+'\n','utf8')
print(json.dumps(dict(updated=len(rows),feedback_corrected=True,raw_audio_changed=False)))
