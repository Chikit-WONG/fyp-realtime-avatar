import json,sys,shutil,hashlib,time
from pathlib import Path
P=Path(sys.argv[1]); H=P/'deployment/r13-idle-inventory-review-20261107-r1'; V=P/'output/r13-idle-inventory-20261107-r1/job-806963/review'
p=H/'diagnose.py'; old=p.read_text(); new=old
def sub(a,b):
 global new
 assert a in new,a
 new=new.replace(a,b)
sub('pairs=[];events=[]','pairs=[];events=[];session=0;trace_sessions={}\n        def identity(e):return json.dumps(e,sort_keys=True,separators=(",",":"))')
sub('if isinstance(e.get("mono_ns"),int):pairs.append', 'if e.get("stage")=="run_switch":session+=1\n                trace_sessions[identity(e)]=session\n                if isinstance(e.get("mono_ns"),int):pairs.append')
sub('events.append(dict(wall_ms=wall,kind=kind,data=e))','events.append(dict(wall_ms=wall,kind=kind,data=e,session=session))')
sub('selected=[e for _,e in joined if e];assert selected','selected=[e for _,e in joined if e];assert selected\n            sids={trace_sessions[identity(e)] for e in selected};assert len(sids)==1\n            sid=next(iter(sids));scoped_trace=[e for e in trace if trace_sessions.get(identity(e))==sid]')
sub('if lo<=e["estimated_mono_ms"]<=hi','if e["session"]==sid and lo<=e["estimated_mono_ms"]<=hi')
sub('c["branches"]','scoped_trace')
assert new!=old
archive=H/'diagnose-before-session-scope.py';assert not archive.exists();shutil.copy2(p,archive)
for name in ['branch-activation','resident-activation','owned-action-proof','runtime-correlation']:
 src=V/(name+'.json');dst=V/(name+'-before-session-scope.json');assert not dst.exists();shutil.copy2(src,dst)
p.write_text(new,encoding='utf8')
correction=V/'review-script-corrections.json';d=json.loads(correction.read_text());
if not isinstance(d,list):d=[d]
d.append(dict(kind='diagnose_phase_scope',epoch=time.time(),source_before_sha=hashlib.sha256(archive.read_bytes()).hexdigest(),source_after_sha=hashlib.sha256(p.read_bytes()).hexdigest(),reason='Inherited calls branches include a context margin that can include a prior session. Restrict actual events and ACKs to the same raw run_switch session as exact browser emissions. Preserve pre-correction outputs; runtime/frozen code unchanged.'))
correction.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('diagnose session scope corrected')
