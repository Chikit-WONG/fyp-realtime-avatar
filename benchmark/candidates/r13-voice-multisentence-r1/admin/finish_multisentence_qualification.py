from pathlib import Path
import hashlib,json,subprocess,sys,time
P=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project')
H=P/'deployment/r13-voice-multisentence-20261111-r1'
for name in ('reference','AX','AY','admission','entry','window','ports','tts-link','allocator','vad','arms','browser'):
 assert json.loads((H/'qualification-run-r3'/(name+'.json')).read_bytes())['exit']==0,name
D=H/'qualification-completion-r1';D.mkdir()
for name,timeout in [('check-actual-imports.py',950),('audit-lifecycle.py',240),('collect-cpu-evidence.py',360),('finalize-cpu-qualification.py',300),('stage-qualification.py',300)]:
 print(json.dumps(dict(starting=name,epoch=time.time())),flush=True)
 args=[sys.executable,'-X','utf8','-I','-B',str(H/name)];start=time.time();out=D/(name+'.stdout');err=D/(name+'.stderr')
 with out.open('xb') as stdout,err.open('xb') as stderr:p=subprocess.run(args,cwd=P,stdin=subprocess.DEVNULL,stdout=stdout,stderr=stderr,timeout=timeout)
 receipt=dict(command=args,exit=p.returncode,seconds=time.time()-start,stdout_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),stderr_sha256=hashlib.sha256(err.read_bytes()).hexdigest(),epoch=time.time())
 (D/(name+'.receipt.json')).write_text(json.dumps(receipt,indent=2)+'\n')
 print(json.dumps(dict(finished=name,exit=p.returncode,seconds=receipt['seconds'],stdout=out.read_text('utf8')[-1500:],stderr=err.read_text('utf8')[-2200:])),flush=True)
 if p.returncode:raise SystemExit(p.returncode)
 if name=='check-actual-imports.py':
  raw=(H/'preflight-actual-imports-r4.json').read_bytes();assert json.loads(raw)['passed']
  with (H/'preflight-actual-imports-final.json').open('xb') as f:f.write(raw)
print('FULL_NEW_QUALIFICATION_AND_REMOTE_STAGE_COMPLETE',flush=True)
