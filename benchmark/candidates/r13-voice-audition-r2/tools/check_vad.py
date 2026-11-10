import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('vad_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
program='ROOT='+repr(stage.ROOT)+'\n'+r'''from pathlib import Path
import sys,subprocess,json,time,hashlib,re
P=Path(ROOT)/'payload';sys.path.insert(0,str(P));import runtime_base as b;import window_protocol as protocol
assert not (P/'job-binding.json').exists()
(P/'vad-prototype/evidence').mkdir(exist_ok=True)
records=[];HTTP=[];real=None;units=0
for label in ('AX','AY'):
 revision,digest,cfg=protocol.revision(b.S/'revisions',label,False);protocol.features(cfg,json.loads((P/'feature-W.json').read_text()))
 b.ARM=label;job='cpu-vad-'+str(time.time_ns());state=b.S/'state'/job/label;state.parent.mkdir();b.init_state(state)
 env=b.env_for('engine',['0','1','2'],'127.0.0.1','cpu','cpu');env.update(cfg['gateway']);env.update(CUDA_VISIBLE_DEVICES='',DH_CPU_VAD_REVISION=label)
 cmd,host=b.base_command('engine',job,env,False)
 for i,value in enumerate(cmd):
  if str(P)+'/' in value and ':' in value:
   src=value.split(':',1)[0];name=Path(src).name
   if name in protocol.FILES:cmd[i]=str(revision/name)+value[len(src):]
 tests=[P/'vad_runtime_check.py']
 if label=='AY':tests += [P/'vad-prototype/tests'/name for name in ('test_vad_owner.py','test_concurrent_sources.py','real_vad_parity.py')]
 for script in tests:
  started=time.time();child=subprocess.Popen(cmd+[str(b.OLD/'conda/engine/bin/python'),'-B',str(script)],env=host,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
  try:out,err=child.communicate(timeout=240)
  except subprocess.TimeoutExpired:child.kill();out,err=child.communicate();err+='\nCPU VAD qualification timeout\n'
  record=dict(label=label,test=script.name,pid=child.pid,reaped=child.poll() is not None,exit=child.returncode,seconds=time.time()-started,stdout=out,stderr=err)
  (state/(script.name+'.log')).write_text(out+'\n'+err);records.append(record)
  assert child.returncode==0,record
  if script.name=='vad_runtime_check.py':HTTP.append(json.loads(out.strip().splitlines()[-1]))
  elif script.name=='real_vad_parity.py':real=json.loads(out.strip().splitlines()[-1])
  else:units+=int(re.search(r'Ran (\d+) tests',err).group(1))
assert units==33 and len(HTTP)==2 and all(x['HTTP_passed'] for x in HTTP)
assert real['passed'] and real['frames']==560 and real['resets']==12 and real['hidden_state_array_checks']==1120 and not real['cuda_initialized'] and not real['owner']['thread_alive']
rows=json.loads((P/'payload-manifest.json').read_text());digest=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
result=dict(passed=True,gpu_used=False,payload_sha256=digest,prototype_unit_tests=units,real_vad_frames=real['frames'],runtime_http_passed=True,runtime_HTTP=HTTP,real_vad=real,processes=[{k:v for k,v in x.items() if k not in ('stdout','stderr')} for x in records],scope='Real CPU VAD and gateway input/framing/reset/close; full ASR/LLM/avatar model continuity still untested')
print(json.dumps(result))
'''
r=json.loads(stage.transport().run(program,1250));(H/'preflight-vad.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
