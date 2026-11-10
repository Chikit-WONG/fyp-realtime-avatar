from pathlib import Path
import importlib.util,json,hashlib,time
H=Path('D:/Users/chikitwong/Desktop/Class/AIAA4490-Final_Year_Capstone_Project/deployment/r13-voice-audition-20261110-r2')
sp=importlib.util.spec_from_file_location('stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
archive=H/"whole-import-current-r4";archive.mkdir(exist_ok=False)
program='ROOT='+repr(stage.ROOT)+r'''
from pathlib import Path
import sys,json,subprocess,time,hashlib,os
p=Path(ROOT)/'payload';sys.path.insert(0,str(p));import runtime_base as base;import reference_contract as c;import reference_controller as rc
assert not (p/'job-binding.json').exists();frozen=c.sources(Path(ROOT));rows=[]
old=[]
for d in (Path(ROOT)/'state').glob('cpu-whole-import-*'):
 files={}
 for f in d.rglob('*'):
  if f.is_file() and f.name in ('stdout.log','stderr.log'):files[str(f.relative_to(Path(ROOT)))]=dict(sha256=c.sha(f),bytes=f.stat().st_size,text=f.read_text(errors='replace'))
 old.append(dict(path=str(d),files=files))
before='\n'.join(line for line in subprocess.check_output(['ps','-u',str(os.getuid()),'-o','pid=,ppid=,pgid=,args='],text=True).splitlines() if ROOT in line)
for role in ('liveact','voxcpm-omni'):
 base.ARM='import';job='cpu-whole-import-r4-'+role+'-'+str(time.time_ns());state=base.S/'state'/job/'import';state.parent.mkdir();base.init_state(state)
 env=base.env_for(role,['0','1','2'],'127.0.0.1','cpu','cpu');env['CUDA_VISIBLE_DEVICES']=''
 cmd,host=base.base_command(role,job,env,False)
 code="import faulthandler,time;faulthandler.enable();faulthandler.dump_traceback_later(45,repeat=True);print('START',time.time(),flush=True);import sys,json,hashlib;from pathlib import Path;import torch;print('TORCH',time.time(),flush=True);assert not torch.cuda.is_initialized();"
 if role=='liveact':code+="sys.path.insert(0,'/opt/liveact');import fast_sr as m;"
 else:code+="sys.path.insert(0,'/app/scripts');import voxcpm_omni_proxy as proxy;print('PROXY',time.time(),flush=True);import vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 as m;"
 code+="assert not torch.cuda.is_initialized();faulthandler.cancel_dump_traceback_later();print(json.dumps(dict(module=m.__name__,path=m.__file__,sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),cuda_initialized=torch.cuda.is_initialized(),model_loaded=False)),flush=True)"
 args=cmd+[str(base.OLD/'conda'/role/'bin/python'),'-B','-c',code];started=time.time();timeout=False
 with (state/'stdout.log').open('xb') as stdout,(state/'stderr.log').open('xb') as stderr:
  child=subprocess.Popen(args,env=host,stdout=stdout,stderr=stderr,start_new_session=True)
  try:child.wait(timeout=600)
  except subprocess.TimeoutExpired:timeout=True
  finally:cleanup=rc.cleanup([(role,child)],state)
 out=(state/'stdout.log').read_text(errors='replace');err=(state/'stderr.log').read_text(errors='replace')
 row=dict(role=role,exit=child.returncode,timed_out=timeout,seconds=time.time()-started,command=args,stdout=out,stderr=err,state=str(state),cleanup=cleanup,proof=json.loads(out.strip().splitlines()[-1]) if child.returncode==0 else None);rows.append(row);c.save(state/'import-result.json',row)
result=dict(passed=all(r['exit']==0 and not r['timed_out'] and r['cleanup']['all_reaped'] for r in rows),gpu_used=False,payload_sha256=frozen['payload_sha256'],rows=rows,previous_attempts=old,process_snapshot_before=before,epoch=time.time())
print(json.dumps(result))
'''
try:
 r=json.loads(stage.transport().run(program,850));(H/'preflight-actual-imports-r4.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=r['passed'],rows=[dict(role=x['role'],exit=x['exit'],seconds=x['seconds'],timed_out=x['timed_out']) for x in r['rows']])));assert r['passed']
except Exception as exc:
 (archive/'r2-driver-error.txt').write_text(repr(exc));raise
