from pathlib import Path
import importlib.util,json
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
program='ROOT='+repr(stage.ROOT)+r'''
from pathlib import Path
import sys,json,subprocess,time,hashlib
p=Path(ROOT)/'payload';sys.path.insert(0,str(p));import runtime_base as base;import reference_contract as c;import reference_controller as rc
assert not (p/'job-binding.json').exists();frozen=c.sources(Path(ROOT));rows=[]
for role in ('liveact','voxcpm-omni'):
 base.ARM='import';job='cpu-whole-import-'+role+'-'+str(time.time_ns());state=base.S/'state'/job/'import';state.parent.mkdir();base.init_state(state)
 env=base.env_for(role,['0','1','2'],'127.0.0.1','cpu','cpu');env['CUDA_VISIBLE_DEVICES']=''
 cmd,host=base.base_command(role,job,env,False)
 if role=='liveact':
  code="import sys,json,hashlib,torch;from pathlib import Path;sys.path.insert(0,'/opt/liveact');import fast_sr as m;assert not torch.cuda.is_initialized();print(json.dumps(dict(module=m.__name__,path=m.__file__,sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),cuda_initialized=torch.cuda.is_initialized(),model_loaded=False)))"
 else:
  code="import sys,json,hashlib,torch;from pathlib import Path;sys.path.insert(0,'/app/scripts');import voxcpm_omni_proxy as proxy;import vllm_omni.entrypoints.openai.tts_adapters.voxcpm2 as m;assert not torch.cuda.is_initialized();print(json.dumps(dict(module=m.__name__,path=m.__file__,sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest(),proxy_path=proxy.__file__,proxy_sha256=hashlib.sha256(Path(proxy.__file__).read_bytes()).hexdigest(),cuda_initialized=torch.cuda.is_initialized(),model_loaded=False)))"
 x=subprocess.run(cmd+[str(base.OLD/'conda'/role/'bin/python'),'-B','-c',code],env=host,capture_output=True,text=True,timeout=180)
 (state/'stdout.log').write_text(x.stdout);(state/'stderr.log').write_text(x.stderr)
 row=dict(role=role,exit=x.returncode,stdout=x.stdout,stderr=x.stderr,proof=json.loads(x.stdout.strip().splitlines()[-1]) if x.returncode==0 else None,state=str(state),child_reaped=True);rows.append(row)
print(json.dumps(dict(passed=all(r['exit']==0 for r in rows),gpu_used=False,payload_sha256=frozen['payload_sha256'],rows=rows)))
'''
r=json.loads(stage.transport().run(program,430));(H/'preflight-actual-imports.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));assert r['passed']
