import importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('stage_probe',H/'stage.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
program='ROOT='+repr(m.ROOT)+r"""
from pathlib import Path
import json,subprocess,sys,time,hashlib
P=Path(ROOT)/'payload';sys.path.insert(0,str(P));import runtime_base as b
out=[]
for label in ('AX','AY'):
 b.ARM=label;job='cpu-allocator-'+str(time.time_ns());state=b.S/'state'/job/label;state.parent.mkdir();b.init_state(state)
 cfg=json.loads((b.S/'revisions'/label/'feature.json').read_text());env=b.env_for('liveact',['0','1','2'],'127.0.0.1','cpu','cpu');env.update(cfg['worker']);env.update(CUDA_VISIBLE_DEVICES='',PYTHONPATH='/opt/liveact')
 cmd,host=b.base_command('liveact',job,env,False)
 # Execute the real wrapper but intercept ONLY its final demo dispatch. No model imported.
 code="import json,sys,runpy;from pathlib import Path;P=Path("+repr(str(P))+" );sys.path.insert(0,str(P));sys.argv=[str(P/'allocator_worker.py'),'--ckpt_dir','probe-only'];seen=[];runpy.run_path=lambda path,run_name:seen.append((path,run_name,sys.argv[:],sys.path[0]));exec(compile((P/'allocator_worker.py').read_text(),str(P/'allocator_worker.py'),'exec'),{'__name__':'__main__'});assert seen==[('/opt/liveact/demo.py','__main__',['/opt/liveact/demo.py','--ckpt_dir','probe-only'],'/opt/liveact')],seen;print('WRAPPER_DISPATCH_OK')"
 x=subprocess.run(cmd+[str(b.OLD/'conda/liveact/bin/python'),'-B','-c',code],env=host,capture_output=True,text=True,timeout=90)
 assert x.returncode==0,(x.stdout,x.stderr)
 proof=json.loads((state/'allocator-runtime.json').read_text());assert proof['passed'] and proof['cuda_initialized'] is False
 out.append(dict(label=label,proof=proof,dispatch_passed=True,stdout=x.stdout,stderr=x.stderr))
rows=json.loads((P/'payload-manifest.json').read_text());sha=hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()
print(json.dumps(dict(passed=True,gpu_used=False,payload_sha256=sha,arms=out)))
"""
r=json.loads(m.transport().run(program,220));(H/'preflight-allocator.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
