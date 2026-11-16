"""New-source normal NSS and actual scheduler-entry CPU qualification; no Slurm job/model."""
from pathlib import Path
import importlib.util,json
H=Path(__file__).resolve().parent
assert (H/'qualification-source-staged.json').is_file()
assert not (H/'preflight-nss.json').exists()
spec=importlib.util.spec_from_file_location('nss_candidate_stage',H/'stage.py');stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
program='ROOT='+repr(stage.ROOT)+'\n'+r'''
from pathlib import Path
import json,os,signal,subprocess,sys,time
R=Path(ROOT);P=R/'payload';sys.path.insert(0,str(P))
import reference_contract as c,reference_controller as ctrl,slurm_access
assert not (P/'job-binding.json').exists() and not os.environ.get('SLURM_JOB_ID')
sources=c.sources(R);external=c.external_sources(R);b=ctrl.shared()
state=R/'state/999931';state.mkdir()
for name in ('cache','runtime-cache','model-cache','home','assets','voice-cache','public-voices'):(state/name).mkdir()
binding=dict(job='999931',reservation='r-'+'1'*32,payload_sha256='2'*64,qualification_sha256='3'*64)
env=ctrl.private_role_environment(b,state,'engine',{},binding,'explicit-CPU-NSS-fixture-key')
env.update(R13_CPU_FIXTURE='1',R13_CPU_NO_REAL_SLURM='1',CUDA_VISIBLE_DEVICES='')
for key in list(env):
 if key.startswith('SLURM_'):env.pop(key)
cmd,host=ctrl.command(b,state,env,False)
assert '--nv' not in cmd and '--cleanenv' in cmd
output=R/'state/cpu-nss-startup-r1'
argv=cmd+[str(c.OLD/'conda/engine/bin/python'),'-I','-B',str(P/'cpu_nss_startup_probe.py'),'--output',str(output)]
start=time.time();p=subprocess.Popen(argv,env=host,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timed_out=False
try:stdout,stderr=p.communicate(timeout=180)
except subprocess.TimeoutExpired:
 timed_out=True;os.killpg(p.pid,signal.SIGTERM)
 try:stdout,stderr=p.communicate(timeout=30)
 except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate(timeout=10)
(state/'driver.stdout').write_bytes(stdout);(state/'driver.stderr').write_bytes(stderr)
path=output/'receipt.json';result=c.read(path) if path.exists() else None
remaining=ctrl.group_members({p.pid})
proof=dict(passed=p.returncode==0 and not timed_out and not remaining and bool(result and result['passed']),exit=p.returncode,timed_out=timed_out,
 remaining_owned=remaining,result=result,result_path=str(path),result_sha256=c.sha(path) if path.exists() else None,command=argv,
 source_manifest_sha256=c.sha(R/'voice-source-manifest.json'),payload_sha256=sources['payload_sha256'],scheduler_dependencies=slurm_access.verify(R),
 elapsed=time.time()-start,actual_RUNNING_positive=False,GPU_used=False,model_loaded=False,full_qualification=False)
assert c.sources(R)==sources
c.save(state/'driver-result.json',proof);print(json.dumps(proof))
'''
raw=stage.transport().run(program,260)
with (H/'preflight-nss.raw').open('x',encoding='utf8') as f:f.write(raw)
proof=json.loads(raw)
with (H/'preflight-nss.json').open('x',encoding='utf8') as f:json.dump(proof,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({k:proof[k] for k in ('passed','exit','timed_out','remaining_owned','GPU_used')}))
assert proof['passed']
