"""Bounded new-candidate startup/stream checks; no Slurm submission or CUDA."""
from pathlib import Path
import argparse,importlib.util,json
H=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('case',choices=['actual-startup','chain-good','chain-faults']);args=ap.parse_args()
assert (H/'qualification-source-staged.json').is_file()
target=H/('preflight-'+args.case+'-r2.json');assert not target.exists(),'Preserve prior result; do not repeat'
spec=importlib.util.spec_from_file_location('scheduler_stage',H/'stage.py');stage=importlib.util.module_from_spec(spec);spec.loader.exec_module(stage)
program='ROOT='+repr(stage.ROOT)+'\nCASE='+repr(args.case)+r'''
from pathlib import Path
import json,os,signal,subprocess,sys,time
R=Path(ROOT);P=R/'payload';sys.path.insert(0,str(P))
import reference_controller as ctrl,reference_contract as c,slurm_access
assert not os.environ.get('SLURM_JOB_ID') and not (P/'job-binding.json').exists()
sources=c.sources(R);external=c.external_sources(R);b=ctrl.shared()
job={'actual-startup':'999922','chain-good':'999925','chain-faults':'999924'}[CASE]
state=R/'state'/job;state.mkdir()
for name in ('cache','runtime-cache','model-cache','home','assets','voice-cache','public-voices'):(state/name).mkdir()
binding=dict(job=job,reservation='r-'+'1'*32,payload_sha256='2'*64,qualification_sha256='3'*64)
env=ctrl.private_role_environment(b,state,'engine',{},binding,'explicit-isolated-CPU-fixture-key-20261112')
env.update(R13_CPU_FIXTURE='1',R13_CPU_NO_REAL_SLURM='1',R13_CPU_FIXTURE_JOB=job,CUDA_VISIBLE_DEVICES='',NO_PROXY='127.0.0.1,localhost')
for key in list(env):
    if key.startswith('SLURM_'):env.pop(key)
command,host=ctrl.command(b,state,env,False)
assert '--nv' not in command and '--cleanenv' in command
if CASE=='actual-startup':
    output=R/'state'/'cpu-actual-startup-r1'
    version=subprocess.run(command+['scontrol','--version'],env=host,capture_output=True,timeout=45)
    (state/'scheduler-version.stdout').write_bytes(version.stdout);(state/'scheduler-version.stderr').write_bytes(version.stderr)
    c.save(state/'scheduler-version.json',dict(exit=version.returncode,command=command+['scontrol','--version'],real_readonly_command=True))
    assert version.returncode==0 and b'slurm 23.11.11' in version.stdout
    argv=[str(c.OLD/'conda/engine/bin/python'),'-I','-B',str(P/'cpu_actual_startup_probe.py'),'--output',str(output)]
    result_path=output/'receipt.json'
else:
    env['R13_CPU_MODE']='good' if CASE=='chain-good' else 'faults'
    command,host=ctrl.command(b,state,env,False)
    argv=[str(c.OLD/'conda/engine/bin/python'),'-I','-B',str(P/'cpu_registered_startup_chain.py')]
    result_path=state/'cpu-chain-result.json'
start=time.time();p=subprocess.Popen(command+argv,env=host,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timed_out=False
try:stdout,stderr=p.communicate(timeout=420)
except subprocess.TimeoutExpired:
    timed_out=True;os.killpg(p.pid,signal.SIGTERM)
    try:stdout,stderr=p.communicate(timeout=40)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);stdout,stderr=p.communicate(timeout=10)
(state/'driver.stdout').write_bytes(stdout);(state/'driver.stderr').write_bytes(stderr)
result=json.loads(result_path.read_bytes()) if result_path.exists() else None
groups={p.pid}|{x['pid'] for x in (result or {}).get('children',[])}
remaining=ctrl.group_members(groups)
proof=dict(passed=p.returncode==0 and not timed_out and not remaining and bool(result and result['passed']),
    state=str(state),result_path=str(result_path),result=result,case=CASE,fixture_job_not_Slurm=job,
    exit=p.returncode,timed_out=timed_out,remaining_owned=remaining,command=command+argv,elapsed=time.time()-start,
    source_manifest_sha256=c.sha(R/'voice-source-manifest.json'),payload_sha256=sources['payload_sha256'],
    chain_sha256=c.sha(result_path) if result_path.exists() else None,
    scheduler_dependencies_verified=slurm_access.verify(R),full_qualification=False,GPU_used=False)
assert c.sources(R)==sources
c.save(state/'driver-result.json',proof);print(json.dumps(proof))
'''
raw=stage.transport().run(program,520)
with (H/('preflight-'+args.case+'-r2.raw')).open('x',encoding='utf8') as f:f.write(raw)
r=json.loads(raw)
with target.open('x',encoding='utf8') as f:json.dump(r,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps({k:r[k] for k in ('passed','case','exit','timed_out','remaining_owned','GPU_used')}))
assert r['passed'],r