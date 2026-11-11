"""Fresh actual-container CPU checks for the independently deployable reference job."""
import importlib.util,json,time
from pathlib import Path
H=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('reference_stage',H/'stage.py');stage=importlib.util.module_from_spec(sp);sp.loader.exec_module(stage)
code='ROOT='+repr(stage.ROOT)+r'''
from pathlib import Path
import sys,json,subprocess,time,hashlib,os
P=Path(ROOT)/'payload';sys.path.insert(0,str(P))
import reference_controller as ctrl
import reference_contract as c
assert not (P/'job-binding.json').exists()
sources=c.sources(Path(ROOT));external=c.external_sources(Path(ROOT));c.launch_contract((P/'reference.sbatch').read_bytes().decode('utf8'))
state=Path(ROOT)/'state'/('cpu-reference-'+str(time.time_ns()));state.mkdir()
for name in ('cache','runtime-cache','model-cache','home'):(state/name).mkdir()
b=ctrl.shared();env=ctrl.service_environment(b,state,'');env['VOICE_TEST_FFMPEG']=str(c.OLD/'conda/media-tools-v2/bin/ffmpeg')
cmd,host=ctrl.command(b,state,env,False)
checks=[]
def run(name,args,command=cmd,hostenv=host,timeout=180):
    p=subprocess.run(command+args,env=hostenv,capture_output=True,timeout=timeout)
    (state/(name+'.stdout')).write_bytes(p.stdout);(state/(name+'.stderr')).write_bytes(p.stderr)
    checks.append(dict(name=name,exit=p.returncode,stdout=p.stdout.decode(errors='replace')[-3500:],stderr=p.stderr.decode(errors='replace')[-7000:]))
    (state/(name+'.receipt.json')).write_text(json.dumps(dict(exit=p.returncode,command=command+args,epoch=time.time()))+'\n')
    assert p.returncode==0,checks[-1]
    return p
python=str(c.OLD/'conda/engine/bin/python')
run('reference-39',[python,'-I','-B',str(P/'test_reference_deployment.py')])
run('multisentence',[python,'-I','-B',str(P/'test_reference_multisentence.py')])
run('native-prompt',[str(c.OLD/'conda/voxcpm-omni/bin/python'),'-I','-B',str(P/'native_multisentence_probe.py')],timeout=300)
run('pending',[python,'-I','-B',str(P/'test_reference_pending.py')])
run('scope-37',[python,'-I','-B',str(P/'test_host_step_launch.py')])
run('original-runtime-40',[python,'-I','-B',str(P/'test_audition_runtime.py')])
run('original-entry-19',[python,'-I','-B',str(P/'test_audition_entry.py')])
for name in ('test_public_voices','test_voice_wire','test_catalog_package'):
    run(name,[python,'-I','-B',str(P/'voice-validation/tests'/(name+'.py'))])
import_code="import sys;sys.path.insert(0,"+repr(str(P))+");import torch;assert not torch.cuda.is_initialized();import reference_controller,reference_contract,reference_entry,reference_client,reference_ops,run_auditions,audition_runtime;sys.path.insert(0,'/app');import scripts.voxcpm_omni_proxy;print('ALL_REAL_ENTRY_IMPORTS_OK CUDA='+str(torch.cuda.is_initialized()));assert not torch.cuda.is_initialized()"
run('actual-reference-imports',[python,'-I','-B','-c',import_code])
# The new candidate gateway is tested in the actual full-avatar CPU bind chain.
import runtime_base as base
base.ARM='voice';job='cpu-voice-gateway-'+str(time.time_ns());target=base.S/'state'/job/'voice';target.parent.mkdir();base.init_state(target)
gateway=base.env_for('engine',['0','1','2'],'127.0.0.1','cpu','cpu');gateway.update(CUDA_VISIBLE_DEVICES='',DH_INTERNAL_API_KEY='explicit-cpu-fixture-only',DH_PLATFORM_ASSETS='/state/assets',DH_PUBLIC_VOICES_DIR='/state/public-voices')
newcmd,newhost=base.base_command('engine',job,gateway,False)
run('actual-gateway-auth-12',[python,'-B',str(P/'hpc_gateway_voice_probe.py')],newcmd,newhost,180)
gateway_proof=json.loads((target/'gateway-voice-probe.json').read_text());assert gateway_proof['checks']==12 and not gateway_proof['CUDA_initialized']
models=b.model_check();assert models==95
ps=subprocess.run(['ps','-eo','pid=,args='],capture_output=True,text=True,timeout=15)
matches=[line for line in ps.stdout.splitlines() if ('test_reference_deployment.py' in line or 'hpc_gateway_voice_probe.py' in line) and 'python' in line and " -c " not in line]
assert not matches,matches
result=dict(passed=True,gpu_used=False,CUDA_initialized=False,payload_sha256=sources['payload_sha256'],state=str(state),
    external_sources=len(external),models=models,checks=checks,actual_gateway=gateway_proof,cpu_processes=matches,
    scope='Actual modules, HTTP routes, process cleanup and guards; PCM/model/Slurm identity fixtures explicitly substituted. No real gender/naturalness or H100 qualification.')
(state/'complete.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
'''
r=json.loads(stage.transport().run(code,1100))
(H/'preflight-reference.json').write_text(json.dumps(r,indent=2)+'\n')
print(json.dumps(dict(passed=r['passed'],checks=[dict(name=x['name'],exit=x['exit']) for x in r['checks']],state=r['state'],external_sources=r['external_sources'],models=r['models'])))
