"""Fresh full-candidate CPU probes; never submits or borrows a GPU job."""
from pathlib import Path
import hashlib,importlib.util,json,subprocess,sys,time
F=Path(__file__).resolve().parent;P=F.parent.parent
ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-complete-20261117-r1'
sha=lambda b:hashlib.sha256(b).hexdigest()
def main():
    group=sys.argv[1];assert group in ('core','imports','controller-r2','controller-r3','protocol','protocol-r2','protocol-r3','protocol-r4','native','native-r2','endpoints','endpoints-r2','admission','admission-r2')
    out=F/('validation/full-'+group+'-cpu-r1');out.mkdir(exist_ok=False)
    staged=json.loads((F/'full-support-current.json').read_bytes())
    for name,row in staged.items():assert sha((F/name).read_bytes())==row['sha256'],name
    program='ROOT='+repr(ROOT)+'\nEXPECTED='+repr(staged)+'\nGROUP='+repr(group)+'\n'+r'''
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time
os.umask(0o077);r=Path(ROOT);p=r/'payload';sys.path.insert(0,str(p))
assert not (p/'job-binding.json').exists() and not os.environ.get('SLURM_JOB_ID')
for name,row in EXPECTED.items():
    raw=(r/name).read_bytes();assert len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],name
    if name.endswith('.py'):compile(raw,str(r/name),'exec')
wrapper=p/'slurm-client/scontrol';wrapper.chmod(0o700)
import reference_contract as c,runtime_base as b,process_owner as owner,full_controller as full
base=r/('state/cpu-full-'+GROUP+'-r1');base.mkdir(exist_ok=False);records=[]
def execute(name,command,env,timeout=120,expected_exit=0):
    d=base/name;d.mkdir()
    started=time.time();timed=False
    with (d/'stdout.raw').open('xb') as out,(d/'stderr.raw').open('xb') as err:
        child=subprocess.Popen(command,env=env,stdout=out,stderr=err,start_new_session=True)
        try:child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:timed=True
        finally:cleanup=owner.cleanup([(name,child)],d)
    row=dict(name=name,command=command,exit=child.returncode,expected_exit=expected_exit,timed_out=timed,seconds=time.time()-started,cleanup=cleanup,
        stdout=(d/'stdout.raw').read_text(errors='replace'),stderr=(d/'stderr.raw').read_text(errors='replace'))
    c.save(d/'receipt.json',row);records.append(row)
    return row
def container(name,role,code,timeout=120,nss=False,fixture=False):
    job='cpu-'+name+'-r1';state=r/'state'/job/'full';state.parent.mkdir();b.init_state(state)
    env=b.env_for(role,['','',''],'127.0.0.1','cpu','cpu');env['CUDA_VISIBLE_DEVICES']=''
    if nss:env['DH_SCHEDULER_ACCESS']='1'
    if fixture:env.update(ASR_IMPL='mock',LLM_IMPL='mock',TTS_IMPL='mock',VAD_IMPL='energy',SMART_TURN_IMPL='none',TEXT_EOT_IMPL='heuristic',LIVEACT_ENABLED='false',LIVEACT_PERSISTENT='false',EXTRA_LANGS='',TTS_PREWARM_OPENERS='false')
    cmd,host=b.base_command(role,job,env,False);assert '--nv' not in cmd
    return execute(name,cmd+[str(c.OLD/'conda'/role/'bin/python'),'-I','-B','-c',code],host,timeout)
cpuenv=dict(os.environ,CUDA_VISIBLE_DEVICES='',NVIDIA_VISIBLE_DEVICES='none')
if GROUP.startswith('admission'):
    c.launch_contract((p/'full.sbatch').read_text())
    if GROUP=='admission':
        row=execute('batch-no-allocation',['bash',str(p/'full.sbatch')],cpuenv,30,2)
        assert row['exit']==2 and not row['stdout'] and not row['stderr']
        row=execute('controller-no-allocation',['python3','-I','-B',str(p/'full_controller.py')],cpuenv,30,1)
        assert row['exit']==1 and 'Slurm allocation required' in row['stderr']
        execute('owned-network-sockets',['python3','-I','-B',str(p/'network_ports.py')],cpuenv,30)
        help_run=subprocess.run(['sbatch','--help'],capture_output=True,timeout=15)
        (base/'sbatch-help.stdout.raw').write_bytes(help_run.stdout);(base/'sbatch-help.stderr.raw').write_bytes(help_run.stderr)
        assert help_run.returncode==0
    else:
        # First three results are complete; help omitted this documented option.
        for name,want in [('batch-no-allocation',2),('controller-no-allocation',1),('owned-network-sockets',0)]:
            previous=c.read(r/'state/cpu-full-admission-r1'/name/'receipt.json')
            assert previous['exit']==want and not previous['timed_out'] and previous['cleanup']['all_reaped']
    def queue(label):
        q=subprocess.run(['squeue','-h','-u','ckwong627','-o','%i|%j|%T'],capture_output=True,timeout=20)
        (base/(label+'.stdout.raw')).write_bytes(q.stdout);(base/(label+'.stderr.raw')).write_bytes(q.stderr)
        assert q.returncode==0 and c.JOB_NAME not in q.stdout.decode()
    queue('queue-before')
    execute('scheduler-resource-test-only',['sbatch','--test-only','--account=ckwong627','--partition=acd_u','--chdir='+ROOT,str(p/'full.sbatch')],cpuenv,60)
    queue('queue-after')
    code="import sys,runpy,json;from pathlib import Path;sys.path.insert(0,"+repr(str(p))+ ");import torch;assert not torch.cuda.is_initialized();calls=[];runpy.run_path=lambda path,run_name:calls.append(dict(path=path,run_name=run_name,argv0=sys.argv[0],module_root=sys.path[0]));exec(compile(Path("+repr(str(p/'allocator_worker.py'))+").read_bytes(),'allocator_worker.py','exec'),{'__name__':'__main__'});assert calls==[dict(path='/opt/liveact/demo.py',run_name='__main__',argv0='/opt/liveact/demo.py',module_root='/opt/liveact')];assert not torch.cuda.is_initialized();print(json.dumps(dict(passed=True,actual_allocator_wrapper=True,actual_installed_allocator_settings=True,worker_entry_dispatch_is_fixture=True,model_loaded=False,cuda_initialized=False,calls=calls)))"
    container('allocator-wrapper-dispatch','liveact',code,120)
elif GROUP.startswith('protocol'):
    execute('actual-HTTP-WebRTC-VAD',['python3','-I','-B',str(p/'cpu_full_protocol.py')],cpuenv,1000)
elif GROUP.startswith('controller'):
    execute('actual-full-main',['python3','-I','-B',str(p/'test_full_controller.py')],cpuenv)
elif GROUP.startswith('native'):
    code="import runpy;runpy.run_path("+repr(str(p/'cpu_native_carryover.py'))+",run_name='__main__')"
    container('native-carryover' if GROUP=='native' else 'native-carryover-r2','voxcpm-omni',code,600)
elif GROUP.startswith('endpoints'):
    job='cpu-full-'+GROUP+'-inner-r1';state=r/'state'/job/'full';state.parent.mkdir();b.init_state(state)
    env=b.env_for('engine',['','',''],'127.0.0.1','cpu','cpu')
    worker=b.env_for('liveact',['','',''],'127.0.0.1','cpu','cpu')
    env.update(CUDA_VISIBLE_DEVICES='',DH_CPU_WORKER_ENV_JSON=json.dumps(worker),DH_CPU_OWNED_PROMPT_STATE_CHECK='1',DH_CPU_EXPECT_PROMPT_MEMORY='1')
    args,host=b.base_command('engine',job,env,False)
    code="import sys,torch,unittest,runpy;sys.path[:0]=['/app',"+repr(str(p))+"];import engine.app;assert not torch.cuda.is_initialized();runpy.run_path("+repr(str(p/'gateway_worker_contract.py'))+",run_name='__main__');suite=unittest.defaultTestLoader.discover("+repr(str(p))+",pattern='test_*endpoint.py');suite.addTests(unittest.defaultTestLoader.discover("+repr(str(p))+",pattern='test_natural_handoff.py'));suite.addTests(unittest.defaultTestLoader.discover("+repr(str(p))+",pattern='test_empty_window.py'));result=unittest.TextTestRunner(verbosity=2).run(suite);assert not torch.cuda.is_initialized();raise SystemExit(not result.wasSuccessful())"
    execute('gateway-worker-HTTP-and-endpoints',args+[str(c.OLD/'conda/engine/bin/python'),'-I','-B','-c',code],host,400)
elif GROUP=='core':
    # This candidate's unchanged controller/helper already passed 23 actual-main
    # cases in phase-contract-linux-r2. Keep those original bytes; do not rerun.
    prior=c.read(r/'state/phase-contract-linux-r2/actual-full-main-with-real-helper/receipt.json')
    assert prior['exit']==0 and not prior['timed_out'] and prior['cleanup']['all_reaped']
    assert 'Ran 23 tests' in prior['stderr'] and '\nOK\n' in prior['stderr']
    execute('linux-ownership',['python3','-I','-B',str(p/'cpu_full_ownership.py')],cpuenv,100)
    execute('link-contracts',['python3','-I','-B',str(p/'test_tts_link.py')],cpuenv)
    container('normal-nss-runtime','engine',"import runpy,sys;sys.path.insert(0,"+repr(str(p))+");sys.argv=['cpu_full_nss.py'];runpy.run_path("+repr(str(p/'cpu_full_nss.py'))+",run_name='__main__')",nss=True)
    code="import sys,json,subprocess;sys.path.insert(0,"+repr(str(p))+");import slurm_identity as i;i.validate(i.collect());p=subprocess.run(['scontrol','--version'],capture_output=True,text=True,timeout=15);assert p.returncode==0;print(json.dumps(dict(normal_NSS=i.collect(),version=p.stdout,stderr=p.stderr,model_loaded=False,GPU_used=False)))"
    container('normal-scontrol-version','engine',code,nss=True)
    code="import sys,json;sys.path.insert(0,"+repr(str(p))+");import runtime_base as b,reference_contract as c,full_controller as f,demo_assets;external=c.external_sources(c.ROOT);models=b.b.model_check();assert models==95;plan=demo_assets.verify(c.ROOT);roles={r:b.env_for(r,['','',''],'127.0.0.1','cpu','cpu') for r in ['voxcpm-omni','voxcpm-tts','engine']};matched=f.reviewed_parameters(c.read(c.ROOT/'reviewed-tts-origin-r1/configuration.json'),roles);print(json.dumps(dict(passed=True,external_sources=len(external),model_paths=models,weights_rehashed=False,private_inputs=len(plan['copy_files']),parameters=matched,model_loaded=False,GPU_used=False)))"
    execute('resource-input-parameters',['python3','-I','-B','-c',code],cpuenv)
else:
    intro="import sys,faulthandler,time,json,hashlib;from pathlib import Path;faulthandler.enable();faulthandler.dump_traceback_later(45,repeat=True);sys.path[:0]=['/app','/opt/liveact',"+repr(str(p))+"];import torch;assert not torch.cuda.is_initialized();"
    final=";assert not torch.cuda.is_initialized();faulthandler.cancel_dump_traceback_later();print(json.dumps(dict(passed=True,cuda_initialized=False,models_loaded=False)))"
    for role,body in [('engine','import engine.app,server.session,engine.public_voices,engine.public_images'),('liveact','import fast_sr,liveact_experiments.web_api,liveact_experiments.playback_rewind,liveact_experiments.step0_stream'),('voxcpm-omni',"sys.path.insert(0,'/app/scripts');import voxcpm_omni_proxy;import vllm_omni.entrypoints.openai.tts_adapters.voxcpm2")]:
        container('actual-import-'+role,role,intro+body+final,600,fixture=role=='engine')
    container('allocator','liveact',intro+'import allocator_probe;print(json.dumps(allocator_probe.inspect()))'+final)
    code="import sys,runpy;sys.path.insert(0,"+repr(str(p))+");sys.argv=['tts_link_probe.py','--build'];runpy.run_path("+repr(str(p/'tts_link_probe.py'))+",run_name='__main__')"
    container('tts-link-build','voxcpm-omni',code,600)
result=dict(passed=all(x['exit']==x['expected_exit'] and not x['timed_out'] and x['cleanup']['all_reaped'] for x in records),records=records,GPU_started=False,avatar_models_loaded=False,CPU_VAD_model_loaded=GROUP.startswith('protocol'),new_qualification=False,epoch=time.time())
c.save(base/'receipt.json',result);print(json.dumps(result))
'''
    compile(program,'remote-program.py','exec');(out/'remote-program.py').write_bytes(program.encode())
    (out/'input-manifest.json').write_bytes((json.dumps(staged,indent=2)+'\n').encode())
    spec=importlib.util.spec_from_file_location('transport',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    run=subprocess.run([*m.SSH,'python3 -I -B -'],input=program.encode(),capture_output=True,timeout=2200)
    (out/'ssh.stdout.raw').write_bytes(run.stdout);(out/'ssh.stderr.raw').write_bytes(run.stderr)
    assert run.returncode==0,run.stderr.decode(errors='replace')[-1800:]
    result=json.loads(run.stdout)
    for row in result['records']:
        (out/(row['name']+'.stdout.raw')).write_bytes(row['stdout'].encode());(out/(row['name']+'.stderr.raw')).write_bytes(row['stderr'].encode())
    (out/'receipt.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
    print(json.dumps(dict(passed=result['passed'],records=[{k:v for k,v in x.items() if k in ('name','exit','timed_out','seconds')} for x in result['records']])))
    raise SystemExit(0 if result['passed'] else 1)
if __name__=='__main__':main()
