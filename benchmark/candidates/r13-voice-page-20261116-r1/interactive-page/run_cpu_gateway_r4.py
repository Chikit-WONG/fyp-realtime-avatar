"""One actual full gateway import/pytest run in the existing clean CPU container."""
from pathlib import Path
import hashlib,importlib.util,json,time
N=Path(__file__).resolve().parent;P=N.parent.parent;D=N/'validation/gateway-r4';D.mkdir(exist_ok=False)
assert (N/'validation/gateway-r1/uploaded.json').is_file() and not (D/'run-intent.json').exists()
ROOT='/data/user/ckwong627/workdir/fyp-r13-avatar-voice-interactive-20261116-r1/cpu-gateway-r1'
R='/data/user/ckwong627/workdir/fyp-r13-voice-registered-audition-20261116-r3'
manifest=json.loads((N/'validation/gateway-r1/source-manifest.json').read_bytes())['files']
program='ROOT='+repr(ROOT)+'\nR3='+repr(R)+'\nEXPECTED='+repr(manifest)+'\n'+r'''
from pathlib import Path
import hashlib,json,os,signal,subprocess,sys,time
r=Path(ROOT);state=r/'state/gateway-r4';state.mkdir(exist_ok=False)
for name in ('cache','runtime-cache','model-cache','home','assets','images','voices'):(state/name).mkdir()
for n,row in EXPECTED.items():assert hashlib.sha256((r/'app'/n).read_bytes()).hexdigest()==row['sha256'],n
sys.path.insert(0,R3+'/payload');import reference_controller as ctrl,reference_contract as c
b=ctrl.shared();env=b.default_env('engine')
env.update(CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',PYTHONPATH='/app',PATH=b.runtime_path('engine'),LD_LIBRARY_PATH=str(c.OLD/'multimedia/root/usr/lib/x86_64-linux-gnu'),ASR_IMPL='mock',LLM_IMPL='mock',TTS_IMPL='mock',VAD_IMPL='energy',SMART_TURN_IMPL='none',TEXT_EOT_IMPL='heuristic',LIVEACT_ENABLED='false',LIVEACT_PERSISTENT='false',LIVEACT_VARIANT='V',TTS_PREWARM_OPENERS='false',DH_PLATFORM_ASSETS='/state/assets',DH_PUBLIC_IMAGES_DIR='/state/images',DH_PUBLIC_VOICES_DIR='/state/voices',DH_STUN_URL='',DH_INTERNAL_API_KEY='CPU-test-key-only',DH_PLATFORM_BASE_URL='',DH_PLATFORM_API_KEY='',DH_AGENT_API_KEY='')
args,host=ctrl.command(b,state,env,False)
for i,arg in enumerate(args):
    if arg==str(c.ROOT)+':'+str(c.ROOT):args[i]=arg+':ro'
    if arg==str(c.APP)+':/app:ro':args[i]=str(r/'app')+':/app:ro'
args[-1:-1]=['--bind',str(r/'tools/pytest')+':/cpu-pytest:ro','--bind',str(r/'tools/pytest_asyncio')+':/cpu-asyncio:ro']
host.update(APPTAINERENV_EXTRA_LANGS='',APPTAINERENV_TTS_SPK_ID='demo_spk',APPTAINERENV_VOXCPM_SPEAKER_ID='demo_spk')
host['APPTAINERENV_PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
assert hashlib.sha256((r/'tools/test_image_voice_session-r2.py').read_bytes()).hexdigest()=='46a93307f5a85e4cef11ce9963704481dbf137017f24e3666455de77d6f48d5d'
args[-1:-1]=['--bind',str(r/'tools/test_image_voice_session-r2.py')+':/app/engine/tests/test_image_voice_session.py:ro']
assert '--nv' not in args and sum(x.endswith(':/app:ro') for x in args)==1
code="import sys,torch;sys.path.insert(0,'/cpu-pytest');sys.path.insert(0,'/cpu-asyncio');sys.path.insert(0,'/app');sys.path.insert(0,'/app/engine/tests');assert not torch.cuda.is_initialized();import engine.app,pytest;result=pytest.main(['-q','-p','pytest_asyncio.plugin','-p','no:cacheprovider','-o','asyncio_default_fixture_loop_scope=function','-k','not test_network_topology_files_agree and not test_compose_matches_gpu2_serving_flags','--override-ini','addopts=','/app/engine/tests/test_image_voice_session.py']);assert not torch.cuda.is_initialized();print('ACTUAL_GATEWAY_CPU_CUDA_UNINITIALIZED');raise SystemExit(result)"
command=args+[str(c.OLD/'conda/engine/bin/python'),'-I','-B','-c',code]
p=subprocess.Popen(command,env=host,stdout=subprocess.PIPE,stderr=subprocess.PIPE,start_new_session=True);timed_out=False
try:out,err=p.communicate(timeout=420)
except subprocess.TimeoutExpired:
    timed_out=True;os.killpg(p.pid,signal.SIGTERM)
    try:out,err=p.communicate(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);out,err=p.communicate(timeout=10)
(state/'gateway.stdout').write_bytes(out);(state/'gateway.stderr').write_bytes(err)
remaining=ctrl.group_members({p.pid});assert not remaining
result=dict(exit=p.returncode,timed_out=timed_out,remaining_owned=remaining,command=command,stdout=out.decode(errors='replace'),stderr=err.decode(errors='replace'),GPU_used=False,model_and_session_fixtures=True,actual_whole_gateway_import=True,epoch=time.time())
(state/'gateway.receipt.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
'''
(D/'run-intent.json').write_text(json.dumps(dict(epoch=time.time(),remote_root=ROOT,CPU_only=True)))
sp=importlib.util.spec_from_file_location('cpu_gateway_run',P/'deployment/dh-engine-upstream-20261025-r1/remote_transport.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
raw=m.run(program,480);(D/'run.raw').write_text(raw,encoding='utf8');result=json.loads(raw)
(D/'stdout.raw').write_bytes(result['stdout'].encode());(D/'stderr.raw').write_bytes(result['stderr'].encode())
(D/'receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(exit=result['exit'],timed_out=result['timed_out'],remaining_owned=result['remaining_owned'],CPU_only=True)))
raise SystemExit(result['exit'])
